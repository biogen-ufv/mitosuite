import base64
import hashlib
import os
import re
import tempfile
from io import StringIO

from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature
import numpy as np
import streamlit as st

from common import files as common_files
from common import workspace
from common.genes import (DEFAULT_CLASS_COLORS, apply_trna_identity, cds_class_name, feature_name,
                          infer_leu_ser_anticodons, record_genetic_code, trna_identity_check)
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes
from smaug.parsers import load_genomes_from_text

try:
    from pycirclize import Circos
    from pycirclize.parser import Genbank as PyCirclizeGenbank
    from pycirclize.parser import Gff as PyCirclizeGff

    PYCIRCLIZE_AVAILABLE = True
except ImportError:
    PYCIRCLIZE_AVAILABLE = False


def resolve_species_name(rec, default_name):
    """Determines the display name of the species based on the 'organism' annotation."""
    organism = (
        rec.annotations.get("organism", "").strip()
        if hasattr(rec, "annotations")
        else ""
    )

    if not organism or "." in organism:
        raw_name = rec.id if (hasattr(rec, "id") and rec.id) else default_name
    else:
        raw_name = organism

    return raw_name.replace("_", " ")


def get_feature_label_text(f):
    """Extracts the best available display label from a feature and standardizes terms like 'origin of light strand' to 'OL'."""
    if getattr(f, "location", None) is None:
        return ""
    if "_nolabel" in f.qualifiers:          # second piece of a feature across the origin, or unnamed feature
        return ""
    if "_display" in f.qualifiers:          # name from the shared GenBank reading (groups_from_record)
        return f.qualifiers["_display"][0]

    gene = f.qualifiers.get("gene", [""])[0]
    product = f.qualifiers.get("product", [""])[0]
    locus = f.qualifiers.get("locus_tag", [""])[0]
    note = f.qualifiers.get("note", [""])[0]

    label = gene if gene else (product if product else (locus if locus else note))
    label = label.strip()

    # Combine metadata to detect 'origin of light strand' variations and convert to 'OL'
    combined_info = f"{label} {' '.join(f.qualifiers.get('note', []))} {' '.join(f.qualifiers.get('product', []))}".lower()
    ol_patterns = ["origin of light", "origin of l-strand", "origin of l strand", "light strand origin", "l-strand origin"]

    if any(pattern in combined_info for pattern in ol_patterns):
        return "OL"

    # Standardize nomenclature (CO1/COI/cox1/"cytochrome c oxidase subunit I" -> COX1, nad1 -> ND1,
    # 12S ribosomal RNA -> rrnS, tRNA-Leu (UUR) -> trnL2, D-loop/control region -> CR, ...)
    try:
        std = feature_name(f)
    except Exception:
        std = ""
    return std or label


def cds_class(f):
    """Gene class of a protein-coding feature from its standardized name."""
    try:
        name = feature_name(f) or get_feature_label_text(f) or ""
    except Exception:
        name = ""
    return cds_class_name(name)


def compute_spacers(feature_lists, genome_len, min_len=1):
    """Intergenic regions (on either strand) not covered by any annotated feature."""
    intervals = []
    for feats in feature_lists:
        for f in feats:
            parts = getattr(f.location, "parts", None) or [f.location]
            for part in parts:
                a, b = int(part.start), int(part.end)
                a, b = max(0, min(a, genome_len)), max(0, min(b, genome_len))
                if b > a:
                    intervals.append((a, b))
    intervals.sort()
    spacers, pos = [], 0
    for a, b in intervals:
        if a - pos >= min_len:
            spacers.append((pos, a))
        pos = max(pos, b)
    if genome_len - pos >= min_len:
        spacers.append((pos, genome_len))
    return [SeqFeature(location=FeatureLocation(a, b, strand=1), type="spacer",
                       qualifiers={"note": ["intergenic spacer"]}) for a, b in spacers]


def extract_clean_features(gbk_obj, category, strand):
    """Safely extracts distinct features per category, sanitizing coordinates within genome bounds."""
    all_feats = []
    if hasattr(gbk_obj, "records") and gbk_obj.records:
        for r in gbk_obj.records:
            all_feats.extend(getattr(r, "features", []))
    elif hasattr(gbk_obj, "record") and gbk_obj.record:
        all_feats.extend(getattr(gbk_obj.record, "features", []))
    elif hasattr(gbk_obj, "features"):
        all_feats.extend(getattr(gbk_obj, "features", []))

    genome_len = getattr(gbk_obj, "genome_length", 1000000)

    cds_feats = [f for f in all_feats if f.type.lower() == "cds"]
    trna_feats = [f for f in all_feats if f.type.lower() == "trna"]
    rrna_feats = [f for f in all_feats if f.type.lower() == "rrna"]
    gene_feats = [f for f in all_feats if f.type.lower() == "gene"]
    mrna_feats = [f for f in all_feats if f.type.lower() == "mrna"]

    if category == "CDS":
        if cds_feats:
            candidate_pool = cds_feats
        elif mrna_feats:
            candidate_pool = mrna_feats
        elif gene_feats:
            candidate_pool = gene_feats
        else:
            candidate_pool = []
    elif category == "tRNA":
        candidate_pool = trna_feats
    elif category == "rRNA":
        candidate_pool = rrna_feats
    elif category == "DLOOP":
        candidate_pool = []
        dloop_keys = ["d_loop", "d-loop", "control_region", "regulatory", "rep_origin", "at_rich_region"]
        for f in all_feats:
            ftype = f.type.lower()
            if ftype in dloop_keys:
                candidate_pool.append(f)
            elif ftype in ["misc_feature", "region"]:
                prod = "".join(f.qualifiers.get("product", [])).lower()
                note = "".join(f.qualifiers.get("note", [])).lower()
                gene = "".join(f.qualifiers.get("gene", [])).lower()
                if any(k in prod or k in note or k in gene for k in ["d-loop", "d_loop", "control region", "at-rich", "origin of light"]):
                    candidate_pool.append(f)
    else:
        candidate_pool = []

    filtered = []
    seen_locations = set()

    for f in candidate_pool:
        if getattr(f, "location", None) is None:
            continue

        raw_start = int(f.location.start)
        raw_end = int(f.location.end)

        # Discard elements fully outside genome boundaries
        if raw_start >= genome_len or raw_end <= 0:
            continue

        # Sanitize and bound coordinates to [0, genome_len]
        clean_start = max(0, min(raw_start, genome_len - 1))
        clean_end = max(clean_start + 1, min(raw_end, genome_len))

        # If feature required adjustment, recreate object with valid coordinates
        if clean_start != raw_start or clean_end != raw_end:
            f = SeqFeature(
                location=FeatureLocation(clean_start, clean_end, strand=getattr(f.location, "strand", 1)),
                type=f.type,
                qualifiers=getattr(f, "qualifiers", {})
            )

        f_len = abs(clean_end - clean_start)
        if genome_len > 0 and f_len >= 0.85 * genome_len:
            continue

        f_strand = getattr(f.location, "strand", 1)
        if f_strand is None or f_strand == 0:
            f_strand = 1

        match_strand = (strand == 1 and f_strand != -1) or (strand == -1 and f_strand == -1)
        if not match_strand:
            continue

        loc_key = (clean_start, clean_end, f_strand)
        if loc_key in seen_locations:
            continue

        seen_locations.add(loc_key)
        filtered.append(f)

    return filtered


def _unnamed(feat) -> bool:
    """A feature the GenBank reading could only name by type and index (misc_feature_6): not labelled."""
    return bool(re.fullmatch(rf"{re.escape(feat.feature_type)}_\d+", feat.name or ""))


def shared_reading(gb_text: str):
    """The GenBank reading of every map style (smaug.parsers), with MitoSuite's canonical gene names
    (common.genes.feature_name: COX1, ND4L, rrnS/rrnL, trnL1/trnL2 and trnS1/trnS2 by the codon family read,
    CR), so a gene has the same name whatever the record's convention (HGNC TRNL1/RNR1, "12S rRNA",
    "tRNA-Leu (UUR)") and in every module (Gene Order, Basic Stats)."""
    from types import SimpleNamespace

    from common.genes import LEU_SER
    from ringmap.genes import ALL_GENES

    genome = load_genomes_from_text(gb_text, filename="record.gb")[0]
    for feat in genome.features:
        shim = SimpleNamespace(type=feat.feature_type,
                               qualifiers={k: [v] for k, v in (feat.qualifiers or {}).items()})
        try:
            name = feature_name(shim)
        except Exception:
            continue
        if name in ALL_GENES or name in LEU_SER or name == "CR":
            feat.name = name
    return genome


def groups_from_record(genome, strand: int) -> dict:
    """Gene groups of one strand from the shared GenBank reading (smaug.parsers, as the Dual-ring style):
    the same features, names and gene classes in every map style. A feature across the origin
    (join(16024..16569,1..576)) becomes one piece per side: pyCirclize draws a feature from its first to its
    last part, so a single feature would cover the whole circle. Only the longest piece is labelled, and
    only the piece where transcription ends gets the arrow head."""
    from smaug.visualizer import classify_canonical_gene

    glen = genome.length
    groups = {k: [] for k in ("COX", "CYTB", "ATP", "ND", "CDS", "TRNA", "RRNA", "DLOOP")}
    for feat in genome.features:
        if (feat.strand == -1) != (strand == -1):
            continue
        cls = DUAL_RING_CLASSES[classify_canonical_gene(feat)]
        pieces = []
        for a, b in (feat.segments or [(feat.start, feat.end)]):
            pieces += [(a - 1, b)] if a <= b else [(a - 1, glen), (0, b)]
        pieces = [(max(0, a), min(glen, b)) for a, b in pieces if min(glen, b) > max(0, a)]
        if not pieces:
            continue
        longest = max(range(len(pieces)), key=lambda i: pieces[i][1] - pieces[i][0])
        head = len(pieces) - 1 if strand == 1 else 0
        for i, (a, b) in enumerate(pieces):
            q = {"gene": [feat.name], "_display": [feat.name]}
            if feat.product:
                q["product"] = [feat.product]
            if i != longest or _unnamed(feat):
                q["_nolabel"] = ["1"]
            if i != head:
                q["_body"] = ["1"]
            groups[cls].append(SeqFeature(location=FeatureLocation(a, b, strand=strand), type=feat.feature_type,
                                          qualifiers=q))
    return groups


LABEL_FONTS = ["Liberation Sans", "Noto Sans", "DejaVu Sans", "Ubuntu", "Ubuntu Condensed", "Liberation Serif"]
_R_EDGE = 105.0          # pycirclize: radius at the edge of the figure (MAX_R 100 + R_PLOT_MARGIN 5)


def heavy_strand(fwd_groups: dict, rev_groups: dict) -> int:
    """The strand carrying most of the genes (by length): the heavy strand in vertebrate mitogenomes (12 PCGs,
    2 rRNAs, 14 tRNAs). 1 or -1."""
    size = lambda groups: sum(int(f.location.end) - int(f.location.start) for fs in groups.values() for f in fs)
    return 1 if size(fwd_groups) >= size(rev_groups) else -1


def _text_width_pt(text: str, size: float, font: str, bold: bool = False) -> float:
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    try:
        tp = TextPath((0, 0), text, size=size, prop=FontProperties(family=font, weight="bold" if bold else "normal"))
        return float(tp.get_extents().width)
    except Exception:
        return len(text) * size * (0.66 if bold else 0.6)


def render_map(gbk, species_name: str, o: dict, class_colors: dict, dpi: int, genome=None):
    """(PNG bytes, SVG bytes, heavy strand) of the circular map. Fonts are resolved while saving, so the drawing
    and the export happen under the chosen font."""
    import matplotlib
    import matplotlib.pyplot as plt
    with matplotlib.rc_context({"font.family": "sans-serif",
                                "font.sans-serif": [o["font"], "DejaVu Sans"],
                                "font.serif": [o["font"], "DejaVu Serif"], "svg.fonttype": "path"}):
        if "Serif" in o["font"]:
            matplotlib.rcParams["font.family"] = "serif"
        fig, heavy = draw_map(gbk, species_name, o, class_colors, genome=genome)
        png = fig_to_bytes(fig, "png", dpi=dpi)
        svg = fig_to_bytes(fig, "svg")
        plt.close(fig)
    return png, svg, heavy


def draw_map(gbk, species_name: str, o: dict, class_colors: dict, genome=None):
    """Circular map of one genome. o: the settings of the page (see render_genome_viewer).
    label_place 'outside' (radial labels around the circle) or 'inside' (inside the gene when it fits, as in the
    Gene Order figure; tRNAs and genes too short for their name stay outside). label_black: outside labels in black
    instead of the gene colour; labels inside are always black."""
    S = float(o["fig_size"])
    circos = Circos(sectors={gbk.name: gbk.genome_length}, start=o["start_angle"])
    sector = circos.get_sector(gbk.name)
    glen = float(gbk.genome_length)

    gc_str = ""
    try:
        _, gc_arr = gbk.calc_gc_content()
        if len(gc_arr) > 0:
            mean_gc = np.mean(gc_arr)
            if mean_gc <= 1.0:
                mean_gc *= 100.0
            gc_str = f"\nGC: {mean_gc:.2f}%"
    except Exception:
        pass
    formatted_species = species_name.replace(" ", r"\ ")
    sector.text(f"$\\mathit{{{formatted_species}}}$\n{gbk.genome_length:,} bp{gc_str}", r=0,
                size=o["center_font_size"], ha="center", va="center", linespacing=1.2)

    fwd_center, rev_center, half_h = o["fwd_center"], o["rev_center"], o["gene_height"] / 2.0

    def strand_groups(strand):
        if genome is not None and genome.features:      # GenBank: the shared reading (as Dual-ring)
            return groups_from_record(genome, strand)
        cds = extract_clean_features(gbk, "CDS", strand=strand)     # GFF files
        groups = {k: [] for k in ("COX", "CYTB", "ATP", "ND", "CDS")}
        for f in cds:
            groups[cds_class(f)].append(f)
        groups["TRNA"] = extract_clean_features(gbk, "tRNA", strand=strand)
        groups["RRNA"] = extract_clean_features(gbk, "rRNA", strand=strand)
        groups["DLOOP"] = extract_clean_features(gbk, "DLOOP", strand=strand)
        return groups

    fwd_groups, rev_groups = strand_groups(1), strand_groups(-1)
    heavy = heavy_strand(fwd_groups, rev_groups)
    spacers = compute_spacers(list(fwd_groups.values()) + list(rev_groups.values()), gbk.genome_length) \
        if o["show_spacers"] else []

    fwd_track = sector.add_track((fwd_center - half_h, fwd_center + half_h))
    rev_track = sector.add_track((rev_center - half_h, rev_center + half_h))
    for strand, track, groups in ((1, fwd_track, fwd_groups), (-1, rev_track, rev_groups)):
        if spacers and strand == heavy:              # non-coding gaps: on the heavy strand only
            track.genomic_features(spacers, fc=class_colors["SPACER"], ec=class_colors["SPACER"], lw=0,
                                   plotstyle="box", alpha=o["alpha"])
        for cls, feats in groups.items():
            heads = [f for f in feats if "_body" not in f.qualifiers]
            bodies = [f for f in feats if "_body" in f.qualifiers]     # no arrow head inside a split feature
            for part, style in ((heads, o["plotstyle"]), (bodies, "box")):
                if part:
                    track.genomic_features(part, fc=class_colors[cls], ec="#111111", lw=o["lw"],
                                           plotstyle=style, alpha=o["alpha"])

    if o["show_labels"]:
        pt_per_r = S / 2.0 / _R_EDGE * 72.0                  # points per radius unit
        thick_pt = o["gene_height"] * pt_per_r
        for strand, groups, center in ((1, fwd_groups, fwd_center), (-1, rev_groups, rev_center)):
            for cls, feats in groups.items():
                colour = class_colors[cls]
                for f in feats:
                    try:
                        name = get_feature_label_text(f)
                        if not name or (o["ignore_hypothetical"] and "hypothetical" in name.lower()):
                            continue
                        if len(name) > o["max_label_length"] and name != "OL":
                            name = name[:o["max_label_length"]] + "…"
                        mid = max(0.0, min(float(f.location.start + f.location.end) / 2.0, glen))
                        inside = None
                        if o["label_place"] == "inside" and cls != "TRNA":
                            flen = float(f.location.end - f.location.start)
                            body = flen * (0.82 if o["plotstyle"] == "arrow" else 0.95)   # without the arrow head
                            arc_pt = body / glen * 2 * np.pi * center * pt_per_r
                            for fs in (o["label_size"], o["label_size"] - 1, o["label_size"] - 1.5):
                                if fs >= 4 and arc_pt >= _text_width_pt(name, fs, o["font"], True) + 4 \
                                        and thick_pt >= fs * 1.15:
                                    inside = fs
                                    break
                        if inside:
                            sector.text(name, x=mid, r=center, size=inside, orientation="horizontal",
                                        color="black", fontweight="bold", va="center", ha="center")
                            continue
                        lab_colour = "black" if o["label_black"] else colour
                        start_r = center + half_h
                        if o["label_r"] > start_r:
                            sector.line(r=(start_r, o["label_r"] - 1), start=mid, end=mid,
                                        color="#6b7280" if o["label_black"] else colour, lw=0.5)
                        sector.text(name, x=mid, r=o["label_r"], size=o["label_size"], orientation="vertical",
                                    color=lab_colour)
                    except Exception:
                        continue

    gcp, gcn, skp, skn = o["gc_colors"]
    if o["show_gc_content"]:
        try:
            pos_list, gc_contents = gbk.calc_gc_content()
            genome_gc = gbk.calc_genome_gc_content() if hasattr(gbk, "calc_genome_gc_content") \
                else np.mean(gc_contents)
            norm_gc = gc_contents - genome_gc
            abs_max = max(np.abs(norm_gc)) if len(norm_gc) > 0 else 1.0
            gc_track = sector.add_track(o["gc_r"])
            gc_track.fill_between(pos_list, np.where(norm_gc > 0, norm_gc, 0), 0, vmin=-abs_max, vmax=abs_max,
                                  color=gcp)
            gc_track.fill_between(pos_list, np.where(norm_gc < 0, norm_gc, 0), 0, vmin=-abs_max, vmax=abs_max,
                                  color=gcn)
        except Exception:
            pass
    if o["show_gc_skew"]:
        try:
            pos_list, gc_skews = gbk.calc_gc_skew()
            abs_max = max(np.abs(gc_skews)) if len(gc_skews) > 0 else 1.0
            skew_track = sector.add_track(o["skew_r"])
            skew_track.fill_between(pos_list, np.where(gc_skews > 0, gc_skews, 0), 0, vmin=-abs_max,
                                    vmax=abs_max, color=skp)
            skew_track.fill_between(pos_list, np.where(gc_skews < 0, gc_skews, 0), 0, vmin=-abs_max,
                                    vmax=abs_max, color=skn)
        except Exception:
            pass

    ticks_track = sector.add_track((o["tick_r"], o["tick_r"]))
    ticks_track.xticks_by_interval(interval=o["tick_interval"], label_size=o["tick_label_size"],
                                   label_margin=o["label_margin"],
                                   show_endlabel=glen % o["tick_interval"] > o["tick_interval"] / 2)
    fig = circos.plotfig(figsize=(S, S), dpi=PREVIEW_DPI)
    if o.get("show_legend"):
        present = [k for k in CLASS_LABELS if fwd_groups.get(k) or rev_groups.get(k)]
        if spacers:
            present.append("SPACER")
        _add_classic_legend(fig, class_colors, present, max(6.0, o["label_size"] + 1))
    return fig, heavy


# ------------------------------------------------------------------ smAUG map style ---- #
STYLE_ARROW = "➡️ Arrow"
STYLE_BOX = "▬ Box"
STYLE_DUAL = "◎ Dual-ring"
MAP_STYLES = [STYLE_ARROW, STYLE_BOX, STYLE_DUAL]

# Legend text of each gene group, the same in every map style
CLASS_LABELS = {
    "ND": "Complex I (ND1–ND6, ND4L)", "CYTB": "Complex III (CYTB)", "COX": "Complex IV (COX1–COX3)",
    "ATP": "Complex V (ATP6, ATP8)", "CDS": "Other features", "RRNA": "rRNA (12S / 16S)", "TRNA": "tRNA genes",
    "DLOOP": "D-loop / Control Region", "SPACER": "Intergenic spacers",
}
# viewer gene groups -> groups of the Dual-ring drawing (smaug.visualizer)
DUAL_RING_KEYS = {"ND": "complex_i", "CYTB": "complex_iii", "COX": "complex_iv", "ATP": "complex_v",
                  "RRNA": "rrna", "TRNA": "trna", "DLOOP": "dloop", "CDS": "other"}
DUAL_RING_CLASSES = {v: k for k, v in DUAL_RING_KEYS.items()}


def _viewer_default_colors() -> dict:
    """Default colours of the viewer, all styles: the shared gene-class palette plus the GC profile colour."""
    try:
        from smaug.visualizer import GC_PROFILE_COLOR
    except ImportError:
        GC_PROFILE_COLOR = "#0284C7"
    return {**DEFAULT_CLASS_COLORS, "GC": GC_PROFILE_COLOR}


VIEWER_COLORS = _viewer_default_colors()


def _add_classic_legend(fig, class_colors: dict, present: list, size: float) -> None:
    """Gene-group legend to the right of an Arrow / Box map (kept by the tight bounding box on export)."""
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=class_colors[k], edgecolor="#111111", linewidth=0.5, label=CLASS_LABELS[k])
               for k in CLASS_LABELS if k in present]
    if handles:
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                   fontsize=size, handlelength=1.2, handleheight=1.0, borderaxespad=0.0)


def _smaug_settings() -> dict:
    """Options of the Dual-ring style (the pyCirclize settings do not apply; colours are shared)."""
    with st.expander("◎ Dual-ring Settings", expanded=True):
        d1, d2, d3 = st.columns(3)
        show_gc = d1.checkbox("GC content profile", value=True, key="vw_smaug_gc")
        show_trna = d2.checkbox("tRNA labels", value=False, key="vw_smaug_trna")
        dpi = d3.select_slider("PNG resolution (DPI)", options=[300, 600], value=300, key="vw_smaug_dpi")
        st.markdown("**Track positions** (radius from the centre; the gene rings start at 257)")
        r1, r2, r3, r4 = st.columns(4)
        r_scale = r1.slider("Size markers (kb ruler)", 120, 255, 250, step=1, key="vw_smaug_r_scale",
                            help="Ring of the tick marks; the kb labels sit 16 px inside it.")
        r_gc = r2.slider("GC reference circle", 60, 250, 168, step=1, key="vw_smaug_r_gc", disabled=not show_gc,
                         help="Dashed circle at the reference GC (50% or the genome mean, below).")
        r_gc_amp = r3.slider("GC profile height", 0, 80, 34, step=1, key="vw_smaug_r_gc_amp", disabled=not show_gc,
                             help="Radial excursion of a ±25 percentage-point GC deviation.")
        r_center = r4.slider("Central circle", 40, 160, 94, step=1, key="vw_smaug_r_center")
        gc_ref = st.radio("GC reference", ["50", "mean"], horizontal=True, key="vw_smaug_gc_ref", disabled=not show_gc,
                          format_func={"50": "50% GC", "mean": "Genome mean GC"}.get)
    return dict(show_gc=show_gc, show_trna=show_trna, dpi=dpi,
                radii={"scale": r_scale, "gc": r_gc, "gc_amp": r_gc_amp, "center": r_center},
                gc_reference=0.5 if gc_ref == "50" else None)


def _render_smaug_map(idx: int, species_name: str, gb_text: str | None, so: dict, class_colors: dict,
                      gc_color: str, show_legend: bool) -> None:
    """One GenBank record in the Dual-ring style (smAUG figure layout, genes only, no ORF search)."""
    import streamlit.components.v1 as components

    from smaug.models import AnalysisConfig, AnalysisResult
    from smaug.visualizer import png_backend_available, render_circular_svg, svg_to_png_bytes, svg_viewer_html

    if not gb_text:
        st.warning("The Dual-ring style needs a GenBank record (annotation and sequence): GFF files are drawn "
                   "in the Arrow or Box style only.")
        return
    colors = {DUAL_RING_KEYS[k]: v for k, v in class_colors.items() if k in DUAL_RING_KEYS}
    colors["gc"] = gc_color
    cache = st.session_state.setdefault("vw_smaug_cache", {})
    if len(cache) > 48:
        cache.clear()
    skey = (hashlib.sha256(gb_text.encode("utf-8", errors="replace")).hexdigest(), so["show_gc"], so["show_trna"],
            tuple(sorted(so["radii"].items())), so["gc_reference"], tuple(sorted(colors.items())), show_legend)
    if skey not in cache:
        rec = shared_reading(gb_text)
        layout = AnalysisResult(genome=rec, config=AnalysisConfig(genetic_code=rec.genetic_code))
        cache[skey] = render_circular_svg(layout, show_orfs=False, show_title=False, height=820,
                                          width=1220 if show_legend else 880, show_legend=show_legend,
                                          show_gc=so["show_gc"], show_trna_labels=so["show_trna"],
                                          radii=so["radii"], gc_reference=so["gc_reference"],
                                          colors=colors)
    svg = cache[skey]

    stem = common_files.safe_filename(species_name.replace(" ", "_"), "map") + "_map"
    png = None
    if png_backend_available():
        pkey = skey + ("png", so["dpi"])
        if pkey not in cache:
            cache[pkey] = svg_to_png_bytes(svg, scale=so["dpi"] / 96)
        png = cache[pkey]

    if png:
        st.image(png, use_container_width=True)
    else:
        components.html(svg_viewer_html(svg, f"{stem}_300dpi.png"), height=860, scrolling=True)

    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button("📥 Download SVG", svg.encode("utf-8"), f"{stem}.svg", "image/svg+xml",
                       key=f"dl_smaug_svg_{idx}", on_click="ignore")
    if png:
        b2.download_button(f"📥 Download PNG ({so['dpi']} DPI)", png, f"{stem}_{so['dpi']}dpi.png", "image/png",
                           key=f"dl_smaug_png_{idx}", on_click="ignore")


def render_genome_viewer():
    """Main rendering function to be imported into larger Streamlit applications."""
    st.title("🧬 Circular Genome Viewer (pyCirclize)")
    st.markdown("""
    This application allows you to load GenBank (`.gbk`, `.gb`, `.gbff`) and GFF (`.gff`, `.gff3`) files.
    Each sequence/species is rendered individually with properly formatted names and options to download in **PNG** and **SVG**.
    """)

    uploaded_files = workspace.uploader(
        "📂 Upload GenBank or GFF file(s) (.gbk, .gb, .gbff, .gff, .gff3)",
        type=["gbk", "gb", "gbff", "gff", "gff3"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        sc1, sc2 = st.columns([3, 1])
        map_style = sc1.radio("Map style", MAP_STYLES, horizontal=True, key="vw_style",
                              help="Arrow / Box: pyCirclize maps with genes as arrows or boxes. Dual-ring: genes on "
                                   "two strand rings with callout labels and a GC profile (GenBank records).")
        show_legend = sc2.checkbox("Show legend", value=True, key="vw_legend")
        smaug_mode = map_style == STYLE_DUAL
        with st.expander("🎨 Color Scheme", expanded=False):
            st.markdown("**Genes**")
            cc = st.columns(5)
            color_cox = cc[0].color_picker("Cytochrome c oxidase (COX)", VIEWER_COLORS["COX"], key="g_ccox")
            color_cytb = cc[1].color_picker("Cytochrome b (CYTB)", VIEWER_COLORS["CYTB"], key="g_ccytb")
            color_atp = cc[2].color_picker("ATP synthase (ATP)", VIEWER_COLORS["ATP"], key="g_catp")
            color_nd = cc[3].color_picker("NADH dehydrogenase (ND)", VIEWER_COLORS["ND"], key="g_cnd")
            color_cds_other = cc[4].color_picker("Other CDS / features", VIEWER_COLORS["CDS"], key="g_ccds")
            cc2 = st.columns(5)
            color_rrna = cc2[0].color_picker("rRNA", VIEWER_COLORS["RRNA"], key="g_crrna2")
            color_trna = cc2[1].color_picker("tRNA", VIEWER_COLORS["TRNA"], key="g_ctrna2")
            color_dloop = cc2[2].color_picker("D-loop / OL / Control", VIEWER_COLORS["DLOOP"], key="g_cdloop2")
            color_spacer = cc2[3].color_picker("Intergenic spacers", VIEWER_COLORS["SPACER"], key="g_cspacer")
            show_spacers = cc2[4].checkbox("Show spacers", value=True, key="g_show_spacers")

            st.markdown("**GC tracks**")
            col_gc6, col_gc7, col_gc8, col_gc9 = st.columns(4)
            with col_gc6:
                color_gc_pos = st.color_picker("GC Content (+)", VIEWER_COLORS["GC"], key="g_gc_p",
                                               help="Also the colour of the GC profile in the Dual-ring style.")
            with col_gc7:
                color_gc_neg = st.color_picker("GC Content (-)", "#808080", key="g_gc_n")
            with col_gc8:
                color_skew_pos = st.color_picker("GC Skew (+)", "#808000", key="g_sk_p")
            with col_gc9:
                color_skew_neg = st.color_picker("GC Skew (-)", "#800080", key="g_sk_n")

        class_colors = {
            "COX": color_cox, "CYTB": color_cytb, "ATP": color_atp, "ND": color_nd, "CDS": color_cds_other,
            "RRNA": color_rrna, "TRNA": color_trna, "DLOOP": color_dloop, "SPACER": color_spacer,
        }

        if smaug_mode:
            smaug_opts = _smaug_settings()
        else:
            if not PYCIRCLIZE_AVAILABLE:
                st.error("The `pycirclize` library is not installed in the Python environment.")
                return

            with st.expander("⚙️ pyCirclize Settings", expanded=False):
                col_c1, col_c2, col_c3 = st.columns(3)
                with col_c1:
                    st.markdown("**📐 Layout & Scale**")
                    pyc_start_angle = st.slider("Start Angle", 0, 360, 0, step=15, key="pyc_sa")
                    pyc_fwd_center = st.slider("Forward Strand Radius (+)", 50.0, 100.0, 90.0, step=0.5, key="pyc_fc")
                    pyc_rev_center = st.slider("Reverse Strand Radius (-)", 50.0, 100.0, 80.0, step=0.5, key="pyc_rc")
                    pyc_gene_height = st.slider("Gene Feature Thickness", 2.0, 20.0, 15.0, step=0.5, key="pyc_gh")
                    pyc_alpha = st.slider("Feature Opacity", 0.1, 1.0, 1.0, step=0.1, key="pyc_al")
                    pyc_lw = st.slider("Border Thickness (lw)", 0.0, 2.0, 0.7, step=0.1, key="pyc_lw")
                    pyc_fig_size = st.slider("Image Size (inches)", 4, 25, 10, step=1, key="pyc_fs")
                    pyc_dpi = st.select_slider("DPI Resolution (PNG)", options=[150, 300, 600, 1200], value=PUBLICATION_DPI, key="pyc_dpi")

                with col_c2:
                    st.markdown("**🏷️ Labels & Ticks**")
                    pyc_tick_interval = st.number_input("Tick Interval (bp)", 100, 500000, 1000, 500, key="pyc_ti")
                    pyc_tick_r = st.slider("Tick Radius (r)", 10, 100, 65, step=1, key="pyc_tr")
                    pyc_tick_label_size = st.slider("Tick Font Size", 4, 20, 8, step=1, key="pyc_tls")
                    pyc_center_font_size = st.slider("Center Text Font Size", 4, 24, 10, step=1, key="pyc_cfs")
                    pyc_label_margin = st.slider("Scale Offset", 1, 10, 2, step=1, key="pyc_lm")
                    show_feature_labels = st.checkbox("Display Feature Labels", value=True, key="pyc_sfl")
                    ignore_hypothetical = st.checkbox("Hide Hypothetical", value=True, key="pyc_ih")
                    pyc_label_r_offset = st.slider("Label Radius Offset (r)", 95, 150, 100, step=1, key="pyc_lro")
                    pyc_feature_label_size = st.slider("Label Font Size", 4, 20, 7, step=1, key="pyc_fls")
                    pyc_max_label_length = st.slider("Truncate Name At", 10, 60, 20, step=5, key="pyc_mll")
                    label_place = st.radio("Gene names", ["outside", "inside"], horizontal=True, key="pyc_lplace",
                                           format_func={"outside": "Around the circle",
                                                        "inside": "Inside the genes (tRNAs outside)"}.get,
                                           help="Inside: in the gene itself, in black, as in the Gene Order figure; a "
                                                "gene too short for its name keeps it outside.")
                    label_black = st.radio("Names outside the circle", ["colour", "black"], horizontal=True,
                                           key="pyc_lcolour", format_func={"colour": "Gene colours",
                                                                            "black": "Black"}.get) == "black"
                    label_font = st.selectbox("Font", LABEL_FONTS, key="pyc_font",
                                              help="Liberation Sans has the metrics of Arial / Helvetica.")

                with col_c3:
                    st.markdown("**📊 GC Content & GC Skew**")
                    show_gc_content = st.checkbox("Display GC Content", value=True, key="pyc_gc")
                    pyc_gc_r = st.slider("GC Content Radius Range", 5, 100, (50, 60), step=1, key="pyc_gcr")
                    show_gc_skew = st.checkbox("Display GC Skew", value=True, key="pyc_skew")
                    pyc_skew_r = st.slider("GC Skew Radius Range", 5, 100, (39, 49), step=1, key="pyc_skr")

            pyc_plotstyle = "box" if map_style == STYLE_BOX else "arrow"

        fix_trna = st.checkbox(
            "Check tRNA identities against the anticodon (ARAGORN)", value=True, key="vw_fix_trna",
            help="A tRNA whose name disagrees with the anticodon read in its own sequence (e.g. a file where "
                 "tRNA-Trp was saved as tRNA-Thr) is shown with the identity read from the sequence, and listed.")
        temp_files_to_clean = []
        parsed_objects = []
        gb_texts = []          # GenBank text of each parsed object (None for GFF), for the Dual-ring style
        shared_recs = []       # the shared GenBank reading (smaug.parsers) of each object, None for GFF

        for file in uploaded_files:
            file_name = file.name.lower()
            file_bytes = file.getvalue()

            is_gff = file_name.endswith((".gff", ".gff3"))
            if is_gff:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".gff", mode="wb") as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name
                temp_files_to_clean.append(tmp_path)
                try:
                    gff_obj = PyCirclizeGff(tmp_path)
                    species_display_name = file.name.replace("_", " ")
                    parsed_objects.append((species_display_name, gff_obj))
                    gb_texts.append(None)
                    shared_recs.append(None)
                except Exception as e:
                    st.warning(f"Failed to process {file.name} as GFF: {e}")
            else:
                try:
                    content_text = file_bytes.decode("utf-8", errors="ignore")
                    records = list(SeqIO.parse(StringIO(content_text), "genbank"))

                    if not records:
                        st.warning(f"No valid GenBank records found in {file.name}")
                        continue

                    for rec in records:
                        species_display_name = resolve_species_name(rec, file.name)

                        if "molecule_type" not in rec.annotations:
                            rec.annotations["molecule_type"] = "DNA"

                        rec.features = [f for f in rec.features if getattr(f, "location", None) is not None]
                        gcode = record_genetic_code(rec)
                        if fix_trna:
                            wrong = trna_identity_check(rec, gcode)
                            if wrong:
                                st.warning(
                                    f"**{species_display_name}**: {len(wrong)} tRNA name(s) in the file disagree with "
                                    "the anticodon read in the sequence; the map shows the identity from the sequence. "
                                    "Fix the file (e.g. re-run Uniformization) to keep it consistent.")
                                st.dataframe(
                                    [{"position": w["position"], "strand": w["strand"], "in the file": w["name"],
                                      "from the sequence": w["read"], "anticodon": w["anticodon"].upper()}
                                     for w in wrong], hide_index=True, use_container_width=True)
                                for w in wrong:
                                    apply_trna_identity(w)
                        infer_leu_ser_anticodons(rec, gcode)   # trnL1/L2, trnS1/S2 when the file does not say

                        gb_buf = StringIO()
                        SeqIO.write(rec, gb_buf, "genbank")
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".gbk", mode="w", encoding="utf-8") as tmp_fix:
                            tmp_fix.write(gb_buf.getvalue())
                            tmp_fix_path = tmp_fix.name
                        temp_files_to_clean.append(tmp_fix_path)

                        gbk_obj = PyCirclizeGenbank(tmp_fix_path)
                        parsed_objects.append((species_display_name, gbk_obj))
                        gb_texts.append(gb_buf.getvalue())
                        try:
                            shared_recs.append(shared_reading(gb_buf.getvalue()))
                        except Exception:
                            shared_recs.append(None)    # the pyCirclize reading is used for this record
                except Exception as e:
                    st.warning(f"Error reading GenBank records from {file.name}: {e}")

        if not parsed_objects:
            st.error("No valid sequences were found in the provided files.")
        else:
            st.markdown("---")
            col_sel1, col_sel2 = st.columns([2, 1])
            with col_sel1:
                seq_options = ["All Sequences"] + [f"{display_name} ({obj.genome_length:,} bp)" for display_name, obj in parsed_objects]
                selected_option = st.selectbox("🎯 Select Sequence:", seq_options)

            if st.button("🚀 Generate Genomic Map(s)", key="btn_pyc"):
                st.session_state["gen_pyc"] = True

            if st.session_state.get("gen_pyc", False):
                entries = [(n, o, t, r) for (n, o), t, r in zip(parsed_objects, gb_texts, shared_recs)]
                if selected_option == "All Sequences":
                    targets_to_render = entries
                else:
                    selected_idx = seq_options.index(selected_option) - 1
                    targets_to_render = [entries[selected_idx]]

                st.info(f"Rendering **{len(targets_to_render)}** circular plot(s)...")

                for idx, (species_name, gbk, gb_text, shared_rec) in enumerate(targets_to_render):
                    st.markdown(f"### 🧬 Sequence {idx+1}: **{species_name}** ({gbk.genome_length:,} bp)")
                    if smaug_mode:
                        try:
                            _render_smaug_map(idx, species_name, gb_text, smaug_opts, class_colors,
                                              color_gc_pos, show_legend)
                        except Exception as err:
                            st.error(f"smAUG could not draw {species_name}: {err}")
                        continue

                    try:
                        opts = dict(start_angle=pyc_start_angle, fwd_center=pyc_fwd_center, rev_center=pyc_rev_center,
                                    plotstyle=pyc_plotstyle, gene_height=pyc_gene_height, alpha=pyc_alpha, lw=pyc_lw,
                                    fig_size=pyc_fig_size, tick_interval=pyc_tick_interval, tick_r=pyc_tick_r,
                                    tick_label_size=pyc_tick_label_size, center_font_size=pyc_center_font_size,
                                    label_margin=pyc_label_margin, show_labels=show_feature_labels,
                                    ignore_hypothetical=ignore_hypothetical, label_r=pyc_label_r_offset,
                                    label_size=pyc_feature_label_size, max_label_length=pyc_max_label_length,
                                    label_place=label_place, label_black=label_black, font=label_font,
                                    show_gc_content=show_gc_content, gc_r=pyc_gc_r, show_gc_skew=show_gc_skew,
                                    skew_r=pyc_skew_r, show_spacers=show_spacers, show_legend=show_legend,
                                    gc_colors=(color_gc_pos, color_gc_neg, color_skew_pos, color_skew_neg))
                        buf_png, buf_svg, heavy = render_map(gbk, species_name, opts, class_colors, pyc_dpi,
                                                             genome=shared_rec)
                        b64 = base64.b64encode(buf_svg).decode()
                        st.markdown(f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;max-width:'
                                    f'{min(1100, 96 * pyc_fig_size)}px;background:white">', unsafe_allow_html=True)
                        if show_spacers:
                            st.caption(f"Intergenic spacers drawn on the heavy strand ({'+' if heavy == 1 else '−'}"
                                       ", the one carrying most of the genes).")

                        c_btn1, c_btn2 = st.columns(2)
                        with c_btn1:
                            st.download_button(
                                f"📥 Download PNG ({pyc_dpi} DPI)",
                                data=buf_png,
                                file_name=f"{species_name}_map.png",
                                mime="image/png",
                                key=f"dl_png_{idx}", on_click="ignore"
                            )
                        with c_btn2:
                            st.download_button(
                                "📥 Download SVG",
                                data=buf_svg,
                                file_name=f"{species_name}_map.svg",
                                mime="image/svg+xml",
                                key=f"dl_svg_{idx}", on_click="ignore"
                            )

                    except Exception as err:
                        st.error(f"Error rendering plot for {species_name}: {err}")

        for t_path in temp_files_to_clean:
            if os.path.exists(t_path):
                try:
                    os.remove(t_path)
                except Exception:
                    pass


if __name__ == "__main__":
    st.set_page_config(page_title="Circular Genome Viewer", layout="wide")
    render_genome_viewer()
