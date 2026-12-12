import base64
import hashlib
import os
import tempfile
from io import StringIO

from Bio import SeqIO
from Bio.SeqFeature import FeatureLocation, SeqFeature
import numpy as np
import streamlit as st

from common import files as common_files
from common import workspace
from common.genes import DEFAULT_CLASS_COLORS, cds_class_name, feature_name, infer_leu_ser_anticodons
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes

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


def render_map(gbk, species_name: str, o: dict, class_colors: dict, dpi: int):
    """(PNG bytes, SVG bytes, heavy strand) of the circular map. Fonts are resolved while saving, so the drawing
    and the export happen under the chosen font."""
    import matplotlib
    import matplotlib.pyplot as plt
    with matplotlib.rc_context({"font.family": "sans-serif",
                                "font.sans-serif": [o["font"], "DejaVu Sans"],
                                "font.serif": [o["font"], "DejaVu Serif"], "svg.fonttype": "path"}):
        if "Serif" in o["font"]:
            matplotlib.rcParams["font.family"] = "serif"
        fig, heavy = draw_map(gbk, species_name, o, class_colors)
        png = fig_to_bytes(fig, "png", dpi=dpi)
        svg = fig_to_bytes(fig, "svg")
        plt.close(fig)
    return png, svg, heavy


def draw_map(gbk, species_name: str, o: dict, class_colors: dict):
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
        cds = extract_clean_features(gbk, "CDS", strand=strand)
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
            if feats:
                track.genomic_features(feats, fc=class_colors[cls], ec="#111111", lw=o["lw"],
                                       plotstyle=o["plotstyle"], alpha=o["alpha"])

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
    return fig, heavy


# ------------------------------------------------------------------ smAUG map style ---- #
STYLE_CLASSIC = "🗺️ Classic (pyCirclize)"
STYLE_SMAUG = "🐉 smAUG (hidden ORFs)"


def _smaug_settings() -> dict:
    """Options of the smAUG drawing style (the classic colour and pyCirclize settings do not apply)."""
    from smaug.genetic_codes import list_genetic_codes
    from smaug.models import PRESETS

    codes = {tid: name for tid, name, _, _ in list_genetic_codes()}
    with st.expander("🐉 smAUG Map Settings", expanded=True):
        c1, c2, c3 = st.columns(3)
        preset = c1.selectbox("Hidden ORF preset", ["mdp", "standard", "strict"],
                              format_func=lambda k: PRESETS[k]["label"], key="vw_smaug_preset")
        gcode = c2.selectbox("Genetic code", ["auto"] + sorted(codes), key="vw_smaug_gcode",
                             format_func=lambda t: "From the file (/transl_table)" if t == "auto"
                             else f"Table {t} — {codes[t]}")
        view = c3.radio("Figure", ["circular", "host"], horizontal=True, key="vw_smaug_view",
                        format_func={"circular": "Circular map", "host": "Host-gene architecture"}.get)
        d1, d2, d3 = st.columns(3)
        show_gc = d1.checkbox("GC content ring", value=True, key="vw_smaug_gc", disabled=view == "host")
        show_trna = d2.checkbox("tRNA labels", value=False, key="vw_smaug_trna", disabled=view == "host")
        dpi = d3.select_slider("PNG resolution (DPI)", options=[300, 600], value=300, key="vw_smaug_dpi")
    st.caption("smAUG draws the canonical genes of each record with the hidden ORFs and mitochondrial-derived "
               "peptides it finds in all six frames. Full analysis, BLAST and exports: 🐉 smAUG page.")
    return dict(preset=preset, gcode=gcode, view=view, show_gc=show_gc, show_trna=show_trna, dpi=dpi)


def _render_smaug_map(idx: int, species_name: str, gb_text: str | None, so: dict) -> None:
    """One record drawn in the smAUG style, with SVG / PNG / ORF table downloads."""
    import pandas as pd
    import streamlit.components.v1 as components

    from smaug.annotator import export_tabular
    from smaug.models import MAX_GENOME_BP, AnalysisConfig
    from smaug.parsers import load_genomes_from_text
    from smaug.pipeline import run_analysis
    from smaug.visualizer import (png_backend_available, render_circular_svg, render_host_genes_svg,
                                  svg_to_png_bytes, svg_viewer_html)

    if not gb_text:
        st.warning("The smAUG style needs a GenBank record (annotation and sequence): GFF files are drawn "
                   "in the classic style only.")
        return
    cache = st.session_state.setdefault("vw_smaug_cache", {})
    if len(cache) > 48:
        cache.clear()
    rkey = (hashlib.sha256(gb_text.encode("utf-8", errors="replace")).hexdigest(), so["preset"], so["gcode"])
    if rkey not in cache:
        rec = load_genomes_from_text(gb_text, filename="record.gb")[0]
        if rec.length > MAX_GENOME_BP:
            st.error(f"{rec.length:,} bp exceeds the smAUG limit of {MAX_GENOME_BP:,} bp "
                     "(designed for mitochondrial genomes).")
            return
        gcode = rec.genetic_code if so["gcode"] == "auto" else int(so["gcode"])
        cfg = AnalysisConfig.from_preset(so["preset"], genetic_code=gcode, circular=rec.topology != "linear")
        with st.spinner("Scanning hidden ORFs with smAUG..."):
            cache[rkey] = run_analysis(rec, cfg)
    res = cache[rkey]

    host = so["view"] == "host"
    skey = rkey + (("host",) if host else ("circ", so["show_gc"], so["show_trna"]))
    if skey not in cache:
        cache[skey] = (render_host_genes_svg(res) if host
                       else render_circular_svg(res, show_gc=so["show_gc"], show_trna_labels=so["show_trna"]))
    svg = cache[skey]

    m1, m2, m3 = st.columns(3)
    m1.metric("Hidden ORFs", len(res.orfs), f"{res.config.min_aa}–{res.config.max_aa} aa")
    m2.metric("Inside host genes", res.summary["orfs_inside_or_overlapping_genes"],
              f"{res.summary['orfs_intergenic']} intergenic")
    m3.metric("Curated MDPs", res.summary["known_mdp_matches"], f"Code table {res.config.genetic_code}")

    stem = common_files.safe_filename(species_name.replace(" ", "_"), "map") + (
        "_smaug_host_genes" if host else "_smaug_map")
    png = None
    if png_backend_available():
        pkey = skey + ("png", so["dpi"])
        if pkey not in cache:
            cache[pkey] = svg_to_png_bytes(svg, scale=so["dpi"] / 96)
        png = cache[pkey]

    if png:
        st.image(png, use_container_width=True)
    else:
        components.html(svg_viewer_html(svg, f"{stem}_300dpi.png"), height=880 if host else 920, scrolling=True)

    b1, b2, b3 = st.columns(3)
    b1.download_button("📥 Download SVG", svg.encode("utf-8"), f"{stem}.svg", "image/svg+xml",
                       key=f"dl_smaug_svg_{idx}", on_click="ignore")
    if png:
        b2.download_button(f"📥 Download PNG ({so['dpi']} DPI)", png, f"{stem}_{so['dpi']}dpi.png", "image/png",
                           key=f"dl_smaug_png_{idx}", on_click="ignore")
    b3.download_button("📥 Hidden ORFs (.tsv)", export_tabular(res, "\t").encode("utf-8"),
                       f"{stem.rsplit('_smaug', 1)[0]}_smaug_orfs.tsv", "text/tab-separated-values",
                       key=f"dl_smaug_tsv_{idx}", on_click="ignore")
    if res.orfs:
        with st.expander(f"📋 Hidden ORFs ({len(res.orfs)})", expanded=False):
            st.dataframe(pd.DataFrame([{
                "ORF ID": o.orf_id, "Host Gene": o.primary_host_gene or "Intergenic",
                "Localization": o.host_summary, "Coords": f"{o.start}..{o.end}", "Strand": o.strand_symbol,
                "aa": o.aa_length, "Score": o.mdp_score, "Curated MDP": o.known_mdp_match or "",
            } for o in res.orfs]), hide_index=True, use_container_width=True)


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
        map_style = st.radio("Map style", [STYLE_CLASSIC, STYLE_SMAUG], horizontal=True, key="vw_map_style",
                             help="smAUG: canonical genes plus the hidden ORFs and mitochondrial-derived peptides "
                                  "found in all six frames (GenBank records).")
        smaug_mode = map_style == STYLE_SMAUG
        if smaug_mode:
            smaug_opts = _smaug_settings()
        else:
            with st.expander("🎨 Color Scheme", expanded=False):
                st.markdown("**Genes**")
                cc = st.columns(5)
                color_cox = cc[0].color_picker("Cytochrome c oxidase (COX)", DEFAULT_CLASS_COLORS["COX"], key="g_ccox")
                color_cytb = cc[1].color_picker("Cytochrome b (CYTB)", DEFAULT_CLASS_COLORS["CYTB"], key="g_ccytb")
                color_atp = cc[2].color_picker("ATP synthase (ATP)", DEFAULT_CLASS_COLORS["ATP"], key="g_catp")
                color_nd = cc[3].color_picker("NADH dehydrogenase (ND)", DEFAULT_CLASS_COLORS["ND"], key="g_cnd")
                color_cds_other = cc[4].color_picker("Other CDS", DEFAULT_CLASS_COLORS["CDS"], key="g_ccds")
                cc2 = st.columns(5)
                color_rrna = cc2[0].color_picker("rRNA", DEFAULT_CLASS_COLORS["RRNA"], key="g_crrna2")
                color_trna = cc2[1].color_picker("tRNA", DEFAULT_CLASS_COLORS["TRNA"], key="g_ctrna2")
                color_dloop = cc2[2].color_picker("D-loop / OL / Control", DEFAULT_CLASS_COLORS["DLOOP"], key="g_cdloop2")
                color_spacer = cc2[3].color_picker("Intergenic spacers", DEFAULT_CLASS_COLORS["SPACER"], key="g_cspacer")
                show_spacers = cc2[4].checkbox("Show spacers", value=True, key="g_show_spacers")

                st.markdown("**GC tracks**")
                col_gc6, col_gc7, col_gc8, col_gc9 = st.columns(4)
                with col_gc6:
                    color_gc_pos = st.color_picker("GC Content (+)", "#000000", key="g_gc_p")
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
                    pyc_plotstyle = st.selectbox("Gene Style", ["arrow", "box"], index=0, key="pyc_ps")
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

        temp_files_to_clean = []
        parsed_objects = []
        gb_texts = []          # GenBank text of each parsed object (None for GFF), for the smAUG style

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
                        infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say

                        gb_buf = StringIO()
                        SeqIO.write(rec, gb_buf, "genbank")
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".gbk", mode="w", encoding="utf-8") as tmp_fix:
                            tmp_fix.write(gb_buf.getvalue())
                            tmp_fix_path = tmp_fix.name
                        temp_files_to_clean.append(tmp_fix_path)

                        gbk_obj = PyCirclizeGenbank(tmp_fix_path)
                        parsed_objects.append((species_display_name, gbk_obj))
                        gb_texts.append(gb_buf.getvalue())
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
                entries = [(n, o, t) for (n, o), t in zip(parsed_objects, gb_texts)]
                if selected_option == "All Sequences":
                    targets_to_render = entries
                else:
                    selected_idx = seq_options.index(selected_option) - 1
                    targets_to_render = [entries[selected_idx]]

                st.info(f"Rendering **{len(targets_to_render)}** circular plot(s)...")

                for idx, (species_name, gbk, gb_text) in enumerate(targets_to_render):
                    st.markdown(f"### 🧬 Sequence {idx+1}: **{species_name}** ({gbk.genome_length:,} bp)")
                    if smaug_mode:
                        try:
                            _render_smaug_map(idx, species_name, gb_text, smaug_opts)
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
                                    skew_r=pyc_skew_r, show_spacers=show_spacers,
                                    gc_colors=(color_gc_pos, color_gc_neg, color_skew_pos, color_skew_neg))
                        buf_png, buf_svg, heavy = render_map(gbk, species_name, opts, class_colors, pyc_dpi)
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
