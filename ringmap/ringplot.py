"""Arrow and Box circular maps (pyCirclize): strand tracks, labels, GC content, GC skew and gene legend."""
from __future__ import annotations

import io
import re

import numpy as np
from Bio.SeqFeature import FeatureLocation, SeqFeature

from .mapmodel import CLASS_LABELS, class_of, label_of
from .mapplot import _LOCK

try:
    from pycirclize import Circos
    PYCIRCLIZE_AVAILABLE = True
except ImportError:
    Circos = None
    PYCIRCLIZE_AVAILABLE = False

LABEL_FONTS = ["Liberation Sans", "Noto Sans", "DejaVu Sans", "Ubuntu", "Ubuntu Condensed", "Liberation Serif"]
_R_EDGE = 105.0          # pycirclize: radius at the edge of the figure (MAX_R 100 + R_PLOT_MARGIN 5)


def _fig_bytes(fig, fmt: str, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    kw = {"format": fmt, "bbox_inches": "tight", "pad_inches": 0.15, "facecolor": "white"}
    if fmt != "svg":                       # Agg draws at most 2^16 px a side
        kw["dpi"] = min(dpi, int(30000 / max(fig.get_size_inches())))
    fig.savefig(buf, **kw)
    return buf.getvalue()


def piece_label(f) -> str:
    """Label of a piece made by gene_groups ("" = none)."""
    return "" if "_nolabel" in f.qualifiers else f.qualifiers["_display"][0]


def gene_groups(genome, strand: int) -> dict:
    """Gene groups of one strand. A feature across the origin (join(16024..16569,1..576)) becomes one piece per
    side: pyCirclize draws a feature from its first to its last part, so a single feature would cover the whole
    circle. Only the longest piece is labelled, and only the piece where transcription ends gets the arrow head."""
    glen = genome.length
    groups = {k: [] for k in ("COX", "CYTB", "ATP", "ND", "CDS", "TRNA", "RRNA", "DLOOP", "NC")}
    for feat in genome.features:
        if (feat.strand == -1) != (strand == -1):
            continue
        cls = class_of(feat)
        pieces = []
        for a, b in (feat.segments or [(feat.start, feat.end)]):
            pieces += [(a - 1, b)] if a <= b else [(a - 1, glen), (0, b)]
        pieces = [(max(0, a), min(glen, b)) for a, b in pieces if min(glen, b) > max(0, a)]
        if not pieces:
            continue
        longest = max(range(len(pieces)), key=lambda i: pieces[i][1] - pieces[i][0])
        head = len(pieces) - 1 if strand == 1 else 0
        for i, (a, b) in enumerate(pieces):
            q = {"gene": [feat.name], "_display": [label_of(feat)]}
            if feat.product:
                q["product"] = [feat.product]
            if i != longest or not label_of(feat):
                q["_nolabel"] = ["1"]
            if i != head or cls in ("DLOOP", "NC"):     # "_body": drawn without an arrow head
                q["_body"] = ["1"]
            groups[cls].append(SeqFeature(location=FeatureLocation(a, b, strand=strand), type=feat.feature_type,
                                          qualifiers=q))
    return groups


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


def render_map(gbk, species_name: str, o: dict, class_colors: dict, dpi: int, genome=None, groups_of=None,
               label=None):
    """(PNG bytes, SVG bytes, heavy strand) of the circular map. Fonts are resolved while saving, so the drawing
    and the export happen under the chosen font."""
    import matplotlib
    import matplotlib.pyplot as plt
    with _LOCK, matplotlib.rc_context({"font.family": "sans-serif",
                                "font.sans-serif": [o["font"], "DejaVu Sans"],
                                "font.serif": [o["font"], "DejaVu Serif"], "svg.fonttype": "path"}):
        if "Serif" in o["font"]:
            matplotlib.rcParams["font.family"] = "serif"
        fig, heavy = draw_map(gbk, species_name, o, class_colors, genome=genome, groups_of=groups_of, label=label)
        png = _fig_bytes(fig, "png", dpi)
        svg = _fig_bytes(fig, "svg")
        plt.close(fig)
    return png, svg, heavy


def _add_classic_legend(fig, class_colors: dict, present: list, size: float) -> None:
    """Gene-group legend to the right of an Arrow / Box map (kept by the tight bounding box on export)."""
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=class_colors[k], edgecolor="#111111", linewidth=0.5, label=CLASS_LABELS[k])
               for k in CLASS_LABELS if k in present]
    if handles:
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                   fontsize=size, handlelength=1.2, handleheight=1.0, borderaxespad=0.0)


def draw_map(gbk, species_name: str, o: dict, class_colors: dict, genome=None, groups_of=None, label=None):
    """Circular map of one genome. o: the settings (default_options). gbk: sequence source with the pyCirclize
    parser interface (mapmodel.MapGenome.sequence_source, or pycirclize Genbank / Gff).
    Genes come from genome (mapmodel.MapGenome), or from groups_of(strand) for files with no such reading;
    label(feature) names them.
    label_place 'outside' (radial labels around the circle) or 'inside' (inside the gene when it fits, as in the
    Gene Order figure; tRNAs and genes too short for their name stay outside). label_black: outside labels in black
    instead of the gene colour; labels inside are always black."""
    S = float(o["fig_size"])
    circos = Circos(sectors={gbk.name: gbk.genome_length}, start=o["start_angle"])
    sector = circos.get_sector(gbk.name)
    glen = float(gbk.genome_length)

    gc_str = ""
    try:
        gc = float(gbk.calc_genome_gc_content())
        gc_str = f"\nGC: {gc * 100.0 if gc <= 1.0 else gc:.2f}%"
    except Exception:                                   # GFF without sequence
        pass
    formatted_species = re.sub(r"([_$%#{} ])", r"\\\1", re.sub(r"[\\^]", " ", species_name))   # no mathtext markup
    sector.text(f"$\\mathit{{{formatted_species}}}$\n{gbk.genome_length:,} bp{gc_str}", r=0,
                size=o["center_font_size"], ha="center", va="center", linespacing=1.2)

    fwd_center, rev_center, half_h = o["fwd_center"], o["rev_center"], o["gene_height"] / 2.0

    groups_of = groups_of or (lambda strand: gene_groups(genome, strand))
    label = label or piece_label
    fwd_groups, rev_groups = groups_of(1), groups_of(-1)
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
                        name = label(f)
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
    fig = circos.plotfig(figsize=(S, S), dpi=300)
    if o.get("show_legend"):
        present = [k for k in CLASS_LABELS if fwd_groups.get(k) or rev_groups.get(k)]
        if spacers:
            present.append("SPACER")
        _add_classic_legend(fig, class_colors, present, max(6.0, o["label_size"] + 1))
    return fig, heavy
