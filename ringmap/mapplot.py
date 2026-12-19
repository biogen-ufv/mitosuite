"""Circular genome map (PNG + SVG) with pyCirclize.

The standard map saved with every job (the other styles: ringplot.py and dualring.py): + strand
track outside, - strand track inside, labels with connector lines, GC content and GC skew
(deviation from the genome mean, in windows), ticks every TICK bp and the organism, length
and GC% in the centre. Features across the origin are drawn in two pieces, labelled once.
"""
from __future__ import annotations

import threading
from pathlib import Path

COLORS = {"CDS+": "#1f77b4", "CDS-": "#d62728", "tRNA": "#2ca02c", "rRNA": "#ff7f0e",
          "control": "#9467bd", "noncoding": "#c7c7c7", "pseudo": "#ffffff",
          "gc+": "#000000", "gc-": "#808080", "skew+": "#808000", "skew-": "#800080"}
FWD_R, REV_R, GENE_H = 90.0, 80.0, 12.0     # strand track centres and thickness (viewer defaults)
GC_R, SKEW_R, TICK_R = (50, 60), (38, 48), 64
LABEL_R, LABEL_SIZE, TICK = 101, 7, 1000


def available() -> bool:
    try:
        import pycirclize  # noqa: F401
        return True
    except ImportError:
        return False


def _gc_windows(seq: str, window: int, step: int):
    import numpy as np
    s = seq.upper()
    L = len(s)
    ext = s + s[:window]
    pos, gc, skew = [], [], []
    for i in range(0, L, step):
        w = ext[i:i + window]
        g, c = w.count("G"), w.count("C")
        acgt = sum(w.count(b) for b in "ACGT") or 1
        pos.append(min(L, i + window / 2))
        gc.append((g + c) / acgt)
        skew.append((g - c) / (g + c) if g + c else 0.0)
    return np.array(pos), np.array(gc), np.array(skew)


_LOCK = threading.Lock()      # pyplot is not thread-safe (a job annotates sequences in threads)


def circular_map(ann, png: Path | None = None, svg: Path | None = None, dpi: int = 600,
                 size: float = 10.0):
    """Draws the map; writes PNG/SVG if paths are given and returns the matplotlib figure."""
    with _LOCK:
        return _circular_map(ann, png, svg, dpi, size)


def _circular_map(ann, png, svg, dpi, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch
    from Bio.SeqFeature import SeqFeature, SimpleLocation
    from pycirclize import Circos

    seq, L = ann.seq, len(ann.seq)
    name = ann.seq_id.split()[0]
    circos = Circos(sectors={name: L})
    sector = circos.sectors[0]

    stranded = ("CDS", "tRNA", "rRNA", "pseudogene")

    def color(f) -> str:
        if f.kind == "CDS":
            return COLORS["CDS+" if f.strand == 1 else "CDS-"]
        if f.kind == "pseudogene":
            return COLORS["pseudo"]
        if f.name == "non-coding region":
            return COLORS["noncoding"]
        return COLORS.get(f.kind, COLORS["control"])

    def edge(f) -> str:
        return COLORS["CDS+" if f.strand == 1 else "CDS-"] if f.kind == "pseudogene" else "#111111"

    def label_of(f) -> str:
        if f.name == "control region":
            return "CR"
        if f.name.endswith("(rCR2)"):
            return "rCR2"
        if f.name.startswith("control region "):
            return "CR" + f.name.split()[-1]
        if f.name == "non-coding region":
            return "NC"
        if f.kind == "pseudogene":
            return "ψ" + f.name
        return f.name

    def pieces(f) -> list:
        strand = f.strand if f.kind in stranded else 1
        if f.end <= L:
            locs = [(f.start, f.end)]
        else:                                         # across the origin
            locs = [(f.start, L), (0, f.end - L)]
        return [SeqFeature(SimpleLocation(a, b, strand=strand), type=f.kind) for a, b in locs if b > a]

    half = GENE_H / 2
    tracks = {1: sector.add_track((FWD_R - half, FWD_R + half)),
              -1: sector.add_track((REV_R - half, REV_R + half))}
    drawn = []
    for f in ann.features:
        if f.kind not in ("CDS", "tRNA", "rRNA", "D-loop", "misc_feature", "pseudogene"):
            continue
        strand = f.strand if f.kind in stranded else 1
        extra = {"hatch": "////"} if f.kind == "pseudogene" else {}
        tracks[strand].genomic_features(pieces(f), fc=color(f), ec=edge(f), lw=0.9 if extra else 0.7,
                                        plotstyle="box" if f.kind in ("D-loop", "misc_feature") else "arrow",
                                        **extra)
        drawn.append((f, strand))

    for f, strand in drawn:                           # labels + connector lines
        label = label_of(f)
        ink = edge(f) if f.kind == "pseudogene" else ("#7f7f7f" if f.name == "non-coding region" else color(f))
        mid = (f.start + f.length / 2) % L
        top = (FWD_R if strand == 1 else REV_R) + half
        sector.line(r=(top, LABEL_R - 1), start=mid, end=mid, color=ink, lw=0.5)
        sector.text(label, x=mid, r=LABEL_R, size=LABEL_SIZE, orientation="vertical", color=ink)

    window = max(50, L // 200)
    pos, gc, skew = _gc_windows(seq, window, max(10, window // 2))
    genome_gc = (sum(seq.upper().count(b) for b in "GC") / max(1, sum(seq.upper().count(b) for b in "ACGT")))
    norm = gc - genome_gc
    lim = float(np.abs(norm).max()) or 1.0
    t = sector.add_track(GC_R)
    t.fill_between(pos, np.where(norm > 0, norm, 0), 0, vmin=-lim, vmax=lim, color=COLORS["gc+"])
    t.fill_between(pos, np.where(norm < 0, norm, 0), 0, vmin=-lim, vmax=lim, color=COLORS["gc-"])
    lim = float(np.abs(skew).max()) or 1.0
    t = sector.add_track(SKEW_R)
    t.fill_between(pos, np.where(skew > 0, skew, 0), 0, vmin=-lim, vmax=lim, color=COLORS["skew+"])
    t.fill_between(pos, np.where(skew < 0, skew, 0), 0, vmin=-lim, vmax=lim, color=COLORS["skew-"])

    ticks = sector.add_track((TICK_R, TICK_R))
    ticks.xticks_by_interval(interval=TICK, label_size=8, label_margin=2,
                             label_formatter=lambda v: f"{v / 1000:g} kb")

    org = (ann.params.organism or "").strip()
    head = org if org and org != "Unknown sp." else name
    sector.text(f"{head}\n{L:,} bp\nGC: {genome_gc * 100:.2f}%", r=0, size=10)

    fig = circos.plotfig()
    fig.set_size_inches(size, size)
    handles = [Patch(fc=COLORS["CDS+"], ec="#111111", label="CDS (+)"),
               Patch(fc=COLORS["CDS-"], ec="#111111", label="CDS (−)"),
               Patch(fc=COLORS["rRNA"], ec="#111111", label="rRNA"),
               Patch(fc=COLORS["tRNA"], ec="#111111", label="tRNA"),
               Patch(fc=COLORS["control"], ec="#111111", label="control region (CR, CR2, rCR2…)")]
    kinds = {f.kind for f in ann.features} | {f.name for f in ann.features}
    if "non-coding region" in kinds:
        handles.append(Patch(fc=COLORS["noncoding"], ec="#111111", label="non-coding region (NC)"))
    if "pseudogene" in kinds:
        handles.append(Patch(fc=COLORS["pseudo"], ec="#555555", hatch="////", label="pseudogene (ψ)"))
    handles += [
               Patch(fc=COLORS["gc+"], label="GC content (vs mean)"),
               Patch(fc=COLORS["skew+"], label="GC skew")]
    fig.legend(handles=handles, loc="lower right", fontsize=8, frameon=False)
    if png:
        fig.savefig(png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    if svg:
        fig.savefig(svg, format="svg", bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return fig
