"""Publication-grade figures in English (600 DPI PNG, editable SVG, and TrueType PDF)."""
from __future__ import annotations

import math
import textwrap
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .io_utils import ensure_dir
from .preprocessing import LengthQC

try:
    from pyvis.network import Network
except Exception:
    Network = None

# Colorblind-safe Okabe-Ito / Nature-inspired palette
COLOR_BLUE = "#0072B2"
COLOR_ORANGE = "#D55E00"
COLOR_GREEN = "#009E73"
COLOR_PURPLE = "#CC79A7"
COLOR_SKY = "#56B4E9"
COLOR_YELLOW = "#E69F00"
COLOR_GRAY = "#64748B"
COLOR_DARK = "#0F172A"

PUB_DPI = 600


@dataclass(frozen=True)
class FigureBundle:
    png: Path
    svg: Path
    pdf: Path

    def to_dict(self) -> dict[str, str]:
        return {"png": str(self.png), "svg": str(self.svg), "pdf": str(self.pdf)}

    @classmethod
    def from_dict(cls, data: dict | None) -> "FigureBundle | None":
        if not data or not isinstance(data, dict):
            return None
        png, svg, pdf = data.get("png"), data.get("svg"), data.get("pdf")
        if not png:
            return None
        p_png = Path(png)
        if not p_png.exists():
            return None
        return cls(
            png=p_png,
            svg=Path(svg) if svg else p_png.with_suffix(".svg"),
            pdf=Path(pdf) if pdf else p_png.with_suffix(".pdf"),
        )


def _apply_pub_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cbd5e1",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
        }
    )


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linestyle=":", linewidth=0.7)


def _save_pub_figure(fig: plt.Figure, outdir: Path, name: str, dpi: int = PUB_DPI) -> FigureBundle:
    ensure_dir(outdir)
    png = outdir / f"{name}.png"
    svg = outdir / f"{name}.svg"
    pdf = outdir / f"{name}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(svg, format="svg", bbox_inches="tight")
    fig.savefig(pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)
    return FigureBundle(png=png, svg=svg, pdf=pdf)


def package_figures_zip(outputs_dir: Path, zip_path: Path) -> Path | None:
    """Packages all generated figures (PNG, SVG, PDF, HTML) into a single ZIP archive."""
    if not outputs_dir.exists():
        return None
    exts = {".png", ".svg", ".pdf", ".html"}
    files = sorted([p for p in outputs_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    if not files:
        return None
    ensure_dir(zip_path.parent)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, arcname=f.relative_to(outputs_dir))
    return zip_path


# =========================================================
# TAB 1 — PREPROCESSING & QC
# =========================================================
def plot_length_distribution(
    qc_list: list[LengthQC],
    outdir: Path,
    min_smith_len: int = 18,
    max_smith_len: int = 30,
    title: str = "sRNA-seq Read Length Distribution",
    name: str = "read_length_qc",
) -> FigureBundle | None:
    valid = [q for q in qc_list if q.length_counts]
    if not valid:
        return None

    _apply_pub_rcparams()
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    ax.axvspan(min_smith_len, max_smith_len, color=COLOR_GREEN, alpha=0.14, label=f"Expected smithRNA range ({min_smith_len}–{max_smith_len} nt)")
    ax.axvline(35, color=COLOR_ORANGE, linestyle="--", linewidth=1.2, alpha=0.85, label="Adapter warning (>35 nt)")

    palette = [COLOR_BLUE, COLOR_ORANGE, COLOR_GREEN, COLOR_PURPLE, COLOR_YELLOW, COLOR_SKY]
    for idx, qc in enumerate(valid):
        xs = sorted(qc.length_counts.keys())
        total = max(1, qc.sampled_reads)
        ys = [(qc.length_counts[x] / total) * 100.0 for x in xs]
        ax.plot(xs, ys, marker="o", markersize=3.2, linewidth=2.0, color=palette[idx % len(palette)], label=f"{qc.sample} (median={qc.median_len:.0f} nt)")

    ax.set_xlabel("Read length (nt)")
    ax.set_ylabel("Read proportion (%)")
    ax.set_title(title)
    _clean_axes(ax)
    ax.legend(loc="upper right", frameon=True)
    return _save_pub_figure(fig, outdir, name)


def plot_trimming_retention(
    df_trim: pd.DataFrame,
    outdir: Path,
    name: str = "trimming_retention",
) -> FigureBundle | None:
    if df_trim is None or df_trim.empty:
        return None
    if not {"Sample", "Input Reads", "Retained Reads"}.issubset(df_trim.columns):
        return None

    _apply_pub_rcparams()
    df = df_trim.copy()
    samples = df["Sample"].astype(str).tolist()
    kept = df["Retained Reads"].astype(float).values
    total = np.maximum(df["Input Reads"].astype(float).values, 1.0)
    discarded = np.maximum(0.0, total - kept)
    pct_kept = (kept / total) * 100.0

    fig, ax = plt.subplots(figsize=(max(6.8, len(samples) * 1.1 + 2.5), 4.4))
    x = np.arange(len(samples))
    w = 0.58
    ax.bar(x, kept / 1e3, width=w, color=COLOR_GREEN, edgecolor=COLOR_DARK, linewidth=0.6, label="Retained (target sRNA length)")
    ax.bar(x, discarded / 1e3, width=w, bottom=kept / 1e3, color="#cbd5e1", edgecolor=COLOR_DARK, linewidth=0.6, label="Discarded (adapter / quality / length)")

    for xi, tot_k, pct in zip(x, total / 1e3, pct_kept):
        ax.text(xi, tot_k * 1.02, f"{pct:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLOR_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(samples, rotation=30, ha="right")
    ax.set_ylabel("Reads (× 10³)")
    ax.set_title("Read Retention After Trimming & Length Filtering")
    ax.set_ylim(0, max(float((total / 1e3).max()) * 1.15, 1.0))
    _clean_axes(ax)
    ax.legend(loc="upper right")
    return _save_pub_figure(fig, outdir, name)


# =========================================================
# TAB 2 — MODULE A (ALIGNMENT, COVERAGE, FILTERS & ANNOTATION)
# =========================================================
def plot_mapping_summary(
    df_map: pd.DataFrame,
    outdir: Path,
    name: str = "mapping_summary",
) -> FigureBundle | None:
    if df_map is None or df_map.empty or not {"sample", "total_reads", "mito_mapped"}.issubset(df_map.columns):
        return None

    _apply_pub_rcparams()
    df = df_map.copy()
    samples = df["sample"].astype(str).tolist()
    total = np.maximum(df["total_reads"].astype(float).values, 1.0)
    nuc = df["nuclear_filtered"].astype(float).values if "nuclear_filtered" in df.columns else np.zeros(len(df))
    mito = df["mito_mapped"].astype(float).values
    unmapped = np.maximum(0.0, total - nuc - mito)

    pct_mito = (mito / total) * 100.0
    pct_nuc = (nuc / total) * 100.0
    pct_un = (unmapped / total) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(9.5, len(samples) * 0.9 + 5.5), 4.4))
    x = np.arange(len(samples))
    w = 0.58

    ax1.bar(x, pct_mito, width=w, color=COLOR_BLUE, edgecolor=COLOR_DARK, linewidth=0.5, label="Mapped to mtDNA")
    bottom = pct_mito.copy()
    if float(nuc.sum()) > 0:
        ax1.bar(x, pct_nuc, width=w, bottom=bottom, color=COLOR_ORANGE, edgecolor=COLOR_DARK, linewidth=0.5, label="Filtered (Nuclear / NUMT)")
        bottom = bottom + pct_nuc
    ax1.bar(x, pct_un, width=w, bottom=bottom, color="#cbd5e1", edgecolor=COLOR_DARK, linewidth=0.5, label="Unmapped")
    ax1.set_xticks(x)
    ax1.set_xticklabels(samples, rotation=30, ha="right")
    ax1.set_ylabel("Library proportion (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. Alignment Composition (%)")
    _clean_axes(ax1)
    ax1.legend(loc="upper right", fontsize=8)

    ax2.bar(x, mito, width=w, color=COLOR_BLUE, edgecolor=COLOR_DARK, linewidth=0.6)
    for xi, m_val, pm in zip(x, mito, pct_mito):
        ax2.text(xi, m_val * 1.03 if m_val > 0 else 0.5, f"{int(m_val):,}\n({pm:.2f}%)", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(samples, rotation=30, ha="right")
    ax2.set_ylabel("mtDNA-mapped reads")
    ax2.set_ylim(0, max(float(mito.max()) * 1.22, 10.0))
    ax2.set_title("B. Mitochondrial Read Depth per Sample")
    _clean_axes(ax2)

    fig.suptitle("sRNA-seq Alignment Summary (Module A)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_mito_coverage(
    coverage_by_chrom: dict[str, dict[str, list[float]]],
    clusters_df: pd.DataFrame | None,
    outdir: Path,
    chrom: str | None = None,
    mito_features: list | None = None,
    name: str = "mito_coverage",
) -> FigureBundle | None:
    if not coverage_by_chrom:
        return None

    _apply_pub_rcparams()
    target_chrom = chrom if (chrom in coverage_by_chrom) else next(iter(coverage_by_chrom.keys()))
    cov = coverage_by_chrom[target_chrom]
    pos = np.array(cov["positions"], dtype=float)
    plus = np.array(cov["plus"], dtype=float)
    minus = -np.array(cov["minus"], dtype=float)

    has_feats = bool(mito_features)
    if has_feats:
        fig, (ax, ax_g) = plt.subplots(2, 1, figsize=(11.2, 5.8), gridspec_kw={"height_ratios": [4.0, 1.1]}, sharex=True)
    else:
        fig, ax = plt.subplots(figsize=(11.0, 4.6))
        ax_g = None

    ax.fill_between(pos, 0, plus, color=COLOR_BLUE, alpha=0.80, label="+ Strand (H / forward)")
    ax.fill_between(pos, 0, minus, color=COLOR_ORANGE, alpha=0.80, label="- Strand (L / reverse)")
    ax.axhline(0, color=COLOR_DARK, linewidth=0.9)

    if clusters_df is not None and not clusters_df.empty and "pass_filter" in clusters_df.columns:
        passed = clusters_df[(clusters_df["pass_filter"] == True) & (clusters_df["chrom"] == target_chrom)]  # noqa: E712
        if not passed.empty:
            y_max = max(float(plus.max()) if len(plus) else 1.0, 1.0)
            y_min = min(float(minus.min()) if len(minus) else -1.0, -1.0)
            p_plus = passed[passed["strand"] == "+"]
            p_minus = passed[passed["strand"] == "-"]
            if not p_plus.empty:
                ax.scatter(p_plus["peak_5p"], [y_max * 1.07] * len(p_plus), color="#1e3a8a", marker="v", s=48, zorder=5, label=f"Presumptive smithRNAs + ({len(p_plus)})")
            if not p_minus.empty:
                ax.scatter(p_minus["peak_5p"], [y_min * 1.07] * len(p_minus), color="#9a3412", marker="^", s=48, zorder=5, label=f"Presumptive smithRNAs - ({len(p_minus)})")

    ax.set_ylabel("Read depth (+ / -)")
    ax.set_title("Strand-Specific Mitochondrial Coverage & Presumptive smithRNA Loci")
    _clean_axes(ax)
    ax.legend(loc="upper right")

    if ax_g is not None and mito_features:
        feat_colors = {"PCG": COLOR_GREEN, "rRNA": COLOR_PURPLE, "tRNA": COLOR_YELLOW, "D-loop": COLOR_ORANGE}
        shown_types: set[str] = set()
        for feat in mito_features:
            col = feat_colors.get(feat.feature_type, COLOR_SKY)
            y0 = 0.55 if feat.strand == "+" else 0.12
            lbl = feat.feature_type if feat.feature_type not in shown_types else None
            if lbl:
                shown_types.add(feat.feature_type)
            ax_g.barh(y0, max(1, feat.end - feat.start), left=feat.start, height=0.32, color=col, edgecolor=COLOR_DARK, linewidth=0.4, alpha=0.88, label=lbl)
            if feat.feature_type in ("PCG", "rRNA", "D-loop") and (feat.end - feat.start) >= 350:
                ax_g.text((feat.start + feat.end) / 2.0, y0, feat.name, ha="center", va="center", fontsize=6.8, color="white", fontweight="bold")
        ax_g.set_ylim(0, 1.0)
        ax_g.set_yticks([0.28, 0.71])
        ax_g.set_yticklabels(["- Strand", "+ Strand"], fontsize=8)
        ax_g.set_xlabel(f"Mitochondrial genome position ({target_chrom}, bp)")
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        ax_g.legend(loc="upper right", ncol=4, fontsize=7.5, frameon=True)
    else:
        ax.set_xlabel(f"Mitochondrial genome position ({target_chrom}, bp)")

    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_cluster_filter_diagnostics(
    df_all: pd.DataFrame,
    outdir: Path,
    min_5p: float = 0.70,
    min_3p: float = 0.40,
    name: str = "cluster_filter_diagnostics",
) -> FigureBundle | None:
    if df_all is None or df_all.empty or not {"conservation_5p", "conservation_3p", "total_reads", "pass_filter"}.issubset(df_all.columns):
        return None

    _apply_pub_rcparams()
    df = df_all.copy()
    passed = df[df["pass_filter"] == True]  # noqa: E712
    failed = df[df["pass_filter"] != True]  # noqa: E712

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    ax.axvspan(min_5p, 1.03, ymin=min_3p / 1.05, ymax=1.0, color=COLOR_GREEN, alpha=0.08)
    ax.axvline(min_5p, color=COLOR_DARK, linestyle="--", linewidth=1.1, label=f"5' threshold (≥ {min_5p:.2f})")
    ax.axhline(min_3p, color=COLOR_GRAY, linestyle=":", linewidth=1.1, label=f"3' threshold (≥ {min_3p:.2f})")

    if not failed.empty:
        s_fail = 20 + 38 * np.log10(failed["total_reads"].clip(lower=1).astype(float))
        ax.scatter(failed["conservation_5p"], failed["conservation_3p"], s=s_fail, color="#94a3b8", alpha=0.55, edgecolors="#475569", linewidths=0.4, label=f"Filtered out ({len(failed)})")
    if not passed.empty:
        s_pass = 30 + 48 * np.log10(passed["total_reads"].clip(lower=1).astype(float))
        ax.scatter(passed["conservation_5p"], passed["conservation_3p"], s=s_pass, color=COLOR_GREEN, alpha=0.88, edgecolors=COLOR_DARK, linewidths=0.6, zorder=5, label=f"Presumptive smithRNAs ({len(passed)})")
        for _, r in passed.sort_values("total_reads", ascending=False).head(8).iterrows():
            lbl = "_".join(str(r["cluster_id"]).split("_")[:2])
            ax.annotate(lbl, (float(r["conservation_5p"]), float(r["conservation_3p"])), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=COLOR_DARK)

    ax.set_xlim(-0.03, 1.04)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("5' boundary conservation (fraction of reads at modal 5' end)")
    ax.set_ylabel("3' boundary conservation (fraction of reads at modal 3' end)")
    ax.set_title("SmithHunter Filter Diagnostics (Point Size ∝ log10 Abundance)")
    _clean_axes(ax)
    ax.legend(loc="lower left", frameon=True)
    return _save_pub_figure(fig, outdir, name)


def plot_smithrna_composition(
    df_presumptive: pd.DataFrame,
    outdir: Path,
    name: str = "smithrna_composition",
) -> FigureBundle | None:
    if df_presumptive is None or df_presumptive.empty or not {"rep_len", "strand", "rep_seq"}.issubset(df_presumptive.columns):
        return None

    _apply_pub_rcparams()
    df = df_presumptive.copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    lens = sorted(df["rep_len"].astype(int).unique().tolist())
    plus_cnts = [int(((df["rep_len"] == L) & (df["strand"] == "+")).sum()) for L in lens]
    minus_cnts = [int(((df["rep_len"] == L) & (df["strand"] == "-")).sum()) for L in lens]
    x = np.arange(len(lens))
    ax1.bar(x, plus_cnts, color=COLOR_BLUE, edgecolor=COLOR_DARK, linewidth=0.5, label="+ Strand")
    ax1.bar(x, minus_cnts, bottom=plus_cnts, color=COLOR_ORANGE, edgecolor=COLOR_DARK, linewidth=0.5, label="- Strand")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(L) for L in lens])
    ax1.set_xlabel("smithRNA length (nt)")
    ax1.set_ylabel("Count of presumptive smithRNAs")
    ax1.set_title("A. Length Distribution by Strand")
    _clean_axes(ax1)
    ax1.legend(loc="upper right")

    first_bases = [str(s).upper().replace("T", "U")[0] for s in df["rep_seq"].dropna().astype(str) if len(str(s).strip()) > 0]
    base_counts = Counter(first_bases)
    total_b = max(1, len(first_bases))
    bases = ["U", "A", "C", "G"]
    base_colors = [COLOR_ORANGE, COLOR_GREEN, COLOR_BLUE, COLOR_YELLOW]
    pcts = [(base_counts.get(b, 0) / total_b) * 100.0 for b in bases]

    bars = ax2.bar(bases, pcts, color=base_colors, edgecolor=COLOR_DARK, linewidth=0.6, width=0.55)
    for bar, b, pct in zip(bars, bases, pcts):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, pct + 1.5, f"{pct:.1f}%\n(n={base_counts.get(b, 0)})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(max(pcts) * 1.25, 25.0))
    ax2.set_xlabel("5' terminal nucleotide (position 1)")
    ax2.set_ylabel("Frequency (%)")
    ax2.set_title("B. 5' First-Nucleotide Bias")
    _clean_axes(ax2)

    fig.suptitle(f"Presumptive smithRNA Characterization (n = {len(df)})", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_mito_feature_distribution(
    df_annotated: pd.DataFrame,
    outdir: Path,
    name: str = "mito_feature_distribution",
) -> FigureBundle | None:
    if df_annotated is None or df_annotated.empty or "mito_feature_type" not in df_annotated.columns:
        return None

    _apply_pub_rcparams()
    df = df_annotated.copy()
    cats = ["tRNA", "rRNA", "PCG", "D-loop", "Intergenic"]
    present_cats = [c for c in cats if (df["mito_feature_type"] == c).any()]
    if not present_cats:
        present_cats = sorted(df["mito_feature_type"].dropna().astype(str).unique().tolist())

    orient_col = "mito_orientation" if "mito_orientation" in df.columns else None
    sense_cnt = [int(((df["mito_feature_type"] == c) & (df[orient_col] == "sense")).sum()) if orient_col else int((df["mito_feature_type"] == c).sum()) for c in present_cats]
    anti_cnt = [int(((df["mito_feature_type"] == c) & (df[orient_col] == "antisense")).sum()) if orient_col else 0 for c in present_cats]
    inter_cnt = [int(((df["mito_feature_type"] == c) & (df[orient_col] == "intergenic")).sum()) if orient_col else 0 for c in present_cats]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(len(present_cats))
    w = 0.56
    ax.bar(x, sense_cnt, width=w, color=COLOR_BLUE, edgecolor=COLOR_DARK, linewidth=0.55, label="Sense (same strand)")
    ax.bar(x, anti_cnt, width=w, bottom=sense_cnt, color=COLOR_ORANGE, edgecolor=COLOR_DARK, linewidth=0.55, label="Antisense (opposite strand)")
    if sum(inter_cnt) > 0:
        bottom2 = [a + b for a, b in zip(sense_cnt, anti_cnt)]
        ax.bar(x, inter_cnt, width=w, bottom=bottom2, color="#94a3b8", edgecolor=COLOR_DARK, linewidth=0.55, label="Intergenic")

    totals = [a + b + c for a, b, c in zip(sense_cnt, anti_cnt, inter_cnt)]
    grand = max(1, sum(totals))
    for xi, tot in zip(x, totals):
        ax.text(xi, tot + max(totals) * 0.03, f"{tot}\n({tot / grand * 100:.1f}%)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(present_cats)
    ax.set_ylim(0, max(totals) * 1.24 if totals else 5)
    ax.set_ylabel("Number of smithRNAs")
    ax.set_title("Mitochondrial Genomic Origin of smithRNAs (GenBank / GFF3)")
    _clean_axes(ax)
    ax.legend(loc="upper right")
    return _save_pub_figure(fig, outdir, name)


def plot_trf_classification(
    df_subtypes: pd.DataFrame,
    outdir: Path,
    name: str = "trf_subtype_classification",
) -> FigureBundle | None:
    """Fine-grained subtype distribution (5'-tRF, 3'-tRF, i-tRF, tRF-half, rRF, PCG, D-loop, Intergenic)."""
    if df_subtypes is None or df_subtypes.empty or "sncrna_subtype" not in df_subtypes.columns:
        return None

    _apply_pub_rcparams()
    counts = df_subtypes["sncrna_subtype"].dropna().astype(str).value_counts()
    if counts.empty:
        return None

    counts = counts.iloc[::-1]
    palette_map = {
        "5'-tRF": COLOR_BLUE, "5'-tRF-half": "#1d4ed8", "3'-tRF": COLOR_SKY, "3'-tRF-half": "#0284c7",
        "i-tRF": COLOR_YELLOW, "tRF-antisense": COLOR_ORANGE,
        "5'-rRF": COLOR_PURPLE, "3'-rRF": "#9333ea", "i-rRF": "#c084fc", "rRF-antisense": "#a855f7",
        "PCG-sense": COLOR_GREEN, "PCG-antisense": "#047857", "D-loop": "#dc2626", "Intergenic": "#94a3b8",
    }
    colors = [palette_map.get(k, COLOR_GRAY) for k in counts.index]

    fig_h = max(3.8, len(counts) * 0.40 + 1.4)
    fig, ax = plt.subplots(figsize=(8.2, fig_h))
    bars = ax.barh(counts.index, counts.values, color=colors, edgecolor=COLOR_DARK, linewidth=0.55)
    total = max(1, int(counts.sum()))
    max_v = max(1, int(counts.max()))
    for bar, v in zip(bars, counts.values):
        ax.text(float(v) + max_v * 0.02, bar.get_y() + bar.get_height() / 2.0, f"{int(v)} ({v / total * 100:.1f}%)", va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax.set_xlim(0, max_v * 1.24)
    ax.set_xlabel("Number of presumptive smithRNAs")
    ax.set_title("Fine-Grained Mitochondrial sncRNA & tRF Subtype Classification")
    _clean_axes(ax)
    return _save_pub_figure(fig, outdir, name)


# =========================================================
# TAB 3 — MODULE B (PRECURSORS 2D, TARGETS, CONSENSUS & DUPLEX)
# =========================================================
def plot_precursor_diagnostics(
    df_pre: pd.DataFrame,
    outdir: Path,
    max_mfe: float = -15.0,
    min_mature_paired: float = 0.50,
    name: str = "precursor_rnafold_diagnostics",
) -> FigureBundle | None:
    if df_pre is None or df_pre.empty or not {"mfe_kcal_mol", "paired_frac_mature", "hairpin_like"}.issubset(df_pre.columns):
        return None

    _apply_pub_rcparams()
    df = df_pre.copy()
    hp = df[df["hairpin_like"] == True]  # noqa: E712
    non_hp = df[df["hairpin_like"] != True]  # noqa: E712

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    ax1.axvline(max_mfe, color=COLOR_DARK, linestyle="--", linewidth=1.0, label=f"MFE ≤ {max_mfe:.1f}")
    ax1.axhline(min_mature_paired, color=COLOR_GRAY, linestyle=":", linewidth=1.0, label=f"Paired ≥ {min_mature_paired:.2f}")

    if not non_hp.empty:
        ax1.scatter(non_hp["mfe_kcal_mol"], non_hp["paired_frac_mature"], s=42, color="#94a3b8", alpha=0.7, edgecolors="#475569", linewidths=0.5, label=f"Non-hairpin ({len(non_hp)})")
    if not hp.empty:
        ax1.scatter(hp["mfe_kcal_mol"], hp["paired_frac_mature"], s=58, color=COLOR_GREEN, alpha=0.9, edgecolors=COLOR_DARK, linewidths=0.6, zorder=5, label=f"Hairpin-like ({len(hp)})")

    ax1.set_xlabel("Minimum Free Energy — MFE (kcal/mol)")
    ax1.set_ylabel("Paired fraction in mature smithRNA")
    ax1.set_ylim(-0.05, 1.08)
    ax1.set_title("A. Precursor Stability vs Mature Stem Pairing")
    _clean_axes(ax1)
    ax1.legend(loc="lower left", fontsize=8)

    mfes = df["mfe_kcal_mol"].dropna().astype(float).values
    bins = min(25, max(6, int(math.sqrt(len(mfes))) + 2))
    ax2.hist(mfes, bins=bins, color=COLOR_BLUE, alpha=0.8, edgecolor=COLOR_DARK, linewidth=0.6)
    ax2.axvline(max_mfe, color=COLOR_ORANGE, linestyle="--", linewidth=1.3, label=f"Threshold ({max_mfe:.1f} kcal/mol)")
    if len(mfes) > 0:
        med = float(np.median(mfes))
        ax2.axvline(med, color=COLOR_DARK, linestyle="-", linewidth=1.2, label=f"Median ({med:.1f} kcal/mol)")
    ax2.set_xlabel("Precursor MFE (kcal/mol)")
    ax2.set_ylabel("Number of precursors")
    ax2.set_title("B. Precursor Free Energy Distribution (RNAfold)")
    _clean_axes(ax2)
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle("Mitochondrial Precursor Secondary Structure Evaluation (RNAfold)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_target_energy_and_pvalue(
    df_preds: pd.DataFrame,
    outdir: Path,
    name: str = "target_energy_pvalue",
) -> FigureBundle | None:
    if df_preds is None or df_preds.empty or "energy" not in df_preds.columns:
        return None

    _apply_pub_rcparams()
    df = df_preds.dropna(subset=["energy"]).copy()
    if df.empty:
        return None

    has_pval = "pvalue" in df.columns and df["pvalue"].notna().any()
    has_ddg = "ddg" in df.columns and df["ddg"].notna().any()
    has_score = "score" in df.columns and df["score"].notna().any()

    if has_pval or has_ddg or has_score:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    else:
        fig, ax1 = plt.subplots(figsize=(6.8, 4.5))
        ax2 = None

    energies = df["energy"].astype(float).values
    bins = min(30, max(8, int(math.sqrt(len(energies))) + 2))
    ax1.hist(energies, bins=bins, color=COLOR_BLUE, alpha=0.82, edgecolor=COLOR_DARK, linewidth=0.5)
    med_e = float(np.median(energies))
    ax1.axvline(med_e, color=COLOR_ORANGE, linestyle="--", linewidth=1.4, label=f"Median = {med_e:.1f} kcal/mol")
    ax1.set_xlabel("Hybridization Free Energy — MFE (kcal/mol)")
    ax1.set_ylabel("Number of interactions")
    ax1.set_title("A. Thermodynamic Stability Distribution (MFE)")
    _clean_axes(ax1)
    ax1.legend(loc="upper left")

    if ax2 is not None:
        if has_pval:
            sub = df.dropna(subset=["pvalue"]).copy()
            pvals = np.clip(sub["pvalue"].astype(float).values, 1e-300, 1.0)
            ax2.scatter(sub["energy"].astype(float), -np.log10(pvals), s=26, alpha=0.72, color=COLOR_GREEN, edgecolors=COLOR_DARK, linewidths=0.3)
            ax2.axhline(-math.log10(0.05), color=COLOR_ORANGE, linestyle="--", linewidth=1.0, label="p = 0.05")
            ax2.set_xlabel("MFE (kcal/mol)")
            ax2.set_ylabel("-log10(p-value)")
            ax2.set_title("B. Duplex MFE vs Statistical Significance")
            ax2.legend(loc="upper right")
        elif has_ddg:
            sub = df.dropna(subset=["ddg"]).copy()
            ax2.scatter(sub["energy"].astype(float), sub["ddg"].astype(float), s=26, alpha=0.72, color=COLOR_GREEN, edgecolors=COLOR_DARK, linewidths=0.3)
            ax2.set_xlabel("ΔG_duplex (kcal/mol)")
            ax2.set_ylabel("PITA ΔΔG (kcal/mol)")
            ax2.set_title("B. Duplex Stability vs Site Accessibility (PITA)")
        else:
            sub = df.dropna(subset=["score"]).copy()
            ax2.scatter(sub["energy"].astype(float), sub["score"].astype(float), s=26, alpha=0.72, color=COLOR_PURPLE, edgecolors=COLOR_DARK, linewidths=0.3)
            ax2.set_xlabel("MFE (kcal/mol)")
            ax2.set_ylabel("miRanda Score")
            ax2.set_title("B. Duplex MFE vs miRanda Score")
        _clean_axes(ax2)

    fig.suptitle(f"Nuclear Target Prediction Summary ({len(df):,} interactions)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_target_hubs(
    df_preds: pd.DataFrame,
    outdir: Path,
    top_n: int = 15,
    name: str = "target_hubs_ranking",
) -> FigureBundle | None:
    if df_preds is None or df_preds.empty or not {"cluster_id", "target_id"}.issubset(df_preds.columns):
        return None

    _apply_pub_rcparams()
    df = df_preds.dropna(subset=["cluster_id", "target_id"]).copy()
    if df.empty:
        return None

    agg = (
        df.groupby("cluster_id")
        .agg(n_targets=("target_id", "nunique"), mean_mfe=("energy", "mean") if "energy" in df.columns else ("target_id", "count"))
        .sort_values(["n_targets", "mean_mfe"], ascending=[False, True])
        .head(top_n)
    )
    if agg.empty:
        return None

    agg = agg.iloc[::-1]
    fig_h = max(4.0, len(agg) * 0.36 + 1.4)
    fig, ax = plt.subplots(figsize=(8.6, fig_h))

    if "energy" in df.columns:
        vals = agg["mean_mfe"].astype(float).values
        vmin, vmax = float(vals.min()), float(vals.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        cmap = plt.cm.viridis_r
        colors = cmap(norm(vals))
    else:
        colors, norm, cmap = [COLOR_BLUE] * len(agg), None, None

    bars = ax.barh(agg.index.astype(str), agg["n_targets"].values, color=colors, edgecolor=COLOR_DARK, linewidth=0.55)
    max_t = max(int(agg["n_targets"].max()), 1)
    for bar, n_t in zip(bars, agg["n_targets"].values):
        ax.text(float(n_t) + max_t * 0.015, bar.get_y() + bar.get_height() / 2.0, str(int(n_t)), va="center", ha="left", fontsize=8.5, fontweight="bold")

    ax.set_xlim(0, max_t * 1.16)
    ax.set_xlabel("Unique nuclear target transcripts")
    ax.set_ylabel("Candidate smithRNA")
    ax.set_title(f"Top {len(agg)} Regulatory smithRNA Hubs")
    _clean_axes(ax)

    if cmap is not None and norm is not None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label("Mean MFE (kcal/mol)")

    return _save_pub_figure(fig, outdir, name)


def plot_tool_consensus(
    preds_by_tool: dict[str, list[dict]],
    outdir: Path,
    name: str = "target_tool_consensus",
) -> FigureBundle | None:
    if not preds_by_tool or len(preds_by_tool) < 2:
        return None

    _apply_pub_rcparams()
    sets_by_tool = {
        tname: {(str(r["cluster_id"]), str(r["target_id"])) for r in rows if r.get("cluster_id") and r.get("target_id")}
        for tname, rows in preds_by_tool.items()
    }
    all_pairs: set[tuple[str, str]] = set().union(*sets_by_tool.values()) if sets_by_tool else set()
    if not all_pairs:
        return None

    combo_counts: Counter[str] = Counter()
    for pair in all_pairs:
        members = sorted([t for t, s in sets_by_tool.items() if pair in s])
        combo_counts[" ∩ ".join(members)] += 1

    ordered = sorted(combo_counts.items(), key=lambda kv: (-kv[0].count("∩"), -kv[1]))
    labels = [k for k, _ in ordered]
    values = [v for _, v in ordered]
    colors = [COLOR_GREEN if "∩" in lbl else COLOR_SKY for lbl in labels]

    fig, ax = plt.subplots(figsize=(max(7.2, len(labels) * 1.25 + 2.0), 4.5))
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor=COLOR_DARK, linewidth=0.6, width=0.58)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(values) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylim(0, max(values) * 1.18)
    ax.set_ylabel("Unique smithRNA → Target pairs")
    ax.set_title("Multi-Predictor Target Concordance (Green = Consensus)")
    _clean_axes(ax)
    return _save_pub_figure(fig, outdir, name)


def compute_rna_2d_coords(structure: str) -> tuple[list[tuple[float, float]], list[tuple[int, int]]]:
    """Pure-Python radial stem-loop 2D layout engine for any nested dot-bracket RNA structure."""
    n = len(structure)
    pair_map: dict[int, int] = {}
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    for idx, ch in enumerate(structure):
        if ch == "(":
            stack.append(idx)
        elif ch == ")" and stack:
            op = stack.pop()
            pair_map[op] = idx
            pair_map[idx] = op
            pairs.append((op, idx))

    coords: list[tuple[float, float] | None] = [None] * n
    step_bp = 1.0
    stem_sep = 1.65

    def _layout_loop(indices: list[int], enter_pair: tuple[int, int] | None, center_dir: float):
        items: list[tuple] = []
        pos = 0
        while pos < len(indices):
            idx = indices[pos]
            if idx in pair_map and pair_map[idx] > idx:
                j = pair_map[idx]
                items.append(("stem", idx, j))
                while pos < len(indices) and indices[pos] <= j:
                    pos += 1
            else:
                items.append(("nt", idx))
                pos += 1

        n_verts = max(3, sum(2 if it[0] == "stem" else 1 for it in items) + (2 if enter_pair else 0))
        radius = max(1.35, (n_verts * step_bp) / (2.0 * math.pi))

        if enter_pair is not None:
            p_i, p_j = enter_pair
            xi, yi = coords[p_i]
            xj, yj = coords[p_j]
            mid_x, mid_y = (xi + xj) / 2.0, (yi + yj) / 2.0
            cx = mid_x + math.cos(center_dir) * radius
            cy = mid_y + math.sin(center_dir) * radius
            ang_i = math.atan2(yi - cy, xi - cx)
            ang_j = math.atan2(yj - cy, xj - cx)
            span = (ang_j - ang_i) % (2.0 * math.pi)
            if span < 0.01:
                span = 2.0 * math.pi
            arc_step = span / max(1, n_verts - 1)
            cur_ang = ang_i + arc_step
        else:
            cx, cy = 0.0, 0.0
            arc_step = (2.0 * math.pi) / max(1, n_verts)
            cur_ang = -math.pi * 0.85

        for it in items:
            if it[0] == "nt":
                idx = it[1]
                coords[idx] = (cx + radius * math.cos(cur_ang), cy + radius * math.sin(cur_ang))
                cur_ang += arc_step
            else:
                _, si, sj = it
                ang1 = cur_ang
                ang2 = cur_ang + arc_step
                cur_ang += 2.0 * arc_step
                coords[si] = (cx + radius * math.cos(ang1), cy + radius * math.sin(ang1))
                coords[sj] = (cx + radius * math.cos(ang2), cy + radius * math.sin(ang2))
                _layout_stem(si, sj, (ang1 + ang2) / 2.0)

    def _layout_stem(i: int, j: int, direction: float):
        cur_i, cur_j = i, j
        dx, dy = math.cos(direction) * step_bp, math.sin(direction) * step_bp
        px, py = -math.sin(direction) * (stem_sep / 2.0), math.cos(direction) * (stem_sep / 2.0)
        while (cur_i + 1) in pair_map and pair_map[cur_i + 1] == cur_j - 1 and (cur_i + 1) < (cur_j - 1):
            xi, yi = coords[cur_i]
            xj, yj = coords[cur_j]
            mx, my = (xi + xj) / 2.0 + dx, (yi + yj) / 2.0 + dy
            dot = (xi - xj) * px + (yi - yj) * py
            sign = 1.0 if dot >= 0 else -1.0
            cur_i += 1
            cur_j -= 1
            coords[cur_i] = (mx + sign * px, my + sign * py)
            coords[cur_j] = (mx - sign * px, my - sign * py)
        inner = list(range(cur_i + 1, cur_j))
        if inner:
            _layout_loop(inner, enter_pair=(cur_i, cur_j), center_dir=direction)

    _layout_loop(list(range(n)), enter_pair=None, center_dir=0.0)
    return [c if c is not None else (float(i), 0.0) for i, c in enumerate(coords)], pairs


def plot_precursor_hairpin_2d(
    precursor_seq: str,
    structure: str,
    cluster_id: str,
    mfe: float,
    mature_start_idx: int,
    mature_end_idx: int,
    outdir: Path,
    name: str = "precursor_hairpin_2d",
) -> FigureBundle | None:
    if not precursor_seq or not structure or len(precursor_seq) != len(structure):
        return None

    _apply_pub_rcparams()
    coords, pairs = compute_rna_2d_coords(structure)
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]

    fig, ax = plt.subplots(figsize=(8.0, 7.2))
    ax.plot(xs, ys, color="#94a3b8", linewidth=1.4, zorder=1)

    for i, j in pairs:
        b1, b2 = precursor_seq[i].upper(), precursor_seq[j].upper()
        is_gc = {b1, b2} == {"G", "C"}
        is_gu = {b1, b2} == {"G", "U"}
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color="#0f172a" if is_gc else ("#64748b" if is_gu else "#334155"), linestyle=":" if is_gu else "-", linewidth=1.1, alpha=0.85, zorder=2)

    for idx, (x, y) in enumerate(coords):
        is_mature = mature_start_idx <= idx < mature_end_idx
        ax.scatter([x], [y], s=145 if is_mature else 105, color=COLOR_ORANGE if is_mature else "#e2e8f0", edgecolors="#9a3412" if is_mature else "#475569", linewidths=0.8, zorder=4)
        ax.text(x, y, precursor_seq[idx].upper(), ha="center", va="center", fontsize=6.2, fontweight="bold", color="white" if is_mature else COLOR_DARK, zorder=5)

    ax.annotate("5'", (xs[0], ys[0]), xytext=(-12, 10), textcoords="offset points", fontsize=9.5, fontweight="bold", color=COLOR_BLUE)
    ax.annotate("3'", (xs[-1], ys[-1]), xytext=(8, -10), textcoords="offset points", fontsize=9.5, fontweight="bold", color=COLOR_GREEN)
    ax.scatter([], [], s=110, color=COLOR_ORANGE, edgecolors="#9a3412", label="Mature smithRNA")
    ax.scatter([], [], s=90, color="#e2e8f0", edgecolors="#475569", label="Flanking precursor region")
    ax.legend(loc="upper right", frameon=True)

    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    ax.set_title(f"Precursor 2D Secondary Structure — {cluster_id}\nMFE = {mfe:.2f} kcal/mol | Length = {len(precursor_seq)} nt", pad=12)
    return _save_pub_figure(fig, outdir, name)


def plot_seed_duplex(
    alignment: dict,
    cluster_id: str,
    target_id: str,
    energy: float | None,
    pvalue: float | None,
    ddg: float | None,
    outdir: Path,
    name: str = "seed_duplex_alignment",
) -> FigureBundle | None:
    if not alignment or not alignment.get("target_window"):
        return None

    _apply_pub_rcparams()
    t_win = alignment["target_window"]
    m_aln = alignment["mir_3to5_aligned"]
    bonds = alignment["bonds"]
    seed_flags = alignment["seed_flags"]
    n_cols = len(t_win)

    fig_w = max(8.5, n_cols * 0.34 + 2.8)
    fig, ax = plt.subplots(figsize=(fig_w, 3.2))

    seed_cols = [i for i, fl in enumerate(seed_flags) if fl]
    if seed_cols:
        x0, x1 = min(seed_cols) - 0.45, max(seed_cols) + 0.45
        ax.axvspan(x0, x1, ymin=0.14, ymax=0.86, color=COLOR_GREEN, alpha=0.16, zorder=1)
        ax.text((x0 + x1) / 2.0, 2.75, f"Seed Region 2–8 ({alignment['seed_matches']}/{alignment['seed_len']})", ha="center", va="bottom", fontsize=9, fontweight="bold", color=COLOR_GREEN)

    ax.text(-1.2, 2.0, "Target 5'", ha="right", va="center", fontsize=9.5, fontweight="bold", color=COLOR_BLUE)
    ax.text(n_cols + 0.2, 2.0, "3'", ha="left", va="center", fontsize=9.5, fontweight="bold", color=COLOR_BLUE)
    ax.text(-1.2, 0.4, "smithRNA 3'", ha="right", va="center", fontsize=9.5, fontweight="bold", color=COLOR_ORANGE)
    ax.text(n_cols + 0.2, 0.4, "5'", ha="left", va="center", fontsize=9.5, fontweight="bold", color=COLOR_ORANGE)

    for i in range(n_cols):
        in_seed = seed_flags[i]
        ax.text(i, 2.0, t_win[i], ha="center", va="center", family="monospace", fontsize=11.5, fontweight="bold", color=COLOR_DARK)
        if m_aln[i] != " ":
            ax.text(i, 0.4, m_aln[i], ha="center", va="center", family="monospace", fontsize=11.5, fontweight="bold", color=COLOR_ORANGE if in_seed else "#334155")
        if bonds[i] == "|":
            ax.plot([i, i], [0.85, 1.55], color=COLOR_GREEN if in_seed else COLOR_DARK, linewidth=1.8)
        elif bonds[i] == ":":
            ax.plot([i, i], [0.85, 1.55], color=COLOR_YELLOW, linestyle=":", linewidth=2.2)

    metrics = [f"Target site: {alignment['target_start_1based']}–{alignment['target_end_1based']}"]
    if energy is not None and not (isinstance(energy, float) and math.isnan(energy)):
        metrics.append(f"MFE = {float(energy):.2f} kcal/mol")
    if ddg is not None and not (isinstance(ddg, float) and math.isnan(ddg)):
        metrics.append(f"ΔΔG (PITA) = {float(ddg):.2f} kcal/mol")
    if pvalue is not None and not (isinstance(pvalue, float) and math.isnan(pvalue)):
        metrics.append(f"p = {float(pvalue):.4g}")

    ax.set_xlim(-3.2, n_cols + 1.5)
    ax.set_ylim(-0.2, 3.25)
    ax.axis("off")
    ax.set_title(f"Duplex Alignment: {cluster_id} ↔ {target_id}\n{' | '.join(metrics)}", fontsize=11, pad=10)
    return _save_pub_figure(fig, outdir, name)


# =========================================================
# TAB 4 — QUANTIFICATION, DIFFERENTIAL EXPRESSION, MAPS & NETWORKS
# =========================================================
def plot_heatmap(
    df_rpm: pd.DataFrame,
    outdir: Path,
    max_rows: int = 60,
    name: str = "smithrna_heatmap",
) -> FigureBundle | None:
    if df_rpm is None or df_rpm.empty:
        return None

    _apply_pub_rcparams()
    mat = df_rpm.copy().astype(float)
    if len(mat) > max_rows:
        mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).head(max_rows).index]

    arr = np.log2(mat + 1.0)
    flat = arr.values.flatten()
    vmin = float(np.percentile(flat, 5)) if flat.size else 0.0
    vmax = float(np.percentile(flat, 95)) if flat.size else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig_h = max(3.8, min(16.0, arr.shape[0] * 0.28 + 1.6))
    fig_w = max(6.8, min(14.0, arr.shape[1] * 0.95 + 3.2))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(arr.values, aspect="auto", interpolation="nearest", cmap="viridis", vmin=vmin, vmax=vmax)

    ax.set_yticks(np.arange(arr.shape[0]))
    ax.set_yticklabels(arr.index, fontsize=8)
    ax.set_xticks(np.arange(arr.shape[1]))
    ax.set_xticklabels(arr.columns, rotation=35, ha="right", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("log2(RPM + 1)")
    ax.set_title("smithRNA Expression Heatmap (log2 RPM)")
    return _save_pub_figure(fig, outdir, name)


def plot_differential_ma_volcano(
    df_diff: pd.DataFrame,
    outdir: Path,
    fc_thresh: float = 1.0,
    pval_thresh: float = 0.05,
    name: str = "differential_ma_volcano",
) -> FigureBundle | None:
    if df_diff is None or df_diff.empty or not {"cluster_id", "meanRPM_G1", "meanRPM_G2", "log2FC"}.issubset(df_diff.columns):
        return None

    _apply_pub_rcparams()
    df = df_diff.copy()
    mean_expr = np.log2(((df["meanRPM_G1"].astype(float) + df["meanRPM_G2"].astype(float)) / 2.0) + 1.0)
    lfc = df["log2FC"].astype(float)
    has_pval = "pvalue" in df.columns and df["pvalue"].notna().any()

    if has_pval:
        fig, (ax_ma, ax_vol) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    else:
        fig, ax_ma = plt.subplots(figsize=(7.2, 4.8))
        ax_vol = None

    up_mask = lfc >= fc_thresh
    down_mask = lfc <= -fc_thresh
    if has_pval:
        sig_mask = df["pvalue"].fillna(1.0).astype(float) <= pval_thresh
        up_mask = up_mask & sig_mask
        down_mask = down_mask & sig_mask
    ns_mask = ~(up_mask | down_mask)

    ax_ma.axhline(0, color=COLOR_DARK, linewidth=0.9)
    ax_ma.axhline(fc_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.9)
    ax_ma.axhline(-fc_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.9)
    ax_ma.scatter(mean_expr[ns_mask], lfc[ns_mask], s=26, color="#94a3b8", alpha=0.65, label=f"Unchanged ({int(ns_mask.sum())})")
    if up_mask.any():
        ax_ma.scatter(mean_expr[up_mask], lfc[up_mask], s=42, color=COLOR_ORANGE, edgecolors=COLOR_DARK, linewidths=0.4, label=f"Up in G2 ({int(up_mask.sum())})")
    if down_mask.any():
        ax_ma.scatter(mean_expr[down_mask], lfc[down_mask], s=42, color=COLOR_BLUE, edgecolors=COLOR_DARK, linewidths=0.4, label=f"Down in G2 ({int(down_mask.sum())})")

    for idx_r, row in df.reindex(lfc.abs().sort_values(ascending=False).head(6).index).iterrows():
        if abs(float(row["log2FC"])) >= fc_thresh:
            lbl = "_".join(str(row["cluster_id"]).split("_")[:2])
            ax_ma.annotate(lbl, (float(mean_expr.loc[idx_r]), float(lfc.loc[idx_r])), xytext=(4, 3), textcoords="offset points", fontsize=7.5)

    ax_ma.set_xlabel("Mean expression — log2(mean RPM + 1)")
    ax_ma.set_ylabel("log2 Fold Change (Group 2 vs Group 1)")
    ax_ma.set_title("A. MA Plot" if has_pval else "MA Plot — Differential Expression (G2 vs G1)")
    _clean_axes(ax_ma)
    ax_ma.legend(loc="upper right", fontsize=8)

    if ax_vol is not None:
        pvals = np.clip(df["pvalue"].fillna(1.0).astype(float).values, 1e-300, 1.0)
        neg_log_p = -np.log10(pvals)
        ax_vol.axvline(fc_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.9)
        ax_vol.axvline(-fc_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.9)
        ax_vol.axhline(-math.log10(pval_thresh), color=COLOR_GRAY, linestyle="--", linewidth=0.9, label=f"p = {pval_thresh}")
        ax_vol.scatter(lfc[ns_mask], neg_log_p[ns_mask], s=26, color="#94a3b8", alpha=0.65, label=f"NS ({int(ns_mask.sum())})")
        if up_mask.any():
            ax_vol.scatter(lfc[up_mask], neg_log_p[up_mask], s=44, color=COLOR_ORANGE, edgecolors=COLOR_DARK, linewidths=0.4, label=f"Up ({int(up_mask.sum())})")
        if down_mask.any():
            ax_vol.scatter(lfc[down_mask], neg_log_p[down_mask], s=44, color=COLOR_BLUE, edgecolors=COLOR_DARK, linewidths=0.4, label=f"Down ({int(down_mask.sum())})")

        sig_indices = df.index[up_mask | down_mask].tolist()
        if sig_indices:
            for idx_r in pd.Series(neg_log_p, index=df.index).loc[sig_indices].sort_values(ascending=False).head(8).index:
                lbl = "_".join(str(df.loc[idx_r, "cluster_id"]).split("_")[:2])
                ax_vol.annotate(lbl, (float(lfc.loc[idx_r]), float(neg_log_p[df.index.get_loc(idx_r)])), xytext=(4, 3), textcoords="offset points", fontsize=7.5)

        ax_vol.set_xlabel("log2 Fold Change (Group 2 vs Group 1)")
        ax_vol.set_ylabel("-log10(p-value)")
        ax_vol.set_title("B. Volcano Plot")
        _clean_axes(ax_vol)
        ax_vol.legend(loc="upper right", fontsize=8)

    method_lbl = str(df["de_method"].iloc[0]) if "de_method" in df.columns else ""
    fig.suptitle(f"smithRNA Differential Expression Analysis{f' ({method_lbl})' if method_lbl else ''}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_sample_correlation(
    df_rpm: pd.DataFrame,
    outdir: Path,
    name: str = "sample_correlation",
) -> FigureBundle | None:
    if df_rpm is None or df_rpm.empty or df_rpm.shape[1] < 2:
        return None

    _apply_pub_rcparams()
    corr = np.log2(df_rpm.astype(float) + 1.0).corr(method="pearson").fillna(0.0)
    n = corr.shape[0]
    side = max(4.8, min(11.0, n * 0.85 + 2.2))
    fig, ax = plt.subplots(figsize=(side, side * 0.9))
    im = ax.imshow(corr.values, cmap="RdYlBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr.index, fontsize=8.5)

    for i in range(n):
        for j in range(n):
            val = float(corr.values[i, j])
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="white" if abs(val) > 0.65 else COLOR_DARK)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation (r)")
    ax.set_title("Library Reproducibility Matrix (log2 RPM)")
    return _save_pub_figure(fig, outdir, name)


def plot_mito_circular_map(
    clusters_df: pd.DataFrame,
    mito_length: int,
    outdir: Path,
    color_col: str = "log2FC",
    mito_features: list | None = None,
    name: str = "mito_circular_map",
) -> FigureBundle | None:
    if clusters_df is None or clusters_df.empty or mito_length <= 0:
        return None

    _apply_pub_rcparams()
    df = clusters_df.copy()
    fig, ax = plt.subplots(figsize=(8.2, 8.2), subplot_kw={"projection": "polar"})
    ax.set_theta_direction(-1)
    ax.set_theta_offset(np.pi / 2.0)

    theta_ring = np.linspace(0, 2 * np.pi, 360)
    ax.plot(theta_ring, np.ones_like(theta_ring), color="#334155", linewidth=2.2, zorder=2)

    if mito_features:
        feat_colors = {"PCG": COLOR_GREEN, "rRNA": COLOR_PURPLE, "tRNA": COLOR_YELLOW, "D-loop": COLOR_ORANGE}
        for feat in mito_features:
            f_start = (feat.start / float(mito_length)) * 2 * np.pi
            f_width = max(0.015, ((feat.end - feat.start) / float(mito_length)) * 2 * np.pi)
            f_mid = f_start + f_width / 2.0
            r_bot = 1.50 if feat.strand == "+" else 1.40
            ax.bar(f_mid, 0.08, width=f_width, bottom=r_bot, color=feat_colors.get(feat.feature_type, COLOR_SKY), edgecolor=COLOR_DARK, linewidth=0.35, alpha=0.88, zorder=3)
            if feat.feature_type in ("PCG", "rRNA", "D-loop") and (feat.end - feat.start) >= 500:
                ax.text(f_mid, 1.66, feat.name, ha="center", va="center", fontsize=6.5, color=COLOR_DARK, fontweight="bold")

    step_kb = 2000 if mito_length <= 25000 else max(5000, (mito_length // 8000) * 1000)
    tick_positions = list(range(0, mito_length, step_kb))
    ax.set_xticks([(p / float(mito_length)) * 2 * np.pi for p in tick_positions])
    ax.set_xticklabels([f"{p / 1000:.0f} kb" for p in tick_positions], fontsize=8.5, color="#334155")
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.82 if mito_features else 1.72)
    ax.grid(alpha=0.22, linestyle=":")

    if color_col in df.columns and df[color_col].notna().any():
        vals = df[color_col].fillna(0.0).astype(float)
        if color_col == "log2FC":
            bound = max(1.0, float(np.max(np.abs(vals))))
            norm, cmap, cbar_label = plt.Normalize(vmin=-bound, vmax=bound), plt.cm.RdBu_r, "log2FC (Group 2 vs Group 1)"
        else:
            vals = np.log10(vals.clip(lower=0) + 1.0)
            norm = plt.Normalize(vmin=float(vals.min()), vmax=max(float(vals.max()), float(vals.min()) + 0.1))
            cmap, cbar_label = plt.cm.plasma, f"log10({color_col} + 1)"
    else:
        vals, norm, cmap, cbar_label = pd.Series(0.5, index=df.index), plt.Normalize(0.0, 1.0), plt.cm.viridis, "Abundance"

    pos_col = "peak_5p" if "peak_5p" in df.columns else "start"
    for idx, row in df.iterrows():
        angle = (float(row.get(pos_col, 0)) / float(mito_length)) * 2 * np.pi
        strand = str(row.get("strand", "+"))
        color = cmap(norm(float(vals.loc[idx])))
        abund = float(row.get("total_reads", row.get("meanRPM_G2", 10.0)) or 1.0)
        bar_h = min(0.36, 0.14 + 0.07 * math.log10(abund + 1.0))
        bar_w = max(0.035, (float(row.get("rep_len", 22)) / float(mito_length)) * 2 * np.pi * 6.0)
        bottom = (1.0 - bar_h - 0.03) if strand == "-" else 1.03
        ax.bar(angle, bar_h, width=bar_w, bottom=bottom, color=color, edgecolor=COLOR_DARK, linewidth=0.5, alpha=0.92)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.09)
    cbar.set_label(cbar_label, fontsize=9.5)

    gene_sub = "\nOuter ring: PCG (green), rRNA (purple), tRNA (yellow), D-loop (orange)" if mito_features else ""
    ax.set_title(f"Mitochondrial Circular Map ({mito_length:,} bp)\nOuter bars: + strand | Inner bars: - strand{gene_sub}", fontsize=10.5, pad=18)
    return _save_pub_figure(fig, outdir, name)


def create_network_graph(
    preds_df: pd.DataFrame,
    out_html: Path,
    max_edges: int = 100,
) -> Path | None:
    if Network is None or preds_df is None or preds_df.empty or not {"cluster_id", "target_id"}.issubset(preds_df.columns):
        return None
    df = preds_df.dropna(subset=["cluster_id", "target_id"]).copy()
    if df.empty:
        return None
    if "energy" in df.columns:
        df = df.sort_values(by="energy", ascending=True)
    df = df.head(max(1, int(max_edges)))

    ensure_dir(out_html.parent)
    # in_line: vis.js inside the file, so the page and the downloaded HTML work without other files
    net = Network(height="560px", width="100%", bgcolor="#0f172a", font_color="#f8fafc", directed=True,
                  cdn_resources="in_line")
    net.barnes_hut(gravity=-4000, central_gravity=0.35, spring_length=130)

    import html as _html

    def safe(x) -> str:        # IDs and descriptions come from user FASTA headers: shown as text, never as HTML
        return _html.escape(str(x))[:200]

    added: set[str] = set()
    for _, row in df.iterrows():
        c, t = safe(row["cluster_id"]), safe(row["target_id"])
        desc = safe(row.get("target_description", row["target_id"]))
        energy, pval = row.get("energy"), row.get("pvalue")
        if c not in added:
            net.add_node(c, label=c, color="#3b82f6", shape="dot", size=20, title=f"smithRNA: {c}")
            added.add(c)
        if t not in added:
            net.add_node(t, label=t, color="#10b981", shape="box", size=16, title=f"Nuclear Target: {desc}")
            added.add(t)
        tip = f"MFE: {energy} kcal/mol" if pd.notna(energy) else "Predicted interaction"
        if pd.notna(pval):
            tip += f" | p-value: {pval}"
        net.add_edge(c, t, value=max(1.0, abs(float(energy)) / 5.0) if pd.notna(energy) else 1.0, title=tip, color="#94a3b8")

    net.save_graph(str(out_html))
    return out_html


# =========================================================
# TAB 5 — FUNCTIONAL ENRICHMENT & RETROGRADE SIGNALING
# =========================================================
def plot_go_enrichment(
    df_go: pd.DataFrame,
    outdir: Path,
    top_n: int = 20,
    name: str = "go_enrichment_dotplot",
) -> FigureBundle | None:
    if df_go is None or df_go.empty or not {"name", "p_value"}.issubset(df_go.columns):
        return None

    _apply_pub_rcparams()
    df = df_go.dropna(subset=["name", "p_value"]).copy()
    if df.empty:
        return None
    df["p_value"] = np.clip(df["p_value"].astype(float), 1e-300, 1.0)
    df["neg_log10_p"] = -np.log10(df["p_value"])
    df = df.sort_values("p_value", ascending=True).head(top_n).iloc[::-1]

    source_palette = {"GO:BP": COLOR_BLUE, "GO:MF": COLOR_GREEN, "GO:CC": COLOR_YELLOW, "KEGG": COLOR_ORANGE, "REAC": COLOR_PURPLE}
    labels = [textwrap.shorten(str(t), width=52, placeholder="…") for t in df["name"].tolist()]
    y_pos = np.arange(len(df))
    sizes_raw = df["intersection_size"].fillna(1).astype(float).values if "intersection_size" in df.columns else np.full(len(df), 5.0)
    sizes = 45.0 + 180.0 * (sizes_raw / max(float(sizes_raw.max()), 1.0))

    fig, ax = plt.subplots(figsize=(9.6, max(4.5, len(df) * 0.34 + 1.6)))
    sources_present = df["source"].astype(str).unique().tolist() if "source" in df.columns else ["GO"]
    for src in sources_present:
        mask = (df["source"].astype(str).values == src) if "source" in df.columns else np.ones(len(df), dtype=bool)
        ax.scatter(df["neg_log10_p"].values[mask], y_pos[mask], s=sizes[mask], color=source_palette.get(src, COLOR_SKY), edgecolors=COLOR_DARK, linewidths=0.6, alpha=0.9, label=src, zorder=4)

    ax.axvline(-math.log10(0.05), color=COLOR_GRAY, linestyle="--", linewidth=1.0, label="p = 0.05")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("-log10(adjusted p-value)")
    ax.set_title(f"Functional Enrichment — Top {len(df)} Terms (Dot Size ∝ Gene Count)")
    _clean_axes(ax)
    ax.legend(loc="lower right", frameon=True, title="Source", title_fontsize=8.5)
    return _save_pub_figure(fig, outdir, name)


def plot_retrograde_enrichment(
    retro_stats: dict,
    outdir: Path,
    name: str = "retrograde_mitocarta_enrichment",
) -> FigureBundle | None:
    """Publication barplot comparing observed vs expected proportion of MitoCarta/OXPHOS nuclear targets."""
    if not retro_stats:
        return None
    _apply_pub_rcparams()
    obs = float(retro_stats.get("observed_pct", 0.0))
    exp = float(retro_stats.get("expected_pct", 0.0))
    orr = float(retro_stats.get("odds_ratio", 1.0))
    pval = float(retro_stats.get("fisher_pvalue", 1.0))
    hits = int(retro_stats.get("n_retrograde_hits", 0))
    tot = int(retro_stats.get("n_predicted_targets", 0))

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    cats = ["Expected\n(Genome Background)", "Observed\n(smithRNA Targets)"]
    vals = [exp, obs]
    cols = ["#94a3b8", COLOR_GREEN if pval <= 0.05 else COLOR_BLUE]
    bars = ax.bar(cats, vals, color=cols, edgecolor=COLOR_DARK, linewidth=0.7, width=0.52)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + max(vals + [1.0]) * 0.03, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_ylim(0, max(vals + [1.0]) * 1.28)
    ax.set_ylabel("Nuclear-encoded mitochondrial genes (%)")
    ax.set_title(f"Retrograde Mito–Nuclear Enrichment (OXPHOS / MitoCarta)\nHits = {hits}/{tot} | Odds Ratio = {orr:.2f} | Fisher p = {pval:.4g}")
    _clean_axes(ax)
    return _save_pub_figure(fig, outdir, name)


# =========================================================
# TAB 6 & 7 — ADVANCED & DOWNSTREAM ANALYSES
# =========================================================
def plot_isomir_and_nta_profile(
    df_isomirs: pd.DataFrame,
    outdir: Path,
    top_n: int = 15,
    name: str = "isomir_nta_profile",
) -> FigureBundle | None:
    """2-panel plot: (A) 5' seed-shifting vs canonical isoforms; (B) 3' Non-Templated Additions (U/A/Other)."""
    if df_isomirs is None or df_isomirs.empty:
        return None
    if not {"cluster_id", "canonical_pct", "seed_shift_5p_pct", "nta_3p_U_pct", "nta_3p_A_pct"}.issubset(df_isomirs.columns):
        return None

    _apply_pub_rcparams()
    df = df_isomirs.head(top_n).iloc[::-1]
    labels = ["_".join(str(c).split("_")[:2]) for c in df["cluster_id"].tolist()]
    y = np.arange(len(df))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, max(4.2, len(df) * 0.34 + 1.5)), sharey=True)

    # Panel A: Canonical vs 5' seed-shift vs 3'-only variation
    canon = df["canonical_pct"].astype(float).values
    s5 = df["seed_shift_5p_pct"].astype(float).values
    v3_only = np.clip(100.0 - canon - s5, 0.0, 100.0)
    ax1.barh(y, canon, color=COLOR_BLUE, edgecolor=COLOR_DARK, linewidth=0.4, label="Canonical (exact 5' & 3')")
    ax1.barh(y, v3_only, left=canon, color=COLOR_SKY, edgecolor=COLOR_DARK, linewidth=0.4, label="3' length variation only")
    ax1.barh(y, s5, left=canon + v3_only, color=COLOR_ORANGE, edgecolor=COLOR_DARK, linewidth=0.4, label="5' seed-shifted isomiR")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Percentage of cluster reads (%)")
    ax1.set_title("A. Isoform Architecture (Canonical vs 5' Seed Shift)")
    _clean_axes(ax1)
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel B: 3' Non-Templated Additions (Uridylation / Adenylation / Other)
    nu = df["nta_3p_U_pct"].astype(float).values
    na = df["nta_3p_A_pct"].astype(float).values
    no = df["nta_3p_other_pct"].astype(float).values if "nta_3p_other_pct" in df.columns else np.zeros(len(df))
    ax2.barh(y, nu, color=COLOR_PURPLE, edgecolor=COLOR_DARK, linewidth=0.4, label="3'-U (Uridylation)")
    ax2.barh(y, na, left=nu, color=COLOR_GREEN, edgecolor=COLOR_DARK, linewidth=0.4, label="3'-A (Adenylation)")
    ax2.barh(y, no, left=nu + na, color="#94a3b8", edgecolor=COLOR_DARK, linewidth=0.4, label="3'-C/G (Other NTA)")
    ax2.set_xlabel("Reads with 3' non-templated tail (%)")
    ax2.set_title("B. 3' Non-Templated Additions (NTA)")
    _clean_axes(ax2)
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("isomiR Heterogeneity & Post-Transcriptional 3' Tail Modifications", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_rna_editing_profile(
    df_editing: pd.DataFrame,
    outdir: Path,
    name: str = "rna_editing_seed_profile",
) -> FigureBundle | None:
    """2-panel plot: (A) Substitution spectrum (A>G / A-to-I, C>U, etc.); (B) Positional profile highlighting Seed 2–8."""
    if df_editing is None or df_editing.empty or not {"substitution", "pos_in_smithrna"}.issubset(df_editing.columns):
        return None

    _apply_pub_rcparams()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    sub_counts = df_editing["substitution"].value_counts()
    sub_colors = [COLOR_ORANGE if s == "A>G" else (COLOR_PURPLE if s == "C>U" else COLOR_BLUE) for s in sub_counts.index]
    x_sub = np.arange(len(sub_counts))
    ax1.bar(x_sub, sub_counts.values, color=sub_colors, edgecolor=COLOR_DARK, linewidth=0.55)
    ax1.set_xticks(x_sub)
    ax1.set_xticklabels(sub_counts.index, rotation=35, ha="right")
    ax1.set_ylabel("Number of recurrent sites")
    ax1.set_title("A. Nucleotide Substitution Spectrum (A>G = A-to-I)")
    _clean_axes(ax1)

    pos_counts = df_editing["pos_in_smithrna"].astype(int).value_counts().sort_index()
    ax2.axvspan(1.5, 8.5, color=COLOR_GREEN, alpha=0.16, label="Seed region (nt 2–8)")
    p_cols = [COLOR_ORANGE if 2 <= p <= 8 else COLOR_BLUE for p in pos_counts.index]
    ax2.bar(pos_counts.index, pos_counts.values, color=p_cols, edgecolor=COLOR_DARK, linewidth=0.55)
    ax2.set_xlabel("Position along mature smithRNA (5' → 3', nt)")
    ax2.set_ylabel("Recurrent editing / SNV sites")
    ax2.set_title("B. Positional Distribution Along Mature smithRNA")
    _clean_axes(ax2)
    ax2.legend(loc="upper right")

    fig.suptitle(f"Recurrent RNA Editing & Seed SNV Analysis (n = {len(df_editing)} sites)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_network_centrality_and_convergent(
    df_hubs: pd.DataFrame,
    df_conv: pd.DataFrame,
    outdir: Path,
    top_n: int = 15,
    name: str = "network_centrality_convergent",
) -> FigureBundle | None:
    """2-panel network analytics figure: (A) smithRNA Hub Centrality; (B) Top Convergent Nuclear Targets."""
    if (df_hubs is None or df_hubs.empty) and (df_conv is None or df_conv.empty):
        return None

    _apply_pub_rcparams()
    has_h = df_hubs is not None and not df_hubs.empty
    has_c = df_conv is not None and not df_conv.empty

    if has_h and has_c:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    else:
        fig, ax_single = plt.subplots(figsize=(7.4, 4.8))
        ax1 = ax_single if has_h else None
        ax2 = ax_single if (has_c and not has_h) else None

    if ax1 is not None and has_h:
        deg = df_hubs["degree_targets"].astype(float)
        bw = df_hubs["betweenness"].astype(float)
        mfe = df_hubs["mean_mfe"].astype(float)
        sc = ax1.scatter(deg, bw, s=45 + deg * 3.5, c=mfe, cmap="viridis_r", edgecolors=COLOR_DARK, linewidths=0.6, alpha=0.9)
        cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
        cbar.set_label("Mean MFE (kcal/mol)")
        for _, r in df_hubs.head(6).iterrows():
            lbl = "_".join(str(r["cluster_id"]).split("_")[:2])
            ax1.annotate(lbl, (float(r["degree_targets"]), float(r["betweenness"])), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        ax1.set_xlabel("Out-Degree (number of nuclear targets)")
        ax1.set_ylabel("Normalized Betweenness Centrality")
        ax1.set_title("A. smithRNA Regulatory Hub Centrality")
        _clean_axes(ax1)

    if ax2 is not None and has_c:
        sub = df_conv.head(top_n).iloc[::-1]
        y_lbls = [textwrap.shorten(str(t), width=26, placeholder="…") for t in sub["target_id"].tolist()]
        bars = ax2.barh(y_lbls, sub["n_regulators"].values, color=COLOR_GREEN, edgecolor=COLOR_DARK, linewidth=0.55)
        mx = max(1, int(sub["n_regulators"].max()))
        for bar, v in zip(bars, sub["n_regulators"].values):
            ax2.text(float(v) + mx * 0.02, bar.get_y() + bar.get_height() / 2.0, str(int(v)), va="center", ha="left", fontsize=8.5, fontweight="bold")
        ax2.set_xlim(0, mx * 1.18)
        ax2.set_xlabel("Number of distinct targeting smithRNAs")
        ax2.set_title("B. Top Convergent Nuclear Targets (Co-regulated)" if has_h else "Top Convergent Nuclear Targets")
        _clean_axes(ax2)

    fig.suptitle("Regulatory Network Topology & Convergent Target Discovery", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_pub_figure(fig, outdir, name)


def plot_inverse_correlation_quadrant(
    df_inv: pd.DataFrame,
    summary_stats: dict,
    outdir: Path,
    smith_thresh: float = 0.5,
    mrna_thresh: float = 0.5,
    name: str = "rnaseq_inverse_correlation",
) -> FigureBundle | None:
    if df_inv is None or df_inv.empty or not {"smith_log2FC", "mrna_log2FC", "is_anticorrelated"}.issubset(df_inv.columns):
        return None

    _apply_pub_rcparams()
    df = df_inv.copy()
    xs = df["smith_log2FC"].astype(float)
    ys = df["mrna_log2FC"].astype(float)
    anti = df["is_anticorrelated"] == True  # noqa: E712

    xlim = max(2.0, float(np.max(np.abs(xs))) * 1.18)
    ylim = max(2.0, float(np.max(np.abs(ys))) * 1.18)

    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    ax.fill_between([smith_thresh, xlim], -ylim, -mrna_thresh, color=COLOR_GREEN, alpha=0.09)
    ax.fill_between([-xlim, -smith_thresh], mrna_thresh, ylim, color=COLOR_GREEN, alpha=0.09)
    ax.axhline(0, color=COLOR_DARK, linewidth=0.9)
    ax.axvline(0, color=COLOR_DARK, linewidth=0.9)
    ax.axvline(smith_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.8)
    ax.axvline(-smith_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.8)
    ax.axhline(mrna_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.8)
    ax.axhline(-mrna_thresh, color=COLOR_GRAY, linestyle="--", linewidth=0.8)

    if (~anti).any():
        ax.scatter(xs[~anti], ys[~anti], s=32, color="#94a3b8", alpha=0.6, edgecolors="#475569", linewidths=0.4, label=f"Other pairs ({int((~anti).sum())})")
    if anti.any():
        ax.scatter(xs[anti], ys[anti], s=55, color=COLOR_GREEN, alpha=0.92, edgecolors=COLOR_DARK, linewidths=0.6, zorder=5, label=f"Anti-correlated ({int(anti.sum())})")
        for _, r in df[anti].head(10).iterrows():
            s_short = "_".join(str(r["cluster_id"]).split("_")[:2])
            g_short = str(r.get("rnaseq_gene", r["target_id"]))[:14]
            ax.annotate(f"{s_short}→{g_short}", (float(r["smith_log2FC"]), float(r["mrna_log2FC"])), xytext=(4, 4), textcoords="offset points", fontsize=7.2, color=COLOR_DARK)

    stat_lines = [f"Pairs: {summary_stats.get('n_pairs', len(df))} | Anti-corr: {summary_stats.get('n_anticorrelated', int(anti.sum()))}"]
    if summary_stats.get("pearson_r") is not None:
        stat_lines.append(f"Pearson r = {summary_stats['pearson_r']:.3f}")
    if summary_stats.get("spearman_rho") is not None:
        stat_lines.append(f"Spearman ρ = {summary_stats['spearman_rho']:.3f}")

    ax.text(0.02, 0.02, "\n".join(stat_lines), transform=ax.transAxes, fontsize=8.5, bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cbd5e1", alpha=0.92))
    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("smithRNA log2 Fold Change")
    ax.set_ylabel("Nuclear Target mRNA log2 Fold Change")
    ax.set_title("sRNA-seq × Nuclear RNA-seq Integration (Inverse Correlation)")
    _clean_axes(ax)
    ax.legend(loc="upper right")
    return _save_pub_figure(fig, outdir, name)


def plot_cross_species_conservation(
    identity_matrix_df: pd.DataFrame,
    outdir: Path,
    max_rows: int = 50,
    name: str = "cross_species_conservation",
) -> FigureBundle | None:
    if identity_matrix_df is None or identity_matrix_df.empty:
        return None

    _apply_pub_rcparams()
    mat = identity_matrix_df.copy().astype(float)
    if len(mat) > max_rows:
        mat = mat.loc[mat.mean(axis=1).sort_values(ascending=False).head(max_rows).index]

    fig_h = max(3.8, min(15.0, mat.shape[0] * 0.32 + 1.6))
    fig_w = max(6.2, min(13.0, mat.shape[1] * 1.15 + 3.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(mat.values, aspect="auto", cmap="YlGnBu", vmin=50.0, vmax=100.0)
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(mat.index, fontsize=8)
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=30, ha="right", fontsize=9)

    if mat.shape[0] <= 30 and mat.shape[1] <= 12:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = float(mat.values[i, j])
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.5, color="white" if val >= 82 else COLOR_DARK, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Sequence identity (%)")
    ax.set_title("Cross-Species Mitochondrial smithRNA Conservation")
    return _save_pub_figure(fig, outdir, name)
