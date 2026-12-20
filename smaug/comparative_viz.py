"""Publication-grade pure-Python SVG visualizers & HTML report for SMAUG comparative analysis.

Zero external dependencies: produces crisp vector SVGs (rasterizable via cairosvg/browser to
300/600 DPI PNG) and a self-contained interactive HTML comparative report:
  1. `render_comparative_overview_svg`: 3-panel publication summary figure
     - Panel A: Per-sample hidden ORF counts by genomic context + ORFs/kb density
     - Panel B: Pan-ORF conservation breakdown (Core / Shared / Unique) + Pairwise Jaccard matrix
     - Panel C: Top conserved hidden ORF clusters presence & amino-acid identity matrix
  2. `render_comparative_synteny_svg`: Normalized 0%–100% comparative mitogenome synteny tracks
     with canonical gene bands and conserved ORF synteny connectors across samples
  3. `render_comparative_html_report`: Self-contained interactive comparative HTML report
"""

from __future__ import annotations

import html
import json
import re
from typing import Dict, List, Optional, Tuple

from .models import ComparativeAnalysisResult
from .visualizer import CANONICAL_COLORS, CONTEXT_COLORS, classify_canonical_gene

_TIER_COLORS: Dict[str, Tuple[str, str]] = {
    "core": ("#DB2777", "Core (all samples)"),
    "shared": ("#4F46E5", "Shared (≥2 samples)"),
    "unique": ("#94A3B8", "Unique (1 sample)"),
}

_CLUSTER_PALETTE = [
    "#DB2777", "#2563EB", "#059669", "#D97706", "#7C3AED",
    "#0891B2", "#EA580C", "#4F46E5", "#BE123C", "#0D9488",
    "#B45309", "#6D28D9", "#0369A1", "#15803D", "#C2410C", "#9333EA",
]

_CONTEXT_ORDER = [
    "contained_in_rrna",
    "contained_cds_alt_frame",
    "contained_cds_antisense",
    "contained_in_dloop",
    "contained_in_trna",
    "spanning_genes",
    "partial_overlap",
    "contained_in_other",
    "intergenic",
]


def _esc(val: object) -> str:
    return html.escape(str(val), quote=True)


def _safe_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._-")[:120] or "smaug_comparative"


def _trunc(text: str, max_len: int) -> str:
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _legend_layout(
    labels: List[str],
    x0: float,
    y0: float,
    max_x: float,
    *,
    char_w: float = 5.3,
    swatch: float = 16.0,
    gap: float = 18.0,
    row_h: float = 16.0,
) -> Tuple[List[Tuple[float, float]], int]:
    """Where to put each legend entry, wrapping to a new row when the row is full.

    Entries used to be laid out at a fixed spacing and cut off at a fixed count, so a label longer
    than its slot ran into the next entry and any context past the sixth was simply missing while
    its colour was still in the chart. Returns one `(x, y)` per label and the number of rows."""
    spots: List[Tuple[float, float]] = []
    x, y, rows = x0, y0, 1
    for label in labels:
        w = swatch + len(str(label)) * char_w + gap
        if x > x0 and x + w - gap > max_x:
            x, y, rows = x0, y + row_h, rows + 1
        spots.append((x, y))
        x += w
    return spots, rows


def _is_species_sample(comp: ComparativeAnalysisResult, sid: str) -> bool:
    res = comp.samples.get(sid)
    return bool(res and res.genome.organism)


def _italic_attr(comp: ComparativeAnalysisResult, sid: str) -> str:
    return ' font-style="italic"' if _is_species_sample(comp, sid) else ""


def _interp_hex(hex_a: str, hex_b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    ra, ga, ba = int(hex_a[1:3], 16), int(hex_a[3:5], 16), int(hex_a[5:7], 16)
    rb, gb, bb = int(hex_b[1:3], 16), int(hex_b[3:5], 16), int(hex_b[5:7], 16)
    r = int(round(ra + (rb - ra) * t))
    g = int(round(ga + (gb - ga) * t))
    b = int(round(ba + (bb - ba) * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def _identity_color(ident: float, threshold: float) -> str:
    """Color gradient from soft violet-pink (at threshold) to deep magenta (100% identity)."""
    span = max(1.0, 100.0 - threshold)
    t = max(0.0, min(1.0, (ident - threshold) / span))
    return _interp_hex("#FBCFE8", "#BE185D", t)


def _jaccard_color(val: float) -> str:
    return _interp_hex("#F1F5F9", "#1D4ED8", max(0.0, min(1.0, val)))


def render_comparative_overview_svg(
    comp: ComparativeAnalysisResult,
    *,
    width: int = 1260,
    max_samples_panel: int = 24,
    max_clusters: int = 20,
) -> str:
    """Render a publication-grade 3-panel comparative SVG summary figure."""
    W = width
    samples_shown = comp.sample_order[:max_samples_panel]
    n_s = len(samples_shown)
    metrics_by_id = {m.sample_id: m for m in comp.sample_metrics}

    conserved = [c for c in comp.clusters if c.sample_count >= 2]
    top_clusters = (conserved if conserved else comp.clusters)[:max_clusters]
    n_c = len(top_clusters)

    # Layout heights (dynamic margins so full scientific names never truncate unnecessarily)
    header_h = 74
    row_h_a = max(18, min(26, int(300 / max(1, n_s))))

    # Which contexts occur at all, and how many legend rows they need: every one of them is shown,
    # since each has a colour in the bars above it.
    present_contexts = [
        ctx for ctx in _CONTEXT_ORDER
        if any(metrics_by_id[s].context_counts.get(ctx, 0) > 0 for s in samples_shown)
    ]
    ctx_legend_labels = [
        CONTEXT_COLORS.get(c, ("#64748B", c))[1].replace("Hidden ORF ", "").replace("inside ", "")
        for c in present_contexts
    ]
    _, ctx_legend_rows = _legend_layout(ctx_legend_labels, 0.0, 0.0, 670 - 32.0)
    panel_a_h = max(230, 72 + n_s * row_h_a + 44 + (ctx_legend_rows - 1) * 16)

    max_lbl_len = max((len(metrics_by_id[s].display_label) for s in samples_shown), default=14)
    lbl_w = min(275, max(188, int(max_lbl_len * 6.0) + 16))
    lbl_max_chars = max(32, int(lbl_w / 5.8))

    # Panel B (right of Panel A): Pan-ORF bar + pairwise Jaccard mini-matrix
    jac_samples = samples_shown[: min(14, n_s)]
    nj = len(jac_samples)
    max_jac_len = max((len(comp.sample_labels[s]) for s in jac_samples), default=14)
    jac_lbl_w = min(205, max(146, int(max_jac_len * 5.4) + 14))
    pb_w_est = W - (20 + 670 + 18) - 20
    jac_grid_avail = max(120, pb_w_est - jac_lbl_w - 20)
    jac_cell = max(14, min(28, int(min(230, jac_grid_avail) / max(1, nj))))
    panel_b_h = max(230, 118 + nj * jac_cell + 54)
    top_row_h = max(panel_a_h, panel_b_h)

    # Panel C: Conserved clusters matrix (dynamic header for angled full scientific names)
    row_h_c = 22
    panel_c_y = header_h + top_row_h + 24
    c_hdr_h = min(136, max(92, int(min(max_lbl_len, 34) * 2.9) + 44))
    panel_c_h = c_hdr_h + 20 + max(1, n_c) * row_h_c + 42
    H = panel_c_y + panel_c_h + 24

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="smaug-comp-overview-svg" '
        f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="background:#FFFFFF;font-family:\'DejaVu Sans\',\'Liberation Sans\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        "<defs>",
        '<linearGradient id="smaugHdrGrad" x1="0" y1="0" x2="1" y2="0">'
        '<stop offset="0%" stop-color="#0F172A"/><stop offset="100%" stop-color="#1E293B"/>'
        "</linearGradient>",
        "</defs>",
        # Outer background & header banner
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect x="0" y="0" width="{W}" height="{header_h}" fill="url(#smaugHdrGrad)"/>',
        f'<rect x="0" y="{header_h - 3}" width="{W}" height="3" fill="#DB2777"/>',
        f'<text x="24" y="32" font-size="20" font-weight="700" fill="#FFFFFF">'
        f'SMAUG Comparative Mitochondrial Hidden ORF Overview</text>',
        f'<text x="24" y="54" font-size="12" fill="#CBD5E1">'
        f'{comp.summary["total_samples"]} samples · {comp.summary["total_orfs_across_samples"]:,} hidden ORFs '
        f'({comp.summary["mean_orf_density_per_kb"]:.1f} ORFs/kb mean) · '
        f'{comp.summary["core_clusters"]} Core / {comp.summary["shared_clusters"]} Shared / '
        f'{comp.summary["unique_clusters"]:,} Unique clusters · '
        f'Identity ≥ {comp.identity_threshold:.0f}% · Preset: {_esc(comp.config.preset)}</text>',
    ]

    # ------------------------------------------------------------------
    # PANEL A: Per-sample stacked genomic context bar chart
    # ------------------------------------------------------------------
    pa_x, pa_y, pa_w, pa_h = 20, header_h + 16, 670, top_row_h
    parts.append(
        f'<rect x="{pa_x}" y="{pa_y}" width="{pa_w}" height="{pa_h}" rx="10" '
        f'fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pa_x + 16}" y="{pa_y + 24}" font-size="13.5" font-weight="700" fill="#0F172A">'
        f'A. Hidden ORF Repertoire &amp; Genomic Context per Sample</text>'
    )
    if len(comp.sample_order) > max_samples_panel:
        parts.append(
            f'<text x="{pa_x + pa_w - 14}" y="{pa_y + 24}" font-size="10" fill="#64748B" text-anchor="end">'
            f'Showing {max_samples_panel}/{len(comp.sample_order)} samples</text>'
        )

    bar_x0 = pa_x + lbl_w + 10
    bar_max_w = max(140, pa_w - lbl_w - 118)
    max_orfs = max((metrics_by_id[s].total_orfs for s in samples_shown), default=1) or 1

    y_cur = pa_y + 42
    for sid in samples_shown:
        m = metrics_by_id[sid]
        parts.append(
            f'<text x="{pa_x + lbl_w}" y="{y_cur + row_h_a * 0.68:.1f}" font-size="10.2" font-weight="600"'
            f'{_italic_attr(comp, sid)} fill="#1E293B" text-anchor="end">'
            f'{_esc(_trunc(m.display_label, lbl_max_chars))}</text>'
        )
        # Track background
        parts.append(
            f'<rect x="{bar_x0}" y="{y_cur + 2}" width="{bar_max_w}" height="{row_h_a - 5}" '
            f'rx="3" fill="#E2E8F0" fill-opacity="0.45"/>'
        )
        x_seg = float(bar_x0)
        for ctx in present_contexts:
            cnt = m.context_counts.get(ctx, 0)
            if cnt <= 0:
                continue
            seg_w = (cnt / max_orfs) * bar_max_w
            color = CONTEXT_COLORS.get(ctx, ("#64748B", ctx))[0]
            parts.append(
                f'<rect x="{x_seg:.1f}" y="{y_cur + 2}" width="{max(0.8, seg_w):.1f}" '
                f'height="{row_h_a - 5}" fill="{color}">'
                f'<title>{_esc(m.display_label)} · {_esc(CONTEXT_COLORS.get(ctx, ("", ctx))[1])}: {cnt}</title></rect>'
            )
            x_seg += seg_w
        parts.append(
            f'<text x="{bar_x0 + bar_max_w + 8}" y="{y_cur + row_h_a * 0.68:.1f}" font-size="10" '
            f'font-weight="600" fill="#334155">{m.total_orfs} ({m.orf_density_per_kb:.1f}/kb)</text>'
        )
        y_cur += row_h_a

    # Context Legend at bottom of Panel A
    leg_y = pa_y + pa_h - 12 - ctx_legend_rows * 16
    spots, _rows = _legend_layout(ctx_legend_labels, pa_x + 16, leg_y, pa_x + pa_w - 16)
    for ctx, label, (lx, ly) in zip(present_contexts, ctx_legend_labels, spots):
        color = CONTEXT_COLORS.get(ctx, ("#64748B", ctx))[0]
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 14:.1f}" y="{ly + 9:.1f}" font-size="9.5" fill="#475569">{_esc(label)}</text>')

    # ------------------------------------------------------------------
    # PANEL B: Pan-ORF Conservation + Pairwise Sample Similarity Matrix
    # ------------------------------------------------------------------
    pb_x, pb_y, pb_w, pb_h = pa_x + pa_w + 18, pa_y, W - (pa_x + pa_w + 18) - 20, top_row_h
    parts.append(
        f'<rect x="{pb_x}" y="{pb_y}" width="{pb_w}" height="{pb_h}" rx="10" '
        f'fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pb_x + 16}" y="{pb_y + 24}" font-size="13.5" font-weight="700" fill="#0F172A">'
        f'B. Pan-ORF Conservation &amp; Pairwise Similarity</text>'
    )

    # Stacked conservation bar
    tot_cl = max(1, comp.summary["total_clusters"])
    c_core = comp.summary["core_clusters"]
    c_shared = comp.summary["shared_clusters"]
    c_uniq = comp.summary["unique_clusters"]
    bar_bx = pb_x + 16
    bar_bw = pb_w - 32
    bar_by = pb_y + 38
    x_p = float(bar_bx)
    for tier_key, cnt in (("core", c_core), ("shared", c_shared), ("unique", c_uniq)):
        if cnt <= 0:
            continue
        w_t = (cnt / tot_cl) * bar_bw
        col = _TIER_COLORS[tier_key][0]
        parts.append(
            f'<rect x="{x_p:.1f}" y="{bar_by}" width="{max(2.0, w_t):.1f}" height="16" fill="{col}">'
            f'<title>{_TIER_COLORS[tier_key][1]}: {cnt} ({cnt / tot_cl * 100:.1f}%)</title></rect>'
        )
        x_p += w_t
    # Tier legend
    tlx = pb_x + 16
    for tier_key, cnt in (("core", c_core), ("shared", c_shared), ("unique", c_uniq)):
        col, tlbl = _TIER_COLORS[tier_key]
        parts.append(f'<rect x="{tlx}" y="{bar_by + 23}" width="9" height="9" rx="2" fill="{col}"/>')
        parts.append(
            f'<text x="{tlx + 13}" y="{bar_by + 31}" font-size="9.5" fill="#334155">'
            f'{_esc(tier_key.title())}: {cnt} ({cnt / tot_cl * 100:.0f}%)</text>'
        )
        tlx += 168

    # Pairwise Jaccard mini-matrix
    mat_y0 = bar_by + 56
    mat_x0 = pb_x + jac_lbl_w
    jac_max_chars = max(24, int((jac_lbl_w - 10) / 5.2))
    parts.append(
        f'<text x="{pb_x + 16}" y="{mat_y0 - 8}" font-size="11" font-weight="600" fill="#334155">'
        f'Pairwise Jaccard Similarity (mean {comp.summary["mean_pairwise_jaccard_pct"]:.1f}%)</text>'
    )
    for i, s1 in enumerate(jac_samples):
        ry = mat_y0 + i * jac_cell
        short_s1 = _trunc(comp.sample_labels[s1], jac_max_chars)
        parts.append(
            f'<text x="{mat_x0 - 6}" y="{ry + jac_cell * 0.7:.1f}" font-size="9"'
            f'{_italic_attr(comp, s1)} fill="#334155" '
            f'text-anchor="end">{_esc(short_s1)}</text>'
        )
        for j, s2 in enumerate(jac_samples):
            cx = mat_x0 + j * jac_cell
            jv = comp.jaccard_matrix[s1][s2]
            sh = comp.shared_cluster_matrix[s1][s2]
            fill = "#E2E8F0" if i == j else _jaccard_color(jv)
            txt_col = "#FFFFFF" if (i != j and jv > 0.45) else "#1E293B"
            parts.append(
                f'<rect x="{cx}" y="{ry}" width="{jac_cell - 1}" height="{jac_cell - 1}" rx="2" fill="{fill}">'
                f'<title>{_esc(comp.sample_labels[s1])} vs {_esc(comp.sample_labels[s2])}: '
                f'Jaccard={jv * 100:.1f}% ({sh} shared clusters)</title></rect>'
            )
            if jac_cell >= 20:
                val_txt = "—" if i == j else f"{jv * 100:.0f}"
                parts.append(
                    f'<text x="{cx + (jac_cell - 1) / 2:.1f}" y="{ry + jac_cell * 0.68:.1f}" '
                    f'font-size="8.2" font-weight="600" fill="{txt_col}" text-anchor="middle">{val_txt}</text>'
                )

    # ------------------------------------------------------------------
    # PANEL C: Top Conserved Hidden ORF Clusters Matrix (Clusters x Samples)
    # ------------------------------------------------------------------
    pc_x, pc_y, pc_w, pc_h = 20, panel_c_y, W - 40, panel_c_h
    parts.append(
        f'<rect x="{pc_x}" y="{pc_y}" width="{pc_w}" height="{pc_h}" rx="10" '
        f'fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{pc_x + 16}" y="{pc_y + 24}" font-size="13.5" font-weight="700" fill="#0F172A">'
        f'C. Top Conserved Hidden ORF Clusters Across Samples (Amino-Acid Identity %)</text>'
    )
    parts.append(
        f'<text x="{pc_x + pc_w - 16}" y="{pc_y + 24}" font-size="10.5" fill="#64748B" text-anchor="end">'
        f'Cells show % aa identity to cluster representative · Grey = absent</text>'
    )

    if not top_clusters:
        parts.append(
            f'<text x="{pc_x + 24}" y="{pc_y + 64}" font-size="12" fill="#64748B">'
            f'No hidden ORF clusters detected across samples.</text>'
        )
    else:
        row_lbl_w = 360
        grid_x0 = pc_x + row_lbl_w + 8
        grid_w = pc_w - row_lbl_w - 92
        col_w = grid_w / max(1, n_s)
        grid_y0 = pc_y + c_hdr_h

        # Angled column sample headers
        for j, sid in enumerate(samples_shown):
            cx = grid_x0 + j * col_w + col_w / 2.0
            slbl = _trunc(comp.sample_labels[sid], 34)
            parts.append(
                f'<text x="{cx:.1f}" y="{grid_y0 - 6}" font-size="9.2" font-weight="600"'
                f'{_italic_attr(comp, sid)} fill="#1E293B" '
                f'transform="rotate(-28 {cx:.1f},{grid_y0 - 6})">{_esc(slbl)}</text>'
            )

        for i, clust in enumerate(top_clusters):
            ry = grid_y0 + i * row_h_c
            tcol = _TIER_COLORS.get(clust.conservation_tier, ("#64748B", ""))[0]
            # Tier badge
            parts.append(
                f'<rect x="{pc_x + 14}" y="{ry + 4}" width="42" height="{row_h_c - 8}" rx="3" fill="{tcol}"/>'
            )
            parts.append(
                f'<text x="{pc_x + 35}" y="{ry + row_h_c * 0.68:.1f}" font-size="8.5" font-weight="700" '
                f'fill="#FFFFFF" text-anchor="middle">{clust.sample_count}/{clust.total_samples}</text>'
            )
            mdp_tag = f" ★{clust.known_mdp_match.split(' (')[0]}" if clust.known_mdp_match else ""
            clabel = f"{clust.cluster_id} · {clust.canonical_host_gene} · {clust.mean_aa_length:.0f}aa{mdp_tag}"
            parts.append(
                f'<text x="{pc_x + 64}" y="{ry + row_h_c * 0.68:.1f}" font-size="10" font-weight="600" '
                f'fill="#0F172A">{_esc(_trunc(clabel, 44))}</text>'
            )

            for j, sid in enumerate(samples_shown):
                cx = grid_x0 + j * col_w
                mem = clust.members.get(sid)
                if mem is None:
                    parts.append(
                        f'<rect x="{cx + 1:.1f}" y="{ry + 2}" width="{max(2.0, col_w - 2):.1f}" '
                        f'height="{row_h_c - 4}" rx="3" fill="#E2E8F0" fill-opacity="0.55"/>'
                    )
                else:
                    cfill = _identity_color(mem.identity_to_rep, comp.identity_threshold)
                    tfill = "#FFFFFF" if mem.identity_to_rep >= (comp.identity_threshold + 100.0) / 2.0 else "#831843"
                    parts.append(
                        f'<rect x="{cx + 1:.1f}" y="{ry + 2}" width="{max(2.0, col_w - 2):.1f}" '
                        f'height="{row_h_c - 4}" rx="3" fill="{cfill}">'
                        f'<title>{_esc(clust.cluster_id)} in {_esc(mem.sample_label)}: {mem.orf_id} '
                        f'({mem.aa_length} aa, {mem.identity_to_rep:.0f}% id, {mem.start}..{mem.end}, '
                        f'start={mem.start_codon})</title></rect>'
                    )
                    if col_w >= 26:
                        parts.append(
                            f'<text x="{cx + col_w / 2.0:.1f}" y="{ry + row_h_c * 0.68:.1f}" '
                            f'font-size="8.6" font-weight="700" fill="{tfill}" text-anchor="middle">'
                            f'{mem.identity_to_rep:.0f}%</text>'
                        )

            # Right-side mean MDP score
            parts.append(
                f'<text x="{grid_x0 + grid_w + 10:.1f}" y="{ry + row_h_c * 0.68:.1f}" font-size="9.5" '
                f'fill="#475569">score {clust.mean_mdp_score:.0f}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


# Genes tried, in this order, as the common start of every track. A mitogenome can be deposited
# starting anywhere on the circle, so without this the same gene sits at a different percentage in
# each sample and the tracks cannot be read against one another.
_SYNTENY_ANCHORS = ("COX1", "CYTB", "ND1", "RNR1", "RNR2", "ND5", "ND4")


def synteny_anchor(comp: ComparativeAnalysisResult, sample_ids: List[str]) -> Tuple[str, Dict[str, int]]:
    """The gene used as 0% of every track, and where it starts in each sample.

    The first gene of `_SYNTENY_ANCHORS` annotated exactly once in every sample wins. Returns
    `("", {})` when no such gene exists; the tracks are then drawn as deposited."""
    for name in _SYNTENY_ANCHORS:
        starts: Dict[str, int] = {}
        for sid in sample_ids:
            found = [f for f in comp.samples[sid].genome.features if f.name == name]
            if len(found) != 1:
                break
            starts[sid] = found[0].start
        else:
            if starts:
                return name, starts
    return "", {}


def _rotated_pct(pos_bp: float, genome_len: int, offset_bp: int) -> float:
    """Position as a percentage of the genome, counted from `offset_bp` around the circle."""
    return ((pos_bp - offset_bp) % max(1, genome_len)) / max(1, genome_len) * 100.0


def _rotated_segments(s_bp: int, e_bp: int, genome_len: int, offset_bp: int) -> List[Tuple[float, float]]:
    """A feature's stretch in rotated percentages: two pieces when it crosses the new start."""
    span = (e_bp - s_bp) % genome_len + 1
    a = _rotated_pct(s_bp, genome_len, offset_bp)
    b = a + span / genome_len * 100.0
    if b <= 100.0:
        return [(a, b)]
    return [(a, 100.0), (0.0, b - 100.0)]


def render_comparative_synteny_svg(
    comp: ComparativeAnalysisResult,
    *,
    width: int = 1260,
    max_samples: int = 24,
    max_linked_clusters: int = 12,
) -> str:
    """Render a normalized 0%–100% comparative mitogenome synteny & conserved ORF track map."""
    W = width
    samples_shown = comp.sample_order[:max_samples]
    n_s = len(samples_shown)

    header_h = 72
    top_pad = 38
    track_h = 48

    max_syn_lbl = max((len(comp.sample_labels[s]) for s in samples_shown), default=14)
    left_w = min(295, max(215, int(max_syn_lbl * 6.3) + 28))
    syn_max_chars = max(34, int((left_w - 20) / 6.0))
    right_pad = 30
    track_x0 = left_w
    track_w = W - left_w - right_pad

    # Select top Core/Shared clusters to highlight with distinct colors and connecting lines
    linked = [c for c in comp.clusters if c.sample_count >= 2][:max_linked_clusters]
    cluster_color_map = {
        c.cluster_id: _CLUSTER_PALETTE[i % len(_CLUSTER_PALETTE)]
        for i, c in enumerate(linked)
    }

    # Every track starts at the same gene, when there is one annotated in all of them
    anchor_name, anchor_starts = synteny_anchor(comp, samples_shown)
    offsets = {sid: (anchor_starts.get(sid, 1) - 1) if anchor_name else 0 for sid in samples_shown}

    # The legend takes as many rows as its labels need, and the figure is made tall enough for them
    _gene_labels_est = [CANONICAL_COLORS[k][1].split(" (")[0]
                        for k in ("complex_i", "complex_iii", "complex_iv", "complex_v", "rrna", "dloop")]
    _marker_labels_est = ["Top linked conserved ORF (above = + strand, below = - strand)",
                          "Curated MDP match"]
    _, _row1 = _legend_layout(_gene_labels_est + _marker_labels_est, 24.0, 0.0, W - 24.0)
    _tags_est = [f"{c.cluster_id} ({c.canonical_host_gene}, {c.sample_count}/{c.total_samples})"
                 for c in linked]
    _row2 = _legend_layout(_tags_est, 118.0, 0.0, W - 24.0, char_w=4.9, swatch=12.0)[1] if _tags_est else 0
    bottom_h = 42 + _row1 * 16 + (_row2 * 16 + 8 if _tags_est else 0)
    H = header_h + top_pad + max(1, n_s) * track_h + bottom_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="smaug-comp-synteny-svg" '
        f'viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="background:#FFFFFF;font-family:\'DejaVu Sans\',\'Liberation Sans\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        f'<rect x="0" y="0" width="{W}" height="{header_h}" fill="#0F172A"/>',
        f'<rect x="0" y="{header_h - 3}" width="{W}" height="3" fill="#2563EB"/>',
        f'<text x="24" y="32" font-size="19" font-weight="700" fill="#FFFFFF">'
        f'Comparative Mitogenome Synteny &amp; Conserved Hidden ORFs</text>',
        f'<text x="24" y="53" font-size="11.5" fill="#CBD5E1">'
        f'Normalized genomic position (0%–100%) across {n_s} samples'
        + (f', every track starting at {_esc(anchor_name)}'
           if anchor_name else ', each track as deposited (no gene annotated in every sample)')
        + f' · Ribbons link top {len(linked)} conserved hidden ORF clusters across genomes</text>',
    ]
    if len(comp.sample_order) > n_s:
        parts.append(
            f'<text x="{W - 24}" y="53" font-size="10.5" fill="#FCA5A5" text-anchor="end">'
            f'Showing {n_s} of {len(comp.sample_order)} samples</text>'
        )

    # Normalized percentage axis ticks (0%, 10%, ..., 100%)
    axis_y = header_h + 22
    for pct in range(0, 101, 10):
        tx = track_x0 + (pct / 100.0) * track_w
        parts.append(
            f'<line x1="{tx:.1f}" y1="{axis_y + 4}" x2="{tx:.1f}" y2="{H - bottom_h}" '
            f'stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{tx:.1f}" y="{axis_y}" font-size="9.5" fill="#64748B" text-anchor="middle">{pct}%</text>'
        )

    # Compute y-center for each sample track
    sample_y: Dict[str, float] = {
        sid: header_h + top_pad + i * track_h + track_h * 0.52
        for i, sid in enumerate(samples_shown)
    }

    # Draw synteny connecting ribbons behind the genome bars for top conserved clusters
    for clust in linked:
        col = cluster_color_map[clust.cluster_id]
        pts: List[Tuple[float, float]] = []
        for sid in samples_shown:
            mem = clust.members.get(sid)
            if mem is not None:
                glen_s = max(1, comp.samples[sid].genome.length)
                pct = _rotated_pct(mem.rel_pos_pct / 100.0 * glen_s, glen_s, offsets[sid])
                px = track_x0 + (pct / 100.0) * track_w
                pts.append((px, sample_y[sid]))
        if len(pts) >= 2:
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                mid_y = 0.5 * (y1 + y2)
                parts.append(
                    f'<path d="M {x1:.1f} {y1:.1f} C {x1:.1f} {mid_y:.1f}, {x2:.1f} {mid_y:.1f}, {x2:.1f} {y2:.1f}" '
                    f'fill="none" stroke="{col}" stroke-width="2.0" stroke-opacity="0.38">'
                    f'<title>{_esc(clust.cluster_id)} ({_esc(clust.canonical_host_gene)}, '
                    f'{clust.sample_count}/{clust.total_samples} samples, {clust.mean_aa_length:.0f} aa)</title></path>'
                )

    # Draw each sample's genome backbone, canonical features, and conserved ORF markers
    for idx_s, sid in enumerate(samples_shown):
        res = comp.samples[sid]
        genome = res.genome
        glen = max(1, genome.length)
        yc = sample_y[sid]

        # Sample label on left
        parts.append(
            f'<text x="{left_w - 12}" y="{yc - 2:.1f}" font-size="10.5" font-weight="700"'
            f'{_italic_attr(comp, sid)} fill="#0F172A" text-anchor="end">'
            f'{_esc(_trunc(comp.sample_labels[sid], syn_max_chars))}</text>'
        )
        parts.append(
            f'<text x="{left_w - 12}" y="{yc + 11:.1f}" font-size="9" fill="#64748B" text-anchor="end">'
            f'{glen:,} bp · {len(res.orfs)} ORFs</text>'
        )

        # Genome backbone bar
        parts.append(
            f'<rect x="{track_x0}" y="{yc - 7:.1f}" width="{track_w}" height="14" rx="4" '
            f'fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.8"/>'
        )

        # Canonical genes as translucent ribbons
        for feat in genome.features:
            if feat.feature_type == "tRNA":
                continue
            fcls = classify_canonical_gene(feat)
            fcol = CANONICAL_COLORS.get(fcls, ("#64748B", ""))[0]
            for pct0, pct1 in _rotated_segments(feat.start, feat.end, glen, offsets[sid]):
                fx0 = track_x0 + (pct0 / 100.0) * track_w
                fw = max(1.5, ((pct1 - pct0) / 100.0) * track_w)
                parts.append(
                    f'<rect x="{fx0:.1f}" y="{yc - 6:.1f}" width="{fw:.1f}" height="12" rx="2" '
                    f'fill="{fcol}" fill-opacity="0.28" stroke="{fcol}" stroke-opacity="0.45" stroke-width="0.5">'
                    f'<title>{_esc(feat.name)} ({feat.feature_type}, {feat.start}..{feat.end})</title></rect>'
                )
                # Label major genes on first sample track if wide enough
                if idx_s == 0 and fw >= 26:
                    parts.append(
                        f'<text x="{fx0 + fw / 2:.1f}" y="{yc - 10:.1f}" font-size="8.2" font-weight="600" '
                        f'fill="#334155" text-anchor="middle">{_esc(_trunc(feat.name, 8))}</text>'
                    )

        # Plot other conserved clusters as subtle dots
        for clust in comp.clusters:
            if clust.sample_count < 2 or clust.cluster_id in cluster_color_map:
                continue
            mem = clust.members.get(sid)
            if mem is None:
                continue
            mx = track_x0 + (_rotated_pct(mem.rel_pos_pct / 100.0 * glen, glen, offsets[sid])
                             / 100.0) * track_w
            my = yc - 10.5 if mem.strand == 1 else yc + 10.5
            dot_col = "#DB2777" if clust.conservation_tier == "core" else "#6366F1"
            parts.append(
                f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="2.2" fill="{dot_col}" fill-opacity="0.55">'
                f'<title>{_esc(clust.cluster_id)} ({clust.conservation_tier}): {mem.orf_id} '
                f'in {_esc(clust.canonical_host_gene)} ({mem.aa_length} aa)</title></circle>'
            )

        # Plot top linked conserved clusters as prominent colored markers
        for clust in linked:
            mem = clust.members.get(sid)
            if mem is None:
                continue
            col = cluster_color_map[clust.cluster_id]
            mx = track_x0 + (_rotated_pct(mem.rel_pos_pct / 100.0 * glen, glen, offsets[sid])
                             / 100.0) * track_w
            my = yc - 10.5 if mem.strand == 1 else yc + 10.5
            if clust.known_mdp_match:
                parts.append(
                    f'<polygon points="{mx:.1f},{my - 5.5:.1f} {mx + 5:.1f},{my:.1f} '
                    f'{mx:.1f},{my + 5.5:.1f} {mx - 5:.1f},{my:.1f}" '
                    f'fill="#F59E0B" stroke="#FFFFFF" stroke-width="1.2">'
                    f'<title>★ {_esc(clust.known_mdp_match)} · {_esc(clust.cluster_id)} ({mem.orf_id}, '
                    f'{mem.aa_length} aa, {mem.identity_to_rep:.0f}% id)</title></polygon>'
                )
            else:
                parts.append(
                    f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="4.6" fill="{col}" stroke="#FFFFFF" stroke-width="1.2">'
                    f'<title>{_esc(clust.cluster_id)} [{clust.conservation_tier} {clust.sample_count}/{clust.total_samples}] · '
                    f'{_esc(clust.canonical_host_gene)} · {mem.orf_id} ({mem.aa_length} aa, '
                    f'{mem.identity_to_rep:.0f}% id)</title></circle>'
                )

    # Bottom Legend
    leg_y = H - bottom_h + 18
    parts.append(f'<line x1="24" y1="{leg_y - 10}" x2="{W - 24}" y2="{leg_y - 10}" stroke="#E2E8F0" stroke-width="1"/>')
    gene_keys = ("complex_i", "complex_iii", "complex_iv", "complex_v", "rrna", "dloop")
    gene_labels = [CANONICAL_COLORS[k][1].split(" (")[0] for k in gene_keys]
    marker_labels = ["Top linked conserved ORF (above = + strand, below = - strand)",
                     "Curated MDP match"]
    spots, _rows = _legend_layout(gene_labels + marker_labels, 24.0, float(leg_y), W - 24.0)
    for key, label, (lx, ly) in zip(gene_keys, gene_labels, spots):
        col = CANONICAL_COLORS[key][0]
        parts.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="12" height="10" rx="2" fill="{col}" '
                     f'fill-opacity="0.4" stroke="{col}"/>')
        parts.append(f'<text x="{lx + 17:.1f}" y="{ly + 9:.1f}" font-size="9.5" fill="#334155">{_esc(label)}</text>')
    lx, ly = spots[len(gene_keys)]
    parts.append(f'<circle cx="{lx + 6:.1f}" cy="{ly + 5:.1f}" r="4.5" fill="#DB2777" stroke="#FFFFFF" stroke-width="1"/>')
    parts.append(f'<text x="{lx + 16:.1f}" y="{ly + 9:.1f}" font-size="9.5" fill="#334155">'
                 f'{_esc(marker_labels[0])}</text>')
    lx, ly = spots[len(gene_keys) + 1]
    parts.append(
        f'<polygon points="{lx + 5:.1f},{ly:.1f} {lx + 10:.1f},{ly + 5:.1f} {lx + 5:.1f},{ly + 10:.1f} '
        f'{lx:.1f},{ly + 5:.1f}" fill="#F59E0B" stroke="#FFFFFF" stroke-width="1"/>'
    )
    parts.append(f'<text x="{lx + 16:.1f}" y="{ly + 9:.1f}" font-size="9.5" fill="#334155">'
                 f'{_esc(marker_labels[1])}</text>')

    # Second legend row: top linked cluster IDs, each with the room its own name needs
    if linked:
        ly2 = max(y for _x, y in spots) + 24.0
        parts.append(f'<text x="24" y="{ly2 + 8:.1f}" font-size="9.2" font-weight="700" fill="#475569">'
                     f'Linked clusters:</text>')
        tags = [f"{c.cluster_id} ({c.canonical_host_gene}, {c.sample_count}/{c.total_samples})"
                for c in linked]
        spots2, _rows2 = _legend_layout(tags, 118.0, ly2, W - 24.0, char_w=4.9, swatch=12.0)
        for clust, tag, (lx2, ly_t) in zip(linked, tags, spots2):
            col = cluster_color_map[clust.cluster_id]
            parts.append(f'<circle cx="{lx2 + 4:.1f}" cy="{ly_t + 5:.1f}" r="4" fill="{col}"/>')
            parts.append(f'<text x="{lx2 + 12:.1f}" y="{ly_t + 8:.1f}" font-size="8.8" fill="#334155">'
                         f'{_esc(tag)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_comparative_html_report(
    comp: ComparativeAnalysisResult,
    *,
    overview_svg: Optional[str] = None,
    synteny_svg: Optional[str] = None,
) -> str:
    """Build a self-contained interactive HTML report for multi-sample comparative SMAUG results."""
    ov_svg = overview_svg or render_comparative_overview_svg(comp)
    syn_svg = synteny_svg or render_comparative_synteny_svg(comp)
    stem = _safe_stem(f"smaug_comparative_{comp.summary['total_samples']}_samples")

    sample_rows = []
    for m in comp.sample_metrics:
        lbl_html = (
            f"<strong><em>{_esc(m.display_label)}</em></strong>"
            if _is_species_sample(comp, m.sample_id)
            else f"<strong>{_esc(m.display_label)}</strong>"
        )
        sample_rows.append(
            f"<tr>"
            f"<td>{lbl_html}</td>"
            f"<td>{m.genome_length:,}</td>"
            f"<td>{m.gc_content:.1f}%</td>"
            f"<td>{m.canonical_features}</td>"
            f"<td><strong>{m.total_orfs}</strong></td>"
            f"<td>{m.orf_density_per_kb:.1f}</td>"
            f"<td>{m.inside_gene_orfs} / {m.intergenic_orfs}</td>"
            f"<td>{m.core_clusters} / {m.shared_clusters} / {m.unique_clusters}</td>"
            f"<td>{m.mean_aa_length:.1f} aa</td>"
            f"<td>{m.known_mdp_matches}</td>"
            f"</tr>"
        )

    # Compact cluster JSON for client-side filtering (cap to 1500 rows for snappy browser render)
    clusters_payload = [
        {
            "cluster_id": c.cluster_id,
            "tier": c.conservation_tier,
            "sample_count": c.sample_count,
            "total_samples": c.total_samples,
            "conservation_pct": c.conservation_pct,
            "host": c.canonical_host_gene,
            "context": c.genomic_context,
            "strand_rel": c.strand_relation,
            "mean_aa": c.mean_aa_length,
            "mean_id": c.mean_identity_pct,
            "score": c.mean_mdp_score,
            "mdp": c.known_mdp_match or "",
            "seq": c.representative_aa,
            "samples": [comp.sample_labels[sid] for sid in comp.sample_order if sid in c.members],
        }
        for c in comp.clusters[:1500]
    ]
    clusters_json = (
        json.dumps(clusters_payload, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("<!--", "<\\u0021--")
    )

    host_options = "\n".join(
        f'<option value="{_esc(h)}">{_esc(h)}</option>' for h in comp.host_gene_order
    )

    warnings_html = ""
    if comp.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in comp.warnings[:20])
        warnings_html = f'<div class="alert-warn"><strong>Analysis Notes:</strong><ul>{items}</ul></div>'

    s = comp.summary
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SMAUG Comparative Report — {s['total_samples']} Mitochondrial Genomes</title>
<style>
  :root {{
    --bg:#F8FAFC; --card:#FFFFFF; --border:#E2E8F0; --text:#0F172A; --muted:#64748B;
    --accent:#DB2777; --accent2:#2563EB; --ok:#059669;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--text); font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; line-height:1.5; }}
  header {{ background:linear-gradient(135deg,#0F172A 0%,#1E293B 60%,#312E81 100%); color:#FFF; padding:26px 36px; border-bottom:4px solid var(--accent); }}
  header h1 {{ margin:0 0 6px; font-size:25px; }}
  header .sub {{ color:#CBD5E1; font-size:13px; }}
  .container {{ max-width:1340px; margin:0 auto; padding:24px 28px 60px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:14px; margin-bottom:22px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:15px 18px; }}
  .kpi .lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:var(--muted); font-weight:700; }}
  .kpi .val {{ font-size:24px; font-weight:800; margin-top:4px; }}
  .kpi .hint {{ font-size:11.5px; color:var(--muted); margin-top:2px; }}
  .kpi.accent .val {{ color:var(--accent); }}
  .kpi.ok .val {{ color:var(--ok); }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:20px; }}
  .card-head {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:14px; }}
  .card h2 {{ margin:0; font-size:17px; }}
  .btn-row {{ display:flex; gap:8px; }}
  button {{ border:none; border-radius:7px; padding:7px 13px; font-size:12px; font-weight:600; cursor:pointer; }}
  button.primary {{ background:var(--accent2); color:#FFF; }}
  button.secondary {{ background:#E2E8F0; color:var(--text); }}
  .svg-wrap {{ overflow-x:auto; border:1px solid var(--border); border-radius:8px; padding:8px; background:#FFF; }}
  .svg-wrap svg {{ max-width:100%; height:auto; display:block; margin:0 auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }}
  th {{ background:#F1F5F9; font-weight:700; color:#334155; position:sticky; top:0; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:12px; }}
  .controls select, .controls input {{ padding:7px 10px; border:1px solid var(--border); border-radius:7px; font-size:12.5px; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:99px; font-size:11px; font-weight:700; color:#FFF; }}
  .badge.core {{ background:#DB2777; }}
  .badge.shared {{ background:#4F46E5; }}
  .badge.unique {{ background:#94A3B8; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:11.5px; }}
  .alert-warn {{ background:#FEF3C7; border:1px solid #F59E0B; color:#92400E; padding:12px 16px; border-radius:10px; margin-bottom:18px; font-size:12.5px; }}
</style>
</head>
<body>
<header>
  <h1>🐉 SMAUG — Comparative Multi-Sample Mitochondrial ORF Report</h1>
  <div class="sub">{s['total_samples']} mitochondrial genomes · Preset: {_esc(comp.config.preset)} ({comp.config.min_aa}–{comp.config.max_aa} aa) · Sequence identity ≥ {comp.identity_threshold:.0f}% · Generated {_esc(comp.generated_at)}</div>
</header>
<div class="container">
  {warnings_html}
  <div class="kpi-grid">
    <div class="kpi"><div class="lbl">Samples Analyzed</div><div class="val">{s['total_samples']}</div><div class="hint">{s['total_orfs_across_samples']:,} total ORFs</div></div>
    <div class="kpi"><div class="lbl">Mean ORFs / Sample</div><div class="val">{s['mean_orfs_per_sample']:.1f}</div><div class="hint">{s['mean_orf_density_per_kb']:.1f} ORFs/kb</div></div>
    <div class="kpi accent"><div class="lbl">Core ORF Clusters</div><div class="val">{s['core_clusters']}</div><div class="hint">present in 100% of samples</div></div>
    <div class="kpi ok"><div class="lbl">Conserved Clusters</div><div class="val">{s['conserved_clusters']}</div><div class="hint">{s['shared_clusters']} shared (≥2 samples)</div></div>
    <div class="kpi"><div class="lbl">Mean Pairwise Jaccard</div><div class="val">{s['mean_pairwise_jaccard_pct']:.1f}%</div><div class="hint">repertoire similarity</div></div>
    <div class="kpi"><div class="lbl">Top Hotspot Gene</div><div class="val" style="font-size:19px;">{_esc(s['top_hotspot_host_gene'])}</div><div class="hint">{s['total_known_mdp_matches']} curated MDP hits</div></div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Comparative Overview (Context Composition, Similarity &amp; Top Conserved Clusters)</h2>
      <div class="btn-row">
        <button class="secondary" onclick="downloadSvg('smaug-comp-overview-svg','{_esc(stem)}_overview.svg')">Download SVG</button>
        <button class="primary" onclick="downloadPng('smaug-comp-overview-svg','{_esc(stem)}_overview_300dpi.png',3)">Download PNG (300 DPI)</button>
      </div>
    </div>
    <div class="svg-wrap">{ov_svg}</div>
  </div>

  <div class="card">
    <div class="card-head">
      <h2>Comparative Mitogenome Synteny &amp; Conserved ORF Tracks</h2>
      <div class="btn-row">
        <button class="secondary" onclick="downloadSvg('smaug-comp-synteny-svg','{_esc(stem)}_synteny.svg')">Download SVG</button>
        <button class="primary" onclick="downloadPng('smaug-comp-synteny-svg','{_esc(stem)}_synteny_300dpi.png',3)">Download PNG (300 DPI)</button>
      </div>
    </div>
    <div class="svg-wrap">{syn_svg}</div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Per-Sample Comparative Summary</h2></div>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr>
          <th>Sample</th><th>Length (bp)</th><th>GC %</th><th>Genes</th><th>Hidden ORFs</th>
          <th>ORFs/kb</th><th>In-Gene / Intergenic</th><th>Core / Shared / Unique</th><th>Mean Length</th><th>Curated MDPs</th>
        </tr></thead>
        <tbody>{''.join(sample_rows)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="card-head"><h2>Conserved &amp; Sample-Specific Hidden ORF Clusters</h2></div>
    <div class="controls">
      <select id="f-tier">
        <option value="conserved">Core + Shared (≥2 samples)</option>
        <option value="core">Core only (100%)</option>
        <option value="shared">Shared only</option>
        <option value="all">All clusters (top 1500)</option>
      </select>
      <select id="f-host">
        <option value="all">All Host Genes</option>
        {host_options}
      </select>
      <input id="f-search" type="text" placeholder="Search cluster ID, host gene, MDP, peptide..." style="min-width:260px;"/>
      <span id="f-count" style="align-self:center;color:var(--muted);font-size:12.5px;"></span>
    </div>
    <div style="overflow-x:auto;max-height:540px;">
      <table>
        <thead><tr>
          <th>Cluster</th><th>Tier</th><th>Samples</th><th>Host Gene</th><th>Context</th>
          <th>Mean aa</th><th>Mean ID%</th><th>Score</th><th>MDP Match</th><th>Representative Peptide</th>
        </tr></thead>
        <tbody id="cluster-body"></tbody>
      </table>
    </div>
  </div>
</div>
<script>
const CLUSTERS = {clusters_json};
function esc(s) {{ return String(s).replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m])); }}
function renderTable() {{
  const tier = document.getElementById('f-tier').value;
  const host = document.getElementById('f-host').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();
  const rows = CLUSTERS.filter(c => {{
    if (tier === 'conserved' && c.sample_count < 2) return false;
    if (tier === 'core' && c.tier !== 'core') return false;
    if (tier === 'shared' && c.tier !== 'shared') return false;
    if (host !== 'all' && c.host !== host) return false;
    if (q && !(c.cluster_id.toLowerCase().includes(q) || c.host.toLowerCase().includes(q) || c.seq.toLowerCase().includes(q) || c.mdp.toLowerCase().includes(q))) return false;
    return true;
  }});
  document.getElementById('f-count').textContent = rows.length + ' clusters shown';
  const body = document.getElementById('cluster-body');
  body.innerHTML = rows.slice(0, 400).map(c =>
    `<tr>
      <td><strong>${{esc(c.cluster_id)}}</strong></td>
      <td><span class="badge ${{esc(c.tier)}}">${{esc(c.tier)}}</span></td>
      <td title="${{esc(c.samples.join(', '))}}">${{c.sample_count}}/${{c.total_samples}} (${{c.conservation_pct}}%)</td>
      <td>${{esc(c.host)}}</td>
      <td>${{esc(c.context)}}</td>
      <td>${{c.mean_aa}}</td>
      <td>${{c.mean_id}}%</td>
      <td>${{c.score}}</td>
      <td>${{esc(c.mdp)}}</td>
      <td class="mono">${{esc(c.seq.length > 42 ? c.seq.slice(0,42)+'…' : c.seq)}}</td>
    </tr>`
  ).join('');
}}
['f-tier','f-host','f-search'].forEach(id => document.getElementById(id).addEventListener('input', renderTable));
renderTable();

function downloadSvg(svgId, filename) {{
  const el = document.getElementById(svgId);
  if (!el) return;
  const blob = new Blob([new XMLSerializer().serializeToString(el)], {{type:'image/svg+xml;charset=utf-8'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = filename; a.click();
}}
function downloadPng(svgId, filename, scale) {{
  const el = document.getElementById(svgId);
  if (!el) return;
  const vb = el.viewBox.baseVal;
  const w = vb.width || el.clientWidth || 1260, h = vb.height || el.clientHeight || 800;
  const svgStr = new XMLSerializer().serializeToString(el);
  const img = new Image();
  img.onload = () => {{
    const cv = document.createElement('canvas'); cv.width = w * scale; cv.height = h * scale;
    const ctx = cv.getContext('2d'); ctx.fillStyle = '#FFFFFF'; ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
    const a = document.createElement('a'); a.href = cv.toDataURL('image/png'); a.download = filename; a.click();
  }};
  img.src = 'data:image/svg+xml;base64,' + btoa(unescape(encodeURIComponent(svgStr)));
}}
</script>
</body>
</html>"""
