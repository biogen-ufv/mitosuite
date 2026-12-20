"""Publication-grade pure-Python SVG visualizers & high-DPI PNG exporter for SMAUG.

Produces two complementary vector diagrams (zero external dependencies for SVG):
  1. Circular Mitochondrial Genome Map (`render_circular_svg`):
     - Canonical + and - strand gene arcs with directional arrows
     - GC-content sliding-window inner ring
     - Dedicated Hidden ORF tracks (+ / -) color-coded by host-gene localization
     - Radial connector ticks linking hidden ORFs to their host genes
     - Badges for curated MDP matches and NCBI BLAST hits
     - Smart angular collision-avoided outer labels and publication legend

  2. Host-Gene Architecture Zoom Map (`render_host_genes_svg`):
     - Genome-wide linear overview strip
     - Per-host-gene zoomed panels showing each canonical gene and every hidden ORF
       nested/overlapping inside it, with exact relative coordinates, strand arrows,
       reading-frame shift, length (aa), start codon, and BLAST/MDP annotations
"""

from __future__ import annotations

import base64
import html
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .context import summarize_by_host_gene
from .models import AnalysisResult, GeneFeature, HiddenORF
from .parsers import clean_species_name, format_genome_header_label, is_organism_derived_id

# Cohesive publication-grade color palettes
CANONICAL_COLORS: Dict[str, Tuple[str, str]] = {
    "complex_i": ("#2563EB", "Complex I (ND1–ND6, ND4L)"),
    "complex_iii": ("#D97706", "Complex III (CYTB)"),
    "complex_iv": ("#059669", "Complex IV (COX1–COX3)"),
    "complex_v": ("#7C3AED", "Complex V (ATP6, ATP8)"),
    "rrna": ("#E11D48", "rRNA (12S / 16S)"),
    "trna": ("#0891B2", "tRNA genes"),
    "dloop": ("#64748B", "D-loop / Control Region"),
    "other": ("#475569", "Other canonical feature"),
}

GC_PROFILE_COLOR = "#0284C7"
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _palette(colors: Optional[Dict[str, str]]) -> Dict[str, str]:
    """Canonical gene colours (+ "gc"), overridden by valid #RRGGBB values only (they go into SVG attributes)."""
    pal = {k: v[0] for k, v in CANONICAL_COLORS.items()}
    pal["gc"] = GC_PROFILE_COLOR
    for k, v in (colors or {}).items():
        if k in pal and isinstance(v, str) and _HEX_COLOR_RE.match(v):
            pal[k] = v
    return pal


CONTEXT_COLORS: Dict[str, Tuple[str, str]] = {
    "contained_in_rrna": ("#DB2777", "Hidden ORF inside rRNA"),
    "contained_cds_alt_frame": ("#EA580C", "Hidden ORF inside CDS (alt-frame)"),
    "contained_cds_antisense": ("#4F46E5", "Hidden ORF inside CDS (antisense)"),
    "contained_in_dloop": ("#0D9488", "Hidden ORF inside D-loop"),
    "contained_in_trna": ("#0284C7", "Hidden ORF inside tRNA"),
    "spanning_genes": ("#CA8A04", "Hidden ORF spanning genes"),
    "partial_overlap": ("#B45309", "Hidden ORF partial overlap"),
    "contained_in_other": ("#6366F1", "Hidden ORF inside other feature"),
    "intergenic": ("#334155", "Intergenic hidden ORF"),
}


def classify_canonical_gene(feat: GeneFeature) -> str:
    ft = feat.feature_type.lower()
    name = (feat.name + " " + feat.product).upper()
    if ft == "rrna":
        return "rrna"
    if ft == "trna":
        return "trna"
    if ft in ("d-loop", "rep_origin") or "D-LOOP" in name or "CONTROL REGION" in name:
        return "dloop"
    if ft == "cds":
        if any(k in name for k in ("COX", "CO1", "CO2", "CO3", "COI", "CYTOCHROME C OXIDASE")):
            return "complex_iv"
        if any(k in name for k in ("CYTB", "COB", "CYTOCHROME B")):
            return "complex_iii"
        if any(k in name for k in ("ATP6", "ATP8", "ATP SYNTHASE")):
            return "complex_v"
        if any(k in name for k in ("ND1", "ND2", "ND3", "ND4", "ND5", "ND6", "NAD", "NADH")):
            return "complex_i"
    return "other"


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _pos_to_angle(pos: float, genome_len: int) -> float:
    """Convert 1-based genomic coordinate to SVG radians (0 bp at 12 o'clock, clockwise)."""
    frac = ((pos - 1.0) % genome_len) / max(1, genome_len)
    return (frac * 2.0 * math.pi) - (math.pi / 2.0)


def _polar(cx: float, cy: float, r: float, angle: float) -> Tuple[float, float]:
    return cx + r * math.cos(angle), cy + r * math.sin(angle)


def _arc_ribbon_path(
    cx: float,
    cy: float,
    r_inner: float,
    r_outer: float,
    start_pos: int,
    end_pos: int,
    genome_len: int,
    strand: int,
    *,
    arrow: bool = True,
    min_sweep_rad: float = 0.014,
) -> str:
    """Create an SVG path for a curved circular ribbon with optional directional arrowhead."""
    if start_pos <= end_pos:
        span_bp = end_pos - start_pos + 1
    else:
        span_bp = (genome_len - start_pos + 1) + end_pos

    a0 = _pos_to_angle(start_pos, genome_len)
    sweep = max(min_sweep_rad, (span_bp / max(1, genome_len)) * 2.0 * math.pi)
    # Cap sweep just below full circle so SVG arc renders cleanly
    sweep = min(sweep, 2.0 * math.pi - 0.005)
    a1 = a0 + sweep
    large_arc = 1 if sweep > math.pi else 0

    r_mid = 0.5 * (r_inner + r_outer)
    tip_rad = min(sweep * 0.28, 0.045) if arrow and sweep > 0.035 else 0.0

    if tip_rad > 0 and strand == 1:
        a_body_end = a1 - tip_rad
        large_body = 1 if (a_body_end - a0) > math.pi else 0
        x0_o, y0_o = _polar(cx, cy, r_outer, a0)
        x1_o, y1_o = _polar(cx, cy, r_outer, a_body_end)
        xt, yt = _polar(cx, cy, r_mid, a1)
        x1_i, y1_i = _polar(cx, cy, r_inner, a_body_end)
        x0_i, y0_i = _polar(cx, cy, r_inner, a0)
        return (
            f"M {x0_o:.2f} {y0_o:.2f} "
            f"A {r_outer:.2f} {r_outer:.2f} 0 {large_body} 1 {x1_o:.2f} {y1_o:.2f} "
            f"L {xt:.2f} {yt:.2f} "
            f"L {x1_i:.2f} {y1_i:.2f} "
            f"A {r_inner:.2f} {r_inner:.2f} 0 {large_body} 0 {x0_i:.2f} {y0_i:.2f} Z"
        )
    if tip_rad > 0 and strand == -1:
        a_body_start = a0 + tip_rad
        large_body = 1 if (a1 - a_body_start) > math.pi else 0
        xt, yt = _polar(cx, cy, r_mid, a0)
        x0_o, y0_o = _polar(cx, cy, r_outer, a_body_start)
        x1_o, y1_o = _polar(cx, cy, r_outer, a1)
        x1_i, y1_i = _polar(cx, cy, r_inner, a1)
        x0_i, y0_i = _polar(cx, cy, r_inner, a_body_start)
        return (
            f"M {xt:.2f} {yt:.2f} "
            f"L {x0_o:.2f} {y0_o:.2f} "
            f"A {r_outer:.2f} {r_outer:.2f} 0 {large_body} 1 {x1_o:.2f} {y1_o:.2f} "
            f"L {x1_i:.2f} {y1_i:.2f} "
            f"A {r_inner:.2f} {r_inner:.2f} 0 {large_body} 0 {x0_i:.2f} {y0_i:.2f} Z"
        )

    x0_o, y0_o = _polar(cx, cy, r_outer, a0)
    x1_o, y1_o = _polar(cx, cy, r_outer, a1)
    x1_i, y1_i = _polar(cx, cy, r_inner, a1)
    x0_i, y0_i = _polar(cx, cy, r_inner, a0)
    return (
        f"M {x0_o:.2f} {y0_o:.2f} "
        f"A {r_outer:.2f} {r_outer:.2f} 0 {large_arc} 1 {x1_o:.2f} {y1_o:.2f} "
        f"L {x1_i:.2f} {y1_i:.2f} "
        f"A {r_inner:.2f} {r_inner:.2f} 0 {large_arc} 0 {x0_i:.2f} {y0_i:.2f} Z"
    )


def _mid_position(start: int, end: int, genome_len: int) -> float:
    if start <= end:
        return 0.5 * (start + end)
    span = (genome_len - start + 1) + end
    return ((start - 1 + span / 2.0) % genome_len) + 1.0


def _angular_diff(a: float, b: float) -> float:
    """Smallest signed angular difference a - b in (-pi, pi]."""
    d = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return d


def _relax_angles_1d(angles: List[float], min_gap_rad: float) -> List[float]:
    """Circularly relax sorted angles so adjacent items maintain >= min_gap_rad."""
    n = len(angles)
    if n <= 1:
        return list(angles)
    out = list(angles)
    max_gap = min(min_gap_rad, (2.0 * math.pi * 0.94) / n)
    for _ in range(60):
        moved = False
        for i in range(n):
            j = (i + 1) % n
            diff = out[j] - out[i]
            if j == 0:
                diff += 2.0 * math.pi
            if diff < max_gap:
                push = 0.5 * (max_gap - diff) + 0.0005
                out[i] -= push
                out[j] += push
                moved = True
        if not moved:
            break
    return out


def _relax_label_angles(
    items: List[Tuple[float, str, str, float]],
    min_gap_rad: float = 0.085,
) -> List[Tuple[float, float, str, str, float]]:
    """De-overlap angular label positions around the circle.

    Input items: (orig_angle, label, color, anchor_r)
    Output: (orig_angle, adjusted_angle, label, color, anchor_r)
    """
    if not items:
        return []
    ordered = sorted(items, key=lambda x: x[0])
    angles = _relax_angles_1d([x[0] for x in ordered], min_gap_rad)
    return [
        (ordered[i][0], angles[i], ordered[i][1], ordered[i][2], ordered[i][3])
        for i in range(len(ordered))
    ]


def _layout_hemisphere_labels(
    items: List[Tuple[float, str, str, float]],
    cx: float,
    cy: float,
    r_ring: float,
    y_min: float,
    y_max: float,
    min_dy: float,
    *,
    is_right: bool,
) -> List[Tuple[float, float, float, str, str, float]]:
    """Lay out outer labels on one hemisphere with guaranteed zero 2D overlap.

    Input items: (orig_angle, label, color, anchor_r)
    Output: (orig_angle, x_anchor, y_anchor, label, color, anchor_r)
    """
    if not items:
        return []

    # Sort top-to-bottom by natural vertical coordinate along the label circle
    with_y = sorted(
        ((cy + r_ring * math.sin(a), a, lbl, col, ar) for a, lbl, col, ar in items),
        key=lambda t: (t[0], t[1] if is_right else -t[1]),
    )
    n = len(with_y)
    dy = min(min_dy, (y_max - y_min) / max(1, n - 1)) if n > 1 else min_dy

    # Pool Adjacent Violators (exact minimum-displacement spacing enforcement)
    blocks: List[List[float]] = []  # [sum_z, count, start_idx]
    for i, (y_nat, *_rest) in enumerate(with_y):
        z = y_nat - i * dy
        blocks.append([z, 1.0, float(i)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            blocks[-1][0] += b2[0]
            blocks[-1][1] += b2[1]

    ys: List[float] = []
    idx = 0
    for s, cnt, _ in blocks:
        mean_z = s / cnt
        for _ in range(int(cnt)):
            ys.append(mean_z + idx * dy)
            idx += 1

    # Clamp strictly into [y_min, y_max] while preserving >= dy separation
    if ys and ys[0] < y_min:
        ys[0] = y_min
        for i in range(1, n):
            if ys[i] < ys[i - 1] + dy:
                ys[i] = ys[i - 1] + dy
    if ys and ys[-1] > y_max:
        ys[-1] = y_max
        for i in range(n - 2, -1, -1):
            if ys[i] > ys[i + 1] - dy:
                ys[i] = ys[i + 1] - dy

    placed: List[Tuple[float, float, float, str, str, float]] = []
    for i, (_, orig_a, lbl, col, ar) in enumerate(with_y):
        y2 = ys[i]
        dy_c = y2 - cy
        if abs(dy_c) < r_ring - 4.0:
            dx = max(16.0, math.sqrt(r_ring * r_ring - dy_c * dy_c))
        else:
            dx = 16.0
        x2 = (cx + dx) if is_right else (cx - dx)
        placed.append((orig_a, x2, y2, lbl, col, ar))
    return placed


def _truncate_label(lbl: str, max_px: float, char_w: float = 6.2) -> str:
    """Trim an overly long label with ellipsis so it never clips or hits the legend."""
    max_chars = max(4, int(max_px / char_w))
    if len(lbl) <= max_chars:
        return lbl
    return lbl[: max_chars - 1].rstrip() + "…"


def _format_kb(bp_zero_based: int) -> str:
    if bp_zero_based == 0:
        return "0 kb"
    kb = bp_zero_based / 1000.0
    if abs(kb - round(kb)) < 1e-6:
        return f"{int(round(kb))} kb"
    return f"{kb:g} kb"


def _compute_gc_ring_path(
    seq: str,
    cx: float,
    cy: float,
    r_base: float,
    r_amp: float,
    bins: int = 180,
    reference: Optional[float] = None,
) -> str:
    """Compute a smooth closed SVG polygon path for sliding-window GC content.

    The base circle (r_base) is `reference` GC (a fraction, e.g. 0.5), or the genome's mean GC when None;
    r_amp is the radial excursion of a ±25 percentage-point deviation.
    """
    n = len(seq)
    if n < 30:
        return ""
    seq_u = seq.upper()
    mean_gc = reference if reference is not None else (seq_u.count("G") + seq_u.count("C")) / n
    win = max(30, n // bins)
    pts: List[str] = []
    for i in range(bins):
        center = int((i / bins) * n)
        half = win // 2
        start = center - half
        if start < 0:
            sub = seq_u[start:] + seq_u[: start + win]
        elif start + win > n:
            sub = seq_u[start:] + seq_u[: (start + win) - n]
        else:
            sub = seq_u[start : start + win]
        gc = (sub.count("G") + sub.count("C")) / max(1, len(sub))
        delta = max(-0.25, min(0.25, gc - mean_gc))
        r = r_base + (delta / 0.25) * r_amp
        angle = (i / bins) * 2.0 * math.pi - (math.pi / 2.0)
        x, y = _polar(cx, cy, r, angle)
        pts.append(f"{x:.1f},{y:.1f}")
    return "M " + " L ".join(pts) + " Z"


def render_circular_svg(
    result: AnalysisResult,
    *,
    width: int = 1220,
    height: int = 880,
    show_gc: bool = True,
    show_trna_labels: bool = False,
    max_orf_labels: int = 16,
    show_orfs: bool = True,
    show_title: bool = True,
    radii: Optional[Dict[str, float]] = None,
    gc_reference: Optional[float] = None,
    colors: Optional[Dict[str, str]] = None,
    show_legend: bool = True,
) -> str:
    """Render a publication-grade circular mitochondrial genome map as SVG.

    show_orfs=False draws the genome layout only (canonical genes, scale, GC profile and legend): no hidden
    ORF rings, markers, counts or ORF legend, and the GC profile takes the room the ORF rings leave free.
    show_title=False leaves out the header (title and subtitle) and moves the map up.
    radii overrides track radii (px, from the centre): "scale" (ruler ring; its kb labels sit 16 px inside),
    "gc" (GC base circle), "gc_amp" (GC profile excursion) and "center" (central circle).
    gc_reference: GC fraction of the base circle (e.g. 0.5); None = the genome's mean GC.
    colors: #RRGGBB overrides of the gene class colours (CANONICAL_COLORS keys) and "gc" (GC profile).
    show_legend=False leaves out the legend panel and centres the map in `width` (e.g. 880).
    """
    pal = _palette(colors)
    genome = result.genome
    g_len = max(1, genome.length)
    orfs = result.orfs if show_orfs else []

    # Right-side publication Legend Panel coordinates
    lx = float(width) - 332.0
    ly = 92.0
    lw = float(width) - lx - 24.0

    cx = min(440.0, lx / 2.0)
    if not show_legend:
        cx = width / 2.0
        lx = float(width)  # labels may use the whole width
    cy = height / 2.0 + (18.0 if show_title else 0.0)
    if not show_title:
        ly = 28.0

    # Highlight marker colors (intentionally unused in canonical/context palettes for max visibility)
    mdp_marker_color = "#FDE047"    # Vivid lemon yellow (diamond)
    blast_marker_color = "#76FF03"  # Electric neon lime (circle)

    # Strictly disjoint concentric track radii so no two rings, ticks, labels, or markers overlap:
    #   Center medallion:        0.0 ..  94.0
    #   GC ring (122 ± 16):    106.0 .. 138.0
    #   L-strand (-) markers:  149.2 .. 160.8  (center 155.0)
    #   L-strand (-) ORFs:     164.0 .. 180.0
    #   H-strand (+) ORFs:     186.0 .. 202.0
    #   H-strand (+) markers:  205.2 .. 216.8  (center 211.0)
    #   Scale labels (tang.):  229.0 .. 239.0  (center 234.0)
    #   Scale ticks & ring:    244.5 .. 250.0  (ring at 250.0)
    #   L-strand (-) genes:    257.0 .. 279.0
    #   H-strand (+) genes:    285.0 .. 307.0
    #   Outer label elbow:     316.0 -> label circle 328.0
    r_label_outer = 328.0
    r_label_elbow = 316.0
    r_canon_plus_out = 307.0
    r_canon_plus_in = 285.0
    r_canon_minus_out = 279.0
    r_canon_minus_in = 257.0
    r_scale = 250.0
    r_scale_lbl = 234.0
    r_badge_plus = 211.0
    r_orf_plus_out = 202.0
    r_orf_plus_in = 186.0
    r_orf_minus_out = 180.0
    r_orf_minus_in = 164.0
    r_badge_minus = 155.0
    r_gc_base = 122.0
    r_gc_amp = 16.0
    r_medallion = 94.0
    if not show_orfs:
        # Layout only: the GC profile moves out into the band of the (absent) ORF rings
        r_gc_base = 168.0
        r_gc_amp = 34.0
    if radii:
        r_scale = float(radii.get("scale", r_scale))
        r_scale_lbl = r_scale - 16.0
        r_gc_base = float(radii.get("gc", r_gc_base))
        r_gc_amp = max(0.0, float(radii.get("gc_amp", r_gc_amp)))
        r_medallion = float(radii.get("center", r_medallion))

    header_label = format_genome_header_label(genome)
    header: List[str] = [
        '<text x="28" y="34" font-size="20" font-weight="700" fill="#0F172A">'
        + ("smAUG — Circular Mitochondrial Genome &amp; Hidden ORF Map" if show_orfs
           else "Circular Mitochondrial Genome Map") + "</text>",
        f'<text x="28" y="54" font-size="12" fill="#475569">'
        f'{_esc(header_label)} • '
        f'{g_len:,} bp • GC {genome.gc_content:.1f}% • '
        f'Genetic Code Table {result.config.genetic_code}'
        + (f' • Preset: {_esc(result.config.preset)}' if show_orfs else '') + '</text>',
        f'<line x1="28" y1="64" x2="{width - 28}" y2="64" stroke="#E2E8F0" stroke-width="1"/>',
    ] if show_title else []
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="smaug-circular-svg" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#FFFFFF;font-family:\'DejaVu Sans\',\'Liberation Sans\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        "<defs>",
        '  <filter id="softShadow" x="-10%" y="-10%" width="120%" height="120%">',
        '    <feDropShadow dx="0" dy="1" stdDeviation="1.5" flood-color="#0F172A" flood-opacity="0.10"/>',
        "  </filter>",
        "</defs>",
        # Subtle background & header bar
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        *header,
    ]

    # Guide track circles
    for r, dash, stroke in [
        (r_canon_plus_out, "", "#E2E8F0"),
        (r_canon_minus_in, "", "#E2E8F0"),
        (r_scale, "", "#CBD5E1"),
        *([(r_orf_plus_out, "3,3", "#E2E8F0"), (r_orf_minus_in, "3,3", "#E2E8F0")] if show_orfs else []),
    ]:
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="none" stroke="{stroke}" stroke-width="1"{dash_attr}/>'
        )

    # Pre-compute scale ticks and tangential scale labels (0 kb, 1 kb, 2 kb, ...)
    # Pick the smallest clean step whose tangential spacing around r_scale_lbl is >= 46 px
    circum_lbl = 2.0 * math.pi * r_scale_lbl
    label_step_bp = 50000
    for candidate in (500, 1000, 2000, 5000, 10000, 20000, 50000):
        if (candidate / g_len) * circum_lbl >= 46.0:
            label_step_bp = candidate
            break
    minor_step_bp = label_step_bp // 2 if label_step_bp >= 500 else label_step_bp

    scale_svg: List[str] = []
    scale_label_wedges: List[Tuple[float, float]] = []  # (angle_rad, half_width_rad)
    min_wrap_arc_px = 34.0

    for pos in range(1, g_len + 1, minor_step_bp):
        bp0 = pos - 1
        ang = _pos_to_angle(pos, g_len)
        is_major = (bp0 % label_step_bp == 0)
        tick_in = r_scale - (5.5 if is_major else 3.0)
        x1, y1 = _polar(cx, cy, tick_in, ang)
        x2, y2 = _polar(cx, cy, r_scale, ang)
        t_stroke = "#64748B" if is_major else "#CBD5E1"
        t_width = "1.1" if is_major else "0.8"
        scale_svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{t_stroke}" stroke-width="{t_width}"/>'
        )
        if not is_major:
            continue
        # Guard against the final tick label colliding with "0 kb" around the origin
        if bp0 > 0:
            rem_arc_px = ((g_len - bp0) / g_len) * circum_lbl
            if rem_arc_px < min_wrap_arc_px:
                continue
        lbl = _format_kb(bp0)
        tx, ty = _polar(cx, cy, r_scale_lbl, ang)
        rot = (math.degrees(ang) + 90.0) % 360.0
        if 90.0 < rot < 270.0:
            rot -= 180.0
        scale_svg.append(
            f'<g transform="translate({tx:.1f},{ty:.1f}) rotate({rot:.1f})">'
            f'<text x="0" y="3.0" font-size="8.5" font-weight="500" '
            f'fill="#475569" text-anchor="middle">{lbl}</text></g>'
        )
        half_w_px = (len(lbl) * 5.0) * 0.5 + 4.0
        scale_label_wedges.append((ang, half_w_px / r_scale_lbl))

    # Pre-compute featured-ORF radial connectors (drawn in background, cleanly skipping scale labels)
    top_orf_ids = {
        o.orf_id
        for o in sorted(orfs, key=lambda x: (-x.mdp_score, -x.aa_length))[:max_orf_labels]
    }
    connector_svg: List[str] = []
    for orf in orfs:
        is_featured = bool(orf.known_mdp_match or orf.blast_hits or orf.orf_id in top_orf_ids)
        if not (orf.primary_host_gene and is_featured):
            continue
        color = CONTEXT_COLORS.get(orf.genomic_context, ("#334155", ""))[0]
        mid_p = _mid_position(orf.start, orf.end, g_len)
        mid_a = _pos_to_angle(mid_p, g_len)
        # Keep connectors strictly in the open corridor between H-strand markers/ORFs and canonical genes
        has_outer_marker = bool(orf.strand == 1 and (orf.known_mdp_match or orf.blast_hits))
        r_start = (r_badge_plus + 7.5) if has_outer_marker else (r_orf_plus_out + 1.5)
        r_end = r_canon_minus_in - 1.5
        hits_scale_label = any(
            abs(_angular_diff(mid_a, lang)) < (lhalf + 0.015)
            for lang, lhalf in scale_label_wedges
        )
        if hits_scale_label:
            # Break connector around the scale-label band (226..242) so lines never strike through text
            segs = [(r_start, r_scale_lbl - 8.5), (r_scale_lbl + 8.5, r_end)]
        else:
            segs = [(r_start, r_end)]
        for ra, rb in segs:
            if rb - ra < 3.0:
                continue
            cx1, cy1 = _polar(cx, cy, ra, mid_a)
            cx2, cy2 = _polar(cx, cy, rb, mid_a)
            connector_svg.append(
                f'<line x1="{cx1:.1f}" y1="{cy1:.1f}" x2="{cx2:.1f}" y2="{cy2:.1f}" '
                f'stroke="{color}" stroke-opacity="0.40" stroke-width="1.0" stroke-dasharray="2,2"/>'
            )

    parts.extend(connector_svg)
    parts.extend(scale_svg)

    # GC-content inner ring
    if show_gc:
        gc_path = _compute_gc_ring_path(genome.sequence, cx, cy, r_gc_base, r_gc_amp, reference=gc_reference)
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_gc_base:.1f}" fill="none" stroke="#CBD5E1" stroke-width="0.8" stroke-dasharray="2,2"/>'
        )
        if gc_path:
            parts.append(
                f'<path d="{gc_path}" fill="{pal["gc"]}" fill-opacity="0.16" stroke="{pal["gc"]}" stroke-width="1.1"/>'
            )

    # Canonical genes (H-strand outer, L-strand inner)
    label_candidates: List[Tuple[float, str, str, float]] = []
    used_canon_classes = set()
    canon_gene_svg: List[str] = []

    for feat in genome.features:
        cls_key = classify_canonical_gene(feat)
        used_canon_classes.add(cls_key)
        color = pal[cls_key]
        if feat.strand == 1:
            r_in, r_out = r_canon_plus_in, r_canon_plus_out
        else:
            r_in, r_out = r_canon_minus_in, r_canon_minus_out

        # Make tRNAs slightly slimmer so CDS & rRNA stand out clearly
        if cls_key == "trna":
            r_in += 3
            r_out -= 3

        d = _arc_ribbon_path(
            cx, cy, r_in, r_out, feat.start, feat.end, g_len, feat.strand,
            arrow=(cls_key not in ("trna", "dloop")),
        )
        strand_s = "+" if feat.strand == 1 else "-"
        tip = f"{feat.name} ({feat.feature_type}) | {feat.start:,}..{feat.end:,} ({strand_s}) | {feat.length(g_len):,} bp"
        if feat.product:
            tip += f" | {feat.product}"
        canon_gene_svg.append(
            f'<g class="smaug-canonical-gene" data-gene="{_esc(feat.name)}">'
            f'<path d="{d}" fill="{color}" fill-opacity="0.90" stroke="#FFFFFF" stroke-width="0.8"/>'
            f"<title>{_esc(tip)}</title></g>"
        )

        # Label major features (CDS, rRNA, D-loop, and optionally tRNA)
        unnamed = bool(re.fullmatch(rf"{re.escape(feat.feature_type)}_\d+", feat.name or ""))
        if (cls_key != "trna" or show_trna_labels) and not unnamed:
            mid_p = _mid_position(feat.start, feat.end, g_len)
            mid_a = _pos_to_angle(mid_p, g_len)
            label_candidates.append((mid_a, feat.name, color, r_out))

    # Draw 2D collision-free canonical gene labels (leader lines behind gene arcs, text on top)
    right_cands = [c for c in label_candidates if math.cos(c[0]) >= 0.0]
    left_cands = [c for c in label_candidates if math.cos(c[0]) < 0.0]
    y_lbl_min, y_lbl_max = (82.0 if show_title else 18.0), float(height) - 18.0
    placed_right = _layout_hemisphere_labels(
        right_cands, cx, cy, r_label_outer, y_lbl_min, y_lbl_max, 14.5, is_right=True
    )
    placed_left = _layout_hemisphere_labels(
        left_cands, cx, cy, r_label_outer, y_lbl_min, y_lbl_max, 14.5, is_right=False
    )

    leader_svg: List[str] = []
    label_text_svg: List[str] = []
    for is_right, placed_list in ((True, placed_right), (False, placed_left)):
        anchor = "start" if is_right else "end"
        for orig_a, x2, y2, lbl, _color, anchor_r in placed_list:
            x0, y0 = _polar(cx, cy, anchor_r + 1.5, orig_a)
            x1, y1 = _polar(cx, cy, r_label_elbow, orig_a)
            # Near the poles the stacked label can land on the inner side of its elbow: the leader then
            # turned back under the text and ran into the neighbours' (ATP8 between ATP6 and COX2)
            x2 = max(x2, x1 + 6.0) if is_right else min(x2, x1 - 6.0)
            tx = x2 + (5.0 if is_right else -5.0)
            avail_w = ((lx - 14.0) - tx) if is_right else (tx - 14.0)
            safe_lbl = _truncate_label(lbl, max(24.0, avail_w))
            leader_svg.append(
                f'<polyline points="{x0:.1f},{y0:.1f} {x1:.1f},{y1:.1f} {x2:.1f},{y2:.1f}" '
                f'fill="none" stroke="#94A3B8" stroke-width="0.8"/>'
            )
            label_text_svg.append(
                f'<text x="{tx:.1f}" y="{y2 + 3.5:.1f}" font-size="10.2" font-weight="600" '
                f'fill="#1E293B" text-anchor="{anchor}">{_esc(safe_lbl)}</text>'
            )

    parts.extend(leader_svg)
    parts.extend(canon_gene_svg)
    parts.extend(label_text_svg)

    # Hidden ORFs on dedicated inner rings (+ outer, - inner)
    used_contexts = set()

    def _diamond_path(px: float, py: float, rad: float) -> str:
        return (
            f"M {px:.1f} {py - rad:.1f} L {px + rad:.1f} {py:.1f} "
            f"L {px:.1f} {py + rad:.1f} L {px - rad:.1f} {py:.1f} Z"
        )

    # Collect highlight marker specs per strand so we can deduplicate nested isoforms & de-overlap
    # Entry: [orig_angle, kind ("mdp"|"blast"), orf_id, tip_text, score, match_key]
    raw_markers: Dict[int, List[Tuple[float, str, str, str, float, str]]] = {1: [], -1: []}

    for orf in orfs:
        used_contexts.add(orf.genomic_context)
        color = CONTEXT_COLORS.get(orf.genomic_context, ("#334155", ""))[0]
        if orf.strand == 1:
            r_in, r_out = r_orf_plus_in, r_orf_plus_out
        else:
            r_in, r_out = r_orf_minus_in, r_orf_minus_out

        d = _arc_ribbon_path(
            cx, cy, r_in, r_out, orf.start, orf.end, g_len, orf.strand,
            arrow=True,
            min_sweep_rad=0.022,
        )
        mid_p = _mid_position(orf.start, orf.end, g_len)
        mid_a = _pos_to_angle(mid_p, g_len)

        stroke_col = "#0F172A" if (orf.known_mdp_match or orf.blast_hits) else "#FFFFFF"
        stroke_w = "1.2" if (orf.known_mdp_match or orf.blast_hits) else "0.6"

        tip_lines = [
            f"{orf.orf_id} ({orf.aa_length} aa, {orf.start_codon}→{orf.stop_codon}, frame {orf.frame:+d})",
            f"Coords: {orf.start:,}..{orf.end:,} ({orf.strand_symbol})",
            f"Host: {orf.host_summary}",
            f"Score: {orf.mdp_score:.1f}",
        ]
        if orf.known_mdp_match:
            tip_lines.append(f"Known MDP: {orf.known_mdp_match} ({orf.known_mdp_identity:.0f}%)")
        if orf.top_blast_hit:
            bh = orf.top_blast_hit
            tip_lines.append(f"BLAST: {bh.accession} ({bh.identity_pct:.0f}% id, E={bh.evalue:.1e})")
        tip_text = _esc(" | ".join(tip_lines))

        parts.append(
            f'<g class="smaug-orf" data-orf-id="{_esc(orf.orf_id)}" '
            f'data-host="{_esc(orf.primary_host_gene or "Intergenic")}" style="cursor:pointer;">'
            f'<path d="{d}" fill="{color}" stroke="{stroke_col}" stroke-width="{stroke_w}"/>'
            f"<title>{tip_text}</title></g>"
        )

        if orf.known_mdp_match:
            raw_markers[orf.strand].append(
                (mid_a, "mdp", orf.orf_id, tip_text, orf.mdp_score, orf.known_mdp_match)
            )
        if orf.blast_hits:
            acc = orf.top_blast_hit.accession if orf.top_blast_hit else orf.orf_id
            raw_markers[orf.strand].append(
                (mid_a, "blast", orf.orf_id, tip_text, orf.mdp_score, acc)
            )

    # Deduplicate overlapping nested isoforms at the same locus, then circularly de-overlap markers
    highlight_markers: List[str] = []
    for strand_val in (1, -1):
        entries = raw_markers[strand_val]
        if not entries:
            continue
        r_badge = r_badge_plus if strand_val == 1 else r_badge_minus
        r_edge = r_orf_plus_out if strand_val == 1 else r_orf_minus_in

        # Merge nested isoforms sharing the same (kind, match_key) within 0.035 rad (~6-7 px)
        entries.sort(key=lambda e: (-e[4], e[0]))
        deduped: List[List[object]] = []  # [orig_a, kind, orf_id, tip_text, match_key, count]
        for orig_a, kind, oid, tip, _score, mkey in entries:
            merged = False
            for d_item in deduped:
                if (
                    d_item[1] == kind
                    and d_item[4] == mkey
                    and abs(_angular_diff(orig_a, float(d_item[0]))) < 0.035
                ):
                    d_item[5] = int(d_item[5]) + 1
                    merged = True
                    break
            if not merged:
                deduped.append([orig_a, kind, oid, tip, mkey, 1])

        deduped.sort(key=lambda d_item: (float(d_item[0]), 0 if d_item[1] == "mdp" else 1))
        min_gap_rad = 13.5 / r_badge
        relaxed_angles = _relax_angles_1d([float(d_item[0]) for d_item in deduped], min_gap_rad)

        for d_item, adj_a in zip(deduped, relaxed_angles):
            orig_a = float(d_item[0])
            kind = str(d_item[1])
            oid = str(d_item[2])
            tip = str(d_item[3])
            cnt = int(d_item[5])
            if cnt > 1:
                tip += _esc(f" (+{cnt - 1} nested isoform{'s' if cnt > 2 else ''})")

            px, py = _polar(cx, cy, r_badge, adj_a)
            marker_group = [f'<g class="smaug-orf" data-orf-id="{_esc(oid)}" style="cursor:pointer;">']
            if abs(_angular_diff(adj_a, orig_a)) > 0.015:
                ex, ey = _polar(cx, cy, r_edge, orig_a)
                marker_group.append(
                    f'<line x1="{ex:.1f}" y1="{ey:.1f}" x2="{px:.1f}" y2="{py:.1f}" '
                    f'stroke="#64748B" stroke-width="0.8"/>'
                )
            if kind == "mdp":
                marker_group.append(f'<path d="{_diamond_path(px, py, 5.8)}" fill="#FFFFFF" stroke="none"/>')
                marker_group.append(
                    f'<path d="{_diamond_path(px, py, 4.9)}" fill="{mdp_marker_color}" '
                    f'stroke="#0F172A" stroke-width="1.2"/>'
                )
            else:
                marker_group.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.3" fill="#FFFFFF" stroke="none"/>')
                marker_group.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.3" fill="{blast_marker_color}" '
                    f'stroke="#0F172A" stroke-width="1.2"/>'
                )
            marker_group.append(f"<title>{tip}</title></g>")
            highlight_markers.append("".join(marker_group))

    # Render all highlight markers above every ORF arc
    parts.extend(highlight_markers)

    # Center information medallion
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_medallion:.1f}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.2"/>'
    )
    if not show_orfs:
        # Layout only: species (GenBank /organism), length and GC% — nothing else
        clean_org = clean_species_name(genome.organism or genome.name) or genome.organism or genome.name
        org_txt = _truncate_label(clean_org, max(40.0, 1.8 * r_medallion), char_w=6.8)
        parts.append(
            f'<text x="{cx:.1f}" y="{cy - 14:.1f}" font-size="12.5" font-weight="700" font-style="italic" '
            f'fill="#0F172A" text-anchor="middle">{_esc(org_txt)}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 8:.1f}" font-size="15.5" font-weight="700" fill="#0F172A" '
            f'text-anchor="middle">{g_len:,} bp</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 27:.1f}" font-size="11" fill="#334155" text-anchor="middle">'
            f'GC {genome.gc_content:.1f}%</text>'
        )
    else:
        clean_org = clean_species_name(genome.organism or genome.name) or genome.organism or genome.name
        short_org = _truncate_label(clean_org, 152.0, char_w=6.6)
        raw_acc = (genome.accession or genome.record_id or "").strip()
        show_acc = bool(raw_acc) and not is_organism_derived_id(raw_acc, clean_org)
        org_style = ' font-style="italic"' if genome.organism else ""
        parts.append(
            f'<text x="{cx:.1f}" y="{cy - (32 if show_acc else 24):.1f}" font-size="12" font-weight="700"{org_style} '
            f'fill="#0F172A" text-anchor="middle">{_esc(short_org)}</text>'
        )
        if show_acc:
            short_acc = _truncate_label(raw_acc, 152.0, char_w=6.0)
            parts.append(
                f'<text x="{cx:.1f}" y="{cy - 16:.1f}" font-size="10.5" fill="#475569" text-anchor="middle">{_esc(short_acc)}</text>'
            )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 5:.1f}" font-size="15.5" font-weight="700" fill="#0F172A" text-anchor="middle">{g_len:,} bp</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 23:.1f}" font-size="10" fill="#334155" text-anchor="middle">'
            f'{len(genome.features)} canonical features</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 39:.1f}" font-size="10.5" font-weight="700" fill="#DB2777" text-anchor="middle">'
            f'{len(orfs)} hidden ORFs found</text>'
        )
        blast_hits_n = sum(1 for o in orfs if o.blast_hits)
        mdp_n = sum(1 for o in orfs if o.known_mdp_match)
        sub_stat = f"{mdp_n} MDP match • {blast_hits_n} BLAST hit"
        parts.append(
            f'<text x="{cx:.1f}" y="{cy + 54:.1f}" font-size="9" fill="#64748B" text-anchor="middle">{_esc(sub_stat)}</text>'
        )

    if not show_legend:
        parts.append("</svg>")
        return "\n".join(parts)

    # Right-side publication Legend Panel
    legend_box_idx = len(parts)
    parts.append(
        f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{height - ly - 28:.1f}" '
        f'rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
    )
    cur_y = ly + 26.0
    parts.append(
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">TRACK ARCHITECTURE</text>'
    )
    cur_y += 18.0
    track_notes = [
        "Outer Ring: canonical genes on the + strand",
        "Second Ring: canonical genes on the - strand",
        *(["Third Ring: hidden ORFs on the + strand", "Fourth Ring: hidden ORFs on the - strand"] if show_orfs else []),
        *(["Inner Trace: Sliding GC% profile"] if show_gc else []),
    ]
    for tn in track_notes:
        parts.append(f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="10" fill="#475569">• {_esc(tn)}</text>')
        cur_y += 15.0

    cur_y += 14.0
    parts.append(
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">CANONICAL GENES</text>'
    )
    cur_y += 18.0
    for key, (_, label) in CANONICAL_COLORS.items():
        col = pal[key]
        if key not in used_canon_classes and used_canon_classes:
            continue
        parts.append(f'<rect x="{lx + 16:.1f}" y="{cur_y - 9:.1f}" width="12" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 34:.1f}" y="{cur_y:.1f}" font-size="10.5" fill="#1E293B">{_esc(label)}</text>')
        cur_y += 18.0

    if not show_orfs:
        # Layout only: the legend box ends with the gene legend instead of the full map height
        parts[legend_box_idx] = (
            f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{cur_y - ly + 6:.1f}" '
            f'rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
        )
        parts.append("</svg>")
        return "\n".join(parts)

    cur_y += 14.0
    parts.append(
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">HIDDEN ORFs BY HOST CONTEXT</text>'
    )
    cur_y += 18.0
    for key, (col, label) in CONTEXT_COLORS.items():
        cnt = sum(1 for o in orfs if o.genomic_context == key)
        if cnt == 0 and orfs:
            continue
        parts.append(f'<rect x="{lx + 16:.1f}" y="{cur_y - 9:.1f}" width="12" height="10" rx="2" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 34:.1f}" y="{cur_y:.1f}" font-size="10.5" fill="#1E293B">{_esc(label)} ({cnt})</text>'
        )
        cur_y += 18.0

    cur_y += 12.0
    parts.append(
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">HIGHLIGHT MARKERS</text>'
    )
    cur_y += 18.0
    parts.append(
        f'<path d="{_diamond_path(lx + 22.0, cur_y - 4.0, 5.2)}" fill="{mdp_marker_color}" stroke="#0F172A" stroke-width="1.1"/>'
    )
    parts.append(f'<text x="{lx + 34:.1f}" y="{cur_y:.1f}" font-size="10.5" fill="#1E293B">Curated MDP match (+ outer / - inner)</text>')
    cur_y += 18.0
    parts.append(
        f'<circle cx="{lx + 22:.1f}" cy="{cur_y - 4:.1f}" r="4.5" fill="{blast_marker_color}" stroke="#0F172A" stroke-width="1.1"/>'
    )
    parts.append(f'<text x="{lx + 34:.1f}" y="{cur_y:.1f}" font-size="10.5" fill="#1E293B">NCBI BLAST hit (+ outer / - inner)</text>')

    # Top host genes mini-summary inside legend
    host_counts = sorted(
        ((k, len(v)) for k, v in summarize_by_host_gene(orfs).items()),
        key=lambda x: (-x[1], x[0]),
    )[:7]
    if host_counts and cur_y + 30 < height - 40:
        cur_y += 22.0
        parts.append(
            f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">TOP HOST GENES</text>'
        )
        cur_y += 17.0
        max_c = max(c for _, c in host_counts)
        for hname, cnt in host_counts:
            if cur_y > height - 42:
                break
            bar_w = max(8.0, (cnt / max(1, max_c)) * 105.0)
            parts.append(
                f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="10" font-weight="600" fill="#334155">{_esc(hname[:14])}</text>'
            )
            parts.append(
                f'<rect x="{lx + 116:.1f}" y="{cur_y - 9:.1f}" width="{bar_w:.1f}" height="10" rx="3" fill="#DB2777" fill-opacity="0.78"/>'
            )
            parts.append(
                f'<text x="{lx + 122 + bar_w:.1f}" y="{cur_y:.1f}" font-size="10" fill="#475569">{cnt}</text>'
            )
            cur_y += 17.0

    parts.append("</svg>")
    return "\n".join(parts)


def _build_host_orf_label(orf: HiddenORF) -> str:
    rel_tag = orf.primary_host_strand_relation or orf.strand_symbol
    if orf.primary_frame_shift is not None and orf.primary_frame_shift != 0:
        rel_tag += f" +{orf.primary_frame_shift}f"
    lbl_bits = [orf.orf_id, f"{orf.aa_length}aa", f"{orf.start_codon}", rel_tag]
    if orf.known_mdp_match:
        lbl_bits.append(f"★ {orf.known_mdp_match.split(' (')[0]}")
    elif orf.top_blast_hit:
        bh = orf.top_blast_hit
        lbl_bits.append(f"BLAST:{bh.accession} ({bh.identity_pct:.0f}%)")
    return " | ".join(lbl_bits)


def _compute_orf_label_layout(
    x0: float,
    x1: float,
    lbl_text: str,
    bar_x0: float,
    bar_x1: float,
) -> Tuple[float, str, float, float]:
    """Compute (text_x, anchor, bbox_left, bbox_right) for an ORF bar + its label."""
    est_lbl_w = len(lbl_text) * 5.8 + 14.0
    if x1 + 6.0 + est_lbl_w <= bar_x1:
        tx = x1 + 6.0
        return tx, "start", x0, x1 + 6.0 + est_lbl_w
    if x0 - 6.0 - est_lbl_w >= bar_x0:
        tx = x0 - 6.0
        return tx, "end", x0 - 6.0 - est_lbl_w, x1
    # Fallback: place aligned with bar start/end inside panel bounds
    tx = max(bar_x0, min(x0, bar_x1 - est_lbl_w))
    return tx, "start", min(x0, tx), max(x1, tx + est_lbl_w)


def _pack_intervals(
    intervals: List[Tuple[float, float, HiddenORF, str, float, str, float, float]],
    min_pad: float = 16.0,
) -> List[List[Tuple[float, float, HiddenORF, str, float, str, float, float]]]:
    """Greedy interval packing using exact bar+label bounding boxes so elements never overlap."""
    ordered = sorted(intervals, key=lambda x: (x[6], -(x[7] - x[6])))
    lanes: List[List[Tuple[float, float, HiddenORF, str, float, str, float, float]]] = []
    lane_ends: List[float] = []
    for item in ordered:
        box_left, box_right = item[6], item[7]
        placed = False
        for li, lend in enumerate(lane_ends):
            if box_left >= lend + min_pad:
                lanes[li].append(item)
                lane_ends[li] = box_right
                placed = True
                break
        if not placed:
            lanes.append([item])
            lane_ends.append(box_right)
    return lanes


def _linear_arrow_path(x0: float, x1: float, y: float, h: float, strand: int) -> str:
    w = max(6.0, x1 - x0)
    tip = min(10.0, w * 0.35)
    ym = y + h / 2.0
    if strand == 1:
        return (
            f"M {x0:.1f} {y:.1f} L {x0 + w - tip:.1f} {y:.1f} "
            f"L {x0 + w:.1f} {ym:.1f} L {x0 + w - tip:.1f} {y + h:.1f} "
            f"L {x0:.1f} {y + h:.1f} Z"
        )
    return (
        f"M {x0 + tip:.1f} {y:.1f} L {x0 + w:.1f} {y:.1f} "
        f"L {x0 + w:.1f} {y + h:.1f} L {x0 + tip:.1f} {y + h:.1f} "
        f"L {x0:.1f} {ym:.1f} Z"
    )


_INTERGENIC_KEY: Tuple = ("Intergenic",)


def _linear_segments(feat: GeneFeature, genome_len: int) -> List[Tuple[int, int]]:
    """A feature's stretches on a line drawn from base 1 to the last base: one per exon, and two
    for any stretch that crosses the origin, so nothing is cut off at the right-hand edge."""
    raw = list(feat.segments) or [(feat.start, feat.end)]
    out: List[Tuple[int, int]] = []
    for s, e in raw:
        s = ((s - 1) % genome_len) + 1
        e = ((e - 1) % genome_len) + 1
        if s <= e:
            out.append((s, e))
        else:
            out.append((s, genome_len))
            out.append((1, e))
    return out


def _host_key(orf: HiddenORF) -> Tuple:
    """The annotated gene that hosts the ORF, told apart from others with the same name."""
    if not orf.host_overlaps:
        return _INTERGENIC_KEY
    h = orf.host_overlaps[0]
    return (h.gene_name, h.gene_type, h.gene_start, h.gene_end, h.gene_strand)


def render_host_genes_svg(
    result: AnalysisResult,
    *,
    width: int = 1160,
    max_orfs_per_gene: int = 12,
    max_host_panels: int = 24,
) -> str:
    """Render a zoomed Host-Gene Architecture SVG showing hidden ORFs nested inside each gene."""
    genome = result.genome
    g_len = max(1, genome.length)
    orfs = result.orfs
    # One panel per annotated gene, not per name: a genome can have two D-loops, trnL or trnS
    grouped: Dict[Tuple, List[HiddenORF]] = {}
    for orf in orfs:
        grouped.setdefault(_host_key(orf), []).append(orf)
    feat_by_key: Dict[Tuple, GeneFeature] = {
        (f.name, f.feature_type, f.start, f.end, f.strand): f for f in genome.features
    }
    same_name: Dict[str, List[Tuple]] = {}
    for key, f in feat_by_key.items():
        same_name.setdefault(f.name, []).append(key)

    # Sort host panels: rRNA & genes with MDP/BLAST hits first, then genomic order
    def panel_sort_key(item: Tuple[Tuple, List[HiddenORF]]) -> Tuple[int, int, str]:
        gkey, gorfs = item
        gname = gkey[0]
        if gkey == _INTERGENIC_KEY:
            return (2, 999999, gname)
        has_special = any(o.known_mdp_match or o.blast_hits for o in gorfs)
        feat = feat_by_key.get(gkey)
        is_rrna = feat is not None and feat.feature_type == "rRNA"
        prio = 0 if (has_special or is_rrna) else 1
        pos = feat.start if feat else 999998
        return (prio, pos, gname)

    # When there are more hosts than panels, tRNAs without a known peptide or BLAST hit give way first
    def is_minor(item: Tuple[Tuple, List[HiddenORF]]) -> bool:
        gkey, gorfs = item
        return gkey[1:2] == ("tRNA",) and not any(o.known_mdp_match or o.blast_hits for o in gorfs)

    kept = sorted(grouped.items(), key=lambda it: (is_minor(it), panel_sort_key(it)))[:max_host_panels]
    ordered_panels = sorted(kept, key=panel_sort_key)
    n_left_out = len(grouped) - len(ordered_panels)

    # Pre-calculate layout heights
    margin_x = 34.0
    plot_w = width - 2 * margin_x
    header_h = 158.0  # Title + linear genome overview strip
    panel_gap = 18.0
    lane_h = 26.0

    panel_specs = []
    total_h = header_h + 24.0

    for gkey, gorfs in ordered_panels:
        gname = gkey[0]
        twins = same_name.get(gname, [])
        if len(twins) > 1 and gkey in twins:
            gname += f" ({twins.index(gkey) + 1} of {len(twins)} with this name)"
        # Prioritize best ORFs per host gene
        shown_orfs = sorted(gorfs, key=lambda o: (-o.mdp_score, -o.aa_length, o.start))[:max_orfs_per_gene]
        feat = feat_by_key.get(gkey)

        bar_x0 = margin_x + 16.0
        bar_x1 = margin_x + plot_w - 16.0
        intervals: List[Tuple[float, float, HiddenORF, str, float, str, float, float]] = []

        if feat is not None:
            feat_len = max(1, feat.length(g_len))
            for orf in shown_orfs:
                ov = orf.host_overlaps[0]  # the primary host, which is the gene of this panel
                if ov.relative_start_in_gene and ov.relative_end_in_gene:
                    rel_s = ov.relative_start_in_gene
                    rel_e = ov.relative_end_in_gene
                else:
                    rel_s = 1
                    rel_e = min(feat_len, orf.nt_length)
                x0 = bar_x0 + ((rel_s - 1) / feat_len) * (bar_x1 - bar_x0)
                x1 = max(x0 + 10.0, bar_x0 + (rel_e / feat_len) * (bar_x1 - bar_x0))
                lbl = _build_host_orf_label(orf)
                tx, anchor, bl, br = _compute_orf_label_layout(x0, x1, lbl, bar_x0, bar_x1)
                intervals.append((x0, x1, orf, lbl, tx, anchor, bl, br))
        else:
            # Intergenic panel uses full genome coordinates
            for orf in shown_orfs:
                x0 = bar_x0 + ((orf.start - 1) / g_len) * (bar_x1 - bar_x0)
                x1 = max(x0 + 10.0, min(bar_x1, bar_x0 + ((orf.start - 1 + orf.nt_length) / g_len) * (bar_x1 - bar_x0)))
                lbl = _build_host_orf_label(orf)
                tx, anchor, bl, br = _compute_orf_label_layout(x0, x1, lbl, bar_x0, bar_x1)
                intervals.append((x0, x1, orf, lbl, tx, anchor, bl, br))

        lanes = _pack_intervals(intervals)
        panel_h = 74.0 + max(1, len(lanes)) * lane_h + 14.0
        panel_specs.append((gname, feat, gorfs, shown_orfs, lanes, total_h, panel_h))
        total_h += panel_h + panel_gap

    if not panel_specs:
        total_h += 120.0

    height = int(math.ceil(total_h + 20.0))

    host_header_label = format_genome_header_label(genome)
    left_out_txt = (
        f"  •  {len(ordered_panels)} of {len(grouped)} host regions shown" if n_left_out else ""
    )
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="smaug-host-svg" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#FFFFFF;font-family:\'DejaVu Sans\',\'Liberation Sans\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
        f'<text x="{margin_x}" y="34" font-size="20" font-weight="700" fill="#0F172A">SMAUG — Host-Gene Hidden ORF Architecture</text>',
        f'<text x="{margin_x}" y="54" font-size="12" fill="#475569">'
        f'Exact localization of hidden ORFs inside canonical genes of {_esc(host_header_label)} '
        f'({g_len:,} bp){left_out_txt}</text>',
        f'<line x1="{margin_x}" y1="64" x2="{width - margin_x}" y2="64" stroke="#E2E8F0" stroke-width="1"/>',
    ]

    # Top Genome-Wide Linear Overview Strip
    ov_y = 84.0
    parts.append(
        f'<text x="{margin_x}" y="{ov_y - 6:.1f}" font-size="10.5" font-weight="700" fill="#334155">'
        f'LINEAR GENOME OVERVIEW (canonical genes + hidden ORF density)</text>'
    )
    parts.append(
        f'<rect x="{margin_x}" y="{ov_y}" width="{plot_w}" height="46" rx="6" fill="#F8FAFC" stroke="#E2E8F0"/>'
    )
    parts.append(
        f'<line x1="{margin_x + 12}" y1="{ov_y + 23}" x2="{margin_x + plot_w - 12}" y2="{ov_y + 23}" stroke="#CBD5E1" stroke-width="1.2"/>'
    )
    inner_w = plot_w - 24.0
    for feat in genome.features:
        cls_key = classify_canonical_gene(feat)
        col = CANONICAL_COLORS[cls_key][0]
        fy = ov_y + (8.0 if feat.strand == 1 else 25.0)
        # One box per exon, and a gene that crosses the origin continues at the left edge instead
        # of being cut off at the right one, which is where it used to end.
        widest = (0.0, 0.0)
        for s_bp, e_bp in _linear_segments(feat, g_len):
            fx0 = margin_x + 12.0 + ((s_bp - 1) / g_len) * inner_w
            fw = max(2.0, ((e_bp - s_bp + 1) / g_len) * inner_w)
            parts.append(
                f'<rect x="{fx0:.1f}" y="{fy:.1f}" width="{fw:.1f}" height="12" rx="2" fill="{col}" fill-opacity="0.82">'
                f'<title>{_esc(feat.name)} ({feat.start}..{feat.end})</title></rect>'
            )
            if fw > widest[1]:
                widest = (fx0, fw)
        if widest[1] >= 34 and cls_key != "trna":
            parts.append(
                f'<text x="{widest[0] + widest[1] / 2:.1f}" y="{fy + 9.2:.1f}" font-size="8.2" font-weight="600" '
                f'fill="#FFFFFF" text-anchor="middle">{_esc(feat.name[:10])}</text>'
            )

    # Hidden ORF tick markers along overview strip
    for orf in orfs:
        ox = margin_x + 12.0 + ((orf.start - 1) / g_len) * inner_w
        ocol = CONTEXT_COLORS.get(orf.genomic_context, ("#334155", ""))[0]
        oy1 = ov_y + (2.0 if orf.strand == 1 else 39.0)
        oy2 = oy1 + 5.0
        parts.append(
            f'<line x1="{ox:.1f}" y1="{oy1:.1f}" x2="{ox:.1f}" y2="{oy2:.1f}" stroke="{ocol}" stroke-width="1.8"/>'
        )

    if not panel_specs:
        parts.append(
            f'<text x="{width / 2:.1f}" y="{header_h + 60:.1f}" font-size="14" fill="#64748B" text-anchor="middle">'
            f'No hidden ORFs detected under the current thresholds.</text>'
        )

    # Render each Host-Gene Zoom Panel
    for gname, feat, all_gorfs, shown_orfs, lanes, py, ph in panel_specs:
        parts.append(
            f'<rect x="{margin_x}" y="{py:.1f}" width="{plot_w}" height="{ph:.1f}" rx="8" '
            f'fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>'
        )
        if feat is not None:
            cls_key = classify_canonical_gene(feat)
            gcol = CANONICAL_COLORS[cls_key][0]
            flen = feat.length(g_len)
            strand_lbl = "+ strand" if feat.strand == 1 else "- strand"
            header_txt = (
                f"Host Gene: {gname}  [{feat.feature_type}]  •  "
                f"{feat.start:,}..{feat.end:,} bp ({strand_lbl}, {flen:,} bp)"
            )
            if feat.product:
                header_txt += f"  •  {feat.product[:45]}"
        else:
            gcol = "#475569"
            flen = g_len
            header_txt = "Intergenic Regions  •  Hidden ORFs outside canonical annotated features"

        count_badge = f"{len(all_gorfs)} hidden ORF" + ("s" if len(all_gorfs) != 1 else "")
        if len(all_gorfs) > len(shown_orfs):
            count_badge += f" (showing top {len(shown_orfs)})"

        parts.append(
            f'<rect x="{margin_x}" y="{py:.1f}" width="6" height="{ph:.1f}" rx="3" fill="{gcol}"/>'
        )
        parts.append(
            f'<text x="{margin_x + 16}" y="{py + 21:.1f}" font-size="12.5" font-weight="700" fill="#0F172A">{_esc(header_txt)}</text>'
        )
        parts.append(
            f'<text x="{width - margin_x - 16}" y="{py + 21:.1f}" font-size="11" font-weight="700" '
            f'fill="{gcol}" text-anchor="end">{_esc(count_badge)}</text>'
        )

        # Draw Host Gene scaled bar (5' -> 3' gene coordinates)
        bar_x0 = margin_x + 16.0
        bar_x1 = margin_x + plot_w - 16.0
        bar_y = py + 34.0
        bar_h = 20.0
        if feat is not None:
            arrow_d = _linear_arrow_path(bar_x0, bar_x1, bar_y, bar_h, 1)
            parts.append(
                f'<path d="{arrow_d}" fill="{gcol}" fill-opacity="0.22" stroke="{gcol}" stroke-width="1.4"/>'
            )
            parts.append(
                f'<text x="{bar_x0 + 8:.1f}" y="{bar_y + 13.5:.1f}" font-size="9.5" font-weight="600" fill="#0F172A">'
                f"5' (1 bp)</text>"
            )
            parts.append(
                f'<text x="{bar_x1 - 14:.1f}" y="{bar_y + 13.5:.1f}" font-size="9.5" font-weight="600" '
                f'fill="#0F172A" text-anchor="end">3\' ({flen:,} bp)</text>'
            )
        else:
            parts.append(
                f'<rect x="{bar_x0:.1f}" y="{bar_y + 4:.1f}" width="{bar_x1 - bar_x0:.1f}" height="12" rx="4" '
                f'fill="#E2E8F0" stroke="#94A3B8"/>'
            )

        # Draw nested hidden ORFs in packed lanes directly underneath the host gene bar
        lane_top_y = py + 66.0
        for li, lane in enumerate(lanes):
            ly = lane_top_y + li * lane_h
            for x0, x1, orf, lbl_text, tx, anchor, _, _ in lane:
                ocol = CONTEXT_COLORS.get(orf.genomic_context, ("#334155", ""))[0]
                rel_strand = 1 if (feat is None or orf.strand == feat.strand) else -1
                orf_d = _linear_arrow_path(x0, x1, ly, 16.0, rel_strand)

                stroke_c = "#0F172A" if (orf.known_mdp_match or orf.blast_hits) else ocol
                parts.append(
                    f'<g class="smaug-orf" data-orf-id="{_esc(orf.orf_id)}" style="cursor:pointer;">'
                    f'<path d="{orf_d}" fill="{ocol}" fill-opacity="0.90" stroke="{stroke_c}" stroke-width="1"/>'
                    f'<text x="{tx:.1f}" y="{ly + 11.5:.1f}" font-size="9.5" font-weight="600" '
                    f'fill="#1E293B" text-anchor="{anchor}">{_esc(lbl_text)}</text>'
                    f'<title>{_esc(orf.orf_id)} | {_esc(orf.host_summary)} | {_esc(orf.annotation_product)}</title>'
                    f"</g>"
                )

    parts.append("</svg>")
    return "\n".join(parts)


def png_backend_available() -> Optional[str]:
    """Detect which server-side high-DPI SVG->PNG backend is available."""
    try:
        import cairosvg  # noqa: F401
        return "cairosvg"
    except ImportError:
        pass
    if shutil.which("rsvg-convert"):
        return "rsvg-convert"
    if shutil.which("inkscape"):
        return "inkscape"
    return None


PNG_TIMEOUT_SEC = 120
MAX_PNG_SCALE = 8.0


def svg_to_png_bytes(svg_text: str, *, scale: float = 3.0) -> Optional[bytes]:
    """Convert an SVG string into high-resolution PNG bytes (default 3x ≈ 300 DPI).

    Returns None if no server-side rasterizer is installed or the conversion fails (the HTML report
    and the Streamlit page then offer the client-side 300-DPI PNG download via HTML5 Canvas).
    """
    scale = max(0.1, min(float(scale), MAX_PNG_SCALE))
    backend = png_backend_available()
    try:
        if backend == "cairosvg":
            import cairosvg
            # unsafe=False (default): no external entities or file:// resources are resolved
            return cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), scale=scale)

        if backend in ("rsvg-convert", "inkscape"):
            with tempfile.TemporaryDirectory() as tmp:
                svg_p = Path(tmp) / "in.svg"
                png_p = Path(tmp) / "out.png"
                svg_p.write_text(svg_text, encoding="utf-8")
                if backend == "rsvg-convert":
                    cmd = ["rsvg-convert", "-z", str(scale), "-o", str(png_p), str(svg_p)]
                else:
                    dpi = int(round(96 * scale))
                    cmd = ["inkscape", str(svg_p), "--export-type=png", f"--export-dpi={dpi}",
                           f"--export-filename={png_p}"]
                subprocess.run(cmd, check=True, timeout=PNG_TIMEOUT_SEC, cwd=tmp,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return png_p.read_bytes() if png_p.exists() else None
    except Exception:  # rasterizer crash, timeout or malformed SVG: fall back to the browser
        return None
    return None


def svg_viewer_html(svg_text: str, png_filename: str) -> str:
    """Inline SVG viewer with a client-side 300-DPI PNG download button (for components.html).

    The SVG comes from render_*_svg (all text escaped); the file name is passed as a JSON literal, so
    it cannot break out of the script.
    """
    b64_svg = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    return f"""
    <style>
      #svg-box svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    </style>
    <div style="font-family:'DejaVu Sans','Liberation Sans',sans-serif;text-align:center;">
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-bottom:8px;">
        <button onclick="dlPng(3)" style="background:#DB2777;color:#fff;border:none;border-radius:7px;padding:6px 13px;font-weight:600;cursor:pointer;font-size:12.5px;">
          ⬇ Download PNG (300 DPI)
        </button>
      </div>
      <div id="svg-box" style="border:1px solid #E2E8F0;border-radius:10px;padding:6px;background:#FFFFFF;overflow:auto;">
        {svg_text}
      </div>
    </div>
    <script>
      function dlPng(scale) {{
        const svg = document.querySelector('#svg-box svg');
        if (!svg) return;
        const vb = svg.viewBox.baseVal;
        const w = vb && vb.width ? vb.width : svg.getBoundingClientRect().width;
        const h = vb && vb.height ? vb.height : svg.getBoundingClientRect().height;
        const img = new Image();
        img.onload = function() {{
          const canvas = document.createElement('canvas');
          canvas.width = Math.round(w * scale);
          canvas.height = Math.round(h * scale);
          const ctx = canvas.getContext('2d');
          ctx.fillStyle = '#FFFFFF';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.scale(scale, scale);
          ctx.drawImage(img, 0, 0, w, h);
          canvas.toBlob(function(blob) {{
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = {json.dumps(png_filename)};
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
          }}, 'image/png', 1.0);
        }};
        img.src = 'data:image/svg+xml;base64,{b64_svg}';
      }}
    </script>
    """
