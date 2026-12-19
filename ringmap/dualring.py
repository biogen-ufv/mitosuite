"""Dual-ring circular map: genes on two strand rings, callout labels, kb ruler and GC profile. Pure SVG."""
from __future__ import annotations

import base64
import html
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .mapmodel import CLASS_LABELS, class_of, display_name, label_of, palette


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


def dual_ring_svg(
    genome,
    *,
    title: str = "",
    width: int = 1220,
    height: int = 820,
    show_gc: bool = True,
    show_trna_labels: bool = False,
    radii: Optional[Dict[str, float]] = None,
    gc_reference: Optional[float] = None,
    colors: Optional[Dict[str, str]] = None,
    show_legend: bool = True,
) -> str:
    """Circular map with the genes on two strand rings, callout labels and a GC profile, as SVG text.

    genome: a mapmodel.MapGenome (or any object with the same attributes).
    radii overrides track radii (px, from the centre): "scale" (ruler ring; its kb labels sit 16 px inside),
    "gc" (GC base circle), "gc_amp" (GC profile excursion) and "center" (central circle).
    gc_reference: GC fraction of the base circle (e.g. 0.5); None = the genome's mean GC.
    colors: #RRGGBB overrides of the gene class colours (mapmodel.CLASS_COLORS keys).
    show_legend=False leaves out the legend panel and centres the map in `width` (e.g. 880).
    """
    pal = palette(colors)
    g_len = max(1, genome.length)

    # Right-side publication Legend Panel coordinates
    lx = float(width) - 332.0
    ly = 28.0
    lw = float(width) - lx - 24.0

    cx = min(440.0, lx / 2.0)
    if not show_legend:
        cx = width / 2.0
        lx = float(width)  # labels may use the whole width
    cy = height / 2.0

    r_label_outer = 328.0
    r_label_elbow = 316.0
    r_plus_out = 307.0
    r_plus_in = 285.0
    r_minus_out = 279.0
    r_minus_in = 257.0
    r_scale = 250.0
    r_scale_lbl = 234.0
    r_gc_base = 168.0
    r_gc_amp = 34.0
    r_medallion = 94.0
    if radii:
        r_scale = float(radii.get("scale", r_scale))
        r_scale_lbl = r_scale - 16.0
        r_gc_base = float(radii.get("gc", r_gc_base))
        r_gc_amp = max(0.0, float(radii.get("gc_amp", r_gc_amp)))
        r_medallion = float(radii.get("center", r_medallion))

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" id="dual-ring-svg" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#FFFFFF;font-family:\'DejaVu Sans\',\'Liberation Sans\',-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,Helvetica,Arial,sans-serif;">',
        "<defs>",
        '  <filter id="softShadow" x="-10%" y="-10%" width="120%" height="120%">',
        '    <feDropShadow dx="0" dy="1" stdDeviation="1.5" flood-color="#0F172A" flood-opacity="0.10"/>',
        "  </filter>",
        "</defs>",
        # Subtle background & header bar
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#FFFFFF"/>',
    ]

    # Guide track circles
    for r, dash, stroke in [
        (r_plus_out, "", "#E2E8F0"),
        (r_minus_in, "", "#E2E8F0"),
        (r_scale, "", "#CBD5E1"),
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

    parts.extend(scale_svg)

    # GC-content inner ring
    if show_gc:
        gc_path = _compute_gc_ring_path(genome.sequence, cx, cy, r_gc_base, r_gc_amp, reference=gc_reference)
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_gc_base:.1f}" fill="none" stroke="#CBD5E1" stroke-width="0.8" stroke-dasharray="2,2"/>'
        )
        if gc_path:
            parts.append(
                f'<path d="{gc_path}" fill="{pal["GC"]}" fill-opacity="0.16" stroke="{pal["GC"]}" stroke-width="1.1"/>'
            )

    # Genes (+ strand outer, - strand inner)
    label_candidates: List[Tuple[float, str, str, float]] = []
    used_classes = set()
    gene_svg: List[str] = []

    for feat in genome.features:
        cls_key = class_of(feat)
        used_classes.add(cls_key)
        color = pal[cls_key]
        if feat.strand == 1:
            r_in, r_out = r_plus_in, r_plus_out
        else:
            r_in, r_out = r_minus_in, r_minus_out

        # Make tRNAs slightly slimmer so CDS & rRNA stand out clearly
        if cls_key == "TRNA":
            r_in += 3
            r_out -= 3

        d = _arc_ribbon_path(
            cx, cy, r_in, r_out, feat.start, feat.end, g_len, feat.strand,
            arrow=(cls_key not in ("TRNA", "DLOOP", "NC")),
        )
        strand_s = "+" if feat.strand == 1 else "-"
        tip = f"{feat.name} ({feat.feature_type}) | {feat.start:,}..{feat.end:,} ({strand_s}) | {feat.length(g_len):,} bp"
        if feat.product:
            tip += f" | {feat.product}"
        gene_svg.append(
            f'<g class="map-gene" data-gene="{_esc(feat.name)}">'
            f'<path d="{d}" fill="{color}" fill-opacity="0.90" stroke="#FFFFFF" stroke-width="0.8"/>'
            f"<title>{_esc(tip)}</title></g>"
        )

        # Label major features (CDS, rRNA, D-loop, and optionally tRNA)
        if (cls_key != "TRNA" or show_trna_labels) and label_of(feat):
            mid_p = _mid_position(feat.start, feat.end, g_len)
            mid_a = _pos_to_angle(mid_p, g_len)
            label_candidates.append((mid_a, label_of(feat), color, r_out))

    # Draw 2D collision-free gene labels (leader lines behind gene arcs, text on top)
    right_cands = [c for c in label_candidates if math.cos(c[0]) >= 0.0]
    left_cands = [c for c in label_candidates if math.cos(c[0]) < 0.0]
    y_lbl_min, y_lbl_max = 18.0, float(height) - 18.0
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
    parts.extend(gene_svg)
    parts.extend(label_text_svg)

    # Center information medallion
    parts.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_medallion:.1f}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1.2"/>'
    )
    org_txt = _truncate_label(title or display_name(genome), max(40.0, 1.8 * r_medallion), char_w=6.8)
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
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">TRACKS</text>'
    )
    cur_y += 18.0
    track_notes = [
        "Outer ring: genes on the + strand",
        "Second ring: genes on the − strand",
        *(["Inner trace: sliding-window GC%"] if show_gc else []),
    ]
    for tn in track_notes:
        parts.append(f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="10" fill="#475569">• {_esc(tn)}</text>')
        cur_y += 15.0

    cur_y += 14.0
    parts.append(
        f'<text x="{lx + 16:.1f}" y="{cur_y:.1f}" font-size="12" font-weight="700" fill="#0F172A">GENES</text>'
    )
    cur_y += 18.0
    for key, label in CLASS_LABELS.items():
        if key not in used_classes:
            continue
        col = pal[key]
        parts.append(f'<rect x="{lx + 16:.1f}" y="{cur_y - 9:.1f}" width="12" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 34:.1f}" y="{cur_y:.1f}" font-size="10.5" fill="#1E293B">{_esc(label)}</text>')
        cur_y += 18.0

    parts[legend_box_idx] = (
        f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{cur_y - ly + 6:.1f}" '
        f'rx="10" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>'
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

    Returns None if no server-side rasterizer is installed or the conversion fails (the page then offers
    the client-side 300-DPI PNG download via HTML5 Canvas).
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

    The SVG comes from dual_ring_svg (all text escaped); the file name is passed as a JSON literal, so
    it cannot break out of the script.
    """
    b64_svg = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    return f"""
    <style>
      #svg-box svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
    </style>
    <div style="font-family:'DejaVu Sans','Liberation Sans',sans-serif;text-align:center;">
      <div style="display:flex;justify-content:flex-end;gap:8px;margin-bottom:8px;">
        <button onclick="dlPng(3)" style="background:#2563EB;color:#fff;border:none;border-radius:7px;padding:6px 13px;font-weight:600;cursor:pointer;font-size:12.5px;">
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
