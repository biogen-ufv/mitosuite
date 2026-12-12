"""Shared tRNA & rRNA comparative structural analysis engine for MitoSuite.

Provides:
- Binary & Infernal CM model discovery (ViennaRNA, Infernal, LocARNA, MAFFT)
- Individual RNA folding (CM-guided via cmalign or ViennaRNA MFE via RNAfold)
- Structural multiple alignment & consensus secondary structure prediction via LocARNA
  (`mlocarna` + `RNAalifold`, with `mafft` + `RNAalifold` fallback)
- Consensus secondary structure SVG renderer (conservation-colored nucleotides,
  base-pair covariation / compensatory mutations, wobble dots, legend) using RNAplot
  2D coordinates with a pure-Python recursive radial stem-loop fallback
- LocARNA structural dendrogram (+ optional pairwise similarity heatmap) renderer
  as publication-ready SVG, PNG, and Newick
- Publication-ready supplementary figure plate organizer (single-page, one-page-per-species,
  consensus plate, and combined multi-page PDF download via headless Chrome with
  matplotlib/CairoSVG fallback)
"""
from __future__ import annotations

import base64
import glob
import html
import io
import math
import os
import re
import shutil
import signal
import subprocess
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable
import xml.etree.ElementTree as ET

# Canonical mitochondrial tRNA display ordering (standard vertebrate H/L-strand layout)
CANONICAL_TRNA_ORDER = [
    "trnF", "trnV", "trnL1", "trnL2", "trnI", "trnQ", "trnM",
    "trnW", "trnA", "trnN", "trnC", "trnY", "trnS1", "trnS2",
    "trnD", "trnK", "trnG", "trnR", "trnH", "trnE", "trnT", "trnP",
]
_TRNA_RANK = {g: i for i, g in enumerate(CANONICAL_TRNA_ORDER)}

WC_PAIRS = {"AU", "UA", "GC", "CG"}
WOBBLE_PAIRS = {"GU", "UG"}
VALID_PAIRS = WC_PAIRS | WOBBLE_PAIRS
OPEN_BRACKETS = "<([{"
CLOSE_BRACKETS = ">)]}"

# Conservation & covariation color palette (R2R / RNAalifold publication convention)
CONSERVATION_PALETTE = [
    (0.97, "#dc2626", "#ffffff", "97–100%"),   # invariant / near-invariant: crimson
    (0.90, "#f59e0b", "#111827", "90–96%"),    # highly conserved: amber
    (0.75, "#fde047", "#111827", "75–89%"),    # moderately conserved: yellow
    (0.50, "#dbeafe", "#1e293b", "50–74%"),    # variable: pale blue
    (0.00, "#ffffff", "#475569", "< 50%"),     # hypervariable: white
]

COVARIATION_COLORS = {
    "compensatory": "#16a34a",  # green: double compensatory mutations (e.g. GC <-> AU)
    "consistent": "#0284c7",    # blue: single-sided consistent mutations (e.g. GC <-> GU)
    "conserved": "#334155",     # slate: invariant canonical pair
    "wobble": "#7c3aed",        # purple: conserved G·U wobble pair
    "incompatible": "#cbd5e1",  # light grey: frequent mismatch/gap
}


# ==============================================================================
# 1. BINARY & MODEL DISCOVERY
# ==============================================================================
def run_tool(cmd: list[str], *, timeout: float, input: str | None = None,
             cwd: str | os.PathLike | None = None) -> subprocess.CompletedProcess:
    """subprocess.run(text=True, capture_output=True) that, on timeout, kills the whole process group.

    mlocarna (Perl) and MAFFT (shell script) start child processes; subprocess.run's timeout only
    kills the direct child, so the aligners kept running on the worker after the job had given up.
    Raises subprocess.TimeoutExpired like subprocess.run.
    """
    proc = subprocess.Popen(
        cmd, cwd=cwd, text=True, start_new_session=True,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.communicate()
        raise
    except BaseException:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


_RNA_CHARS = re.compile(r"[^ACGUTRYKMSWBDHVN]")


def clean_rna(seq: object) -> str:
    """Upper-case RNA with only IUPAC letters (T->U): nothing that could add a FASTA record or option."""
    return _RNA_CHARS.sub("", str(seq or "").upper()).replace("T", "U")


def find_binary(binary_name: str) -> str | None:
    """Search for an executable in PATH and common Conda/Docker directories."""
    path = shutil.which(binary_name)
    if path:
        return path
    candidates = [
        f"/opt/conda/envs/app_env/bin/{binary_name}",
        f"/opt/conda/envs/ringmap_tools/bin/{binary_name}",
        f"/opt/conda/bin/{binary_name}",
        f"/usr/local/bin/{binary_name}",
        f"/usr/bin/{binary_name}",
        f"/opt/vienna/bin/{binary_name}",
    ]
    for p in candidates:
        if os.path.exists(p) and os.access(p, os.X_OK):
            return p
    return None


def detect_rna_tools() -> dict[str, str | None]:
    """Return paths to external RNA structure and alignment tools."""
    names = [
        "RNAfold", "RNAalifold", "RNAplot", "RNAeval",
        "cmalign", "mlocarna", "locarna", "mafft",
    ]
    return {n: find_binary(n) for n in names}


def find_ncrna_cm_dir() -> Path | None:
    """Locate The One RingMap ncRNA Infernal covariance model directory if present."""
    try:
        from ringmap import refdb
        for db in refdb.list_dbs():
            nc = Path(db) / "ncRNA"
            if nc.is_dir() and any(nc.glob("*.cm")):
                return nc
    except Exception:
        pass
    root = Path(__file__).resolve().parent.parent
    for base in (
        Path(os.environ.get("ANNOT_DB_DIR", "")),
        root / "data" / "ringmap" / "db",
    ):
        if not str(base) or not base.is_dir():
            continue
        for sub in sorted(base.iterdir(), reverse=True):
            nc = sub / "ncRNA"
            if nc.is_dir() and any(nc.glob("*.cm")):
                return nc
    return None


def trna_sort_key(gene: str, start: int = 0) -> tuple[int, str, int]:
    """Canonical sorting key for mitochondrial tRNAs (trnF..trnP, then alphabetical)."""
    return (_TRNA_RANK.get(gene, 999), str(gene), int(start or 0))


# ==============================================================================
# 2. SVG NORMALIZATION & DOT-BRACKET UTILITIES
# ==============================================================================
def svg_for_download(svg_str: str) -> str:
    """Ensure an SVG has xmlns, viewBox, and intrinsic width/height for vector editors & PDF."""
    if not svg_str or "<svg" not in svg_str.lower():
        return svg_str or ""
    if "xmlns=" not in svg_str.lower():
        svg_str = re.sub(
            r"<svg", '<svg xmlns="http://www.w3.org/2000/svg"',
            svg_str, count=1, flags=re.IGNORECASE,
        )
    m_tag = re.search(r"<svg[^>]*>", svg_str, re.IGNORECASE)
    if not m_tag:
        return svg_str
    tag = m_tag.group(0)
    if not re.search(r"viewBox=", tag, re.IGNORECASE):
        w = re.search(r'\bwidth=["\']([\d.]+)', tag)
        h = re.search(r'\bheight=["\']([\d.]+)', tag)
        if w and h and not tag.endswith("/>"):
            new_tag = tag[:-1].rstrip("/") + f' viewBox="0 0 {w.group(1)} {h.group(1)}">'
            svg_str = svg_str.replace(tag, new_tag, 1)
            tag = new_tag
    # Replace percentage width/height with intrinsic dimensions from viewBox if present
    vb = re.search(r'viewBox=["\']\s*([-\d.]+)\s+([-\d.]+)\s+([\d.]+)\s+([\d.]+)\s*["\']', tag, re.I)
    if vb:
        vb_w, vb_h = vb.group(3), vb.group(4)
        if re.search(r'\bwidth=["\'][^"\']*%["\']', tag) or not re.search(r'\bwidth=', tag):
            new_tag = re.sub(r'\s*width=["\'][^"\']*["\']', "", tag)
            new_tag = new_tag[:-1] + f' width="{vb_w}">'
            svg_str = svg_str.replace(tag, new_tag, 1)
            tag = new_tag
        if re.search(r'\bheight=["\'][^"\']*%["\']', tag) or not re.search(r'\bheight=', tag):
            new_tag = re.sub(r'\s*height=["\'][^"\']*["\']', "", tag)
            new_tag = new_tag[:-1] + f' height="{vb_h}">'
            svg_str = svg_str.replace(tag, new_tag, 1)
    return svg_str


def prepare_svg_for_display(svg_str: str) -> str:
    """Scale an SVG cleanly to fit its container while preserving aspect ratio."""
    s = svg_for_download(svg_str)
    if not s or "<svg" not in s.lower():
        return ""
    m_tag = re.search(r"<svg[^>]*>", s, re.IGNORECASE)
    if not m_tag:
        return s
    tag = m_tag.group(0)
    clean_tag = re.sub(r'\s*(?:width|height|preserveAspectRatio)=["\'][^"\']*["\']', "", tag, flags=re.I)
    clean_tag = clean_tag[:-1] + ' width="100%" height="100%" preserveAspectRatio="xMidYMid meet">'
    return s.replace(tag, clean_tag, 1)


def parse_dot_bracket_pairs(dot_bracket: str) -> list[tuple[int, int]]:
    """Return sorted list of 0-based base-pair index tuples (i, j) with i < j."""
    stacks: dict[str, list[int]] = {ch: [] for ch in OPEN_BRACKETS}
    pairs: list[tuple[int, int]] = []
    for idx, ch in enumerate(dot_bracket):
        if ch in stacks:
            stacks[ch].append(idx)
        elif ch in CLOSE_BRACKETS:
            o = OPEN_BRACKETS[CLOSE_BRACKETS.index(ch)]
            if stacks[o]:
                i = stacks[o].pop()
                pairs.append((i, idx))
    pairs.sort()
    return pairs


def normalize_dot_bracket(ss: str) -> str:
    """Convert Stockholm/WUSS secondary-structure notation to balanced () and . notation."""
    pairs = parse_dot_bracket_pairs(ss)
    out = ["."] * len(ss)
    for i, j in pairs:
        out[i] = "("
        out[j] = ")"
    return "".join(out)


# ==============================================================================
# 3. 2D COORDINATE LAYOUT (RNAplot PARSER + PURE-PYTHON RADIAL FALLBACK)
# ==============================================================================
def extract_coords_from_rnaplot_svg(svg_text: str, expected_len: int) -> list[tuple[float, float]] | None:
    """Extract per-nucleotide (x, y) coordinates from a ViennaRNA RNAplot SVG."""
    if not svg_text or expected_len <= 0:
        return None
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError:
        return None

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower()

    # 1. Try <polyline id="outline" points="x0,y0 x1,y1 ...">
    for elem in root.iter():
        if _local(elem.tag) == "polyline" and elem.attrib.get("id", "").lower() == "outline":
            pts_raw = elem.attrib.get("points", "").strip()
            coords: list[tuple[float, float]] = []
            for tok in pts_raw.split():
                if "," in tok:
                    xs, ys = tok.split(",", 1)
                    coords.append((float(xs), float(ys)))
            if len(coords) == expected_len:
                return coords

    # 2. Try <g id="seq"> <text x="..." y="...">
    for elem in root.iter():
        if _local(elem.tag) == "g" and elem.attrib.get("id", "").lower() == "seq":
            coords = []
            for child in elem:
                if _local(child.tag) == "text":
                    x = child.attrib.get("x")
                    y = child.attrib.get("y")
                    if x is not None and y is not None:
                        coords.append((float(x), float(y)))
            if len(coords) == expected_len:
                return coords

    # 3. Regex fallback for text elements inside seq group
    m = re.search(r'<g[^>]*id=["\']seq["\'][^>]*>(.*?)</g>', svg_text, re.S | re.I)
    if m:
        pts = re.findall(r'<text[^>]*x=["\']([-\d.]+)["\'][^>]*y=["\']([-\d.]+)["\']', m.group(1), re.I)
        if len(pts) == expected_len:
            return [(float(x), float(y)) for x, y in pts]

    return None


def compute_radial_layout(sequence: str, dot_bracket: str) -> list[tuple[float, float]]:
    """Pure-Python recursive radial (Bruccoleri-style) 2D layout for RNA secondary structures.

    Produces clean cloverleaf/stem-loop geometry whenever RNAplot is unavailable.
    """
    n = len(sequence)
    if n == 0:
        return []
    db = normalize_dot_bracket(dot_bracket) if len(dot_bracket) == n else "." * n
    pairs = parse_dot_bracket_pairs(db)
    partner: dict[int, int] = {}
    for i, j in pairs:
        partner[i] = j
        partner[j] = i

    pair_dist = 22.0   # distance between paired bases across a stem
    stem_step = 18.0   # step along a stem axis
    loop_step = 18.0   # arc step along loops

    coords: list[tuple[float, float] | None] = [None] * n

    def _layout_loop(start: int, end: int, p_start: tuple[float, float], p_end: tuple[float, float],
                     is_exterior: bool = False) -> None:
        """Place unpaired bases and child helices between indices [start..end] inclusive."""
        # Collect elements along this loop: either ('base', idx) or ('helix', i, j)
        items: list[tuple] = []
        k = start
        while k <= end:
            if k in partner and partner[k] > k and partner[k] <= end:
                j = partner[k]
                items.append(("helix", k, j))
                k = j + 1
            else:
                items.append(("base", k))
                k += 1

        if is_exterior:
            # Arrange exterior loop bases and root helices along a gentle baseline / arc
            if not items:
                return
            x_cur = 0.0
            for item in items:
                if item[0] == "base":
                    coords[item[1]] = (x_cur, 0.0)
                    x_cur += loop_step
                else:
                    _, hi, hj = item
                    p1 = (x_cur, 0.0)
                    p2 = (x_cur + pair_dist, 0.0)
                    _layout_helix(hi, hj, p1, p2, direction=(0.0, -1.0))
                    x_cur += pair_dist + loop_step
            return

        # Internal / hairpin / multiloop closed by closing pair (start-1, end+1) at (p_start, p_end)
        mx = 0.5 * (p_start[0] + p_end[0])
        my = 0.5 * (p_start[1] + p_end[1])
        vx = p_end[0] - p_start[0]
        vy = p_end[1] - p_start[1]
        vlen = math.hypot(vx, vy) or pair_dist
        # Outward normal pointing into the loop (rotated -90 deg from p_start -> p_end)
        ux, uy = vx / vlen, vy / vlen
        nx, ny = uy, -ux

        # Count arc segments needed on the circle
        seg_lengths = [pair_dist if it[0] == "helix" else loop_step for it in items]
        total_arc = sum(seg_lengths) + loop_step * (len(items) + 1) * 0.55 + vlen
        radius = max(vlen * 0.65, total_arc / (2.0 * math.pi))
        d_center = math.sqrt(max(0.0, radius * radius - (vlen * 0.5) ** 2))
        cx = mx + nx * d_center
        cy = my + ny * d_center

        ang_start = math.atan2(p_start[1] - cy, p_start[0] - cx)
        ang_end = math.atan2(p_end[1] - cy, p_end[0] - cx)
        # Sweep the major arc from ang_start to ang_end (same winding as outward normal)
        sweep = (ang_end - ang_start) % (2.0 * math.pi)
        if sweep < 1e-6:
            sweep = 2.0 * math.pi
        # Verify midpoint of sweep points in (nx, ny) direction
        mid_ang = ang_start + 0.5 * sweep
        if math.cos(mid_ang) * nx + math.sin(mid_ang) * ny < 0:
            sweep = sweep - 2.0 * math.pi  # go the other way around the circle

        # Assign angular weights
        weights: list[float] = []
        for it in items:
            weights.append(1.0)
            if it[0] == "helix":
                weights.append(1.25)
        weights.append(1.0)
        tot_w = sum(weights) or 1.0

        cur_w = 0.0
        for it in items:
            cur_w += 1.0
            if it[0] == "base":
                theta = ang_start + sweep * (cur_w / tot_w)
                coords[it[1]] = (cx + radius * math.cos(theta), cy + radius * math.sin(theta))
            else:
                _, hi, hj = it
                t1 = ang_start + sweep * (cur_w / tot_w)
                cur_w += 1.25
                t2 = ang_start + sweep * (cur_w / tot_w)
                hp1 = (cx + radius * math.cos(t1), cy + radius * math.sin(t1))
                hp2 = (cx + radius * math.cos(t2), cy + radius * math.sin(t2))
                # Outward helix axis perpendicular to chord (hp1 -> hp2) pointing away from (cx, cy)
                hmx, hmy = 0.5 * (hp1[0] + hp2[0]), 0.5 * (hp1[1] + hp2[1])
                odx, ody = hmx - cx, hmy - cy
                olen = math.hypot(odx, ody) or 1.0
                _layout_helix(hi, hj, hp1, hp2, direction=(odx / olen, ody / olen))

    def _layout_helix(i: int, j: int, p1: tuple[float, float], p2: tuple[float, float],
                      direction: tuple[float, float]) -> None:
        """Stack consecutive base pairs along `direction`, then recurse into the enclosed loop."""
        dx, dy = direction
        # Enforce exact pair_dist perpendicular to direction
        px, py = -dy, dx
        if (p2[0] - p1[0]) * px + (p2[1] - p1[1]) * py < 0:
            px, py = -px, -py
        mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
        cur1 = (mx - 0.5 * pair_dist * px, my - 0.5 * pair_dist * py)
        cur2 = (mx + 0.5 * pair_dist * px, my + 0.5 * pair_dist * py)

        step_idx = 0
        while i < j and partner.get(i) == j:
            c1 = (cur1[0] + step_idx * stem_step * dx, cur1[1] + step_idx * stem_step * dy)
            c2 = (cur2[0] + step_idx * stem_step * dx, cur2[1] + step_idx * stem_step * dy)
            coords[i] = c1
            coords[j] = c2
            last_i, last_j, last_c1, last_c2 = i, j, c1, c2
            i += 1
            j -= 1
            step_idx += 1

        if last_i + 1 <= last_j - 1:
            _layout_loop(last_i + 1, last_j - 1, last_c1, last_c2, is_exterior=False)

    _layout_loop(0, n - 1, (0.0, 0.0), (pair_dist, 0.0), is_exterior=True)

    # Safety fill for any unplaced index
    for idx in range(n):
        if coords[idx] is None:
            coords[idx] = (idx * loop_step, 0.0)
    return [(float(x), float(y)) for x, y in coords]  # type: ignore[misc]


def run_rnaplot_svg(seq: str, dot_bracket: str, rnaplot_bin: str | None = None,
                    seq_id: str = "seq", timeout: int = 45) -> str:
    """Run ViennaRNA RNAplot to produce an SVG string, or empty string on failure."""
    exe = rnaplot_bin or find_binary("RNAplot")
    if not exe or not seq or not dot_bracket:
        return ""
    seq_u = clean_rna(seq)
    # RNAplot names its output after the FASTA id: keep it to plain file-name characters
    seq_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(seq_id))[:60] or "seq"
    plot_input = f">{seq_id}\n{seq_u}\n{dot_bracket}\n"
    with tempfile.TemporaryDirectory() as tmpdir:
        for cmd in ([exe, "--output-format=svg"], [exe, "-o", "svg"], [exe, "-f", "svg"]):
            for old in glob.glob(os.path.join(tmpdir, "*.svg")):
                try:
                    os.remove(old)
                except OSError:
                    pass
            try:
                res = run_tool(cmd, cwd=tmpdir, input=plot_input, timeout=timeout)
            except Exception:
                continue
            if res.returncode == 0:
                svgs = glob.glob(os.path.join(tmpdir, "*.svg"))
                if svgs:
                    return svg_for_download(Path(svgs[0]).read_text(encoding="utf-8", errors="ignore"))
    return ""


def render_simple_structure_svg(sequence: str, dot_bracket: str = "", title: str = "") -> str:
    """Render a clean vector 2D structure SVG in pure Python (fallback when RNAplot is absent)."""
    seq = sequence.upper().replace("T", "U")
    n = len(seq)
    if n == 0:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="120" viewBox="0 0 240 120">'
            '<rect width="240" height="120" fill="#ffffff"/>'
            '<text x="120" y="64" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" '
            'text-anchor="middle" fill="#dc2626">Empty sequence</text></svg>'
        )
    coords = compute_radial_layout(seq, dot_bracket)
    pairs = parse_dot_bracket_pairs(normalize_dot_bracket(dot_bracket)) if len(dot_bracket) == n else []
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    pad = 32.0
    min_x, max_x = min(xs) - pad, max(xs) + pad
    min_y, max_y = min(ys) - pad - (18.0 if title else 0.0), max(ys) + pad
    w = max(180.0, max_x - min_x)
    h = max(180.0, max_y - min_y)

    r_node = 7.2 if n <= 120 else (4.2 if n <= 500 else 2.2)
    font_sz = 9.0 if n <= 120 else (5.5 if n <= 500 else 0.0)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}" height="{h:.1f}" '
        f'viewBox="{min_x:.1f} {min_y:.1f} {w:.1f} {h:.1f}">',
        f'<rect x="{min_x:.1f}" y="{min_y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="#ffffff"/>',
    ]
    if title:
        lines.append(
            f'<text x="{(min_x + max_x) / 2:.1f}" y="{min_y + 18:.1f}" '
            f'font-family="DejaVu Sans, Arial, sans-serif" font-size="12" font-weight="bold" '
            f'text-anchor="middle" fill="#0f172a">{html.escape(title)}</text>'
        )

    # Backbone
    pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    lines.append(
        f'<polyline points="{pts_str}" fill="none" stroke="#94a3b8" stroke-width="{1.6 if n <= 150 else 1.0}"/>'
    )

    # Base pairs
    for i, j in pairs:
        x1, y1 = coords[i]
        x2, y2 = coords[j]
        pair_key = seq[i] + seq[j]
        if pair_key in WOBBLE_PAIRS:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            lines.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="#cbd5e1" stroke-width="1.0" stroke-dasharray="2,2"/>'
            )
            lines.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="2.6" fill="#7c3aed"/>')
        else:
            lines.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="#334155" stroke-width="{1.6 if n <= 150 else 0.9}"/>'
            )

    # Bases
    base_colors = {"A": "#fef3c7", "U": "#dbeafe", "G": "#dcfce7", "C": "#fce7f3"}
    for idx, (x, y) in enumerate(coords):
        b = seq[idx]
        fill = base_colors.get(b, "#f1f5f9")
        lines.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_node:.1f}" fill="{fill}" '
            f'stroke="#475569" stroke-width="{1.0 if n <= 150 else 0.4}"/>'
        )
        if font_sz > 0:
            lines.append(
                f'<text x="{x:.1f}" y="{y + font_sz * 0.35:.1f}" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="{font_sz:.1f}" '
                f'font-weight="bold" text-anchor="middle" fill="#0f172a">{b}</text>'
            )

    # 5' / 3' markers
    if n >= 2:
        x0, y0 = coords[0]
        xn, yn = coords[-1]
        lines.append(
            f'<text x="{x0 - 12:.1f}" y="{y0 + 3:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="10" font-weight="bold" fill="#2563eb">5\'</text>'
        )
        lines.append(
            f'<text x="{xn + 10:.1f}" y="{yn + 3:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="10" font-weight="bold" fill="#dc2626">3\'</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines)


# ==============================================================================
# 4. INDIVIDUAL RNA FOLDING (CM-GUIDED OR VIENNARNA MFE)
# ==============================================================================
def fold_rna_structure(
    sequence: str,
    gene_name: str = "",
    rna_type: str = "tRNA",
    method: str = "auto",
    cm_dir: Path | None = None,
    constraint: str | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    """Fold a single tRNA or rRNA sequence using Infernal CM-guided projection or ViennaRNA MFE.

    `method`:
      - "auto" or "cm": use Infernal CM model if available in `cm_dir`, else RNAfold MFE
      - "mfe": always use ViennaRNA RNAfold MFE
    Returns dict with keys: structure, mfe, svg, method, log.
    """
    seq = clean_rna(sequence)
    if not seq:
        return {
            "structure": "", "mfe": 0.0,
            "svg": render_simple_structure_svg("", "", title=gene_name),
            "method": "none", "log": "Empty sequence.",
        }

    rnafold_bin = find_binary("RNAfold")
    rnaplot_bin = find_binary("RNAplot")
    use_cm = method in ("auto", "cm")
    cm_path: Path | None = None

    if use_cm:
        if cm_dir is None:
            cm_dir = find_ncrna_cm_dir()
        if cm_dir and Path(cm_dir).is_dir() and gene_name:
            cm_root = Path(cm_dir)
            cm_key = gene_name
            if gene_name in ("12S rRNA", "12S", "rrnS"):
                cm_key = "rrnS"
            elif gene_name in ("16S rRNA", "16S", "rrnL"):
                cm_key = "rrnL"
            # gene names come from uploaded annotations: never let one become a path ("../x")
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", cm_key):
                cm_key = ""
            cand = cm_root / f"{cm_key}.cm"
            if cm_key and cand.is_file():
                cm_path = cand
            elif cm_key in ("trnL", "trnS"):
                try:
                    from common.structures import cm_structure
                    best = None
                    for k in ("1", "2"):
                        c = cm_root / f"{cm_key}{k}.cm"
                        if c.exists():
                            proj = cm_structure(seq, c)
                            if proj and (best is None or proj[0].count("(") - proj[1] > best[0]):
                                best = (proj[0].count("(") - proj[1], c)
                    if best:
                        cm_path = best[1]
                except Exception:
                    cm_path = None

    # Attempt CM-guided folding via common.structures.fold if a matching CM exists
    if cm_path is not None:
        try:
            from common.structures import fold as cm_fold
            res = cm_fold(
                seq, constraint=constraint, cm=cm_path, timeout=timeout,
                complete=(rna_type.lower() == "rrna"),
            )
            if res.get("structure"):
                svg = res.get("svg") or ""
                if not svg:
                    svg = render_simple_structure_svg(seq, res["structure"], title=gene_name)
                return {
                    "structure": res["structure"],
                    "mfe": float(res["mfe"]) if res.get("mfe") is not None else 0.0,
                    "svg": svg_for_download(svg),
                    "method": res.get("method", f"CM {cm_path.stem}"),
                    "log": f"Success ({res.get('method', 'CM')})",
                }
        except Exception:
            pass

    # Standard ViennaRNA RNAfold MFE
    if not rnafold_bin:
        return {
            "structure": "." * len(seq),
            "mfe": 0.0,
            "svg": render_simple_structure_svg(seq, "." * len(seq), title=gene_name),
            "method": "Python fallback (RNAfold unavailable)",
            "log": "Warning: RNAfold not installed. Using Python fallback.",
        }

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            args = [rnafold_bin, "--noPS"]
            inp = f">seq\n{seq}\n"
            if constraint and len(constraint) == len(seq):
                args.append("-C")
                inp += constraint + "\n"
            proc = run_tool(args, cwd=tmpdir, input=inp, timeout=timeout)
            if proc.returncode != 0:
                return {
                    "structure": "", "mfe": 0.0,
                    "svg": render_simple_structure_svg(seq, "", title=gene_name),
                    "method": "RNAfold error",
                    "log": f"RNAfold Error ({proc.returncode}): {proc.stderr[-250:]}",
                }
            dot_bracket, mfe = "", 0.0
            for line in proc.stdout.splitlines():
                m = re.search(r"([.\(\)]+)\s+\(\s*([-\d.]+)\)", line)
                if m:
                    dot_bracket = m.group(1)
                    mfe = float(m.group(2))
                    break
            if not dot_bracket:
                return {
                    "structure": "", "mfe": 0.0,
                    "svg": render_simple_structure_svg(seq, "", title=gene_name),
                    "method": "Parse error",
                    "log": f"Failed to parse RNAfold output: {proc.stdout[-200:]}",
                }
            svg = run_rnaplot_svg(seq, dot_bracket, rnaplot_bin=rnaplot_bin, seq_id="seq")
            if not svg:
                svg = render_simple_structure_svg(seq, dot_bracket, title=gene_name)
                log_msg = "RNAfold MFE | SVG via Python radial layout"
            else:
                log_msg = "Success (RNAfold + RNAplot SVG)"
            return {
                "structure": dot_bracket,
                "mfe": mfe,
                "svg": svg_for_download(svg),
                "method": "RNAfold MFE" + (" (anticodon constrained)" if constraint else ""),
                "log": log_msg,
            }
    except Exception as exc:
        return {
            "structure": "", "mfe": 0.0,
            "svg": render_simple_structure_svg(seq, "", title=gene_name),
            "method": "Exception",
            "log": f"Exception during folding: {exc}",
        }


# ==============================================================================
# 5. ALIGNMENT, LOCARNA, MATRIX & NEWICK PARSERS
# ==============================================================================
def _unique_labels(raw_labels: list[str]) -> list[str]:
    """Make display labels unique while preserving order."""
    counts: dict[str, int] = {}
    out: list[str] = []
    for raw in raw_labels:
        clean = re.sub(r"\s+", " ", str(raw or "Seq")).strip() or "Seq"
        counts[clean] = counts.get(clean, 0) + 1
        out.append(clean if counts[clean] == 1 else f"{clean} #{counts[clean]}")
    return out


def parse_clustal_aln(text: str) -> tuple[list[tuple[str, str]], str, float | None, float | None]:
    """Parse Clustal / LocARNA `result.aln` text.

    Returns (aligned_seqs, ss_cons, consensus_mfe, covar_energy).
    """
    seqs: dict[str, list[str]] = {}
    order: list[str] = []
    ss_parts: list[str] = []
    mfe: float | None = None
    covar: float | None = None

    for raw_line in text.splitlines():
        line = raw_line.rstrip("\r\n")
        stripped = line.strip()
        if not stripped:
            continue
        low = stripped.lower()
        if low.startswith("clustal") or low.startswith("mlocarna") or low.startswith("probcons"):
            continue
        # Consensus conservation symbols line (* : .)
        if set(stripped) <= {"*", ":", ".", " "}:
            continue
        if stripped.startswith("alifold"):
            # Example: alifold   ((((...))))... (-15.20 = -10.50 + -4.70)
            parts = stripped.split(None, 1)
            if len(parts) == 2:
                rest = parts[1].strip()
                m_energy = re.search(
                    r"\(\s*([-\d.]+)\s*=\s*([-\d.]+)\s*\+\s*([-\d.]+)\s*\)\s*$", rest
                )
                if m_energy:
                    mfe = float(m_energy.group(1))
                    covar = float(m_energy.group(3))
                    ss_tok = rest[:m_energy.start()].strip()
                else:
                    m_simple = re.search(r"\(\s*([-\d.]+)\s*\)\s*$", rest)
                    if m_simple:
                        mfe = float(m_simple.group(1))
                        ss_tok = rest[:m_simple.start()].strip()
                    else:
                        ss_tok = rest.split()[0]
                ss_parts.append(ss_tok)
            continue

        parts = stripped.split()
        if len(parts) >= 2:
            name, chunk = parts[0], parts[1]
            # Validate sequence chunk looks like RNA/DNA/gap symbols
            if re.fullmatch(r"[A-Za-z\-._~]+", chunk):
                if name not in seqs:
                    seqs[name] = []
                    order.append(name)
                seqs[name].append(chunk.upper().replace("T", "U"))

    aligned = [(name, "".join(seqs[name])) for name in order]
    ss_cons = "".join(ss_parts)
    if aligned and len(ss_cons) != len(aligned[0][1]):
        # Trim or ignore mismatched alifold line
        if len(ss_cons) > len(aligned[0][1]):
            ss_cons = ss_cons[:len(aligned[0][1])]
    return aligned, ss_cons, mfe, covar


def parse_stockholm(text: str) -> tuple[list[tuple[str, str]], str]:
    """Parse Stockholm alignment (`result.stk`) -> (aligned_seqs, ss_cons)."""
    seqs: dict[str, list[str]] = {}
    order: list[str] = []
    ss_parts: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line == "//":
            continue
        if line.startswith("#=GC"):
            parts = line.split()
            if len(parts) >= 3 and parts[1].upper() == "SS_CONS":
                ss_parts.append(parts[2])
            continue
        if line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            name, chunk = parts[0], parts[1]
            if name not in seqs:
                seqs[name] = []
                order.append(name)
            seqs[name].append(chunk.upper().replace("T", "U"))

    return [(name, "".join(seqs[name])) for name in order], "".join(ss_parts)


def parse_locarna_matrix(text: str, seq_ids: list[str]) -> list[list[float]] | None:
    """Parse LocARNA `results/result.matrix` into an N x N symmetric score matrix.

    Supports both labeled (`S001 100 52 ...`) and unlabeled whitespace-delimited formats
    (full matrix or lower/upper triangular).
    """
    n = len(seq_ids)
    if n == 0 or not text.strip():
        return None
    id_to_idx = {sid: i for i, sid in enumerate(seq_ids)}

    rows_raw: list[tuple[int | None, list[float]]] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        # Skip pure header row containing only sequence IDs
        if all(t in id_to_idx for t in toks):
            continue
        row_idx: int | None = None
        if toks[0] in id_to_idx:
            row_idx = id_to_idx[toks[0]]
            num_toks = toks[1:]
        else:
            num_toks = toks
        vals: list[float] = []
        ok = True
        for t in num_toks:
            try:
                vals.append(float(t))
            except ValueError:
                ok = False
                break
        if ok and vals:
            rows_raw.append((row_idx, vals))

    if len(rows_raw) < n:
        return None

    mat: list[list[float | None]] = [[None] * n for _ in range(n)]
    for pos, (ridx, vals) in enumerate(rows_raw[:n]):
        i = ridx if ridx is not None else pos
        if len(vals) == n:
            for j, v in enumerate(vals):
                mat[i][j] = v
        elif len(vals) == n - i:
            # Upper triangular starting at diagonal
            for offset, v in enumerate(vals):
                mat[i][i + offset] = v
                mat[i + offset][i] = v
        elif len(vals) == i + 1:
            # Lower triangular
            for j, v in enumerate(vals):
                mat[i][j] = v
                mat[j][i] = v
        else:
            for j, v in enumerate(vals[:n]):
                mat[i][j] = v

    # Symmetrize & fill missing entries safely
    filled: list[list[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            a, b = mat[i][j], mat[j][i]
            if a is not None and b is not None:
                filled[i][j] = 0.5 * (a + b)
            elif a is not None:
                filled[i][j] = a
            elif b is not None:
                filled[i][j] = b
    return filled


def score_matrix_to_distance(score_matrix: list[list[float]]) -> list[list[float]]:
    """Convert a symmetric LocARNA similarity score matrix S into a distance matrix D in [0, 1]."""
    n = len(score_matrix)
    dist = [[0.0] * n for _ in range(n)]
    if n <= 1:
        return dist
    diag = [score_matrix[i][i] for i in range(n)]
    off_vals = [score_matrix[i][j] for i in range(n) for j in range(n) if i != j]
    s_max = max(off_vals) if off_vals else 1.0
    s_min = min(off_vals) if off_vals else 0.0
    has_pos_diag = all(d > 0 for d in diag) and max(diag) >= s_max

    for i in range(n):
        for j in range(i + 1, n):
            s = score_matrix[i][j]
            if has_pos_diag:
                denom = math.sqrt(diag[i] * diag[j])
                sim = s / denom if denom > 0 else 0.0
                d = max(0.0, min(1.0, 1.0 - sim))
            else:
                span = (s_max - s_min) if s_max > s_min else 1.0
                d = max(0.0, min(1.0, (s_max - s) / span))
            dist[i][j] = dist[j][i] = round(d, 6)
    return dist


def compute_alignment_distance_matrix(
    aligned_seqs: list[tuple[str, str]], ss_cons: str = ""
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute pairwise sequence+structure similarity (%) and distance matrices from an MSA.

    Used when LocARNA's `result.matrix` is unavailable or when running the MAFFT+RNAalifold fallback.
    """
    n = len(aligned_seqs)
    sim_mat = [[100.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    dist_mat = [[0.0] * n for _ in range(n)]
    if n <= 1:
        return sim_mat, dist_mat

    pairs = parse_dot_bracket_pairs(normalize_dot_bracket(ss_cons)) if ss_cons else []
    seqs = [s.upper().replace("T", "U") for _, s in aligned_seqs]

    for i in range(n):
        for j in range(i + 1, n):
            a, b = seqs[i], seqs[j]
            L = min(len(a), len(b))
            matches = compared = 0
            for k in range(L):
                ca, cb = a[k], b[k]
                if ca in "-.~" and cb in "-.~":
                    continue
                compared += 1
                if ca == cb:
                    matches += 1
            seq_id = (matches / compared) if compared else 0.0

            # Structural compatibility agreement on consensus pairs
            if pairs:
                st_match = 0
                for p, q in pairs:
                    if q < L:
                        pa = (a[p] + a[q]) in VALID_PAIRS
                        pb = (b[p] + b[q]) in VALID_PAIRS
                        if pa == pb:
                            st_match += 1
                struct_sim = st_match / len(pairs)
                combined = 0.7 * seq_id + 0.3 * struct_sim
            else:
                combined = seq_id

            sim_pct = round(combined * 100.0, 2)
            d = round(max(0.0, min(1.0, 1.0 - combined)), 6)
            sim_mat[i][j] = sim_mat[j][i] = sim_pct
            dist_mat[i][j] = dist_mat[j][i] = d

    return sim_mat, dist_mat


def _newick_escape(label: str) -> str:
    """Format a taxon label safely for Newick output."""
    safe = re.sub(r"[\r\n]+", " ", str(label)).strip()
    if re.search(r"[\s(),:;'\[\]]", safe):
        return "'" + safe.replace("'", "_") + "'"
    return safe


def remap_newick(newick_str: str, id_map: dict[str, str]) -> str:
    """Replace short safe IDs (e.g. S001) in a Newick string with escaped real labels."""
    if not newick_str:
        return ""
    # Replace longest IDs first on token boundaries
    out = newick_str.strip()
    for sid in sorted(id_map, key=len, reverse=True):
        label = _newick_escape(id_map[sid])
        out = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(sid)}(?![A-Za-z0-9_])", label, out)
    if not out.endswith(";"):
        out += ";"
    return out


def linkage_to_newick(linkage_matrix, labels: list[str]) -> str:
    """Convert a SciPy hierarchical clustering linkage matrix to a Newick string."""
    n = len(labels)
    if n == 0:
        return ";"
    if n == 1:
        return f"{_newick_escape(labels[0])}:0.0;"

    from scipy.cluster.hierarchy import to_tree
    tree = to_tree(linkage_matrix, rd=False)

    def _build(node, parent_dist: float) -> str:
        bl = max(0.0, parent_dist - node.dist)
        if node.is_leaf():
            return f"{_newick_escape(labels[node.id])}:{bl:.5f}"
        left = _build(node.get_left(), node.dist)
        right = _build(node.get_right(), node.dist)
        return f"({left},{right}):{bl:.5f}"

    left = _build(tree.get_left(), tree.dist)
    right = _build(tree.get_right(), tree.dist)
    return f"({left},{right});"


# ==============================================================================
# 6. CONSENSUS STRUCTURE COMPUTATION & COVARIATION ANALYSIS
# ==============================================================================
def _run_rnaalifold(aligned_seqs: list[tuple[str, str]], timeout: int = 120) -> tuple[str, float | None, float | None]:
    """Run ViennaRNA RNAalifold on an alignment and return (ss_cons, mfe, covar)."""
    exe = find_binary("RNAalifold")
    if not exe or len(aligned_seqs) < 2:
        return "", None, None
    aln_len = len(aligned_seqs[0][1])
    lines = ["CLUSTAL W (1.83) multiple sequence alignment", ""]
    for idx, (_, seq) in enumerate(aligned_seqs, 1):
        lines.append(f"S{idx:03d}  {seq.upper().replace('T', 'U')}")
    clustal_text = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        aln_file = Path(tmpdir) / "align.aln"
        aln_file.write_text(clustal_text, encoding="utf-8")
        try:
            res = run_tool([exe, "--noPS", str(aln_file)], cwd=tmpdir, timeout=timeout)
        except Exception:
            return "", None, None
        if res.returncode != 0:
            return "", None, None
        for line in res.stdout.splitlines():
            m = re.search(
                r"^([().]+)\s+\(\s*([-\d.]+)\s*=\s*([-\d.]+)\s*\+\s*([-\d.]+)\s*\)",
                line.strip(),
            )
            if m and len(m.group(1)) == aln_len:
                return m.group(1), float(m.group(2)), float(m.group(4))
            m2 = re.search(r"^([().]+)\s+\(\s*([-\d.]+)\s*\)", line.strip())
            if m2 and len(m2.group(1)) == aln_len:
                return m2.group(1), float(m2.group(2)), None
    return "", None, None


def compute_consensus_stats(
    aligned_seqs: list[tuple[str, str]],
    ss_cons: str,
    max_gap_frac: float = 0.5,
    mfe: float | None = None,
    covar_energy: float | None = None,
) -> dict[str, Any]:
    """Prune gap-rich columns, maintain balanced consensus pairs, and compute conservation + covariation.

    Returns a rich dictionary suitable for consensus SVG rendering, summary tables, and exports.
    """
    if not aligned_seqs:
        return {
            "n_seqs": 0, "consensus_seq": "", "consensus_db": "",
            "conservation": [], "pairs": [], "stats": {},
        }

    n_seqs = len(aligned_seqs)
    seqs = [s.upper().replace("T", "U") for _, s in aligned_seqs]
    aln_len = max(len(s) for s in seqs)
    seqs = [s.ljust(aln_len, "-") for s in seqs]

    norm_ss = normalize_dot_bracket(ss_cons.ljust(aln_len, ".")[:aln_len]) if ss_cons else "." * aln_len
    raw_pairs = parse_dot_bracket_pairs(norm_ss)

    # Identify columns to keep (gap fraction <= max_gap_frac)
    kept_cols: list[int] = []
    for col in range(aln_len):
        gaps = sum(1 for s in seqs if s[col] in "-.~")
        if gaps / n_seqs <= max_gap_frac:
            kept_cols.append(col)
    if not kept_cols:
        kept_cols = list(range(aln_len))

    col_to_new = {col: idx for idx, col in enumerate(kept_cols)}
    cons_len = len(kept_cols)

    # Consensus bases & per-position conservation
    cons_bases: list[str] = []
    conservation: list[float] = []
    gap_fracs: list[float] = []
    for col in kept_cols:
        counts = {"A": 0, "C": 0, "G": 0, "U": 0}
        gaps = 0
        for s in seqs:
            ch = s[col]
            if ch in counts:
                counts[ch] += 1
            elif ch in "-.~":
                gaps += 1
        best_base = max(counts, key=lambda b: (counts[b], b))
        best_count = counts[best_base]
        if best_count == 0:
            best_base = "N"
        cons_bases.append(best_base)
        conservation.append(best_count / n_seqs)
        gap_fracs.append(gaps / n_seqs)

    # Keep only pairs where both columns survive pruning
    cons_db = ["."] * cons_len
    pair_records: list[dict[str, Any]] = []
    n_comp = n_consist = n_conserved = n_wobble = n_incompat = 0

    for raw_i, raw_j in raw_pairs:
        if raw_i not in col_to_new or raw_j not in col_to_new:
            continue
        ni, nj = col_to_new[raw_i], col_to_new[raw_j]
        if ni >= nj:
            continue
        cons_db[ni] = "("
        cons_db[nj] = ")"

        pair_counts: dict[str, int] = {}
        compat = 0
        wc_count = 0
        wobble_count = 0
        for s in seqs:
            b1, b2 = s[raw_i], s[raw_j]
            if b1 in "-.~" or b2 in "-.~":
                continue
            p = b1 + b2
            if p in VALID_PAIRS:
                compat += 1
                pair_counts[p] = pair_counts.get(p, 0) + 1
                if p in WC_PAIRS:
                    wc_count += 1
                else:
                    wobble_count += 1

        compat_frac = compat / n_seqs
        distinct_valid = [p for p, cnt in pair_counts.items() if cnt >= 1]

        # Classify covariation:
        # compensatory = exists two valid pairs differing at BOTH positions (e.g. GC and AU)
        is_compensatory = False
        for a_idx in range(len(distinct_valid)):
            for b_idx in range(a_idx + 1, len(distinct_valid)):
                p1, p2 = distinct_valid[a_idx], distinct_valid[b_idx]
                if p1[0] != p2[0] and p1[1] != p2[1]:
                    is_compensatory = True
                    break
            if is_compensatory:
                break

        if compat_frac < 0.5:
            cov_class = "incompatible"
            n_incompat += 1
        elif is_compensatory:
            cov_class = "compensatory"
            n_comp += 1
        elif len(distinct_valid) >= 2:
            cov_class = "consistent"
            n_consist += 1
        elif wobble_count > wc_count:
            cov_class = "wobble"
            n_wobble += 1
        else:
            cov_class = "conserved"
            n_conserved += 1

        is_cons_wobble = (cons_bases[ni] + cons_bases[nj]) in WOBBLE_PAIRS
        pair_records.append({
            "i": ni,
            "j": nj,
            "cons_pair": cons_bases[ni] + cons_bases[nj],
            "compat_frac": round(compat_frac, 4),
            "distinct_pairs": sorted(distinct_valid),
            "cov_class": cov_class,
            "is_wobble": is_cons_wobble or cov_class == "wobble",
        })

    cons_seq_str = "".join(cons_bases)
    cons_db_str = "".join(cons_db)
    mean_cons = (sum(conservation) / len(conservation) * 100.0) if conservation else 0.0
    invariant_sites = sum(1 for c in conservation if c >= 0.999)

    return {
        "n_seqs": n_seqs,
        "aln_len": aln_len,
        "consensus_seq": cons_seq_str,
        "consensus_db": cons_db_str,
        "conservation": conservation,
        "gap_fracs": gap_fracs,
        "pairs": pair_records,
        "mfe": mfe,
        "covar_energy": covar_energy,
        "stats": {
            "n_seqs": n_seqs,
            "consensus_length": cons_len,
            "alignment_length": aln_len,
            "mean_conservation_pct": round(mean_cons, 1),
            "invariant_sites": invariant_sites,
            "total_pairs": len(pair_records),
            "compensatory_pairs": n_comp,
            "consistent_pairs": n_consist,
            "conserved_wc_pairs": n_conserved,
            "wobble_pairs": n_wobble,
            "incompatible_pairs": n_incompat,
            "consensus_mfe": mfe,
            "covar_energy": covar_energy,
        },
    }


def _conservation_style(frac: float) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for a nucleotide conservation fraction in [0, 1]."""
    for threshold, fill, fg, _ in CONSERVATION_PALETTE:
        if frac >= threshold - 1e-9:
            return fill, fg
    return "#ffffff", "#475569"


def render_consensus_svg(
    consensus_data: dict[str, Any],
    title: str = "Consensus Secondary Structure",
    subtitle: str = "",
    rnaplot_bin: str | None = None,
) -> str:
    """Render a publication-grade annotated consensus 2D RNA secondary structure SVG.

    - Uses RNAplot 2D coordinates when available, else pure-Python radial stem-loop layout.
    - Colors nucleotides by sequence conservation across the alignment.
    - Colors base-pair bonds by evolutionary covariation (compensatory, consistent, WC, G·U wobble).
    - Includes 5'/3' end labels, position ticks, and a clean legend footer.
    """
    seq = consensus_data.get("consensus_seq", "")
    db = consensus_data.get("consensus_db", "")
    conservation = consensus_data.get("conservation", [])
    pairs = consensus_data.get("pairs", [])
    stats = consensus_data.get("stats", {})
    n = len(seq)

    if n == 0:
        return render_simple_structure_svg("", "", title=title)

    # Obtain 2D coordinates from ViennaRNA RNAplot if available
    coords: list[tuple[float, float]] | None = None
    raw_rnaplot = run_rnaplot_svg(seq, db, rnaplot_bin=rnaplot_bin, seq_id="cons")
    if raw_rnaplot:
        coords = extract_coords_from_rnaplot_svg(raw_rnaplot, n)
    if coords is None:
        coords = compute_radial_layout(seq, db)

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)

    # Adaptive visual sizing for tRNA (~70 nt) vs rRNA (~900–1600 nt)
    is_large = n > 200
    # Compute typical neighbor spacing to size circles nicely relative to RNAplot coordinate scale
    step_dists = [
        math.hypot(coords[k + 1][0] - coords[k][0], coords[k + 1][1] - coords[k][1])
        for k in range(n - 1)
    ]
    median_step = sorted(step_dists)[len(step_dists) // 2] if step_dists else 15.0
    r_node = max(1.8, min(median_step * (0.34 if not is_large else 0.28), 7.5 if not is_large else 3.2))

    # Scale drawing into a crisp target canvas width so header/legend fonts are always consistent!
    target_w = 620.0 if not is_large else 820.0
    draw_w = target_w - 64.0
    scale = draw_w / max(span_x + 4 * r_node, 100.0)
    # Cap vertical height proportionally while preserving 1:1 aspect ratio
    max_draw_h = 560.0 if not is_large else 780.0
    if (span_y + 4 * r_node) * scale > max_draw_h:
        scale = max_draw_h / max(span_y + 4 * r_node, 100.0)

    # Transform coordinates to canvas space
    header_h = 46.0 if title else 16.0
    legend_h = 68.0
    scaled_w = (span_x + 4 * r_node) * scale
    scaled_h = (span_y + 4 * r_node) * scale
    canvas_w = max(target_w, scaled_w + 56.0)
    canvas_h = header_h + scaled_h + legend_h + 24.0

    off_x = (canvas_w - scaled_w) / 2.0 - (min(xs) - 2 * r_node) * scale
    off_y = header_h + 10.0 - (min(ys) - 2 * r_node) * scale

    pts = [(x * scale + off_x, y * scale + off_y) for x, y in coords]
    r_px = max(2.0, min(r_node * scale, 10.5 if not is_large else 4.2))
    f_px = 0.0 if is_large else max(7.0, min(r_px * 1.18, 11.0))

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{canvas_w:.1f}" height="{canvas_h:.1f}" '
        f'viewBox="0 0 {canvas_w:.1f} {canvas_h:.1f}">',
        f'<rect x="0" y="0" width="{canvas_w:.1f}" height="{canvas_h:.1f}" fill="#ffffff"/>',
    ]

    # Header
    if title:
        svg.append(
            f'<text x="{canvas_w / 2:.1f}" y="22" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="14" font-weight="bold" text-anchor="middle" fill="#0f172a">'
            f'{html.escape(title)}</text>'
        )
    if not subtitle:
        mfe_val = stats.get("consensus_mfe")
        mfe_txt = f" · Consensus ΔG {mfe_val:.2f} kcal/mol" if mfe_val is not None else ""
        cov_n = stats.get("compensatory_pairs", 0) + stats.get("consistent_pairs", 0)
        subtitle = (
            f"N = {stats.get('n_seqs', '?')} seqs · {n} nt · "
            f"Mean conservation {stats.get('mean_conservation_pct', 0):.1f}% · "
            f"{stats.get('total_pairs', 0)} pairs ({cov_n} covarying){mfe_txt}"
        )
    svg.append(
        f'<text x="{canvas_w / 2:.1f}" y="38" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="10.2" text-anchor="middle" fill="#475569">{html.escape(subtitle)}</text>'
    )

    # Backbone polyline
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    svg.append(
        f'<polyline points="{poly_pts}" fill="none" stroke="#94a3b8" '
        f'stroke-width="{1.6 if not is_large else 0.9}" stroke-linejoin="round"/>'
    )

    # Base pairs (colored by covariation class)
    for pr in pairs:
        i, j = pr["i"], pr["j"]
        x1, y1 = pts[i]
        x2, y2 = pts[j]
        cov_cls = pr.get("cov_class", "conserved")
        color = COVARIATION_COLORS.get(cov_cls, "#334155")
        is_wobble = pr.get("is_wobble", False)
        lw = (2.4 if cov_cls in ("compensatory", "consistent") else 1.5) if not is_large else 1.1
        dash = ' stroke-dasharray="3,2"' if cov_cls == "incompatible" else ""

        # Subtle highlight halo behind covarying base pairs (R2R style)
        if cov_cls in ("compensatory", "consistent"):
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{color}" stroke-opacity="0.22" stroke-width="{(r_px * 1.55):.1f}" '
                f'stroke-linecap="round"/>'
            )

        if is_wobble:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{color}" stroke-width="{max(0.8, lw * 0.6):.1f}" stroke-dasharray="2,2"/>'
            )
            svg.append(
                f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="{max(2.0, r_px * 0.38):.1f}" fill="{color}"/>'
            )
        else:
            svg.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{color}" stroke-width="{lw:.1f}"{dash}/>'
            )

    # Nucleotides (colored by conservation)
    for idx, (x, y) in enumerate(pts):
        cons = conservation[idx] if idx < len(conservation) else 1.0
        fill, fg = _conservation_style(cons)
        stroke = "#64748b" if cons < 0.90 else "#1e293b"
        dash = ' stroke-dasharray="2,1.5"' if cons < 0.50 else ""
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r_px:.1f}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{1.0 if not is_large else 0.4}"{dash}/>'
        )
        if f_px > 0:
            svg.append(
                f'<text x="{x:.1f}" y="{y + f_px * 0.35:.1f}" '
                f'font-family="DejaVu Sans, Arial, sans-serif" font-size="{f_px:.1f}" '
                f'font-weight="bold" text-anchor="middle" fill="{fg}">{seq[idx]}</text>'
            )

    # Position tick labels (every 10 nt for tRNA, every 100 nt for rRNA)
    tick_step = 10 if not is_large else 100
    cx_mid = sum(p[0] for p in pts) / n
    cy_mid = sum(p[1] for p in pts) / n
    for pos in range(tick_step, n, tick_step):
        x, y = pts[pos - 1]
        dx, dy = x - cx_mid, y - cy_mid
        dlen = math.hypot(dx, dy) or 1.0
        tx = x + (r_px + 10.0) * (dx / dlen)
        ty = y + (r_px + 10.0) * (dy / dlen)
        svg.append(
            f'<text x="{tx:.1f}" y="{ty + 3:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="8.0" text-anchor="middle" fill="#64748b">{pos}</text>'
        )

    # 5' and 3' labels
    if n >= 2:
        x0, y0 = pts[0]
        xn, yn = pts[-1]
        svg.append(
            f'<text x="{x0 - r_px - 10:.1f}" y="{y0 + 3.5:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="10.5" font-weight="bold" text-anchor="middle" fill="#1d4ed8">5\'</text>'
        )
        svg.append(
            f'<text x="{xn + r_px + 10:.1f}" y="{yn + 3.5:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="10.5" font-weight="bold" text-anchor="middle" fill="#b91c1c">3\'</text>'
        )

    # Legend box at bottom
    ly = canvas_h - legend_h - 6.0
    svg.append(
        f'<rect x="14" y="{ly:.1f}" width="{canvas_w - 28:.1f}" height="{legend_h - 4:.1f}" '
        f'rx="6" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
    )
    # Row 1: Sequence conservation
    svg.append(
        f'<text x="24" y="{ly + 19:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="9.5" font-weight="bold" fill="#334155">Sequence conservation:</text>'
    )
    lx = 162.0
    for _, fill, fg, lbl in CONSERVATION_PALETTE:
        dash = ' stroke-dasharray="2,1"' if lbl == "< 50%" else ""
        svg.append(
            f'<circle cx="{lx:.1f}" cy="{ly + 15.5:.1f}" r="5.5" fill="{fill}" '
            f'stroke="#475569" stroke-width="0.9"{dash}/>'
        )
        svg.append(
            f'<text x="{lx + 9:.1f}" y="{ly + 19:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="9" fill="#334155">{html.escape(lbl)}</text>'
        )
        lx += 82.0

    # Row 2: Base-pair covariation
    svg.append(
        f'<text x="24" y="{ly + 45:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
        f'font-size="9.5" font-weight="bold" fill="#334155">Base-pair covariation:</text>'
    )
    cov_items = [
        ("compensatory", "Compensatory (double)", False),
        ("consistent", "Consistent (single)", False),
        ("conserved", "Conserved WC", False),
        ("wobble", "G·U wobble", True),
    ]
    lx = 162.0
    for key, lbl, is_w in cov_items:
        col = COVARIATION_COLORS[key]
        if is_w:
            svg.append(f'<circle cx="{lx + 6:.1f}" cy="{ly + 41.5:.1f}" r="3.5" fill="{col}"/>')
        else:
            svg.append(
                f'<line x1="{lx - 2:.1f}" y1="{ly + 41.5:.1f}" x2="{lx + 14:.1f}" y2="{ly + 41.5:.1f}" '
                f'stroke="{col}" stroke-width="3" stroke-linecap="round"/>'
            )
        svg.append(
            f'<text x="{lx + 19:.1f}" y="{ly + 45:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="9" fill="#334155">{html.escape(lbl)}</text>'
        )
        lx += 116.0 if key == "compensatory" else (106.0 if key == "consistent" else 92.0)

    svg.append("</svg>")
    return "\n".join(svg)


# ==============================================================================
# 7. LOCARNA STRUCTURAL ALIGNMENT & DENDROGRAM ENGINE
# ==============================================================================
@lru_cache(maxsize=4)
def _mlocarna_supported_flags(exe: str) -> set[str]:
    """Inspect `mlocarna --help` to determine supported CLI flags on this installation."""
    flags: set[str] = set()
    try:
        r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=15)
        txt = (r.stdout or "") + "\n" + (r.stderr or "")
        flags.update(re.findall(r"--[a-z0-9][a-z0-9-]*", txt))
    except Exception:
        pass
    return flags


def _run_mafft_fallback(records: list[tuple[str, str]], timeout: int = 180) -> list[tuple[str, str]]:
    """Align sequences using MAFFT (or simple padding if MAFFT is missing)."""
    mafft_bin = find_binary("mafft")
    if not mafft_bin:
        max_l = max((len(s) for _, s in records), default=0)
        return [(sid, s.upper().replace("T", "U").ljust(max_l, "-")) for sid, s in records]

    fa = "".join(f">{sid}\n{seq.upper().replace('T', 'U')}\n" for sid, seq in records)
    with tempfile.TemporaryDirectory() as tmpdir:
        in_fa = Path(tmpdir) / "in.fa"
        in_fa.write_text(fa, encoding="utf-8")
        try:
            res = run_tool([mafft_bin, "--auto", "--quiet", str(in_fa)], cwd=tmpdir, timeout=timeout)
            if res.returncode == 0 and res.stdout.strip():
                out: list[tuple[str, str]] = []
                cur_id, buf = None, []
                for line in res.stdout.splitlines():
                    if line.startswith(">"):
                        if cur_id is not None:
                            out.append((cur_id, "".join(buf).upper().replace("T", "U")))
                        cur_id = line[1:].strip().split()[0]
                        buf = []
                    else:
                        buf.append(line.strip())
                if cur_id is not None:
                    out.append((cur_id, "".join(buf).upper().replace("T", "U")))
                if len(out) == len(records):
                    return out
        except Exception:
            pass
    max_l = max((len(s) for _, s in records), default=0)
    return [(sid, s.upper().replace("T", "U").ljust(max_l, "-")) for sid, s in records]


def render_locarna_dendrogram(
    labels: list[str],
    dist_matrix: list[list[float]] | None = None,
    score_matrix: list[list[float]] | None = None,
    newick_str: str | None = None,
    title: str = "LocARNA Structural Dendrogram",
    subtitle: str = "",
    show_heatmap: bool = True,
    linkage_method: str = "average",
    italic_labels: bool = True,
) -> dict[str, Any]:
    """Render a publication-grade LocARNA structural dendrogram (+ optional similarity heatmap).

    Returns dict with keys: svg (str), png (bytes), newick (str), leaf_order (list[str]).
    """
    n = len(labels)
    if n < 2:
        return {"svg": "", "png": b"", "newick": newick_str or "", "leaf_order": list(labels)}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform

    # Build linkage matrix from distance matrix
    if dist_matrix is None and score_matrix is not None:
        dist_matrix = score_matrix_to_distance(score_matrix)
    if dist_matrix is None:
        dist_matrix = [[0.0 if i == j else 0.5 for j in range(n)] for i in range(n)]

    D = np.array(dist_matrix, dtype=float)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    D = np.clip(D, 0.0, None)
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=linkage_method)

    # Generate Newick from linkage if LocARNA did not supply one
    final_newick = newick_str if newick_str and newick_str.strip() else linkage_to_newick(Z, labels)

    # Determine leaf ordering via scipy dendrogram
    dend_info = dendrogram(Z, no_plot=True)
    order_idx = dend_info["leaves"]
    ordered_labels = [labels[i] for i in order_idx]

    # Decide matrix to display in heatmap (LocARNA score or similarity %)
    show_hm = bool(show_heatmap and n >= 2 and (score_matrix is not None or dist_matrix is not None))
    if score_matrix is not None:
        hm_raw = np.array(score_matrix, dtype=float)
        hm_label = "LocARNA Score"
    else:
        hm_raw = (1.0 - D) * 100.0
        hm_label = "Similarity (%)"
    hm_ord = hm_raw[np.ix_(order_idx, order_idx)]

    max_lab_len = max(len(lbl) for lbl in ordered_labels)
    fig_h = max(4.2, min(16.0, 0.34 * n + 2.2))
    w_tree = 4.2
    w_lab = max(2.2, min(4.5, 0.085 * max_lab_len + 0.6))
    w_hm = max(3.0, min(6.2, 0.34 * n + 1.2)) if show_hm else 0.0
    fig_w = w_tree + w_lab + (w_hm + 0.8 if show_hm else 0.4)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    if show_hm:
        gs = fig.add_gridspec(
            1, 4, width_ratios=[w_tree, w_lab, w_hm, 0.22],
            wspace=0.05, left=0.04, right=0.93, top=0.84, bottom=0.14,
        )
        ax_tree = fig.add_subplot(gs[0, 0])
        ax_lab = fig.add_subplot(gs[0, 1])
        ax_hm = fig.add_subplot(gs[0, 2])
        ax_cb = fig.add_subplot(gs[0, 3])
    else:
        gs = fig.add_gridspec(
            1, 2, width_ratios=[w_tree, w_lab],
            wspace=0.02, left=0.05, right=0.97, top=0.84, bottom=0.14,
        )
        ax_tree = fig.add_subplot(gs[0, 0])
        ax_lab = fig.add_subplot(gs[0, 1])
        ax_hm = ax_cb = None

    # Draw horizontal left-rooted dendrogram (root left, leaf tips right pointing at labels)
    dendrogram(
        Z,
        orientation="left",
        ax=ax_tree,
        no_labels=True,
        color_threshold=0.0,
        above_threshold_color="#1e3a8a",
        link_color_func=lambda k: "#1e3a8a",
    )
    ax_tree.set_ylim(10.0 * n, 0.0)
    x_lo, x_hi = ax_tree.get_xlim()
    if abs(x_lo - x_hi) < 1e-9:
        ax_tree.set_xlim(0.05, 0.0)
    ax_tree.spines["top"].set_visible(False)
    ax_tree.spines["right"].set_visible(False)
    ax_tree.spines["left"].set_visible(False)
    ax_tree.set_yticks([])
    ax_tree.set_xlabel(f"Structural Distance ({linkage_method.upper()})", fontsize=9, color="#334155")
    ax_tree.tick_params(axis="x", labelsize=8, colors="#475569")

    # Align leaf label y-positions with dendrogram leaf coordinates (5, 15, 25, ...) and heatmap rows
    ax_lab.set_ylim(10.0 * n, 0.0)
    ax_lab.set_xlim(0, 1)
    ax_lab.axis("off")

    label_fs = max(7.0, min(9.5, 140.0 / max(n, 10)))
    for rank, lbl in enumerate(ordered_labels):
        y_pos = 5.0 + 10.0 * rank
        ax_lab.text(
            0.02, y_pos, lbl,
            va="center", ha="left",
            fontsize=label_fs,
            fontstyle="italic" if italic_labels else "normal",
            color="#0f172a",
        )

    if show_hm and ax_hm is not None and ax_cb is not None:
        im = ax_hm.imshow(hm_ord, cmap="YlGnBu", aspect="auto", interpolation="nearest")
        ax_hm.set_yticks([])
        short_ticks = [lbl[:14] + ("…" if len(lbl) > 14 else "") for lbl in ordered_labels]
        ax_hm.set_xticks(range(n))
        ax_hm.set_xticklabels(
            short_ticks, rotation=45, ha="right",
            fontsize=max(6.2, min(8.0, 110.0 / max(n, 10))),
            fontstyle="italic" if italic_labels else "normal",
            color="#334155",
        )
        # Annotate cell values for small matrices
        if n <= 12:
            v_mid = 0.5 * (float(np.min(hm_ord)) + float(np.max(hm_ord)))
            for r in range(n):
                for c in range(n):
                    val = hm_ord[r, c]
                    txt = f"{val:.0f}" if abs(val) >= 10 else f"{val:.1f}"
                    ax_hm.text(
                        c, r, txt, ha="center", va="center",
                        fontsize=max(6.0, min(7.8, 72.0 / max(n, 6))),
                        color="#ffffff" if val > v_mid else "#0f172a",
                    )
        ax_hm.set_title("Pairwise Structural Similarity", fontsize=9.5, color="#1e293b", pad=6)
        cb = fig.colorbar(im, cax=ax_cb)
        cb.ax.tick_params(labelsize=7.5, colors="#475569")
        cb.set_label(hm_label, fontsize=8.5, color="#334155")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", color="#0f172a", y=0.96)
    if subtitle:
        fig.text(0.5, 0.90, subtitle, ha="center", va="top", fontsize=9.2, color="#475569")

    svg_buf = io.StringIO()
    fig.savefig(svg_buf, format="svg", bbox_inches="tight", facecolor="white")
    png_buf = io.BytesIO()
    fig.savefig(png_buf, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return {
        "svg": svg_for_download(svg_buf.getvalue()),
        "png": png_buf.getvalue(),
        "newick": final_newick,
        "leaf_order": ordered_labels,
    }


def run_locarna_analysis(
    records: list[dict[str, Any]],
    label_key: str = "label",
    seq_key: str = "sequence",
    title: str = "Consensus Secondary Structure",
    threads: int = 4,
    max_diff: int | None = None,
    plfold_span: int | None = None,
    min_prob: float = 0.01,
    max_gap_frac: float = 0.5,
    linkage_method: str = "average",
    show_heatmap: bool = True,
    italic_labels: bool = True,
    timeout: int = 600,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Run LocARNA (`mlocarna`) structural alignment, consensus folding, and dendrogram analysis.

    `records`: list of dicts containing at least `label_key` and `seq_key`.
    Automatically falls back to MAFFT + RNAalifold if `mlocarna` is missing or fails.
    """
    step = progress or (lambda _f, _t: None)

    valid = []
    for r in records:
        sq = clean_rna(r.get(seq_key, ""))
        if len(sq) >= 10:
            valid.append((str(r.get(label_key, r.get("species", r.get("organism", "Seq")))), sq))

    if len(valid) < 2:
        return {"error": "LocARNA & consensus analysis require at least 2 non-empty sequences."}

    labels = _unique_labels([v[0] for v in valid])
    seq_ids = [f"S{i:03d}" for i in range(1, len(valid) + 1)]
    id_map = dict(zip(seq_ids, labels))
    safe_records = [(sid, sq) for sid, (_, sq) in zip(seq_ids, valid)]
    max_seq_len = max(len(sq) for _, sq in safe_records)

    mlocarna_bin = find_binary("mlocarna")
    rnaplot_bin = find_binary("RNAplot")

    aligned_safe: list[tuple[str, str]] = []
    ss_cons = ""
    cons_mfe: float | None = None
    covar_energy: float | None = None
    score_matrix: list[list[float]] | None = None
    newick_raw = ""
    aln_text = ""
    stk_text = ""
    engine_used = ""
    warnings_list: list[str] = []

    if mlocarna_bin:
        step(0.10, f"Running LocARNA (mlocarna) on {len(valid)} sequences…")
        supported = _mlocarna_supported_flags(mlocarna_bin)
        with tempfile.TemporaryDirectory() as tmpdir:
            in_fa = Path(tmpdir) / "input.fa"
            out_dir = Path(tmpdir) / "locarna_out"
            in_fa.write_text(
                "".join(f">{sid}\n{sq}\n" for sid, sq in safe_records),
                encoding="utf-8",
            )
            cmd = [mlocarna_bin, f"--tgtdir={out_dir}"]
            if "--threads" in supported:
                cmd.append(f"--threads={max(1, int(threads))}")
            if "--stockholm" in supported:
                cmd.append("--stockholm")
            if "--min-prob" in supported and min_prob:
                cmd.append(f"--min-prob={min_prob}")

            # Automatic speed/memory tuning for long RNAs (12S / 16S rRNAs)
            eff_max_diff = max_diff
            eff_span = plfold_span
            if max_seq_len > 220:
                if eff_max_diff is None:
                    eff_max_diff = 60
                if eff_span is None:
                    eff_span = 150
            if eff_max_diff and "--max-diff" in supported:
                cmd.append(f"--max-diff={int(eff_max_diff)}")
            if eff_span and "--plfold-span" in supported:
                cmd.append(f"--plfold-span={int(eff_span)}")
                if "--plfold-winsize" in supported:
                    cmd.append(f"--plfold-winsize={int(eff_span) + 100}")
            cmd.append(str(in_fa))

            try:
                proc = run_tool(cmd, cwd=tmpdir, timeout=timeout)
                res_dir = out_dir / "results"
                aln_file = res_dir / "result.aln"
                stk_file = res_dir / "result.stk"
                mat_file = res_dir / "result.matrix"
                tree_file = res_dir / "result.tree"

                if aln_file.exists():
                    aln_text = aln_file.read_text(encoding="utf-8", errors="ignore")
                    aligned_safe, ss_cons, cons_mfe, covar_energy = parse_clustal_aln(aln_text)
                if stk_file.exists():
                    stk_text = stk_file.read_text(encoding="utf-8", errors="ignore")
                    stk_aligned, stk_ss = parse_stockholm(stk_text)
                    if not aligned_safe and stk_aligned:
                        aligned_safe = stk_aligned
                    if not ss_cons and stk_ss:
                        ss_cons = stk_ss
                if mat_file.exists():
                    score_matrix = parse_locarna_matrix(
                        mat_file.read_text(encoding="utf-8", errors="ignore"), seq_ids
                    )
                if tree_file.exists():
                    newick_raw = tree_file.read_text(encoding="utf-8", errors="ignore").strip()

                if aligned_safe:
                    engine_used = "LocARNA (mlocarna + RNAalifold)"
                else:
                    err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
                    warnings_list.append(
                        f"mlocarna did not produce an alignment (exit {proc.returncode}: {err_tail}); "
                        "fell back to MAFFT + RNAalifold."
                    )
            except subprocess.TimeoutExpired:
                warnings_list.append(
                    f"mlocarna exceeded timeout ({timeout} s); fell back to MAFFT + RNAalifold."
                )
            except Exception as exc:
                warnings_list.append(f"mlocarna error ({exc}); fell back to MAFFT + RNAalifold.")
    else:
        warnings_list.append("mlocarna executable not found; using MAFFT + RNAalifold fallback.")

    # Fallback alignment if mlocarna did not yield one
    if not aligned_safe:
        step(0.45, "Running fallback alignment (MAFFT + RNAalifold)…")
        aligned_safe = _run_mafft_fallback(safe_records, timeout=min(timeout, 240))
        engine_used = "MAFFT + RNAalifold (LocARNA fallback)"

    # Ensure sequence order matches seq_ids
    aln_by_id = dict(aligned_safe)
    ordered_aligned_safe = [(sid, aln_by_id[sid]) for sid in seq_ids if sid in aln_by_id]
    if len(ordered_aligned_safe) < 2:
        return {"error": "Alignment produced fewer than 2 sequences."}

    # Ensure consensus structure exists via RNAalifold if mlocarna didn't emit alifold line
    if not ss_cons or set(ss_cons) <= {"."}:
        step(0.60, "Computing consensus structure (RNAalifold)…")
        ali_ss, ali_mfe, ali_cov = _run_rnaalifold(ordered_aligned_safe)
        if ali_ss:
            ss_cons = ali_ss
            if cons_mfe is None:
                cons_mfe = ali_mfe
            if covar_energy is None:
                covar_energy = ali_cov

    # Map sequence IDs back to human-readable species/gene labels
    aligned_labeled = [(id_map[sid], sq) for sid, sq in ordered_aligned_safe]
    present_ids = [sid for sid, _ in ordered_aligned_safe]
    present_labels = [id_map[sid] for sid in present_ids]

    # Build readable Clustal & Stockholm outputs with real labels
    if not aln_text:
        pad_w = max(len(lbl) for lbl in present_labels) + 2
        aln_lines = ["CLUSTAL W multiple sequence alignment (MitoSuite)", ""]
        for lbl, sq in aligned_labeled:
            safe_lbl = lbl.replace(" ", "_")
            aln_lines.append(f"{safe_lbl:<{pad_w}} {sq}")
        if ss_cons:
            aln_lines.append(f"{'SS_cons':<{pad_w}} {ss_cons}")
        aln_text = "\n".join(aln_lines) + "\n"
    else:
        # Replace safe IDs with readable tokens in exported Clustal text
        for sid in sorted(id_map, key=len, reverse=True):
            aln_text = re.sub(
                rf"(?m)^{re.escape(sid)}(\s+)",
                lambda m, _lbl=id_map[sid].replace(" ", "_"): _lbl + m.group(1),
                aln_text,
            )

    if not stk_text:
        stk_lines = ["# STOCKHOLM 1.0", f"#=GF ID {title.replace(' ', '_')}"]
        for lbl, sq in aligned_labeled:
            stk_lines.append(f"{lbl.replace(' ', '_')}  {sq}")
        if ss_cons:
            stk_lines.append(f"#=GC SS_cons  {ss_cons}")
        stk_lines.append("//")
        stk_text = "\n".join(stk_lines) + "\n"
    else:
        for sid in sorted(id_map, key=len, reverse=True):
            stk_text = re.sub(
                rf"(?m)^{re.escape(sid)}(\s+)",
                lambda m, _lbl=id_map[sid].replace(" ", "_"): _lbl + m.group(1),
                stk_text,
            )

    # Step 2: Consensus statistics & annotated 2D SVG
    step(0.75, "Drawing consensus secondary structure…")
    consensus = compute_consensus_stats(
        aligned_labeled, ss_cons, max_gap_frac=max_gap_frac,
        mfe=cons_mfe, covar_energy=covar_energy,
    )
    consensus_svg = render_consensus_svg(consensus, title=title, rnaplot_bin=rnaplot_bin)

    # Step 3: Distance/score matrix + LocARNA dendrogram
    step(0.88, "Building LocARNA structural dendrogram…")
    if score_matrix is not None and len(score_matrix) == len(present_labels):
        dist_matrix = score_matrix_to_distance(score_matrix)
        matrix_kind = "LocARNA pairwise alignment score"
    else:
        score_matrix, dist_matrix = compute_alignment_distance_matrix(aligned_labeled, ss_cons)
        matrix_kind = "Sequence-structure similarity (%)"

    newick_mapped = remap_newick(newick_raw, id_map) if newick_raw else ""
    dend = render_locarna_dendrogram(
        present_labels,
        dist_matrix=dist_matrix,
        score_matrix=score_matrix,
        newick_str=newick_mapped,
        title=f"LocARNA Dendrogram — {title}",
        subtitle=f"{engine_used} · {len(present_labels)} sequences · {matrix_kind}",
        show_heatmap=show_heatmap,
        linkage_method=linkage_method,
        italic_labels=italic_labels,
    )
    step(1.0, "Done")

    return {
        "error": "",
        "engine": engine_used,
        "warnings": warnings_list,
        "title": title,
        "labels": present_labels,
        "aligned_seqs": aligned_labeled,
        "ss_cons_raw": ss_cons,
        "clustal_aln": aln_text,
        "stockholm_stk": stk_text,
        "consensus": consensus,
        "consensus_svg": consensus_svg,
        "score_matrix": score_matrix,
        "dist_matrix": dist_matrix,
        "matrix_kind": matrix_kind,
        "newick": dend["newick"],
        "dendrogram_svg": dend["svg"],
        "dendrogram_png": dend["png"],
        "leaf_order": dend["leaf_order"],
    }


# ==============================================================================
# 8. PUBLICATION SUPPLEMENT PLATE BUILDER & MULTI-PAGE PDF EXPORT
# ==============================================================================
PAPER_MM = {
    "A4": (210.0, 297.0),
    "Letter": (215.9, 279.4),
}


def _svg_data_uri(svg_str: str) -> str:
    clean = svg_for_download(svg_str)
    b64 = base64.b64encode(clean.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _png_data_uri(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _chunk(seq: list, size: int) -> list[list]:
    size = max(1, int(size))
    return [seq[i:i + size] for i in range(0, len(seq), size)]


def build_trna_supplement_pages(
    folded_items: list[dict[str, Any]],
    layout_mode: str = "per_species",
    cols: int = 4,
    rows: int = 6,
    fig_prefix: str = "Supplementary Figure S",
    consensus_items: list[dict[str, Any]] | None = None,
    locarna_results: list[dict[str, Any]] | None = None,
    include_consensus_plate: bool = True,
    include_dendrogram: bool = True,
    show_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Build structured page definitions for a publication-ready tRNA supplementary PDF.

    `layout_mode`:
      - "per_species": One page per species containing all of its tRNAs (default for multi-species)
      - "single_page": Organize all selected tRNAs onto a single page
      - "consensus_only": Only consensus structure plate (+ optional dendrogram)
    """
    pages: list[dict[str, Any]] = []
    fig_num = 1
    per_page = max(1, cols * rows)

    # 1. Optional Consensus Plate (all consensus tRNA structures on 1 page)
    if include_consensus_plate and consensus_items:
        valid_cons = [c for c in consensus_items if c.get("consensus_svg")]
        for chunk_idx, grp in enumerate(_chunk(valid_cons, per_page), 1):
            suffix = f" (part {chunk_idx})" if len(valid_cons) > per_page else ""
            panels = []
            for c in grp:
                st_info = c.get("consensus", {}).get("stats", {})
                meta = (
                    f"N={st_info.get('n_seqs', '?')} · {st_info.get('consensus_length', '?')} nt · "
                    f"Cons {st_info.get('mean_conservation_pct', 0):.0f}%"
                )
                if st_info.get("consensus_mfe") is not None:
                    meta += f" · ΔG {st_info['consensus_mfe']:.1f}"
                panels.append({
                    "title": c.get("gene", c.get("title", "tRNA")),
                    "meta": meta if show_metadata else "",
                    "svg": c["consensus_svg"],
                })
            pages.append({
                "kind": "grid",
                "figure_label": f"{fig_prefix}{fig_num}",
                "title": f"Consensus Mitochondrial tRNA Secondary Structures{suffix}",
                "italic_species": "",
                "subtitle": (
                    f"{len(grp)} consensus tRNA structure(s) · LocARNA / RNAalifold · "
                    "nucleotides colored by conservation, base pairs by covariation"
                ),
                "cols": min(cols, max(1, len(grp))),
                "rows": math.ceil(len(grp) / min(cols, max(1, len(grp)))),
                "panels": panels,
            })
            fig_num += 1

    # 2. Optional LocARNA Dendrogram page(s)
    if include_dendrogram and locarna_results:
        for lr in locarna_results:
            if lr.get("dendrogram_svg") or lr.get("dendrogram_png"):
                pages.append({
                    "kind": "feature",
                    "figure_label": f"{fig_prefix}{fig_num}",
                    "title": f"LocARNA Structural Alignment & Dendrogram — {lr.get('title', 'tRNA')}",
                    "italic_species": "",
                    "subtitle": (
                        f"{lr.get('engine', 'LocARNA')} · {len(lr.get('labels', []))} sequences · "
                        f"{lr.get('matrix_kind', '')}"
                    ),
                    "svg": lr.get("dendrogram_svg", ""),
                    "png": lr.get("dendrogram_png", b""),
                    "secondary_svg": lr.get("consensus_svg", "") if not include_consensus_plate else "",
                })
                fig_num += 1

    # 3. Individual tRNA structure pages
    if layout_mode != "consensus_only" and folded_items:
        if layout_mode == "single_page":
            sorted_all = sorted(
                folded_items,
                key=lambda x: (str(x.get("species", "")), trna_sort_key(x.get("gene", x.get("name", "")), x.get("start", 0))),
            )
            n_tot = len(sorted_all)
            eff_cols = max(1, math.ceil(math.sqrt(n_tot * 0.85))) if n_tot > per_page else min(cols, max(1, n_tot))
            eff_rows = max(1, math.ceil(n_tot / eff_cols))
            species_set = list(dict.fromkeys(str(x.get("species", "")) for x in sorted_all))
            sp_title = species_set[0] if len(species_set) == 1 else f"{len(species_set)} species"
            panels = []
            for it in sorted_all:
                gene_lbl = it.get("gene") or it.get("name", "tRNA")
                ac = f" ({it['anticodon']})" if it.get("anticodon") else ""
                sp_prefix = f"{it.get('species', '')} · " if len(species_set) > 1 else ""
                mfe_val = it.get("mfe")
                mfe_txt = f" · ΔG {mfe_val:.1f}" if isinstance(mfe_val, (int, float)) else ""
                panels.append({
                    "title": f"{gene_lbl}{ac}",
                    "subtitle_italic": sp_prefix.rstrip(" · ") if len(species_set) > 1 else "",
                    "meta": f"{len(it.get('sequence', ''))} nt{mfe_txt}" if show_metadata else "",
                    "svg": it.get("svg", ""),
                })
            pages.append({
                "kind": "grid",
                "figure_label": f"{fig_prefix}{fig_num}",
                "title": "Mitochondrial tRNA Secondary Structures" if len(species_set) == 1 else f"Mitochondrial tRNA Secondary Structures ({sp_title})",
                "italic_species": species_set[0] if len(species_set) == 1 else "",
                "subtitle": f"{n_tot} tRNA structures organized on a single publication plate",
                "cols": eff_cols,
                "rows": eff_rows,
                "panels": panels,
            })
            fig_num += 1
        else:
            # One page per species with all its tRNAs
            by_species: dict[str, list[dict[str, Any]]] = {}
            for it in folded_items:
                sp = str(it.get("species") or it.get("organism") or "Unknown Species")
                by_species.setdefault(sp, []).append(it)

            for sp, items in by_species.items():
                items_sorted = sorted(
                    items,
                    key=lambda x: trna_sort_key(x.get("gene", x.get("name", "")), x.get("start", 0)),
                )
                chunks = _chunk(items_sorted, per_page)
                for p_idx, grp in enumerate(chunks, 1):
                    cont = f" (cont. {p_idx}/{len(chunks)})" if len(chunks) > 1 else ""
                    eff_cols = min(cols, max(1, len(grp)))
                    eff_rows = max(1, math.ceil(len(grp) / eff_cols))
                    panels = []
                    for it in grp:
                        gene_lbl = it.get("gene") or it.get("name", "tRNA")
                        ac = f" ({it['anticodon']})" if it.get("anticodon") else ""
                        mfe_val = it.get("mfe")
                        mfe_txt = f" · ΔG {mfe_val:.1f}" if isinstance(mfe_val, (int, float)) else ""
                        coord_txt = f" · {it['start']}–{it['end']}({it.get('strand', '+')})" if it.get("start") else ""
                        panels.append({
                            "title": f"{gene_lbl}{ac}",
                            "meta": (f"{len(it.get('sequence', ''))} nt{mfe_txt}{coord_txt}") if show_metadata else "",
                            "svg": it.get("svg", ""),
                        })
                    pages.append({
                        "kind": "grid",
                        "figure_label": f"{fig_prefix}{fig_num}",
                        "title": f"Mitochondrial tRNA Secondary Structures{cont}",
                        "italic_species": sp,
                        "subtitle": f"{len(grp)} of {len(items_sorted)} tRNA genes · predicted secondary structures",
                        "cols": eff_cols,
                        "rows": eff_rows,
                        "panels": panels,
                    })
                    fig_num += 1

    return pages


def build_rrna_supplement_pages(
    folded_items: list[dict[str, Any]],
    layout_mode: str = "per_species",
    fig_prefix: str = "Supplementary Figure S",
    consensus_results: list[dict[str, Any]] | None = None,
    include_consensus: bool = True,
    include_dendrogram: bool = True,
    show_metadata: bool = True,
) -> list[dict[str, Any]]:
    """Build structured page definitions for a publication-ready rRNA supplementary PDF.

    `layout_mode`:
      - "per_species": One page per species showing 12S and 16S rRNA together
      - "single_page": All selected rRNA structures organized on one single page
      - "one_per_page": Full-page high-detail view (1 rRNA structure per page)
      - "consensus_only": Only consensus structure & LocARNA dendrogram pages
    """
    pages: list[dict[str, Any]] = []
    fig_num = 1

    # 1. Consensus structure & LocARNA dendrogram pages
    if consensus_results:
        for res in consensus_results:
            gene = res.get("title", "rRNA")
            if include_consensus and res.get("consensus_svg"):
                st_info = res.get("consensus", {}).get("stats", {})
                mfe_txt = f" · Consensus ΔG {st_info['consensus_mfe']:.2f} kcal/mol" if st_info.get("consensus_mfe") is not None else ""
                pages.append({
                    "kind": "feature",
                    "figure_label": f"{fig_prefix}{fig_num}",
                    "title": f"Consensus Secondary Structure — {gene}",
                    "italic_species": "",
                    "subtitle": (
                        f"{res.get('engine', 'LocARNA')} · N = {st_info.get('n_seqs', '?')} seqs · "
                        f"{st_info.get('consensus_length', '?')} nt · "
                        f"Mean conservation {st_info.get('mean_conservation_pct', 0):.1f}%{mfe_txt}"
                    ),
                    "svg": res["consensus_svg"],
                    "png": b"",
                })
                fig_num += 1
            if include_dendrogram and (res.get("dendrogram_svg") or res.get("dendrogram_png")):
                pages.append({
                    "kind": "feature",
                    "figure_label": f"{fig_prefix}{fig_num}",
                    "title": f"LocARNA Structural Dendrogram — {gene}",
                    "italic_species": "",
                    "subtitle": (
                        f"{res.get('engine', 'LocARNA')} · {len(res.get('labels', []))} sequences · "
                        f"{res.get('matrix_kind', '')}"
                    ),
                    "svg": res.get("dendrogram_svg", ""),
                    "png": res.get("dendrogram_png", b""),
                })
                fig_num += 1

    # 2. Individual rRNA structure pages
    valid_items = [it for it in folded_items if it.get("svg_content") or it.get("svg")]
    if layout_mode == "consensus_only" or not valid_items:
        return pages

    def _panel_for(it: dict[str, Any], include_species: bool = False) -> dict[str, Any]:
        svg_s = it.get("svg_content") or it.get("svg") or ""
        seq_len = len(it.get("sequence", ""))
        mfe_v = it.get("mfe")
        mfe_txt = f"ΔG {mfe_v:.2f} kcal/mol" if isinstance(mfe_v, (int, float)) else ""
        gc_txt = f" · GC {it['gc_percent']:.1f}%" if it.get("gc_percent") is not None else ""
        coord = f" · {it['start']}–{it['end']}({it.get('strand', '+')})" if it.get("start") else ""
        return {
            "title": it.get("standard_name", "rRNA"),
            "subtitle_italic": it.get("organism", "") if include_species else "",
            "meta": f"{seq_len} nt{gc_txt} · {mfe_txt}{coord}" if show_metadata else "",
            "svg": svg_s,
        }

    if layout_mode == "single_page":
        n_tot = len(valid_items)
        cols = 1 if n_tot == 1 else (2 if n_tot <= 6 else 3)
        rows = max(1, math.ceil(n_tot / cols))
        pages.append({
            "kind": "grid",
            "figure_label": f"{fig_prefix}{fig_num}",
            "title": "Mitochondrial rRNA Secondary Structures",
            "italic_species": "",
            "subtitle": f"{n_tot} rRNA secondary structures organized on a single publication plate",
            "cols": cols,
            "rows": rows,
            "panels": [_panel_for(it, include_species=True) for it in valid_items],
        })
    elif layout_mode == "one_per_page":
        for it in valid_items:
            p = _panel_for(it, include_species=False)
            pages.append({
                "kind": "feature",
                "figure_label": f"{fig_prefix}{fig_num}",
                "title": f"{it.get('standard_name', 'rRNA')} Secondary Structure",
                "italic_species": it.get("organism", ""),
                "subtitle": p["meta"],
                "svg": p["svg"],
                "png": b"",
            })
            fig_num += 1
    else:
        # per_species: 1 page per species with 12S and 16S together
        by_species: dict[str, list[dict[str, Any]]] = {}
        for it in valid_items:
            sp = str(it.get("organism") or it.get("species") or "Unknown Species")
            by_species.setdefault(sp, []).append(it)
        for sp, items in by_species.items():
            items_sorted = sorted(items, key=lambda x: str(x.get("standard_name", "")))
            cols = 1 if len(items_sorted) == 1 else 2
            rows = max(1, math.ceil(len(items_sorted) / cols))
            pages.append({
                "kind": "grid",
                "figure_label": f"{fig_prefix}{fig_num}",
                "title": "Mitochondrial rRNA Secondary Structures (12S & 16S)",
                "italic_species": sp,
                "subtitle": f"{len(items_sorted)} rRNA gene(s)",
                "cols": cols,
                "rows": rows,
                "panels": [_panel_for(it, include_species=False) for it in items_sorted],
            })
            fig_num += 1

    return pages


def build_supplement_html(
    pages: list[dict[str, Any]],
    paper_size: str = "A4",
    orientation: str = "portrait",
    doc_title: str = "MitoSuite RNA Secondary Structures Supplement",
) -> str:
    """Render structured supplement pages into print-engineered HTML (for preview & vector PDF)."""
    base_w, base_h = PAPER_MM.get(paper_size, PAPER_MM["A4"])
    if orientation.lower() == "landscape":
        page_w, page_h = base_h, base_w
    else:
        page_w, page_h = base_w, base_h
    margin_mm = 10.0
    inner_w = page_w - 2 * margin_mm
    inner_h = page_h - 2 * margin_mm
    total_pages = len(pages)

    css = f"""
    @page {{
        size: {paper_size} {orientation.lower()};
        margin: {margin_mm}mm;
    }}
    * {{ box-sizing: border-box; }}
    html, body {{
        margin: 0;
        padding: 0;
        background: #f1f5f9;
        font-family: 'DejaVu Sans', Arial, Helvetica, sans-serif;
        color: #0f172a;
    }}
    .suppl-page {{
        width: {inner_w:.1f}mm;
        height: {inner_h:.1f}mm;
        margin: 12px auto;
        padding: 3mm;
        background: #ffffff;
        box-shadow: 0 2px 12px rgba(15, 23, 42, 0.12);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        overflow: hidden;
        page-break-after: always;
        break-after: page;
    }}
    .suppl-page:last-child {{
        page-break-after: auto;
        break-after: auto;
    }}
    .page-header {{
        border-bottom: 1.4pt solid #1e3a8a;
        padding-bottom: 2.2mm;
        margin-bottom: 2.5mm;
        flex: 0 0 auto;
    }}
    .page-title {{
        font-size: 11pt;
        font-weight: 700;
        color: #0f172a;
        margin: 0;
        line-height: 1.25;
    }}
    .page-title .fig-lbl {{
        color: #1e3a8a;
    }}
    .page-title i {{
        font-style: italic;
        font-weight: 700;
    }}
    .page-sub {{
        font-size: 7.8pt;
        color: #475569;
        margin: 1mm 0 0 0;
    }}
    .panel-grid {{
        flex: 1 1 auto;
        display: grid;
        gap: 2.2mm;
        min-height: 0;
    }}
    .panel {{
        border: 0.6pt solid #cbd5e1;
        border-radius: 2mm;
        padding: 1.6mm;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: space-between;
        overflow: hidden;
        min-height: 0;
        background: #ffffff;
    }}
    .panel-head {{
        text-align: center;
        width: 100%;
        flex: 0 0 auto;
        margin-bottom: 0.8mm;
    }}
    .panel-title {{
        font-size: 8.2pt;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.15;
    }}
    .panel-sp {{
        font-size: 7.2pt;
        font-style: italic;
        color: #334155;
    }}
    .panel-img-wrap {{
        flex: 1 1 auto;
        width: 100%;
        min-height: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        overflow: hidden;
    }}
    .panel-img-wrap img {{
        max-width: 100%;
        max-height: 100%;
        width: auto;
        height: auto;
        object-fit: contain;
    }}
    .panel-meta {{
        font-size: 6.4pt;
        color: #475569;
        text-align: center;
        margin-top: 0.6mm;
        flex: 0 0 auto;
        line-height: 1.15;
    }}
    .feature-body {{
        flex: 1 1 auto;
        min-height: 0;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 3mm;
        overflow: hidden;
        padding: 1.5mm;
    }}
    .feature-body img {{
        max-width: 100%;
        max-height: 100%;
        object-fit: contain;
    }}
    .page-footer {{
        flex: 0 0 auto;
        border-top: 0.6pt solid #e2e8f0;
        margin-top: 2mm;
        padding-top: 1.2mm;
        display: flex;
        justify-content: space-between;
        font-size: 7pt;
        color: #64748b;
    }}
    @media print {{
        html, body {{ background: #ffffff; }}
        .suppl-page {{
            margin: 0;
            box-shadow: none;
            width: 100%;
            height: {inner_h - 0.5:.1f}mm;
            padding: 0;
        }}
    }}
    """

    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(doc_title)}</title>",
        f"<style>{css}</style></head><body>",
    ]

    for p_idx, page in enumerate(pages, 1):
        fig_lbl = html.escape(page.get("figure_label", f"Page {p_idx}"))
        title_txt = html.escape(page.get("title", ""))
        sp_txt = page.get("italic_species", "")
        sp_html = f" — <i>{html.escape(sp_txt)}</i>" if sp_txt else ""
        sub_txt = html.escape(page.get("subtitle", ""))

        parts.append("<section class='suppl-page'>")
        parts.append(
            "<header class='page-header'>"
            f"<div class='page-title'><span class='fig-lbl'>{fig_lbl}.</span> {title_txt}{sp_html}</div>"
            + (f"<div class='page-sub'>{sub_txt}</div>" if sub_txt else "")
            + "</header>"
        )

        if page.get("kind") == "feature":
            parts.append("<div class='feature-body'>")
            if page.get("svg"):
                parts.append(f"<img src='{_svg_data_uri(page['svg'])}' alt='{title_txt}'/>")
            elif page.get("png"):
                parts.append(f"<img src='{_png_data_uri(page['png'])}' alt='{title_txt}'/>")
            if page.get("secondary_svg"):
                parts.append(
                    f"<img style='max-height:46%;' src='{_svg_data_uri(page['secondary_svg'])}' alt='Consensus'/>"
                )
            parts.append("</div>")
        else:
            cols = max(1, int(page.get("cols", 4)))
            rows = max(1, int(page.get("rows", 1)))
            parts.append(
                f"<div class='panel-grid' style='grid-template-columns:repeat({cols}, minmax(0, 1fr)); "
                f"grid-template-rows:repeat({rows}, minmax(0, 1fr));'>"
            )
            for pnl in page.get("panels", []):
                p_title = html.escape(str(pnl.get("title", "")))
                p_sp = pnl.get("subtitle_italic", "")
                p_meta = html.escape(str(pnl.get("meta", "")))
                img_html = (
                    f"<img src='{_svg_data_uri(pnl['svg'])}' alt='{p_title}'/>"
                    if pnl.get("svg")
                    else "<span style='color:#94a3b8;font-size:8pt;'>No SVG</span>"
                )
                parts.append(
                    "<div class='panel'>"
                    "<div class='panel-head'>"
                    f"<div class='panel-title'>{p_title}</div>"
                    + (f"<div class='panel-sp'>{html.escape(p_sp)}</div>" if p_sp else "")
                    + "</div>"
                    f"<div class='panel-img-wrap'>{img_html}</div>"
                    + (f"<div class='panel-meta'>{p_meta}</div>" if p_meta else "")
                    + "</div>"
                )
            parts.append("</div>")

        parts.append(
            "<footer class='page-footer'>"
            f"<span>{html.escape(doc_title)}</span>"
            f"<span>Page {p_idx} of {total_pages}</span>"
            "</footer>"
            "</section>"
        )

    parts.append("</body></html>")
    return "\n".join(parts)


def render_supplement_pdf(
    html_text: str,
    pages: list[dict[str, Any]] | None = None,
    paper_size: str = "A4",
    orientation: str = "portrait",
    timeout: int = 180,
) -> tuple[bytes | None, str]:
    """Render the multi-page supplementary plate into a single PDF file.

    1. Primary path: Headless Chrome via `common.report.to_pdf` (true vector SVG PDF!).
    2. Fallback path: `matplotlib.backends.backend_pdf.PdfPages` + `cairosvg` rasterization.
    Returns (pdf_bytes_or_None, engine_description).
    """
    # Primary: true vector PDF via headless Chrome
    try:
        from common import report as _report
        pdf_bytes = _report.to_pdf(html_text, timeout=timeout)
        if pdf_bytes and pdf_bytes.startswith(b"%PDF"):
            return pdf_bytes, "Headless Chrome (vector PDF)"
    except Exception:
        pass

    # Fallback: matplotlib PdfPages + cairosvg
    if not pages:
        return None, "Headless Chrome unavailable and no structured pages provided for fallback."
    try:
        import cairosvg
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        from PIL import Image

        base_w, base_h = PAPER_MM.get(paper_size, PAPER_MM["A4"])
        if orientation.lower() == "landscape":
            w_in, h_in = base_h / 25.4, base_w / 25.4
        else:
            w_in, h_in = base_w / 25.4, base_h / 25.4

        def _svg_to_pil(svg_s: str, dpi_px: int = 900):
            png_data = cairosvg.svg2png(bytestring=svg_for_download(svg_s).encode("utf-8"), output_width=dpi_px)
            return Image.open(io.BytesIO(png_data)).convert("RGBA")

        buf = io.BytesIO()
        with PdfPages(buf) as pdf:
            for p_idx, page in enumerate(pages, 1):
                fig = plt.figure(figsize=(w_in, h_in), facecolor="white")
                fig_lbl = page.get("figure_label", f"Page {p_idx}")
                title_line = f"{fig_lbl}. {page.get('title', '')}"
                if page.get("italic_species"):
                    title_line += f" — {page['italic_species']}"
                fig.suptitle(title_line, fontsize=11, fontweight="bold", y=0.97, color="#0f172a")
                if page.get("subtitle"):
                    fig.text(0.5, 0.94, page["subtitle"], ha="center", va="top", fontsize=8, color="#475569")

                if page.get("kind") == "feature":
                    ax = fig.add_axes([0.05, 0.06, 0.90, 0.84])
                    ax.axis("off")
                    if page.get("png"):
                        img = Image.open(io.BytesIO(page["png"]))
                        ax.imshow(img)
                    elif page.get("svg"):
                        ax.imshow(_svg_to_pil(page["svg"], dpi_px=1400))
                else:
                    cols = max(1, int(page.get("cols", 4)))
                    rows = max(1, int(page.get("rows", 1)))
                    gs = fig.add_gridspec(
                        rows, cols, left=0.04, right=0.96, top=0.91, bottom=0.05,
                        wspace=0.14, hspace=0.28,
                    )
                    for idx, pnl in enumerate(page.get("panels", [])):
                        r, c = divmod(idx, cols)
                        if r >= rows:
                            break
                        ax = fig.add_subplot(gs[r, c])
                        ax.axis("off")
                        if pnl.get("svg"):
                            ax.imshow(_svg_to_pil(pnl["svg"], dpi_px=550))
                        ax.set_title(pnl.get("title", ""), fontsize=7.5, fontweight="bold", pad=2)
                        if pnl.get("meta"):
                            ax.text(
                                0.5, -0.05, pnl["meta"], transform=ax.transAxes,
                                ha="center", va="top", fontsize=5.8, color="#475569",
                            )
                fig.text(0.96, 0.018, f"Page {p_idx} of {len(pages)}", ha="right", fontsize=7, color="#64748b")
                pdf.savefig(fig, dpi=200)
                plt.close(fig)
        return buf.getvalue(), "Matplotlib + CairoSVG fallback PDF"
    except Exception as exc:
        return None, f"PDF generation unavailable ({exc}). Download the print-ready HTML and print to PDF."


def export_svgs_zip(
    individual_items: list[dict[str, Any]] | None = None,
    consensus_items: list[dict[str, Any]] | None = None,
    locarna_results: list[dict[str, Any]] | None = None,
) -> bytes:
    """Bundle individual SVGs, consensus SVGs, dendrograms, alignments, and Newick trees into a ZIP."""
    buf = io.BytesIO()
    used_names: set[str] = set()

    def _safe_name(base: str, ext: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_") or "item"
        cand = f"{clean}.{ext}"
        k = 2
        while cand in used_names:
            cand = f"{clean}_{k}.{ext}"
            k += 1
        used_names.add(cand)
        return cand

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for it in individual_items or []:
            svg = it.get("svg") or it.get("svg_content") or ""
            if svg:
                sp = it.get("species") or it.get("organism") or "species"
                gn = it.get("gene") or it.get("standard_name") or it.get("name") or "rna"
                zf.writestr(f"individual/{_safe_name(f'{sp}_{gn}', 'svg')}", svg_for_download(svg))

        for c in consensus_items or []:
            if c.get("consensus_svg"):
                gn = c.get("gene") or c.get("title") or "consensus"
                zf.writestr(f"consensus/{_safe_name(f'{gn}_consensus', 'svg')}", svg_for_download(c["consensus_svg"]))

        for lr in locarna_results or []:
            gn = lr.get("gene") or lr.get("title") or "locarna"
            if lr.get("consensus_svg"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_consensus', 'svg')}", svg_for_download(lr["consensus_svg"]))
            if lr.get("dendrogram_svg"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_dendrogram', 'svg')}", svg_for_download(lr["dendrogram_svg"]))
            if lr.get("dendrogram_png"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_dendrogram', 'png')}", lr["dendrogram_png"])
            if lr.get("newick"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_tree', 'nwk')}", lr["newick"])
            if lr.get("clustal_aln"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_alignment', 'aln')}", lr["clustal_aln"])
            if lr.get("stockholm_stk"):
                zf.writestr(f"locarna/{_safe_name(f'{gn}_alignment', 'stk')}", lr["stockholm_stk"])

    return buf.getvalue()
