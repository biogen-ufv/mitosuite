"""Figures of the species delimitation tool: the summary figure (tree + one bar column per method),
the ordered distance heatmap, and the programs' own SVG graphics with the real sequence names."""
from __future__ import annotations

import glob
import html
import os
import re

import numpy as np

METHOD_COLORS = {"ASAP": "#1d4ed8", "ABGD": "#0f766e", "mPTP": "#b45309", "PTP": "#a16207",
                 "Threshold": "#7c3aed", "Majority": "#111827", "Names in input": "#6b7280"}


# ------------------------------------------------------------------ tree ---- #
def _layout(tree):
    """x (root-to-node distance), y (leaves 0..n-1 top to bottom) of every clade of a ladderized tree."""
    tree.ladderize(reverse=True)
    leaves = tree.get_terminals()
    y = {c: i for i, c in enumerate(leaves)}
    x = {}

    def walk(c, d):
        x[c] = d
        for ch in c.clades:
            walk(ch, d + (ch.branch_length or 0.0))
    walk(tree.root, 0.0)

    def gy(c):
        if c not in y:
            y[c] = np.mean([gy(ch) for ch in c.clades])
        return y[c]
    gy(tree.root)
    return leaves, x, y


def _runs(order: list[str], part: dict):
    """Contiguous runs [(group, start, end)] of a partition along the leaf order."""
    runs, prev, start = [], None, 0
    for i, n in enumerate(order + [None]):
        g = part.get(n) if n is not None else object()
        if i and g != prev:
            runs.append((prev, start, i - 1))
            start = i
        prev = g
    return [r for r in runs if r[0] is not None]


def leaf_order(tree_file: str, idmap: dict) -> list[str]:
    from Bio import Phylo
    leaves, _, _ = _layout(Phylo.read(tree_file, "newick"))
    return [idmap.get(c.name, c.name) for c in leaves]


def summary_figure(tree_file: str, parts: dict[str, dict], idmap: dict, labels: dict | None = None,
                   support: dict | None = None):
    """Tree (FastTree ML, rooted as in the analysis) with one column of bars per method: each bar is one
    delimited species. A species split into non-adjacent pieces of the tree is drawn hatched.
    support: {sequence: text} written at the root of the mPTP species (posterior)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from Bio import Phylo

    tree = Phylo.read(tree_file, "newick")
    leaves, X, Y = _layout(tree)
    order = [idmap.get(c.name, c.name) for c in leaves]
    n = len(leaves)
    labels = labels or {}
    texts = []
    for name in order:
        lab = labels.get(name, "")
        texts.append(f"{name}  {lab}" if lab and lab.replace(" ", "_") not in name else name)
    maxlab = max(len(t) for t in texts)
    methods = list(parts)
    h = max(3.5, 0.22 * n + 1.4)
    w_tree, w_lab, w_bar = 4.5, max(1.6, 0.068 * maxlab), 0.45 * len(methods) + 0.3
    fig = plt.figure(figsize=(w_tree + w_lab + w_bar, h))
    gs = fig.add_gridspec(1, 3, width_ratios=[w_tree, w_lab, w_bar], wspace=0.0,
                          left=0.02, right=0.99, top=1 - 1.0 / h, bottom=0.55 / h)
    ax, axl, axb = (fig.add_subplot(gs[0, i]) for i in range(3))
    for a in (ax, axl, axb):
        a.set_ylim(n - 0.5, -0.5)
        a.axis("off")

    # tree (rectangular)
    xmax = max(X.values()) or 1.0
    for c in tree.find_clades(order="preorder"):
        if c.clades:
            ys = [Y[ch] for ch in c.clades]
            ax.plot([X[c], X[c]], [min(ys), max(ys)], color="#111827", lw=0.9, solid_capstyle="butt")
            for ch in c.clades:
                ax.plot([X[c], X[ch]], [Y[ch], Y[ch]], color="#111827", lw=0.9, solid_capstyle="butt")
    ax.set_xlim(-0.02 * xmax, xmax * 1.02)
    for c in leaves:                                     # dotted guide from the tip to its label
        ax.plot([X[c], xmax * 1.02], [Y[c], Y[c]], color="#d1d5db", lw=0.5, ls=":")
    if support:
        rev = {v: k for k, v in idmap.items()}
        for members, txt in support.items():
            ids = [rev.get(m, m) for m in members]
            node = tree.common_ancestor(ids) if len(ids) > 1 else None
            if node is not None:
                ax.text(X[node] - 0.005 * xmax, Y[node] - 0.25, txt, ha="right", va="bottom", fontsize=6.5,
                        color="#b45309")
    # scale bar: a round length about 1/5 of the tree depth
    sb = 10 ** np.floor(np.log10(xmax / 5)) if xmax > 0 else 0.01
    sb = sb * (5 if xmax / sb >= 25 else 2 if xmax / sb >= 10 else 1)
    ax.plot([0, sb], [n - 0.1, n - 0.1], color="#111827", lw=1.2, clip_on=False)
    ax.text(sb / 2, n + 0.15, f"{sb:g} subst./site", ha="center", va="top", fontsize=7, clip_on=False)

    # labels
    axl.set_xlim(0, 1)
    for i, t in enumerate(texts):
        axl.text(0.02, i, t, va="center", ha="left", fontsize=7.5, style="normal")

    # bars
    axb.set_xlim(-0.1, len(methods) - 0.1)
    for j, m in enumerate(methods):
        col = METHOD_COLORS.get(m, "#374151")
        runs = _runs(order, parts[m])
        count = {}
        for g, *_ in runs:
            count[g] = count.get(g, 0) + 1
        for g, a, b in runs:
            split = count[g] > 1
            axb.add_patch(Rectangle((j + 0.2, a - 0.38), 0.5, b - a + 0.76, facecolor="white" if split else col,
                                    edgecolor=col, hatch="////" if split else None, lw=0.8))
        axb.text(j + 0.45, -0.9, m.replace("Names in input", "Input names"), rotation=90, ha="center", va="bottom",
                 fontsize=8, color=col, fontweight="bold", clip_on=False)
    return fig


# --------------------------------------------------------------- heatmap ---- #
def distance_heatmap(dist, order: list[str], part: dict | None = None, title: str = ""):
    """Plotly heatmap of the distances in tree order; species of `part` outlined."""
    import plotly.graph_objects as go
    D = dist.loc[order, order]
    fig = go.Figure(go.Heatmap(z=D.values * 100, x=order, y=order, colorscale="Viridis_r",
                               colorbar=dict(title="distance<br>(%)"),
                               hovertemplate="%{y}<br>%{x}<br>%{z:.2f}%<extra></extra>"))
    if part:
        for g, a, b in _runs(order, part):
            fig.add_shape(type="rect", x0=a - 0.5, x1=b + 0.5, y0=a - 0.5, y1=b + 0.5,
                          line=dict(color="#f97316", width=2), xref="x", yref="y")
    size = max(450, 16 * len(order) + 200)
    fig.update_layout(title=title or "Pairwise distances (tree order)", height=size, width=size + 120,
                      yaxis=dict(autorange="reversed", tickfont=dict(size=9)),
                      xaxis=dict(tickfont=dict(size=9), tickangle=-60))
    return fig


# ------------------------------------------------------- program graphics ---- #
PROGRAM_SVGS = [  # (method, glob below the run folder, title)
    ("ASAP", "asap/*.svg", None),
    ("ABGD", "abgd/*.svg", None),
    ("mPTP", "mptp/ml.svg", "mPTP: maximum-likelihood delimitation"),
    ("mPTP", "mptp/mcmc.*.combined.svg", "mPTP: MCMC support"),
    ("PTP", "ptp/ml.svg", "PTP: maximum-likelihood delimitation"),
    ("PTP", "ptp/mcmc.*.combined.svg", "PTP: MCMC support"),
]
_TITLES = {"groups": "ASAP: partitions (groups)", "histogram": "ASAP: distance histogram",
           "ranks": "ASAP: ranked distances", "abgd": "ABGD: partitions per prior",
           "disthist": "ABGD: distance histogram", "rank": "ABGD: ranked distances"}


def _title(method, path):
    base = os.path.basename(path)[:-4]
    for k, t in _TITLES.items():
        if base.endswith(k) and t.startswith(method):
            return t
    return "ASAP: ASAP-scores and clustering tree" if method == "ASAP" else f"{method}: {base}"


SVG_NS = "http://www.w3.org/2000/svg"


def _num(v, default=0.0):
    try:
        return float(re.match(r"[-\d.]+", str(v)).group(0))
    except (AttributeError, ValueError, TypeError):
        return default


def _font(e) -> float:
    m = re.search(r"font-size\s*:\s*([\d.]+)", e.get("style") or "")
    return _num(e.get("font-size"), 0) or (float(m.group(1)) if m else 12.0)


def _set_font(e, fs: float) -> None:
    e.set("font-size", f"{fs:g}")
    if e.get("style"):                                   # ASAP writes it in an invalid style ('font-size :10')
        e.set("style", re.sub(r"font-size\s*:\s*[\d.]+(px)?\s*;?", "", e.get("style")))


def _rename_svg(svg: str, idmap: dict, label_font: float = 15.0, tree_width: float | None = None) -> str:
    """Puts the real names in place of S0001.. at a readable size and makes room for them: the programs sized
    the drawing for 5-letter labels in 10-12 px. Labels on the left push the rest of the drawing right; labels
    on the right widen the canvas. tree_width: compress the drawing horizontally to about this width (mPTP
    draws its tree 1900 px wide, so that the names end up tiny when the figure fits the page); only the
    coordinates are scaled, never the letters."""
    import xml.etree.ElementTree as ET
    ET.register_namespace("", SVG_NS)
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:                                # not parseable: plain substitution
        return re.sub(r"\bS\d{4}\b", lambda m: html.escape(idmap.get(m.group(0), m.group(0))), svg)
    width = _num(root.get("width"), 0) or _num((root.get("viewBox") or "0 0 0 0").split()[2], 800)
    tag = lambda e: e.tag.split("}")[-1]
    shrunk = False
    if tree_width:
        xs = [_num(e.get(k), 0) for e in root.iter() for k in ("x1", "x2", "cx") if e.get(k) is not None]
        sx = min(1.0, tree_width / max(xs)) if xs and max(xs) > 0 else 1.0
        if sx < 0.98:
            for e in root.iter():
                for k in ("x1", "x2", "cx") + (("x",) if tag(e) == "text" else ()):
                    if e.get(k) is not None:
                        e.set(k, f"{_num(e.get(k)) * sx:.1f}")
            width, shrunk = max(xs) * sx + 40, True
    left, right_end, extra_left = [], 0.0, 0.0
    for e in root.iter():
        if tag(e) == "text" and e.text and re.fullmatch(r"\s*S\d{4}\s*", e.text):
            sid = e.text.strip()
            name = idmap.get(sid, sid)
            fs0 = _font(e)
            fs = max(fs0, label_font)
            _set_font(e, fs)
            grow = max(0.0, len(name) * fs * 0.6 - len(sid) * fs0 * 0.6)
            e.text = name
            x = _num(e.get("x"), 0)
            if x < 0.3 * width:
                left.append(e)
                extra_left = max(extra_left, grow)
            else:
                right_end = max(right_end, x + len(name) * fs * 0.6 + 10)
    if extra_left:                                       # shift everything but the left labels
        g = ET.Element(f"{{{SVG_NS}}}g", {"transform": f"translate({extra_left:.0f},0)"})
        for child in list(root):
            root.remove(child)
            g.append(child)
        root.append(g)
        for e in left:                                   # labels stay where they were
            e.set("x", f"{_num(e.get('x')) - extra_left:.1f}")
    old_w = _num(root.get("width"), 0) or width
    new_w = max(width + extra_left, right_end + extra_left)
    if new_w > old_w or shrunk:
        root.set("width", f"{new_w:.0f}")
        if root.get("viewBox"):
            vb = root.get("viewBox").split()
            root.set("viewBox", f"{vb[0]} {vb[1]} {new_w:.0f} {vb[3]}")
    out = ET.tostring(root, encoding="unicode")
    # the rest (tooltips in attributes): names without quotes, which would end a JavaScript string
    return re.sub(r"\bS\d{4}\b", lambda m: html.escape(idmap.get(m.group(0), m.group(0)).replace("'", "’")), out)


def asap_partitions_figure(spart_path: str, tree_file: str | None, idmap: dict, names: dict | None = None,
                           max_partitions: int = 10):
    """ASAP's partitions drawn again (its own figure overlaps the header, uses tiny letters and has no legend):
    one column per partition, best ASAP-score first; rows in the order of the ML tree; one coloured block per
    species with its number of sequences."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    from common.delimit import parse_spart
    sp = parse_spart(spart_path)
    if not sp["assign"]:
        return None
    names = names or {}
    ks = sorted(range(len(sp["counts"])), key=lambda k: (sp["scores"][k] if sp["scores"] else k, sp["counts"][k]))
    ks = ks[:max_partitions]
    ids = list(sp["assign"])
    if tree_file and os.path.exists(tree_file):
        order_names = leaf_order(tree_file, idmap)
        rev = {v: k for k, v in idmap.items()}
        ids = [rev[n] for n in order_names if rev.get(n) in sp["assign"]] + \
              [i for i in ids if idmap.get(i, i) not in order_names]
    labels = [names.get(idmap.get(i, i), idmap.get(i, i)) for i in ids]
    n, m = len(ids), len(ks)
    maxlab = max(len(t) for t in labels)
    w_lab, col_w = max(1.8, 0.075 * maxlab), 0.62
    h = max(3.5, 0.24 * n + 1.75)
    fig = plt.figure(figsize=(w_lab + col_w * m + 0.4, h))
    ax = fig.add_axes([w_lab / (w_lab + col_w * m + 0.4), 0.7 / h, col_w * m / (w_lab + col_w * m + 0.4),
                       1 - 1.7 / h])
    ax.set_xlim(0, m)
    ax.set_ylim(n, 0)
    ax.axis("off")
    pal = plt.get_cmap("tab20").colors
    for j, k in enumerate(ks):
        groups = [sp["assign"][i][k] for i in ids]
        colour, runs, start = {}, [], 0
        for r in range(1, n + 1):
            if r == n or groups[r] != groups[start]:
                runs.append((groups[start], start, r))
                start = r
        for g, a, b in runs:
            if g not in colour:
                colour[g] = pal[len(colour) % len(pal)]
            ax.add_patch(Rectangle((j + 0.08, a + 0.04), 0.84, b - a - 0.08, facecolor=colour[g],
                                   edgecolor="#1f2937" if j == 0 else "white", lw=1.2 if j == 0 else 0.6))
            size = sum(1 for x in groups if x == g)
            if b - a >= 1:
                ax.text(j + 0.5, a + 0.5, str(size), ha="center", va="center", fontsize=7.5, color="#111827")
        score = f"{sp['scores'][k]:.1f}" if sp["scores"] else "–"
        ax.text(j + 0.5, -0.35, f"#{j + 1}\n{sp['counts'][k]} spp.\nscore {score}", ha="center", va="bottom",
                fontsize=8, fontweight="bold" if j == 0 else "normal", color="#111827", clip_on=False)
    for r, t in enumerate(labels):
        ax.text(-0.1, r + 0.5, t, ha="right", va="center", fontsize=8, clip_on=False)
    fig.text(0.01, 0.012,
             "Columns: ASAP partitions, best ASAP-score (lowest) first (#1 outlined). Each coloured block is one "
             "species of that partition and\nthe number is how many sequences it has; colours are not comparable "
             "between columns. Rows: sequences in the order of the ML tree.", fontsize=7.5, color="#374151",
             va="bottom")
    return fig


def program_svgs(work: str, idmap: dict, names: dict | None = None,
                 tree_file: str | None = None) -> list[tuple[str, str, str]]:
    """[(method, title, svg text)] with S0001.. replaced by the real names (XML-escaped). names: the name shown
    for each sequence (e.g. accession + species). ASAP's partition figure is drawn again (asap_partitions_figure)."""
    shown = {sid: (names or {}).get(n, n) for sid, n in idmap.items()}
    out = []
    for method, pat, title in PROGRAM_SVGS:
        for f in sorted(glob.glob(os.path.join(work, pat))):
            if method == "ASAP" and f.endswith(".groups.svg"):
                sp = [x for x in glob.glob(os.path.join(work, "asap", "*.spart")) if not x.endswith(".xml")]
                fig = asap_partitions_figure(sp[0], tree_file, idmap, names) if sp else None
                if fig is not None:
                    import io

                    import matplotlib.pyplot as plt
                    buf = io.StringIO()
                    fig.savefig(buf, format="svg", bbox_inches="tight")
                    plt.close(fig)
                    out.append((method, "ASAP: partitions (groups)", buf.getvalue()))
                    continue
            try:
                svg = open(f, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if "<svg" not in svg:
                continue
            svg = _rename_svg(svg.replace('font-family="Arial;"', 'font-family="Arial"'), shown,
                              tree_width=800 if method in ("mPTP", "PTP") else None)
            svg = svg.replace('font-family="Arial;"', 'font-family="Arial, Liberation Sans, sans-serif"')
            out.append((method, title or _title(method, f), svg))
    return out


def svg_to_png(svg: str, scale: float = 4.0) -> bytes | None:
    """High-resolution PNG of an SVG (cairosvg); None when it is not installed."""
    try:
        import cairosvg
    except ImportError:
        return None
    return cairosvg.svg2png(bytestring=svg.encode("utf-8"), scale=scale, background_color="white")
