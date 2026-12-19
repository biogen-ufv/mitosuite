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

_REFSEQ_PREFIX = re.compile(r"^[A-Z]{2}_\d")


def clean_species_label(text: str) -> str:
    """Remove underscores from species/tip labels while keeping RefSeq accession prefixes (e.g. NC_024682.1) intact."""
    s = str(text or "").strip()
    if not s:
        return ""
    tokens = []
    for tok in s.split():
        if _REFSEQ_PREFIX.match(tok):
            m = re.match(r"^([A-Z]{2}_\d+(?:\.\d+)?)(?:_(.+))?$", tok)
            if m and m.group(2):
                tokens.append(m.group(1))
                tokens.append(m.group(2).replace("_", " "))
            else:
                tokens.append(tok)
        else:
            tokens.append(tok.replace("_", " "))
    return " ".join(" ".join(tokens).split())


def format_tip_label(name: str, label: str = "", show_label: bool = True) -> str:
    """Format a tree/plot tip label cleanly without underscores, rescuing truncated 16-char LOCUS prefixes
    when the full organism name is in `label`."""
    cname = clean_species_label(name)
    clab = clean_species_label(label)
    if not clab:
        return cname
    clow, llow = cname.lower(), clab.lower()
    if llow in clow:
        return cname
    if llow.startswith(clow) and len(clow) >= 6:
        return clab
    return f"{cname}  {clab}" if show_label else cname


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
                   support: dict | None = None, show_labels: bool = True, italic: bool = True):
    """Tree (FastTree ML, rooted as in the analysis) with one column of bars per method: each bar is one
    delimited species. A species split into non-adjacent pieces of the tree is drawn hatched.
    support: {members_tuple: text} written at the root of the mPTP species (posterior)."""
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
    texts = [format_tip_label(name, labels.get(name, ""), show_label=show_labels) for name in order]
    maxlab = max((len(t) for t in texts), default=1)
    methods = list(parts)
    pad_l, pad_r = 0.15, 0.20
    pad_t, pad_b = 1.25, 0.65
    h = max(3.8, 0.24 * n + pad_t + pad_b)
    w_tree = 4.5
    w_lab = max(1.8, 0.085 * maxlab + 0.35)
    w_bar = max(0.75, 0.48 * len(methods) + 0.25)
    total_w = pad_l + w_tree + w_lab + w_bar + pad_r

    fig = plt.figure(figsize=(total_w, h))
    y0 = pad_b / h
    yh = (h - pad_t - pad_b) / h
    ax = fig.add_axes([pad_l / total_w, y0, w_tree / total_w, yh])
    axl = fig.add_axes([(pad_l + w_tree) / total_w, y0, w_lab / total_w, yh])
    axb = fig.add_axes([(pad_l + w_tree + w_lab) / total_w, y0, w_bar / total_w, yh])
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

    # labels (measured against the actual renderer so long italic species names never collide with the bars)
    lab_pad_l, lab_pad_r = 0.08, 0.24
    axl.set_xlim(0, w_lab)
    label_artists = [
        axl.text(lab_pad_l, i, t, va="center", ha="left", fontsize=8.0,
                 fontstyle="italic" if italic else "normal", clip_on=False)
        for i, t in enumerate(texts)
    ]
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        max_text_in = max(
            (txt.get_window_extent(renderer=renderer).width / fig.dpi for txt in label_artists),
            default=1.0,
        )
        exact_w_lab = max(1.6, lab_pad_l + max_text_in + lab_pad_r)
        if abs(exact_w_lab - w_lab) > 0.05:
            w_lab = exact_w_lab
            total_w = pad_l + w_tree + w_lab + w_bar + pad_r
            fig.set_size_inches(total_w, h)
            ax.set_position([pad_l / total_w, y0, w_tree / total_w, yh])
            axl.set_position([(pad_l + w_tree) / total_w, y0, w_lab / total_w, yh])
            axb.set_position([(pad_l + w_tree + w_lab) / total_w, y0, w_bar / total_w, yh])
            axl.set_xlim(0, w_lab)
    except Exception:
        pass

    # bars
    axb.set_xlim(-0.1, max(len(methods), 1) - 0.1)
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
        axb.text(j + 0.45, -0.75, m.replace("Names in input", "Input names"), rotation=90, ha="center", va="bottom",
                 fontsize=8, color=col, fontweight="bold", clip_on=False)
    return fig


# --------------------------------------------------------------- heatmap ---- #
def distance_heatmap(dist, order: list[str], part: dict | None = None, title: str = "", italic: bool = True):
    """Plotly heatmap of the distances in tree order; species of `part` outlined."""
    import plotly.graph_objects as go
    D = dist.loc[order, order]
    clean = [clean_species_label(n) for n in order]
    ticks = [f"<i>{html.escape(c)}</i>" if italic else html.escape(c) for c in clean]
    fig = go.Figure(go.Heatmap(z=D.values * 100, x=order, y=order, colorscale="Viridis_r",
                               colorbar=dict(title="distance<br>(%)"),
                               hovertemplate="%{y}<br>%{x}<br>%{z:.2f}%<extra></extra>"))
    if part:
        for g, a, b in _runs(order, part):
            fig.add_shape(type="rect", x0=a - 0.5, x1=b + 0.5, y0=a - 0.5, y1=b + 0.5,
                          line=dict(color="#f97316", width=2), xref="x", yref="y")
    size = max(480, 16 * len(order) + 240)
    fig.update_layout(title=title or "Pairwise distances (tree order)", height=size, width=size + 140,
                      yaxis=dict(autorange="reversed", tickmode="array", tickvals=order, ticktext=ticks,
                                 tickfont=dict(size=9), automargin=True),
                      xaxis=dict(tickmode="array", tickvals=order, ticktext=ticks,
                                 tickfont=dict(size=9), tickangle=-60, automargin=True))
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


def _set_font(e, fs: float, italic: bool = False) -> None:
    e.set("font-size", f"{fs:g}")
    if italic:
        e.set("font-style", "italic")
    if e.get("style"):                                   # ASAP writes it in an invalid style ('font-size :10')
        st_val = re.sub(r"font-size\s*:\s*[\d.]+(px)?\s*;?", "", e.get("style"))
        if italic:
            st_val = re.sub(r"font-style\s*:\s*[^;]+;?", "", st_val)
        e.set("style", st_val)


def _rename_svg(svg: str, idmap: dict, label_font: float = 15.0, tree_width: float | None = None,
                italic: bool = True) -> str:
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
            name = clean_species_label(idmap.get(sid, sid))
            fs0 = _font(e)
            fs = max(fs0, label_font)
            _set_font(e, fs, italic=italic)
            grow = max(0.0, len(name) * fs * 0.72 - len(sid) * fs0 * 0.6 + 16)
            e.text = name
            x = _num(e.get("x"), 0)
            if x < 0.3 * width:
                left.append(e)
                extra_left = max(extra_left, grow)
            else:
                right_end = max(right_end, x + len(name) * fs * 0.72 + 24)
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
    return re.sub(r"\bS\d{4}\b", lambda m: html.escape(clean_species_label(idmap.get(m.group(0), m.group(0))).replace("'", "’")), out)


def asap_partitions_figure(spart_path: str, tree_file: str | None, idmap: dict, names: dict | None = None,
                           max_partitions: int = 10, italic: bool = True):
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
    labels = [clean_species_label(names.get(idmap.get(i, i), idmap.get(i, i))) for i in ids]
    n, m = len(ids), len(ks)
    maxlab = max((len(t) for t in labels), default=1)
    w_lab, col_w = max(1.9, 0.088 * maxlab + 0.35), 0.62
    h = max(3.6, 0.24 * n + 1.75)
    total_w = w_lab + col_w * m + 0.4
    fig = plt.figure(figsize=(total_w, h))
    ax = fig.add_axes([w_lab / total_w, 0.7 / h, col_w * m / total_w, 1 - 1.7 / h])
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
    label_artists = [
        ax.text(-0.1, r + 0.5, t, ha="right", va="center", fontsize=8,
                fontstyle="italic" if italic else "normal", clip_on=False)
        for r, t in enumerate(labels)
    ]
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        max_text_in = max(
            (txt.get_window_extent(renderer=renderer).width / fig.dpi for txt in label_artists),
            default=1.0,
        )
        exact_w_lab = max(1.8, max_text_in + 0.40)
        if abs(exact_w_lab - w_lab) > 0.05:
            w_lab = exact_w_lab
            total_w = w_lab + col_w * m + 0.4
            fig.set_size_inches(total_w, h)
            ax.set_position([w_lab / total_w, 0.7 / h, col_w * m / total_w, 1 - 1.7 / h])
    except Exception:
        pass
    fig.text(0.01, 0.012,
             "Columns: ASAP partitions, best ASAP-score (lowest) first (#1 outlined). Each coloured block is one "
             "species of that partition and\nthe number is how many sequences it has; colours are not comparable "
             "between columns. Rows: sequences in the order of the ML tree.", fontsize=7.5, color="#374151",
             va="bottom")
    return fig


def program_svgs(work: str, idmap: dict, names: dict | None = None,
                 tree_file: str | None = None, italic: bool = True) -> list[tuple[str, str, str]]:
    """[(method, title, svg text)] with S0001.. replaced by the real names (XML-escaped). names: the name shown
    for each sequence (e.g. accession + species). ASAP's partition figure is drawn again (asap_partitions_figure)."""
    shown = {sid: clean_species_label((names or {}).get(n, n)) for sid, n in idmap.items()}
    out = []
    for method, pat, title in PROGRAM_SVGS:
        for f in sorted(glob.glob(os.path.join(work, pat))):
            if method == "ASAP" and f.endswith(".groups.svg"):
                sp = [x for x in glob.glob(os.path.join(work, "asap", "*.spart")) if not x.endswith(".xml")]
                fig = asap_partitions_figure(sp[0], tree_file, idmap, names, italic=italic) if sp else None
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
                              tree_width=800 if method in ("mPTP", "PTP") else None, italic=italic)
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
