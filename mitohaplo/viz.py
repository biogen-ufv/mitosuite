"""Haplotype network figures: PopART-style Matplotlib figure for publication (pie-chart nodes,
hatch marks) and interactive Plotly network, plus diversity plots."""

from __future__ import annotations

import io
import math
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Wedge
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from mitohaplo.network import HaplotypeNetworkResult
from mitohaplo.analysis import AnalysisResult

PALETTES: Dict[str, List[str]] = {
    "Okabe-Ito (colour-blind safe)": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#999999",
    ],
    "PopART classic": [
        "#1F77B4",
        "#FF7F0E",
        "#2CA02C",
        "#D62728",
        "#9467BD",
        "#8C564B",
        "#E377C2",
        "#7F7F7F",
        "#BCBD22",
        "#17BECF",
    ],
    "Viridis (discrete)": [
        "#440154",
        "#3B528B",
        "#21918C",
        "#5EC962",
        "#FDE725",
        "#482878",
        "#26828E",
        "#35B779",
    ],
    "Set2 Pastel": [
        "#66C2A5",
        "#FC8D62",
        "#8DA0CB",
        "#E78AC3",
        "#A6D854",
        "#FFD92F",
        "#E5C494",
        "#B3B3B3",
    ],
    "Nature / NPG": [
        "#E64B35",
        "#4DBBD5",
        "#00A087",
        "#3C5488",
        "#F39B7F",
        "#8491B4",
        "#91D1C2",
        "#DC0000",
        "#7E6148",
        "#B09C85",
    ],
}


def build_population_colors(
    populations: Sequence[str], palette_name: str = "Okabe-Ito (colour-blind safe)"
) -> Dict[str, str]:
    """Atribui uma cor consistente para cada população."""
    palette = PALETTES.get(palette_name, PALETTES["Okabe-Ito (colour-blind safe)"])
    colors: Dict[str, str] = {}
    for idx, pop in enumerate(populations):
        colors[pop] = palette[idx % len(palette)]
    return colors


def _node_radius(
    count: int,
    max_count: int,
    scale_mode: str = "sqrt",
    base_size: float = 1.0,
    is_median: bool = False,
) -> float:
    """Calcula o raio do nó em coordenadas do gráfico."""
    if is_median:
        return 0.032 * base_size
    c = max(1, count)
    mc = max(1, max_count)
    min_r = 0.075 * base_size
    max_r = 0.23 * base_size
    if mc == 1:
        return 0.12 * base_size
    if scale_mode == "linear":
        frac = (c - 1) / (mc - 1)
    elif scale_mode == "log":
        frac = math.log1p(c - 1) / math.log1p(mc - 1)
    else:  # sqrt (área proporcional à frequência - padrão PopART)
        frac = (math.sqrt(c) - 1.0) / (math.sqrt(mc) - 1.0)
    return min_r + frac * (max_r - min_r)


def compute_layout(
    graph: nx.Graph,
    layout_name: str = "kamada_kawai",
    seed: int = 42,
    repulsion: float = 1.2,
    use_edge_weights: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Calcula posições 2D para todos os nós, lidando com componentes desconexos (ex.: TCS)
    e evitando sobreposições severas entre nós.
    """
    n_nodes = graph.number_of_nodes()
    if n_nodes == 0:
        return {}
    if n_nodes == 1:
        only = next(iter(graph.nodes()))
        return {only: np.array([0.0, 0.0], dtype=float)}

    components = sorted(
        list(nx.connected_components(graph)), key=len, reverse=True
    )
    pos_all: Dict[str, np.ndarray] = {}
    x_offset = 0.0

    for comp_idx, comp_nodes in enumerate(components):
        sub = graph.subgraph(comp_nodes).copy()
        n_sub = sub.number_of_nodes()

        if n_sub == 1:
            only = next(iter(sub.nodes()))
            sub_pos = {only: np.array([0.0, 0.0], dtype=float)}
        elif n_sub == 2:
            a, b = list(sub.nodes())
            sub_pos = {
                a: np.array([-0.6, 0.0], dtype=float),
                b: np.array([0.6, 0.0], dtype=float),
            }
        else:
            # Define peso visual das arestas (suavizado para que grandes saltos em mitogenomas não esmaguem o resto)
            for u, v, d in sub.edges(data=True):
                w = max(1, int(d.get("weight", 1)))
                d["layout_dist"] = 1.0 + 0.35 * math.log1p(w) if use_edge_weights else 1.0

            if layout_name == "kamada_kawai":
                try:
                    raw = nx.kamada_kawai_layout(
                        sub,
                        weight="layout_dist" if use_edge_weights else None,
                        scale=max(1.2, math.sqrt(n_sub) * 0.75 * repulsion),
                    )
                    sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}
                except Exception:
                    raw = nx.spring_layout(
                        sub, seed=seed + comp_idx, k=repulsion / math.sqrt(n_sub)
                    )
                    sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}
            elif layout_name == "spectral":
                try:
                    raw = nx.spectral_layout(
                        sub, scale=max(1.2, math.sqrt(n_sub) * 0.75 * repulsion)
                    )
                    sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}
                except Exception:
                    raw = nx.spring_layout(
                        sub, seed=seed + comp_idx, k=repulsion / math.sqrt(n_sub)
                    )
                    sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}
            elif layout_name == "circular":
                raw = nx.circular_layout(
                    sub, scale=max(1.0, n_sub * 0.22 * repulsion)
                )
                sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}
            else:  # spring
                k_val = (1.1 * repulsion) / math.sqrt(n_sub)
                raw = nx.spring_layout(
                    sub,
                    seed=seed + comp_idx,
                    k=k_val,
                    iterations=180,
                    scale=max(1.2, math.sqrt(n_sub) * 0.85 * repulsion),
                )
                sub_pos = {k: np.array(v, dtype=float) for k, v in raw.items()}

        # Normaliza componente para começar em x_offset
        coords = np.array(list(sub_pos.values()))
        min_x, max_x = coords[:, 0].min(), coords[:, 0].max()
        center_y = 0.5 * (coords[:, 1].min() + coords[:, 1].max())
        shift_x = x_offset - min_x
        for node, xy in sub_pos.items():
            pos_all[node] = np.array([xy[0] + shift_x, xy[1] - center_y], dtype=float)

        width = max(0.8, max_x - min_x)
        x_offset += width + 1.1 * repulsion

    # Centraliza o conjunto inteiro em (0, 0)
    all_coords = np.array(list(pos_all.values()))
    center = 0.5 * (all_coords.min(axis=0) + all_coords.max(axis=0))
    for k in pos_all:
        pos_all[k] = pos_all[k] - center

    # Passo leve de separação para evitar sobreposição de círculos
    nodes_list = list(pos_all.keys())
    min_sep = 0.42 * max(0.8, repulsion * 0.8)
    for _ in range(35):
        moved = False
        for i in range(len(nodes_list)):
            for j in range(i + 1, len(nodes_list)):
                u, v = nodes_list[i], nodes_list[j]
                delta = pos_all[v] - pos_all[u]
                dist = float(np.linalg.norm(delta))
                if dist < min_sep:
                    if dist < 1e-6:
                        angle = (i * 2.39996 + j) % (2 * math.pi)
                        direction = np.array([math.cos(angle), math.sin(angle)])
                    else:
                        direction = delta / dist
                    push = 0.5 * (min_sep - dist)
                    pos_all[u] = pos_all[u] - direction * push
                    pos_all[v] = pos_all[v] + direction * push
                    moved = True
        if not moved:
            break

    return pos_all


def draw_matplotlib_network(
    network: HaplotypeNetworkResult,
    populations: Sequence[str],
    pop_colors: Dict[str, str],
    layout_name: str = "kamada_kawai",
    seed: int = 42,
    repulsion: float = 1.2,
    use_edge_weights: bool = False,
    node_scale: str = "sqrt",
    node_size_mult: float = 1.0,
    mutation_style: str = "hatch",  # 'hatch', 'number', 'dots', 'both', 'none'
    max_hatch_marks: int = 12,
    show_labels: bool = True,
    show_counts_in_label: bool = False,
    show_median_labels: bool = False,
    font_size: float = 9.5,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (11.5, 8.0),
    pos_override: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[plt.Figure, Dict[str, np.ndarray]]:
    """
    Desenha a rede de haplótipos estilo PopART em Matplotlib com nós em gráfico de pizza,
    traços mutacionais (hatch marks) ou números nas arestas, vetores medianos e legendas.
    """
    g = network.graph
    pos = (
        pos_override
        if pos_override is not None
        else compute_layout(
            g,
            layout_name=layout_name,
            seed=seed,
            repulsion=repulsion,
            use_edge_weights=use_edge_weights,
        )
    )

    counts = [
        int(d.get("count", 0))
        for _, d in g.nodes(data=True)
        if d.get("node_type") == "haplotype"
    ]
    max_count = max(counts) if counts else 1

    radii: Dict[str, float] = {}
    for n, d in g.nodes(data=True):
        is_mv = d.get("node_type") == "median_vector"
        radii[n] = _node_radius(
            int(d.get("count", 0)),
            max_count=max_count,
            scale_mode=node_scale,
            base_size=node_size_mult,
            is_median=is_mv,
        )

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    # 1. Desenha arestas e marcadores de passos mutacionais
    for u, v, data in g.edges(data=True):
        p1 = pos[u]
        p2 = pos[v]
        w = max(1, int(data.get("weight", 1)))
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            color="#333333",
            linewidth=1.5,
            zorder=1,
            solid_capstyle="round",
        )

        vec = p2 - p1
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6 or mutation_style == "none":
            continue
        unit = vec / dist
        perp = np.array([-unit[1], unit[0]])

        # Segmento visível fora dos círculos dos nós
        r1 = radii[u]
        r2 = radii[v]
        usable_start = r1 + 0.03 * node_size_mult
        usable_end = dist - r2 - 0.03 * node_size_mult
        mid = 0.5 * (p1 + p2)

        effective_style = mutation_style
        if mutation_style in {"hatch", "dots"} and w > max_hatch_marks:
            effective_style = "number"

        if effective_style in {"hatch", "both"} and usable_end > usable_start:
            n_ticks = w if w <= max_hatch_marks else 0
            if n_ticks > 0:
                tick_len = 0.038 * node_size_mult
                # Centraliza os traços ao redor do ponto médio com espaçamento legível
                max_span = min(usable_end - usable_start, 0.55 * dist)
                step = min(0.055 * node_size_mult, max_span / (n_ticks + 1))
                center_d = 0.5 * (usable_start + usable_end)
                offsets = [
                    center_d + (k - 0.5 * (n_ticks - 1)) * step for k in range(n_ticks)
                ]
                for off in offsets:
                    pt = p1 + unit * off
                    t1 = pt - perp * tick_len
                    t2 = pt + perp * tick_len
                    ax.plot(
                        [t1[0], t2[0]],
                        [t1[1], t2[1]],
                        color="#222222",
                        linewidth=1.35,
                        zorder=2,
                    )

        if effective_style == "dots" and usable_end > usable_start and w > 1:
            n_dots = w - 1
            for k in range(1, n_dots + 1):
                frac = k / (n_dots + 1)
                off = usable_start + frac * (usable_end - usable_start)
                pt = p1 + unit * off
                dot = Circle(
                    (pt[0], pt[1]),
                    radius=0.022 * node_size_mult,
                    facecolor="white",
                    edgecolor="#222222",
                    linewidth=1.1,
                    zorder=3,
                )
                ax.add_patch(dot)

        if effective_style in {"number", "both"} or (
            mutation_style == "both" and w > max_hatch_marks
        ):
            label_pt = (
                mid + perp * (0.08 * node_size_mult)
                if effective_style == "both" and w <= max_hatch_marks
                else mid
            )
            ax.text(
                label_pt[0],
                label_pt[1],
                str(w),
                fontsize=max(7.0, font_size - 1.5),
                fontweight="bold",
                color="#1F2937",
                ha="center",
                va="center",
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    facecolor="#FFFDF7",
                    edgecolor="#9CA3AF",
                    linewidth=0.8,
                ),
                zorder=4,
            )

    # 2. Desenha nós (gráficos de pizza para haplótipos, pontos pequenos para vetores medianos)
    for n, d in g.nodes(data=True):
        x, y = pos[n]
        r = radii[n]
        is_mv = d.get("node_type") == "median_vector"

        if is_mv:
            circ = Circle(
                (x, y),
                radius=r,
                facecolor="#111827",
                edgecolor="#111827",
                linewidth=1.0,
                zorder=5,
            )
            ax.add_patch(circ)
            if show_median_labels:
                ax.text(
                    x,
                    y + r + 0.03 * node_size_mult,
                    n,
                    fontsize=max(6.5, font_size - 2.0),
                    color="#4B5563",
                    style="italic",
                    ha="center",
                    va="bottom",
                    zorder=7,
                )
            continue

        pop_counts: Dict[str, int] = d.get("population_counts", {})
        total = max(1, sum(pop_counts.values()))
        ordered_pops = [p for p in populations if pop_counts.get(p, 0) > 0]
        if not ordered_pops:
            ordered_pops = list(pop_counts.keys())

        if len(ordered_pops) <= 1:
            color = (
                pop_colors.get(ordered_pops[0], "#3B82F6")
                if ordered_pops
                else "#3B82F6"
            )
            circ = Circle(
                (x, y),
                radius=r,
                facecolor=color,
                edgecolor="#1F2937",
                linewidth=1.35,
                zorder=5,
            )
            ax.add_patch(circ)
        else:
            start_angle = 90.0
            for p in ordered_pops:
                cnt = pop_counts.get(p, 0)
                if cnt <= 0:
                    continue
                sweep = 360.0 * (cnt / total)
                wedge = Wedge(
                    (x, y),
                    r=r,
                    theta1=start_angle,
                    theta2=start_angle + sweep,
                    facecolor=pop_colors.get(p, "#9CA3AF"),
                    edgecolor="#1F2937",
                    linewidth=0.8,
                    zorder=5,
                )
                ax.add_patch(wedge)
                start_angle += sweep
            # Borda externa nítida
            border = Circle(
                (x, y),
                radius=r,
                facecolor="none",
                edgecolor="#1F2937",
                linewidth=1.35,
                zorder=6,
            )
            ax.add_patch(border)

        if show_labels:
            lbl = f"{n} (n={d.get('count', 0)})" if show_counts_in_label else n
            ax.text(
                x,
                y + r + 0.042 * node_size_mult,
                lbl,
                fontsize=font_size,
                fontweight="bold",
                color="#111827",
                ha="center",
                va="bottom",
                bbox=dict(
                    boxstyle="round,pad=0.12",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.72,
                ),
                zorder=7,
            )

    # Ajusta limites com margem confortável
    coords = np.array(list(pos.values()))
    max_r = max(radii.values()) if radii else 0.2
    pad = max_r + 0.45 * node_size_mult
    x_min, x_max = coords[:, 0].min() - pad, coords[:, 0].max() + pad
    y_min, y_max = coords[:, 1].min() - pad, coords[:, 1].max() + pad + 0.15
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=font_size + 3.5, fontweight="bold", pad=14, color="#111827")

    # 3. Legenda de Populações + Escala de Tamanhos (fora da área do grafo, à direita)
    legend_handles: List[object] = []
    for pop in populations:
        legend_handles.append(
            Patch(
                facecolor=pop_colors.get(pop, "#9CA3AF"),
                edgecolor="#1F2937",
                linewidth=0.8,
                label=pop,
            )
        )
    if network.n_median_vectors > 0:
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                markerfacecolor="#111827",
                markeredgecolor="#111827",
                markersize=6,
                label="Median vector (mv)",
            )
        )

    if legend_handles:
        leg1 = ax.legend(
            handles=legend_handles,
            title="Populations / groups",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=True,
            facecolor="#FAFAFA",
            edgecolor="#D1D5DB",
            fontsize=max(8.0, font_size - 0.5),
            title_fontsize=max(8.5, font_size),
        )
        ax.add_artist(leg1)

    # Mini-legenda de escala de amostras
    if counts:
        ref_vals = sorted({1, max(1, max_count // 2), max_count})
        size_handles = []
        for rv in ref_vals:
            r_val = _node_radius(rv, max_count, node_scale, node_size_mult, False)
            ms = max(5.0, min(22.0, r_val * 68.0))
            size_handles.append(
                plt.Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor="#E5E7EB",
                    markeredgecolor="#1F2937",
                    markeredgewidth=1.1,
                    markersize=ms,
                    label=f"n = {rv}",
                )
            )
        ax.legend(
            handles=size_handles,
            title="Frequency (samples)",
            loc="lower left",
            bbox_to_anchor=(1.02, 0.0),
            frameon=True,
            facecolor="#FAFAFA",
            edgecolor="#D1D5DB",
            labelspacing=1.15,
            borderpad=0.9,
            fontsize=max(8.0, font_size - 0.5),
            title_fontsize=max(8.5, font_size),
        )

    # Rodapé informativo sobre marcadores de mutação
    if mutation_style == "hatch":
        note = (
            f"Hatch marks on edges = mutational steps "
            f"(numbers shown above {max_hatch_marks} mutations)"
        )
    elif mutation_style == "number":
        note = "Numbers on edges = mutational steps"
    elif mutation_style == "dots":
        note = f"White dots on edges = unsampled intermediate haplotypes (numbers above {max_hatch_marks})"
    elif mutation_style == "both":
        note = "Hatch marks and numbers on edges = mutational steps"
    else:
        note = ""
    if note:
        fig.text(
            0.01,
            0.01,
            note,
            fontsize=max(7.5, font_size - 1.5),
            color="#6B7280",
        )

    fig.tight_layout(rect=[0.0, 0.03, 0.84, 0.98])
    return fig, pos


def figure_to_bytes(fig: plt.Figure, fmt: str = "png", dpi: int = 300) -> bytes:
    """Serializa uma figura Matplotlib para PNG, SVG ou PDF em memória."""
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return buf.getvalue()


def draw_plotly_network(
    network: HaplotypeNetworkResult,
    populations: Sequence[str],
    pop_colors: Dict[str, str],
    pos: Optional[Dict[str, np.ndarray]] = None,
    layout_name: str = "kamada_kawai",
    seed: int = 42,
    repulsion: float = 1.2,
    use_edge_weights: bool = False,
    node_scale: str = "sqrt",
    title: str = "Interactive haplotype network",
) -> go.Figure:
    """
    Cria visualização interativa Plotly com zoom, pan e tooltips detalhados
    (incluindo composição populacional de cada haplótipo e sítios mutados em cada aresta).
    """
    g = network.graph
    if pos is None:
        pos = compute_layout(
            g,
            layout_name=layout_name,
            seed=seed,
            repulsion=repulsion,
            use_edge_weights=use_edge_weights,
        )

    fig = go.Figure()

    # Arestas + rótulos de mutação nos pontos médios
    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    mid_x: List[float] = []
    mid_y: List[float] = []
    mid_text: List[str] = []
    mid_hover: List[str] = []

    for u, v, d in g.edges(data=True):
        x0, y0 = float(pos[u][0]), float(pos[u][1])
        x1, y1 = float(pos[v][0]), float(pos[v][1])
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

        w = int(d.get("weight", 1))
        muts = d.get("mutations", [])
        mut_str = ", ".join(muts[:15])
        if len(muts) > 15:
            mut_str += f" (+{len(muts) - 15} more)"
        mid_x.append(0.5 * (x0 + x1))
        mid_y.append(0.5 * (y0 + y1))
        mid_text.append(str(w))
        mid_hover.append(
            f"<b>Edge {u} ↔ {v}</b><br>"
            f"Mutational steps: <b>{w}</b>"
            + (f"<br>Sites: {mut_str}" if mut_str else "")
        )

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#4B5563", width=2.0),
            hoverinfo="none",
            showlegend=False,
        )
    )

    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers+text",
                text=mid_text,
                textposition="middle center",
                textfont=dict(size=10, color="#1F2937"),
                marker=dict(
                    size=18,
                    color="#FFFDF7",
                    line=dict(color="#9CA3AF", width=1),
                    symbol="square",
                ),
                hovertext=mid_hover,
                hoverinfo="text",
                name="Mutational steps",
                showlegend=False,
            )
        )

    # Nós de haplótipos agrupados pela população predominante (para legenda interativa)
    counts = [
        int(d.get("count", 0))
        for _, d in g.nodes(data=True)
        if d.get("node_type") == "haplotype"
    ]
    max_count = max(counts) if counts else 1

    pop_buckets: Dict[str, List[str]] = {p: [] for p in populations}
    for n, d in g.nodes(data=True):
        if d.get("node_type") != "haplotype":
            continue
        pc: Dict[str, int] = d.get("population_counts", {})
        dom_pop = max(pc.items(), key=lambda kv: kv[1])[0] if pc else populations[0]
        pop_buckets.setdefault(dom_pop, []).append(n)

    for pop in populations:
        nodes_in_pop = pop_buckets.get(pop, [])
        if not nodes_in_pop:
            continue
        nx_list, ny_list, sizes, labels, hovers = [], [], [], [], []
        for n in nodes_in_pop:
            d = g.nodes[n]
            cnt = int(d.get("count", 1))
            nx_list.append(float(pos[n][0]))
            ny_list.append(float(pos[n][1]))
            r = _node_radius(cnt, max_count, scale_mode=node_scale, base_size=1.0)
            sizes.append(max(16.0, r * 220.0))
            labels.append(n)

            pc = d.get("population_counts", {})
            pop_lines = "<br>".join(
                f"  • {p}: {c} ({100.0 * c / cnt:.1f}%)"
                for p, c in sorted(pc.items(), key=lambda kv: -kv[1])
            )
            samples = d.get("sample_ids", [])
            sample_preview = ", ".join(samples[:8])
            if len(samples) > 8:
                sample_preview += f" (+{len(samples) - 8})"
            shared_tag = " [shared]" if len(pc) > 1 else ""
            hovers.append(
                f"<b>{n}{shared_tag}</b> (n = {cnt})<br>"
                f"<b>Populations:</b><br>{pop_lines}<br>"
                f"<b>Samples:</b> {sample_preview}"
            )

        fig.add_trace(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont=dict(size=12, color="#111827"),
                marker=dict(
                    size=sizes,
                    color=pop_colors.get(pop, "#3B82F6"),
                    line=dict(color="#1F2937", width=2),
                ),
                hovertext=hovers,
                hoverinfo="text",
                name=pop,
            )
        )

    # Vetores medianos
    mv_nodes = [
        n for n, d in g.nodes(data=True) if d.get("node_type") == "median_vector"
    ]
    if mv_nodes:
        fig.add_trace(
            go.Scatter(
                x=[float(pos[n][0]) for n in mv_nodes],
                y=[float(pos[n][1]) for n in mv_nodes],
                mode="markers",
                marker=dict(
                    size=10,
                    color="#111827",
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=1),
                ),
                hovertext=[
                    f"<b>{n}</b><br>Inferred median vector (unsampled or ancestral haplotype)"
                    for n in mv_nodes
                ],
                hoverinfo="text",
                name="Median vector (mv)",
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color="#111827")),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, scaleanchor="y", scaleratio=1),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        legend=dict(
            title="Main population",
            bgcolor="#FAFAFA",
            bordercolor="#D1D5DB",
            borderwidth=1,
        ),
        margin=dict(l=20, r=20, t=55, b=20),
        height=640,
    )
    return fig


def plot_mismatch_distribution(analysis: AnalysisResult) -> go.Figure:
    """Gráfico da distribuição de mismatch (diferenças par-a-par entre amostras)."""
    counts = analysis.mismatch_counts
    if not counts:
        return go.Figure()
    max_d = max(counts.keys())
    xs = list(range(0, max_d + 1))
    total = sum(counts.values())
    ys = [counts.get(x, 0) / total for x in xs]
    raw_ys = [counts.get(x, 0) for x in xs]

    fig = go.Figure(
        data=[
            go.Bar(
                x=xs,
                y=ys,
                marker_color="#2563EB",
                hovertemplate="Differences: %{x}<br>Proportion: %{y:.3f}<br>Pairs: %{customdata}<extra></extra>",
                customdata=raw_ys,
            )
        ]
    )
    fig.update_layout(
        title="Mismatch distribution (pairwise differences)",
        xaxis_title="Number of nucleotide differences",
        yaxis_title="Relative frequency of pairs",
        plot_bgcolor="white",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_haplotype_composition(
    analysis: AnalysisResult, pop_colors: Dict[str, str]
) -> go.Figure:
    """Gráfico de barras empilhadas mostrando frequência de cada haplótipo por população."""
    h_ids = [h.haplotype_id for h in analysis.haplotypes]
    fig = go.Figure()
    for pop in analysis.populations:
        vals = [h.population_counts.get(pop, 0) for h in analysis.haplotypes]
        fig.add_trace(
            go.Bar(
                name=pop,
                x=h_ids,
                y=vals,
                marker_color=pop_colors.get(pop, "#9CA3AF"),
            )
        )
    fig.update_layout(
        barmode="stack",
        title="Haplotype frequency by population",
        xaxis_title="Haplotype",
        yaxis_title="Number of sequences",
        plot_bgcolor="white",
        height=380,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def plot_snp_density_along_genome(analysis: AnalysisResult) -> go.Figure:
    """
    Gráfico de densidade de sítios polimórficos ao longo do genoma mitocondrial
    (útil para localizar regiões hipervariáveis como D-loop em mitogenomas completos).
    """
    if not analysis.kept_positions or not analysis.variable_positions:
        return go.Figure()

    start_p = min(analysis.kept_positions)
    end_p = max(analysis.kept_positions)
    span = max(1, end_p - start_p + 1)
    n_bins = min(60, max(10, span // 50))
    hist, edges = np.histogram(
        analysis.variable_positions, bins=n_bins, range=(start_p, end_p)
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = edges[1] - edges[0]

    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=hist,
                width=bin_width * 0.9,
                marker_color="#059669",
                hovertemplate="Position ~%{x:.0f} bp<br>Polymorphic sites: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Polymorphic sites along the alignment",
        xaxis_title="Alignment position (bp)",
        yaxis_title="Number of polymorphic sites",
        plot_bgcolor="white",
        height=360,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
