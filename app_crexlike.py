import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform
import streamlit as st

from common import order_hub, workspace

from common import gene_order as go_core
from common.plots import PREVIEW_DPI, show_matplotlib


# ==============================================================================
# 1. DATA EXTRACTION & FEATURE FILTERING
# ==============================================================================
_FEATURE_TO_CLASS = {"CDS": "PCG", "TRNA": "tRNA", "RRNA": "rRNA"}


def _to_tuples(genes):
    return [(g[1:], -1 if g[0] == "-" else 1) for g in genes]


def _to_strings(genes):
    return [f"{'-' if s < 0 else '+'}{g}" for g, s in genes]


@st.cache_data(show_spinner="Processing GenBank records and extracting gene synteny...")
def extract_gene_orders_bytes(gbk_bytes: bytes, selected_feature_types: tuple):
    """
    Parses Multi-GBK bytes and extracts the signed gene order ("+COX1", "-ND6", ...) of each
    genome in coordinate order, for the selected classes (CDS = protein-coding genes, tRNA, rRNA).
    The class comes from the standardized gene name; a gene annotated as `gene` + CDS counts once;
    extra copies get a suffix (trnL_2) and drop out of the shared core set unless all genomes have them.
    """
    classes = {_FEATURE_TO_CLASS[ft.upper()] for ft in selected_feature_types if ft.upper() in _FEATURE_TO_CLASS}
    orders = go_core.parse_gene_orders(gbk_bytes, classes=classes)
    return {name: _to_strings(genes) for name, genes in orders.items()}


def extract_gene_orders_multigbk(uploaded_file, selected_feature_types):
    """Wrapper accepting an uploaded file-like object."""
    return extract_gene_orders_bytes(
        uploaded_file.getvalue(), tuple(selected_feature_types)
    )


@st.cache_data(show_spinner="Computing DCJ rearrangement distance matrix...")
def compute_crex_distance_matrix(filtered_gene_orders, enable_circular=True):
    """All-vs-all exact DCJ (double-cut-and-join) distance between the circular signed gene orders
    (shared core genes only). It is invariant to the starting gene and to the strand the genome was
    annotated on, so `enable_circular` does not change it (kept for API compatibility)."""
    genome_names = list(filtered_gene_orders.keys())
    num_genomes = len(genome_names)
    dist_matrix = np.zeros((num_genomes, num_genomes))
    tuples = {gn: _to_tuples(filtered_gene_orders[gn]) for gn in genome_names}

    for i in range(num_genomes):
        for j in range(i + 1, num_genomes):
            d = go_core.dcj_distance(tuples[genome_names[i]], tuples[genome_names[j]])
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d

    return pd.DataFrame(dist_matrix, index=genome_names, columns=genome_names)


# ==============================================================================
# 2. CIRCULAR GENOME NORMALIZATION (ROTATION & FLIP)
# ==============================================================================
def count_breakpoints(g1, g2):
    """Signed circular breakpoints: adjacencies of g2 absent from g1 (A+ B+ == B- A-)."""
    if len(g1) < 2 or len(g2) < 2:
        return 0
    return go_core.count_breakpoints(_to_tuples(g1), _to_tuples(g2), signed=True)


def align_circular_genomes(ref_genes, qry_genes):
    """
    Writes the query circular genome from the same start and strand as the reference: the query is
    read on the opposite strand when the reference's first gene has the other sign in it, then
    rotated to start at that gene. Returns (aligned query, rotation offset, flipped?).
    (Breakpoint counts are the same for every rotation/reading, so they cannot be used to choose one.)
    """
    qry = list(qry_genes)
    if not ref_genes or not qry:
        return qry, 0, False
    anchor_sign, anchor = ref_genes[0][0], ref_genes[0][1:]
    names = [g[1:] for g in qry]
    if anchor not in names:
        return qry, 0, False

    flipped = False
    if qry[names.index(anchor)][0] != anchor_sign:
        qry = _to_strings(go_core.flip(_to_tuples(qry)))
        names = [g[1:] for g in qry]
        flipped = True
    shift = names.index(anchor)
    return qry[shift:] + qry[:shift], shift, flipped


# ==============================================================================
# 3. CREX REARRANGEMENT RECONSTRUCTION ENGINE
# ==============================================================================
def solve_crex_trajectory(ref_genes, qry_genes):
    """
    Heuristic step-by-step scenario from Query to Reference: at each step, the inversion,
    transposition or inverse transposition that removes most breakpoints. When no single event
    reduces the breakpoints (or after 25 steps) the remaining difference is reported as one
    "Unresolved" step: it is NOT an inferred TDRL. Not the CREx common-interval algorithm; the
    number of steps is an upper-bound-like heuristic, use the DCJ distance for comparisons.
    """

    def invert_gene(g):
        return g.replace("+", "TEMP").replace("-", "+").replace("TEMP", "-")

    current = list(qry_genes)
    target = list(ref_genes)
    steps = []

    # Same gene content: zero signed breakpoints == the same circular genome (any start/strand)
    if count_breakpoints(target, current) == 0:
        return steps, 0, {"Inversion": 0, "Transposition": 0, "InvTransposition": 0, "Unresolved": 0}

    event_counts = {
        "Inversion": 0,
        "Transposition": 0,
        "InvTransposition": 0,
        "Unresolved": 0,
    }
    max_iterations = 25
    iter_count = 0

    while count_breakpoints(target, current) > 0 and iter_count < max_iterations:
        iter_count += 1
        n = len(current)
        best_op = None

        # Check for Inversions
        for i in range(n):
            for j in range(i + 1, n + 1):
                sub = current[i:j]
                inverted_sub = [invert_gene(g) for g in reversed(sub)]
                candidate = current[:i] + inverted_sub + current[j:]
                breaks = count_breakpoints(target, candidate)

                if best_op is None or breaks < best_op["breaks"]:
                    best_op = {
                        "type": "Inversion",
                        "state": candidate,
                        "breaks": breaks,
                        "desc": f"Inversion of block [{', '.join([g[1:] for g in sub])}]",
                    }

        # Check for Transpositions
        for i in range(n):
            for j in range(i + 1, n + 1):
                block = current[i:j]
                rem = current[:i] + current[j:]
                for k in range(len(rem) + 1):
                    if k == i:
                        continue
                    candidate = rem[:k] + block + rem[k:]
                    breaks = count_breakpoints(target, candidate)

                    if best_op is not None and breaks < best_op["breaks"] - 0.5:
                        best_op = {
                            "type": "Transposition",
                            "state": candidate,
                            "breaks": breaks,
                            "desc": f"Transposition of block [{', '.join([g[1:] for g in block])}] to position {k}",
                        }

                    # Check Inverse Transposition
                    inv_block = [invert_gene(g) for g in reversed(block)]
                    candidate_inv = rem[:k] + inv_block + rem[k:]
                    breaks_inv = count_breakpoints(target, candidate_inv)
                    if (
                        best_op is not None
                        and breaks_inv < best_op["breaks"] - 0.5
                    ):
                        best_op = {
                            "type": "InvTransposition",
                            "state": candidate_inv,
                            "breaks": breaks_inv,
                            "desc": f"Inverse Transposition of block [{', '.join([g[1:] for g in block])}] to position {k}",
                        }

        if best_op and best_op["breaks"] < count_breakpoints(target, current):
            current = best_op["state"]
            event_counts[best_op["type"]] += 1
            steps.append(
                {
                    "step": len(steps) + 1,
                    "event": best_op["type"],
                    "description": best_op["desc"],
                    "state": list(current),
                }
            )
        else:
            break

    if count_breakpoints(target, current) > 0:
        # No single event reduces the breakpoints any further: report the rest as unresolved
        event_counts["Unresolved"] += 1
        steps.append(
            {
                "step": len(steps) + 1,
                "event": "Unresolved",
                "description": (
                    f"Remaining difference not resolved by a single breakpoint-reducing event "
                    f"({count_breakpoints(target, current)} breakpoint(s) left); may involve several "
                    "events or a TDRL"
                ),
                "state": list(target),
            }
        )

    total_distance = sum(event_counts.values())
    return steps, total_distance, event_counts


# ==============================================================================
# 4. VISUALIZATION FUNCTIONS
# ==============================================================================
def plot_crex_arrow_map(ref_genes, qry_genes, ref_name, qry_name):
    """Renders direct pairwise synteny map with direction arrows."""
    num_genes = len(ref_genes)
    fig, ax = plt.subplots(figsize=(max(11, num_genes * 0.75), 3.5), dpi=PREVIEW_DPI)
    arrow_width, arrow_length, x_space = 0.4, 0.65, 0.8

    ref_pure = [g[1:] for g in ref_genes]

    # Reference Genome (Y=2)
    for idx, g in enumerate(ref_genes):
        strand, name = g[0], g[1:]
        x_pos = idx * x_space
        dx = arrow_length if strand == "+" else -arrow_length
        x_base = x_pos if strand == "+" else x_pos + arrow_length

        arrow = patches.FancyArrow(
            x_base,
            2.0,
            dx,
            0,
            width=arrow_width,
            length_includes_head=True,
            head_width=arrow_width * 1.4,
            head_length=0.18,
            facecolor="#2b5c8f",
            edgecolor="#1d3d5e",
        )
        ax.add_patch(arrow)
        ax.text(
            x_pos + arrow_length / 2,
            2.0,
            name,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="white",
        )

    # Query Genome (Y=1)
    for idx, g in enumerate(qry_genes):
        strand, name = g[0], g[1:]
        x_pos = idx * x_space
        dx = arrow_length if strand == "+" else -arrow_length
        x_base = x_pos if strand == "+" else x_pos + arrow_length

        # Color coding relative to reference position
        if name in ref_pure:
            ref_idx = ref_pure.index(name)
            ref_strand = ref_genes[ref_idx][0]
            if ref_idx == idx and ref_strand == strand:
                color = "#2ca02c"  # Conserved
            elif ref_strand != strand:
                color = "#d62728"  # Inverted
            else:
                color = "#ff7f0e"  # Transposed
        else:
            color = "#7f7f7f"

        arrow = patches.FancyArrow(
            x_base,
            1.0,
            dx,
            0,
            width=arrow_width,
            length_includes_head=True,
            head_width=arrow_width * 1.4,
            head_length=0.18,
            facecolor=color,
            edgecolor="#333333",
        )
        ax.add_patch(arrow)
        ax.text(
            x_pos + arrow_length / 2,
            1.0,
            name,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color="white",
        )

    ax.set_yticks([1.0, 2.0])
    ax.set_yticklabels([qry_name, ref_name], fontsize=10, fontweight="bold")
    ax.set_xlim(-0.5, num_genes * x_space + 0.5)
    ax.set_ylim(0.4, 2.6)

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.set_xticks([])

    p_cons = patches.Patch(color="#2ca02c", label="Syntenic / Conserved")
    p_inv = patches.Patch(color="#d62728", label="Inverted Strand")
    p_tra = patches.Patch(color="#ff7f0e", label="Transposed Position")
    ax.legend(
        handles=[p_cons, p_inv, p_tra],
        loc="upper right",
        bbox_to_anchor=(1, 1.25),
        ncol=3,
        frameon=False,
    )

    plt.tight_layout()
    return fig


def plot_synteny_dotplot(ref_genes, qry_genes, ref_name, qry_name):
    """Renders 2D Dot Plot Matrix showing gene positions and strand alignment."""
    ref_pure = [g[1:] for g in ref_genes]
    qry_pure = [g[1:] for g in qry_genes]

    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=PREVIEW_DPI)

    x_coords = []
    y_coords = []
    colors = []
    markers = []

    for qry_idx, q_gene in enumerate(qry_genes):
        q_strand, q_name = q_gene[0], q_gene[1:]
        if q_name in ref_pure:
            ref_idx = ref_pure.index(q_name)
            r_strand = ref_genes[ref_idx][0]

            x_coords.append(ref_idx + 1)
            y_coords.append(qry_idx + 1)

            if r_strand == q_strand:
                colors.append("#1f77b4")  # Same strand
                markers.append("^")
            else:
                colors.append("#d62728")  # Opposite strand
                markers.append("v")

    for x, y, c, m in zip(x_coords, y_coords, colors, markers):
        ax.scatter(
            x,
            y,
            color=c,
            marker=m,
            s=80,
            zorder=3,
            edgecolor="black",
            linewidth=0.5,
        )

    # Diagonal reference line
    max_val = max(len(ref_genes), len(qry_genes))
    ax.plot([1, max_val], [1, max_val], "--", color="#cccccc", zorder=1)

    ax.set_xlabel(f"Gene Position in Reference ({ref_name})", fontweight="bold")
    ax.set_ylabel(f"Gene Position in Query ({qry_name})", fontweight="bold")
    ax.set_xticks(range(1, len(ref_genes) + 1))
    ax.set_xticklabels(ref_pure, rotation=90, fontsize=7)
    ax.set_yticks(range(1, len(qry_genes) + 1))
    ax.set_yticklabels(qry_pure, fontsize=7)
    ax.grid(True, linestyle=":", alpha=0.6, zorder=0)

    # Custom Legend
    from matplotlib.lines import Line2D

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="w",
            label="Same Strand (+)",
            markerfacecolor="#1f77b4",
            markersize=9,
        ),
        Line2D(
            [0],
            [0],
            marker="v",
            color="w",
            label="Inverted Strand (-)",
            markerfacecolor="#d62728",
            markersize=9,
        ),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    plt.tight_layout()
    return fig


# ==============================================================================
# 5. STREAMLIT USER INTERFACE MAIN APP
# ==============================================================================
def main_crex_complete():
    st.set_page_config(
        page_title="CREx Synteny Analysis Suite", layout="wide"
    )

    st.title("🧬 CREx Analysis Suite: Gene Order Rearrangements")
    st.markdown(
        """
    Gene order rearrangement analysis of circular mitochondrial/plastid genomes (shared core genes).
    The distance matrix and tree use the exact **DCJ (double-cut-and-join) distance**; the pairwise
    scenario is a **heuristic** (greedy breakpoint reduction with inversions, transpositions and
    inverse transpositions), inspired by CREx but not the CREx common-interval algorithm.
    """
    )

    # Sidebar Options
    st.sidebar.header("⚙️ Analysis Settings")
    selected_features = st.sidebar.multiselect(
        "Select Gene Features to Include:",
        options=["CDS", "tRNA", "rRNA"],
        default=["CDS", "rRNA"],
        key="crex_selected_features",
        help="tRNAs suffer frequent gene remolding. Select 'CDS' or 'CDS + rRNA' for cleaner backbone synteny.",
    )

    enable_circular = st.sidebar.checkbox(
        "Enable Circular Genome Normalization",
        value=True,
        key="crex_enable_circular",
        help="Writes the query from the same start gene and strand as the reference (scenario and plots). The DCJ distance does not depend on it.",
    )

    if order_hub.is_active():
        uploaded_multigbk = order_hub.get_gbk_file()
        if not uploaded_multigbk:
            order_hub.render_missing_gbk_notice()
            return
    else:
        uploaded_multigbk = workspace.uploader(
            "Upload Multi-GBK / GenBank File (.gbk / .gb / .txt)",
            type=["txt", "gbk", "gb"],
        )

    if not selected_features:
        st.warning("Please select at least one feature type in the sidebar.")
        return

    if uploaded_multigbk:
        raw_gene_orders = extract_gene_orders_bytes(
            uploaded_multigbk.getvalue(), tuple(selected_features)
        )

        genome_names = list(raw_gene_orders.keys())
        num_genomes = len(genome_names)

        if num_genomes < 2:
            st.error(
                "At least 2 annotated genomes are required in the file to perform pairwise synteny analysis."
            )
            return

        # Find Core Shared Genes across all loaded genomes
        pure_gene_lists = [
            [g[1:] for g in raw_gene_orders[gn]] for gn in genome_names
        ]
        core_genes = set(pure_gene_lists[0])
        for p_list in pure_gene_lists[1:]:
            core_genes = core_genes.intersection(set(p_list))

        core_genes = sorted(list(core_genes))

        st.success(
            f"Successfully loaded **{num_genomes} genomes** sharing **{len(core_genes)} core homologous genes** ({', '.join(selected_features)})."
        )

        if len(core_genes) < 3:
            st.error(
                "Not enough shared genes between genomes to conduct rearrangement analysis (minimum 3 required)."
            )
            return

        # Filter gene lists to shared core set
        filtered_gene_orders = {}
        for gn in genome_names:
            filtered_gene_orders[gn] = [
                g for g in raw_gene_orders[gn] if g[1:] in core_genes
            ]

        # ==============================================================================
        # SECTION 1: MACRO-EVOLUTIONARY ANALYSIS (CREX DISTANCE & PHYLOGENY)
        # ==============================================================================
        if num_genomes >= 3:
            st.subheader(
                "📊 1. Macro-Evolutionary Analysis (DCJ Rearrangement Distance & Tree)"
            )

            df_dist = compute_crex_distance_matrix(
                filtered_gene_orders, enable_circular=enable_circular
            )
            dist_matrix = df_dist.values
            if not dist_matrix.any():
                st.info("All DCJ distances are 0: the shared genes are in the same order and orientation "
                        "in every genome, so the tree collapses to a single node.")

            col_mat, col_tree = st.columns([1, 1])

            with col_mat:
                st.markdown("**DCJ Rearrangement Distance Matrix** (minimum number of DCJ operations)")
                st.dataframe(df_dist.style.format("{:.0f}"), use_container_width=True)

            with col_tree:
                st.markdown("**Gene Order Clustering (UPGMA)**")
                dist_vector = squareform(dist_matrix, checks=False)
                Z = linkage(dist_vector, method="average")

                fig_tree, ax_tree = plt.subplots(figsize=(6, 3.8), dpi=PREVIEW_DPI)
                dendrogram(
                    Z, labels=genome_names, ax=ax_tree, orientation="left"
                )
                ax_tree.set_xlabel("DCJ Rearrangement Distance")
                ax_tree.spines["top"].set_visible(False)
                ax_tree.spines["right"].set_visible(False)
                plt.tight_layout()
                show_matplotlib(fig_tree, "crex_phylogeny", key="crex_tree")

            st.divider()

        # ==============================================================================
        # SECTION 2: PAIRWISE MICRO-EVOLUTIONARY ANALYSIS
        # ==============================================================================
        st.subheader("🔍 2. Detailed Pairwise CREx Scenario Analysis")

        col_ref, col_qry = st.columns(2)
        with col_ref:
            ref_selected = st.selectbox(
                "Select Reference Genome (Anchor):",
                genome_names,
                index=0,
            )
        with col_qry:
            qry_options = [g for g in genome_names if g != ref_selected]
            qry_selected = st.selectbox("Select Query Genome:", qry_options, index=0)

        ref_genes = filtered_gene_orders[ref_selected]
        qry_genes_raw = filtered_gene_orders[qry_selected]

        # Normalization
        if enable_circular:
            qry_genes_aligned, shift_offset, is_flipped = align_circular_genomes(
                ref_genes, qry_genes_raw
            )
            st.info(
                f"🔄 **Circular Normalization Applied:** Query shifted by `{shift_offset}` positions | Strand Flipped: `{is_flipped}`"
            )
        else:
            qry_genes_aligned = qry_genes_raw

        # Solve Trajectory
        steps, total_dist, event_counts = solve_crex_trajectory(
            ref_genes, qry_genes_aligned
        )

        # Overview Metrics
        dcj = go_core.dcj_distance(_to_tuples(ref_genes), _to_tuples(qry_genes_raw))
        m0, m1, m2, m3, m4, m5 = st.columns(6)
        m0.metric("DCJ Distance (exact)", dcj)
        m1.metric("Heuristic Scenario", f"{total_dist} steps")
        m2.metric("Inversions", event_counts["Inversion"])
        m3.metric("Transpositions", event_counts["Transposition"])
        m4.metric("Inv. Transpositions", event_counts["InvTransposition"])
        m5.metric("Unresolved", event_counts["Unresolved"],
                  help="Differences no single breakpoint-reducing event could explain (several events or a TDRL).")

        # Plots
        tab_arrows, tab_dotplot, tab_steps = st.tabs(
            [
                "🏹 Gene Order Alignment Map",
                "📈 Synteny Dot Plot Matrix",
                "📜 Step-by-Step Scenario Trajectory",
            ]
        )

        with tab_arrows:
            fig_arrows = plot_crex_arrow_map(
                ref_genes,
                qry_genes_aligned,
                ref_selected,
                qry_selected,
            )
            show_matplotlib(fig_arrows, "crex_gene_order_alignment", key="crex_arrows")

        with tab_dotplot:
            col_dp1, col_dp2 = st.columns([1.2, 1])
            with col_dp1:
                fig_dp = plot_synteny_dotplot(
                    ref_genes,
                    qry_genes_aligned,
                    ref_selected,
                    qry_selected,
                )
                show_matplotlib(fig_dp, "crex_synteny_dotplot", key="crex_dotplot")
            with col_dp2:
                st.markdown("##### Dot Plot Interpretation")
                st.markdown(
                    """
                - **Diagonal Line ($y = x$):** Represents complete syntenic identity.
                - **Blue Triangles ($\Delta$):** Genes located on the same strand.
                - **Red Inverted Triangles ($\nabla$):** Genes located on the opposite strand (Inverted).
                - **Off-diagonal points:** Transposed gene clusters or complex rearrangements.
                """
                )

        with tab_steps:
            if not steps:
                st.success("✅ Both genomes have identical gene orders (Conserved Synteny).")
            else:
                st.markdown("#### Heuristic Rearrangement Scenario")
                for s in steps:
                    st.markdown(
                        f"**Step {s['step']}: `{s['event']}`** — {s['description']}"
                    )
                    st.caption(f"State: `{' '.join(s['state'])}`")
                    st.divider()


if __name__ == "__main__":
    main_crex_complete()
