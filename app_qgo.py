from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

from common import order_hub, workspace
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from common import gene_order as go_core
from common.plots import show_plotly


# -----------------------------------------------------------------------------
# Cached GenBank parser
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading and processing GenBank files...")
def parse_multi_gbk(gbk_bytes: bytes) -> Dict[str, List[Tuple[str, int]]]:
    """{genome: signed gene order [(gene, strand), ...]} in coordinate order (PCGs, tRNAs,
    rRNAs and control region), with standardized names; extra copies become gene_2, ..."""
    return go_core.parse_gene_orders(gbk_bytes)


# -----------------------------------------------------------------------------
# Helpers: breakpoint distance
# -----------------------------------------------------------------------------
def calculate_breakpoint_distance(genes1, genes2) -> float:
    """Signed breakpoint distance (0-1) between two circular gene orders; invariant to the
    starting gene and to reading the genome on the opposite strand."""
    return round(float(go_core.breakpoint_distance(genes1, genes2, signed=True)), 4)


# -----------------------------------------------------------------------------
# qGO (Shi, Yang, Wei & Niu 2024, BMC Genomics 25:1097)
# -----------------------------------------------------------------------------
# The paper gives the procedure but no equations or code; this is an automated reading of it:
#  1. every gene order is written from the same start gene (ND1; the paper reorders the data to
#     "nad1, I, Q, M"), on the strand where that gene is +, and identical orders form one type;
#  2. each order is cut into regions at boundary genes (default trnN and trnY, the partition named
#     in the paper): genes up to the first boundary are region 1, then region 2, ...;
#  3. two orders are compared gene by gene after a homology alignment (the paper aligns by hand;
#     here: the longest common subsequence of the two orders). An aligned gene scores 0; a gene
#     at a different position scores its weight: 1 if it lies in the same region in both orders,
#     2 in adjacent regions, 3 otherwise; a gene on opposite strands adds 1; a gene present in
#     only one of the two orders scores 1 (not specified in the paper);
#  4. the pair score is the sum of its gene scores (pairwise distance matrix); a genome's RS is
#     its mean pair score against all other genomes, and a gene's RF its mean score over all
#     pairs of genomes.
QGO_DEFAULT_START = "ND1"
QGO_DEFAULT_BOUNDARIES = ("trnN", "trnY")


def qgo_prepare(genes, start=QGO_DEFAULT_START):
    """Normalized signed order starting at `start` (+ strand); unchanged start if it is absent."""
    if any(g == start for g, _ in genes):
        return go_core.normalize(genes, start)
    return go_core.normalize(genes, go_core.choose_anchor([genes]))


def qgo_regions(genes, boundaries=QGO_DEFAULT_BOUNDARIES):
    """{gene: region index (0-based)}: a new region starts after each boundary gene present."""
    cut = {g for g in boundaries}
    regions, r = {}, 0
    for g, _ in genes:
        regions[g] = r
        if g in cut:
            r += 1
    return regions


def _lcs_matched(a, b):
    """Genes aligned by a longest common subsequence of two name lists (deterministic)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    matched, i, j = set(), 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            matched.add(a[i])
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return matched


def qgo_pair_gene_scores(a, b, boundaries=QGO_DEFAULT_BOUNDARIES):
    """{gene: score} for two prepared orders (see the notes above)."""
    names_a, names_b = [g for g, _ in a], [g for g, _ in b]
    strand_a, strand_b = dict(a), dict(b)
    reg_a, reg_b = qgo_regions(a, boundaries), qgo_regions(b, boundaries)
    matched = _lcs_matched(names_a, names_b)
    scores = {}
    for g in set(names_a) | set(names_b):
        if g not in strand_a or g not in strand_b:
            scores[g] = 1
            continue
        sc = 0
        if g not in matched:
            sc += min(3, 1 + abs(reg_a[g] - reg_b[g]))
        if strand_a[g] != strand_b[g]:
            sc += 1
        scores[g] = sc
    return scores


@st.cache_data(show_spinner="Computing qGO pairwise scores...")
def calculate_qgo_shi(genomes, start=QGO_DEFAULT_START, boundaries=QGO_DEFAULT_BOUNDARIES):
    """qGO of Shi et al. (2024). Returns (pairwise distance DataFrame, RS DataFrame, RF DataFrame,
    types DataFrame)."""
    boundaries = tuple(boundaries)
    names = list(genomes.keys())
    prepared = {n: qgo_prepare(genomes[n], start) for n in names}

    # unique gene order types
    type_of, type_orders, type_members = {}, [], []
    keys = {}
    for n in names:
        k = tuple(prepared[n])
        if k not in keys:
            keys[k] = len(type_orders)
            type_orders.append(prepared[n])
            type_members.append([])
        type_of[n] = keys[k]
        type_members[keys[k]].append(n)

    t = len(type_orders)
    pair_scores = {}
    for i in range(t):
        for j in range(i + 1, t):
            pair_scores[(i, j)] = qgo_pair_gene_scores(type_orders[i], type_orders[j], boundaries)

    def type_dist(i, j):
        if i == j:
            return 0
        return sum(pair_scores[(min(i, j), max(i, j))].values())

    n_g = len(names)
    dist = np.zeros((n_g, n_g))
    for a in range(n_g):
        for b in range(a + 1, n_g):
            dist[a, b] = dist[b, a] = type_dist(type_of[names[a]], type_of[names[b]])
    df_dist = pd.DataFrame(dist, index=names, columns=names)

    rs = dist.sum(axis=1) / (n_g - 1) if n_g > 1 else np.zeros(n_g)
    df_rs = pd.DataFrame({
        "Genome": names,
        "Gene Order Type": [f"Type_{type_of[n] + 1}" for n in names],
        "RS (mean qGO score vs. other genomes)": np.round(rs, 4),
    }).sort_values("RS (mean qGO score vs. other genomes)", ascending=False)

    n_pairs = n_g * (n_g - 1) / 2
    rf_tot: Dict[str, float] = {}
    for (i, j), sc in pair_scores.items():
        w = len(type_members[i]) * len(type_members[j])
        for g, v in sc.items():
            rf_tot[g] = rf_tot.get(g, 0.0) + w * v
    all_genes = sorted({g for o in type_orders for g, _ in o})
    df_rf = pd.DataFrame({
        "Gene": all_genes,
        "RF (mean score over genome pairs)": [round(rf_tot.get(g, 0.0) / n_pairs, 4) if n_pairs else 0.0
                                              for g in all_genes],
    }).sort_values("RF (mean score over genome pairs)", ascending=False)

    df_types = pd.DataFrame({
        "Gene Order Type": [f"Type_{i + 1}" for i in range(t)],
        "Count": [len(m) for m in type_members],
        "Genomes": [", ".join(m) for m in type_members],
        "Order": [" ".join(f"{'-' if s < 0 else ''}{g}" for g, s in o) for o in type_orders],
    })
    return df_dist, df_rs, df_rf, df_types


# -----------------------------------------------------------------------------
# Cached qGO computation
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Computing entropy and positional distances...")
def calculate_qgo_full(
    genomes: Dict[str, List[str]]
) -> Tuple[dict, pd.DataFrame, pd.DataFrame, dict, pd.DataFrame, List[str]]:
    # Circular genomes: rotate/flip every genome to start at the same anchor gene (+ strand),
    # so the same order written from another start or strand is the same GOT and positions match.
    anchor = go_core.choose_anchor(genomes.values())
    norm = {name: go_core.normalize(genes, anchor) for name, genes in genomes.items()}
    names_only = {name: [g for g, _ in genes] for name, genes in norm.items()}

    all_genes = sorted(list(set(g for genes in names_only.values() for g in genes)))
    max_len = max(len(genes) for genes in names_only.values())
    total_genomes = len(genomes)

    # 1. Position frequency matrix
    position_matrix = np.zeros((len(all_genes), max_len))
    gene_to_idx = {gene: idx for idx, gene in enumerate(all_genes)}

    for genes in names_only.values():
        for pos_idx, gene in enumerate(genes):
            gene_row = gene_to_idx[gene]
            position_matrix[gene_row, pos_idx] += 1

    prob_matrix = position_matrix / total_genomes

    # 2. Entropia Posicional do Gene (H_i)
    gene_entropies = []
    for i, gene in enumerate(all_genes):
        row_probs = prob_matrix[i, :]
        non_zero_probs = row_probs[row_probs > 0]
        h_i = -np.sum(non_zero_probs * np.log2(non_zero_probs))
        gene_entropies.append(
            {
                "Gene": gene,
                "Position_Entropy_Hi": round(float(h_i), 4),
                "Mobility_Class": (
                    "High Mobility (Hotspot)"
                    if h_i > 1.0
                    else ("Moderate" if h_i > 0.3 else "Stable / Conservated")
                ),
            }
        )

    df_gene_entropy = pd.DataFrame(gene_entropies).sort_values(
        by="Position_Entropy_Hi", ascending=False
    )
    df_prob_matrix = pd.DataFrame(
        prob_matrix,
        index=all_genes,
        columns=[f"Pos_{i+1}" for i in range(max_len)],
    )

    # 3. Unique GOTs
    got_map = {}
    got_representatives = {}
    got_counts = {}

    for name, genes in norm.items():
        order_key = "->".join(f"{'-' if st_ < 0 else '+'}{g}" for g, st_ in genes)
        if order_key not in got_map:
            got_id = f"GOT_{len(got_map) + 1}"
            got_map[order_key] = got_id
            got_representatives[got_id] = genes
            got_counts[got_id] = 0
        got_counts[got_map[order_key]] += 1

    # 4. Breakpoint distance matrix between GOTs
    got_ids = list(got_representatives.keys())
    n_gots = len(got_ids)
    dist_matrix = np.zeros((n_gots, n_gots))

    for i in range(n_gots):
        for j in range(n_gots):
            if i != j:
                dist_matrix[i, j] = calculate_breakpoint_distance(
                    got_representatives[got_ids[i]],
                    got_representatives[got_ids[j]],
                )

    df_dist = pd.DataFrame(dist_matrix, index=got_ids, columns=got_ids)

    # 5. Global entropy and qGO index
    num_gots = len(got_map)
    global_entropy = -sum(
        (c / total_genomes) * np.log2(c / total_genomes)
        for c in got_counts.values()
    )
    max_entropy = np.log2(num_gots) if num_gots > 1 else 1.0
    qgo_index = global_entropy / max_entropy if num_gots > 1 else 0.0

    metrics = {
        "Total Genomes (N)": total_genomes,
        "Unique GOTs (S)": num_gots,
        "Global Entropy (H)": round(float(global_entropy), 4),
        "GOT Evenness": round(float(qgo_index), 4),
        "Anchor gene": anchor or "none (canonical rotation)",
    }

    return (
        metrics,
        df_gene_entropy,
        df_prob_matrix,
        got_counts,
        df_dist,
        got_ids,
    )


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """DataFrame to CSV bytes for download."""
    return df.to_csv(index=True).encode("utf-8")


# -----------------------------------------------------------------------------
# Interface Principal Streamlit
# -----------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="qGO - Gene Organization Diversity", page_icon="🧬", layout="wide"
    )
    st.title("🧬 qGO: Diversity of Mitochondrial Gene Organization")

    if order_hub.is_active():
        uploaded_gbk = order_hub.get_gbk_file()
        if not uploaded_gbk:
            order_hub.render_missing_gbk_notice()
            return
    else:
        uploaded_gbk = workspace.uploader(
            "Upload Multi-GenBank file (.gbk)", type=["gbk", "gb"]
        )

    if uploaded_gbk:
        gbk_bytes = uploaded_gbk.getvalue()
        genomes = parse_multi_gbk(gbk_bytes)

        if not genomes:
            st.error(
                "No valid gene or genome found in the file."
            )
            return

        # =====================================================================
        # PART 1: qGO (Shi et al. 2024)
        # =====================================================================
        st.header("1. qGO scores (Shi et al., 2024)")
        st.markdown(
            "Implementation of the procedure in Shi, Yang, Wei & Niu (2024), *BMC Genomics* 25:1097. "
            "The paper describes the steps but gives no equations or code, so some steps are automated "
            "here as explained below."
        )
        with st.expander("ℹ️ How the qGO score is computed here (and what is an interpretation)"):
            st.markdown(
                """
1. Each gene order is written from the same **start gene** (ND1 by default; the paper reorders its data to
   *nad1, I, Q, M*), on the strand where that gene is +. Identical orders form one **gene order type**.
2. Each order is cut into **regions** after the boundary genes (default **trnN** and **trnY**, the partition
   named in the paper): genes up to trnN are region 1, up to trnY region 2, the rest region 3.
3. Two orders are compared gene by gene after a **homology alignment**. The paper aligns by hand; here the
   alignment is the longest common subsequence of the two orders (*interpretation*).
   - aligned gene: 0;
   - gene at a different position: weight **1** (same region in both orders), **2** (adjacent regions)
     or **3** (other regions);
   - gene on opposite strands: **+1**;
   - gene present in only one of the two orders: **1** (*not specified in the paper*).
4. **Pair score** = sum of the gene scores (pairwise distance matrix and UPGMA tree);
   **RS** of a genome = mean pair score against all other genomes;
   **RF** of a gene = mean score of the gene over all pairs of genomes.
                """
            )

        all_names = sorted({g for genes in genomes.values() for g, _ in genes})
        c_start, c_bounds = st.columns([1, 2])
        with c_start:
            start_opts = all_names if QGO_DEFAULT_START in all_names else [all_names[0]] + all_names
            qgo_start = st.selectbox(
                "Start gene", start_opts,
                index=start_opts.index(QGO_DEFAULT_START) if QGO_DEFAULT_START in start_opts else 0,
                key="qgo_start_gene",
            )
        with c_bounds:
            qgo_bounds = st.multiselect(
                "Region boundary genes (a new region starts after each)",
                all_names,
                default=[g for g in QGO_DEFAULT_BOUNDARIES if g in all_names],
                key="qgo_boundaries",
            )

        df_qd, df_rs, df_rf, df_types = calculate_qgo_shi(genomes, qgo_start, tuple(qgo_bounds))

        m1, m2, m3 = st.columns(3)
        m1.metric("Genomes", len(genomes))
        m2.metric("Gene order types", len(df_types))
        m3.metric("Mean pairwise qGO score",
                  f"{df_qd.values[np.triu_indices(len(df_qd), 1)].mean():.2f}" if len(df_qd) > 1 else "0")

        q1, q2, q3, q4 = st.tabs([
            "🌳 Pairwise scores & tree", "🧬 RS per genome", "🎯 RF per gene", "📋 Gene order types",
        ])
        with q1:
            if len(df_qd) > 1 and df_qd.values.any():
                labels = df_qd.index.tolist()
                fig_q = ff.create_dendrogram(
                    df_qd.values, labels=labels, orientation="left",
                    linkagefun=lambda x: linkage(squareform(df_qd.values, checks=False), method="average"),
                )
                fig_q.update_layout(title="UPGMA tree of pairwise qGO scores",
                                    height=max(400, 22 * len(labels)), width=900,
                                    xaxis_title="qGO score")
                show_plotly(fig_q, "qgo_shi_tree", use_container_width=True)
            elif len(df_qd) > 1:
                st.info("All pairwise qGO scores are 0: every genome has the same gene organization.")
            st.dataframe(df_qd, use_container_width=True)
            st.download_button("📥 Download qGO Matrix CSV", data=convert_df_to_csv(df_qd),
                               file_name="qgo_pairwise_scores.csv", mime="text/csv", on_click="ignore")
        with q2:
            fig_rs = px.bar(df_rs, x="Genome", y="RS (mean qGO score vs. other genomes)",
                            color="Gene Order Type", title="Species rearrangement score (RS)")
            show_plotly(fig_rs, "qgo_shi_rs", use_container_width=True)
            st.dataframe(df_rs, use_container_width=True, hide_index=True)
            st.download_button("📥 Download RS CSV", data=df_rs.to_csv(index=False).encode("utf-8"),
                               file_name="qgo_rs.csv", mime="text/csv", on_click="ignore")
        with q3:
            fig_rf = px.bar(df_rf, x="Gene", y="RF (mean score over genome pairs)",
                            color="RF (mean score over genome pairs)", color_continuous_scale="Reds",
                            title="Gene rearrangement frequency (RF)")
            show_plotly(fig_rf, "qgo_shi_rf", use_container_width=True)
            st.dataframe(df_rf, use_container_width=True, hide_index=True)
            st.download_button("📥 Download RF CSV", data=df_rf.to_csv(index=False).encode("utf-8"),
                               file_name="qgo_rf.csv", mime="text/csv", on_click="ignore")
        with q4:
            st.dataframe(df_types, use_container_width=True, hide_index=True)

        st.markdown("---")

        # =====================================================================
        # PART 2: complementary gene order diversity statistics (not part of qGO)
        # =====================================================================
        st.header("2. Gene order type diversity (complementary statistics)")
        st.caption(
            "Not part of the qGO method of Shi et al. (2024): Shannon entropy of gene order type (GOT) "
            "frequencies, positional entropy of each gene and breakpoint distances between GOTs."
        )
        metrics, df_gene_entropy, df_prob_matrix, got_counts, df_dist, got_ids = (
            calculate_qgo_full(genomes)
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Genomes", metrics["Total Genomes (N)"])
        col2.metric("Unique Order Types (GOTs)", metrics["Unique GOTs (S)"])
        col3.metric("Global Entropy (H)", metrics["Global Entropy (H)"])
        col4.metric("GOT Evenness (H / log2 S)", metrics["GOT Evenness"])
        st.caption(
            f"Genomes are rotated/flipped to start at **{metrics['Anchor gene']}** on the + strand, so the "
            "same order annotated from another start or strand is the same GOT. GOTs take gene strand into "
            "account. Evenness = H / log2(S) (0 when S = 1)."
        )

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "📊 Gene Positional Entropy (H_i)",
                "🗺️ Gene Position Probability (P_ij)",
                "🌳 GOT Breakpoint Distance & Clustering",
                "📈 GOTs Distribution",
            ]
        )

        with tab1:
            st.subheader(
                "Positional Lability per Gene (Hotspots vs. Conserved)"
            )
            fig_entropy = px.bar(
                df_gene_entropy,
                x="Gene",
                y="Position_Entropy_Hi",
                color="Mobility_Class",
                title="Gene Positional Entropy (H_i)",
                color_discrete_map={
                    "High Mobility (Hotspot)": "red",
                    "Moderate": "orange",
                    "Stable / Conservated": "green",
                },
            )
            show_plotly(fig_entropy, "qgo_positional_entropy", use_container_width=True)
            st.dataframe(df_gene_entropy, use_container_width=True)

            st.download_button(
                "📥 Download Gene Entropy CSV",
                data=convert_df_to_csv(df_gene_entropy),
                file_name="gene_positional_entropy.csv",
                mime="text/csv", on_click="ignore"
            )

        with tab2:
            st.subheader("Gene Position Probability Heatmap (P_ij)")
            fig_heatmap = go.Figure(
                data=go.Heatmap(
                    z=df_prob_matrix.values,
                    x=df_prob_matrix.columns,
                    y=df_prob_matrix.index,
                    colorscale="Viridis",
                    colorbar=dict(title="Probability"),
                )
            )
            fig_heatmap.update_layout(height=700, yaxis={"autorange": "reversed"})
            show_plotly(fig_heatmap, "qgo_position_probability", use_container_width=True)

            st.download_button(
                "📥 Download Probability Matrix CSV",
                data=convert_df_to_csv(df_prob_matrix),
                file_name="gene_position_probability_matrix.csv",
                mime="text/csv", on_click="ignore"
            )

        with tab3:
            st.subheader(
                "GOT Breakpoint Distance Matrix & Hierarchical Dendrogram"
            )
            st.markdown(
                "Calculates breakpoint distances (0.0 to 1.0) between Gene Order Types and clusters them structurally."
            )

            if len(got_ids) > 1:
                condensed_dist = squareform(df_dist.values, checks=False)
                fig_dendro = ff.create_dendrogram(
                    df_dist.values,
                    labels=got_ids,
                    linkagefun=lambda x: linkage(condensed_dist, method="average"),
                )
                fig_dendro.update_layout(
                    title="Hierarchical Clustering of Gene Order Types (GOTs)",
                    width=800,
                    height=500,
                    xaxis_title="GOTs",
                    yaxis_title="Breakpoint Distance",
                )
                show_plotly(fig_dendro, "qgo_got_dendrogram", use_container_width=True)
            else:
                st.info(
                    "At least 2 unique GOTs are required to display hierarchical clustering."
                )

            st.markdown("#### Pairwise Breakpoint Distance Matrix")
            st.dataframe(df_dist, use_container_width=True)

            st.download_button(
                "📥 Download Distance Matrix CSV",
                data=convert_df_to_csv(df_dist),
                file_name="got_breakpoint_distance_matrix.csv",
                mime="text/csv", on_click="ignore"
            )

        with tab4:
            st.subheader("Gene Order Types (GOTs) Frequency")
            df_gots = pd.DataFrame(
                list(got_counts.items()), columns=["GOT", "Count"]
            )
            fig_pie = px.pie(
                df_gots, names="GOT", values="Count", title="Population GOTs Share"
            )
            show_plotly(fig_pie, "qgo_got_distribution", use_container_width=True)


if __name__ == "__main__":
    main()
