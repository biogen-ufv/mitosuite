import re
from typing import Dict, List, Tuple
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

from common import order_hub, workspace

from common import gene_order as go_core
from common.plots import show_plotly


# =============================================================================
# 1. GENBANK PARSER & FEATURE EXTRACTION
# =============================================================================
GENE_FILTER_CLASSES = {
    "All": ("PCG", "tRNA", "rRNA", "CR"),
    "PCGs + rRNAs": ("PCG", "rRNA"),
    "PCGs Only": ("PCG",),
    "tRNAs Only": ("tRNA",),
    "rRNAs Only": ("rRNA",),
}


@st.cache_data(show_spinner="Extracting and filtering genes from GenBank file...")
def parse_multi_gbk_advanced(
    gbk_bytes: bytes, gene_filter: str = "All"
) -> Dict[str, List[Tuple[str, int]]]:
    """Extracts genes in (Gene_Name, Strand) format, where Strand is +1 or -1, in coordinate order.
    The gene class comes from the standardized name (not the feature type), so tRNA/rRNA `gene`
    features are not counted as PCGs; a `gene` and its CDS/tRNA/rRNA count once."""
    classes = GENE_FILTER_CLASSES.get(gene_filter, GENE_FILTER_CLASSES["All"])
    return go_core.parse_gene_orders(gbk_bytes, classes=classes)


# =============================================================================
# 2. CORE qMGR ALGORITHM (Zhang et al. 2020, Mitochondrion 52:20-23)
# =============================================================================
# Faithful to the reference implementation (github.com/zhanglab2019/qMGR, qMGR.pl):
#  * the reference ("benchmark") is a circular gene order; every gene has a left and a right
#    neighbour;
#  * for each gene of a genome, a changed right neighbour scores 1 and a changed left neighbour
#    scores 1 (direction matters, so an inverted block is detected even without strand data);
#  * each reference gene missing from the genome scores 2;
#  * RS (species rearrangement score) = sum of the scores of the genome (0 = same order as the
#    reference); RF (gene rearrangement frequency) = sum over genomes of the gene's score / (2 N).
# Before comparing, each genome is read in the same direction as the reference (flipped when
# the anchor gene lies on the opposite strand), since circular genomes may be annotated on either
# strand. "Strand-sensitive" (not in the original) also requires the neighbours' strands to match.
MOST_FREQUENT = "★ Most frequent arrangement"


def _oriented(genes, ref_genes):
    """`genes` read in the same direction as `ref_genes` (anchor gene on the same strand)."""
    anchor = go_core.choose_anchor([ref_genes, genes])
    if anchor is None:
        return list(genes)
    s_ref = next(s for g, s in ref_genes if g == anchor)
    s_q = next(s for g, s in genes if g == anchor)
    return go_core.flip(genes) if s_ref * s_q < 0 else list(genes)


def _label(gene, check_strand):
    g, s = gene
    return (g, s) if check_strand else g


_COPY_SUFFIX = re.compile(r"_\d+$")


def _base(genes):
    """Extra copies (trnM_2) are compared under the gene's own name, as in qMGR.pl."""
    return [(_COPY_SUFFIX.sub("", g), s) for g, s in genes]


def qmgr_gene_scores(ref_genes, genes, check_strand: bool = False) -> Dict[str, int]:
    """{gene: score} of one genome against the reference (see module notes)."""
    genes = _base(_oriented(genes, ref_genes))
    ref_genes = _base(ref_genes)
    n_ref = len(ref_genes)
    left, right = {}, {}
    for i, gene in enumerate(ref_genes):
        left[gene[0]] = _label(ref_genes[(i - 1) % n_ref], check_strand)
        right[gene[0]] = _label(ref_genes[(i + 1) % n_ref], check_strand)

    n = len(genes)
    scores: Dict[str, int] = {}
    for i, gene in enumerate(genes):
        g = gene[0]
        sc = 0
        if n > 1:
            sc += right.get(g) != _label(genes[(i + 1) % n], check_strand)
            sc += left.get(g) != _label(genes[(i - 1) % n], check_strand)
        scores[g] = scores.get(g, 0) + sc
    present = {g for g, _ in genes}
    for g, _ in ref_genes:
        if g not in present:
            scores[g] = scores.get(g, 0) + 2
    return scores


def resolve_reference(genomes: Dict[str, List[Tuple[str, int]]], choice: str) -> str:
    """Genome name to use as reference: the chosen one, or a representative of the most frequent
    arrangement (ties: first in file order)."""
    if choice in genomes:
        return choice
    anchor = go_core.choose_anchor(genomes.values())
    keys = {n: go_core.order_key(go_core.normalize(g, anchor)) for n, g in genomes.items()}
    counts: Dict[tuple, int] = {}
    for k in keys.values():
        counts[k] = counts.get(k, 0) + 1
    best = max(counts.values())
    return next(n for n, k in keys.items() if counts[k] == best)


def assign_haplotype_ids(
    genomes: Dict[str, List[Tuple[str, int]]], check_strand: bool = True
) -> Dict[str, str]:
    """Assigns haplotype IDs (Haplotype_1, ...) per gene arrangement. Genomes are rotated/flipped
    to a common anchor gene first, so the same circular order is one haplotype."""
    anchor = go_core.choose_anchor(genomes.values())
    pattern_to_id = {}
    genome_to_haplo_id = {}

    for name, genes in genomes.items():
        pattern = go_core.order_key(go_core.normalize(genes, anchor), signed=check_strand)
        if pattern not in pattern_to_id:
            pattern_to_id[pattern] = f"Haplotype_{len(pattern_to_id) + 1}"
        genome_to_haplo_id[name] = pattern_to_id[pattern]

    return genome_to_haplo_id


@st.cache_data(show_spinner="Calculating qMGR metrics...")
def calculate_qmgr_full(
    genomes: Dict[str, List[Tuple[str, int]]],
    ref_name: str,
    check_strand: bool = False,
) -> pd.DataFrame:
    """RS of every genome against the reference, plus RS / (2 x reference genes) for comparing
    datasets of different sizes (0 = same order as the reference)."""
    ref_genes = genomes[ref_name]
    haplo_ids = assign_haplotype_ids(genomes, check_strand)
    max_rs = 2 * len(ref_genes)

    results = []
    for name, genes in genomes.items():
        rs = sum(qmgr_gene_scores(ref_genes, genes, check_strand).values())
        results.append(
            {
                "Genome": name,
                "Haplotype Pattern": haplo_ids[name],
                "RS (rearrangement score)": rs,
                "RS normalized": round(rs / max_rs, 4) if max_rs else 0.0,
            }
        )

    return pd.DataFrame(results).sort_values(by="RS (rearrangement score)", ascending=False)


# =============================================================================
# 3. QUANTITATIVE ANALYSIS MODULES
# =============================================================================
@st.cache_data(show_spinner="Calculating pairwise matrix (All vs All)...")
def calculate_pairwise_qmgr(
    genomes: Dict[str, List[Tuple[str, int]]], check_strand: bool = False
) -> pd.DataFrame:
    """N x N matrix of normalized RS: row = genome used as reference, column = scored genome."""
    names = list(genomes.keys())
    matrix = np.zeros((len(names), len(names)))
    for i, name_i in enumerate(names):
        max_rs = 2 * len(genomes[name_i])
        for j, name_j in enumerate(names):
            if i != j and max_rs:
                rs = sum(qmgr_gene_scores(genomes[name_i], genomes[name_j], check_strand).values())
                matrix[i, j] = round(rs / max_rs, 4)
    return pd.DataFrame(matrix, index=names, columns=names)


@st.cache_data(show_spinner="Calculating rearrangement frequency per gene (RF)...")
def calculate_rf_per_gene(
    genomes: Dict[str, List[Tuple[str, int]]],
    ref_name: str,
    check_strand: bool = False,
) -> pd.DataFrame:
    """RF of each reference gene = sum over genomes of its score / (2 x number of genomes)."""
    ref_genes = _base(genomes[ref_name])
    totals = {g: 0 for g, _ in ref_genes}
    for genes in genomes.values():
        for g, sc in qmgr_gene_scores(ref_genes, genes, check_strand).items():
            if g in totals:
                totals[g] += sc
    n = len(genomes)
    rf_results = [
        {
            "Gene": g,
            "Summed Score": tot,
            "Total Genomes": n,
            "Rearrangement Frequency (RF)": round(tot / (2 * n), 4) if n else 0.0,
        }
        for g, tot in totals.items()
    ]
    return pd.DataFrame(rf_results).sort_values(
        by="Rearrangement Frequency (RF)", ascending=False
    )


def compare_gene_classes(
    gbk_bytes: bytes, ref_name: str, check_strand: bool = False
) -> pd.DataFrame:
    """Compares normalized RS across PCG, tRNA, and rRNA subsets."""
    classes = ["PCGs Only", "tRNAs Only", "PCGs + rRNAs"]
    combined_results = []

    for g_class in classes:
        parsed = parse_multi_gbk_advanced(gbk_bytes, g_class)
        if ref_name in parsed:
            df = calculate_qmgr_full(parsed, ref_name, check_strand)
            df["Gene Class"] = g_class
            combined_results.append(df)

    if combined_results:
        return pd.concat(combined_results, ignore_index=True)
    return pd.DataFrame()


@st.cache_data(show_spinner="Mapping junctions and breakpoints...")
def calculate_breakpoints(
    genomes: Dict[str, List[Tuple[str, int]]],
    ref_name: str,
    check_strand: bool = True,
) -> pd.DataFrame:
    """For each junction (adjacency) of the reference, how many genomes keep it; a junction
    read on the opposite strand (B(-) -> A(-) for A(+) -> B(+)) counts as conserved."""
    ref_genes = genomes[ref_name]
    n_ref = len(ref_genes)
    genome_adjs = {name: set(go_core.adjacencies(genes, signed=check_strand)) for name, genes in genomes.items()}
    total_genomes = len(genomes)

    breakpoint_stats = []
    for i in range(n_ref):
        g1, s1 = ref_genes[i]
        g2, s2 = ref_genes[(i + 1) % n_ref]
        if check_strand:
            j_str = f"{g1}({'+' if s1 >= 0 else '-'}) ➔ {g2}({'+' if s2 >= 0 else '-'})"
        else:
            j_str = f"{g1} ➔ {g2}"
        adj = go_core.adjacency((g1, s1), (g2, s2), signed=check_strand)
        conserved_count = sum(1 for a in genome_adjs.values() if adj in a)

        breakpoint_stats.append(
            {
                "Gene Junction (Reference)": j_str,
                "Conserved Genomes": conserved_count,
                "Broken Genomes": total_genomes - conserved_count,
                "Breakpoint Frequency": round(float(1.0 - conserved_count / total_genomes), 4),
            }
        )

    return pd.DataFrame(breakpoint_stats).sort_values(
        by="Breakpoint Frequency", ascending=False
    )


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts DataFrame to CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


# =============================================================================
# 4. MAIN INTERFACE (STREAMLIT APP WITH TABS)
# =============================================================================
def main():
    st.set_page_config(
        page_title="qMGR Suite - Analysis Platform", page_icon="🧬", layout="wide"
    )

    st.title("🧬 qMGR Suite: Complete Mitochondrial Rearrangement Platform")
    st.markdown(
        "Quantification of mitogenome rearrangements (qMGR; Zhang et al. 2020, *Mitochondrion* 52:20-23). "
        "For each gene, a changed left or right neighbour relative to the reference scores 1 and a missing "
        "reference gene scores 2. **RS** = sum of the scores of a genome (0 = same order as the reference); "
        "**RF** = summed score of a gene / (2 × number of genomes)."
    )

    if order_hub.is_active():
        uploaded_gbk = order_hub.get_gbk_file()
        if not uploaded_gbk:
            order_hub.render_missing_gbk_notice()
            return
    else:
        uploaded_gbk = workspace.uploader(
            "Upload Multi-GenBank File (.gbk, .gb)", type=["gbk", "gb"]
        )

    if uploaded_gbk:
        # Sidebar Settings
        st.sidebar.header("⚙️ General Parameters")

        gene_filter = st.sidebar.selectbox(
            "Gene Filter (Tabs 1 & 2)",
            ["All", "PCGs + rRNAs", "PCGs Only", "tRNAs Only", "rRNAs Only"],
            key="qmgr_gene_filter",
        )

        check_strand = st.sidebar.checkbox(
            "Strand-Sensitive (+ / -)", value=False, key="qmgr_check_strand",
            help="Not in the original qMGR: neighbours must also be on the same strand.",
        )

        gbk_bytes = uploaded_gbk.getvalue()
        genomes = parse_multi_gbk_advanced(gbk_bytes, gene_filter)

        if not genomes:
            st.error("No valid features were found with the selected filter.")
            return

        genome_keys = [MOST_FREQUENT] + list(genomes.keys())
        if st.session_state.get("qmgr_ref_genome") not in genome_keys:
            st.session_state.pop("qmgr_ref_genome", None)

        ref_choice = st.sidebar.selectbox(
            "Reference (benchmark) gene order",
            genome_keys,
            key="qmgr_ref_genome",
        )
        ref_genome = resolve_reference(genomes, ref_choice)
        if ref_choice == MOST_FREQUENT:
            st.sidebar.caption(f"Most frequent arrangement represented by **{ref_genome}**.")

        # Haplotype Pattern Mapping
        haplo_map = assign_haplotype_ids(genomes, check_strand)

        # Tab Layout
        tab1, tab2, tab3, tab4, tab5 = st.tabs(
            [
                "📊 Reference qMGR",
                "🔥 Pairwise Heatmap (N x N)",
                "🎯 Gene Hotspots (RF)",
                "⚖️ PCGs vs tRNAs",
                "🗺️ Architecture & Breakpoints",
            ]
        )

        # ---------------------------------------------------------------------
        # TAB 1: Reference qMGR
        # ---------------------------------------------------------------------
        with tab1:
            st.subheader(f"Rearrangement score (RS) relative to the reference: **{ref_genome}**")
            df_qmgr = calculate_qmgr_full(genomes, ref_genome, check_strand)

            col1, col2 = st.columns([2, 1])
            with col1:
                fig1 = px.bar(
                    df_qmgr,
                    x="Genome",
                    y="RS (rearrangement score)",
                    color="Haplotype Pattern",
                    hover_data=["Haplotype Pattern", "RS normalized"],
                    color_discrete_sequence=px.colors.qualitative.Set2,
                    title="Rearrangement Score RS per Genome (0 = same order as the reference)",
                )
                show_plotly(fig1, "qmgr_reference", use_container_width=True)

            with col2:
                st.dataframe(df_qmgr, use_container_width=True)
                st.download_button(
                    "📥 Download qMGR Table (CSV)",
                    data=convert_df_to_csv(df_qmgr),
                    file_name="qmgr_reference_results.csv",
                    mime="text/csv", on_click="ignore"
                )

        # ---------------------------------------------------------------------
        # TAB 2: Pairwise Heatmap (N x N)
        # ---------------------------------------------------------------------
        with tab2:
            st.subheader("🔥 Pairwise Rearrangement Matrix (All vs All)")
            st.markdown(
                "Normalized RS of each column genome when the row genome is used as reference "
                "(0 = same order). Not symmetric when gene content differs."
            )

            df_pairwise = calculate_pairwise_qmgr(genomes, check_strand)

            fig2 = px.imshow(
                df_pairwise,
                labels=dict(x="Scored genome", y="Reference genome", color="RS normalized"),
                x=df_pairwise.columns,
                y=df_pairwise.index,
                color_continuous_scale="Reds",
                text_auto=True,
                aspect="auto",
            )
            fig2.update_layout(title="Pairwise Normalized Rearrangement Score")
            show_plotly(fig2, "qmgr_pairwise_heatmap", use_container_width=True)

            st.download_button(
                "📥 Download Pairwise Matrix (CSV)",
                data=convert_df_to_csv(df_pairwise),
                file_name="qmgr_pairwise_matrix.csv",
                mime="text/csv", on_click="ignore"
            )

        # ---------------------------------------------------------------------
        # TAB 3: Gene Hotspots (RF)
        # ---------------------------------------------------------------------
        with tab3:
            st.subheader("🎯 Rearrangement Frequency per Gene ($RF_{gene}$)")
            st.markdown(
                "Genes with high RF are rearrangement hotspots; RF = 0 means the gene kept both "
                "reference neighbours in every genome. "
                "$$RF_{gene} = \\frac{\\sum_{genomes} \\text{score}_{gene}}{2N}$$"
            )

            df_rf = calculate_rf_per_gene(genomes, ref_genome, check_strand)

            fig3 = px.bar(
                df_rf,
                x="Gene",
                y="Rearrangement Frequency (RF)",
                color="Rearrangement Frequency (RF)",
                color_continuous_scale="Reds",
                title="Gene Mobility and Hotspot Mapping",
            )
            show_plotly(fig3, "qmgr_gene_hotspots", use_container_width=True)

            st.dataframe(df_rf, use_container_width=True)
            st.download_button(
                "📥 Download Hotspot Data (CSV)",
                data=convert_df_to_csv(df_rf),
                file_name="qmgr_gene_hotspots.csv",
                mime="text/csv", on_click="ignore"
            )

        # ---------------------------------------------------------------------
        # TAB 4: PCGs vs tRNAs
        # ---------------------------------------------------------------------
        with tab4:
            st.subheader("⚖️ Mutational Dynamics: PCGs vs tRNAs vs rRNAs")
            st.markdown(
                "Evaluates the biological hypothesis of rearrangement rate variation across different functional gene classes."
            )

            df_classes = compare_gene_classes(gbk_bytes, ref_genome, check_strand)

            if not df_classes.empty:
                col_box, col_tbl = st.columns([2, 1])

                with col_box:
                    fig4 = px.box(
                        df_classes,
                        x="Gene Class",
                        y="RS normalized",
                        color="Gene Class",
                        points="all",
                        hover_data=["Genome"],
                        title="Normalized Rearrangement Score by Gene Class",
                    )
                    show_plotly(fig4, "qmgr_gene_classes", use_container_width=True)

                with col_tbl:
                    st.dataframe(df_classes, use_container_width=True)
                    st.download_button(
                        "📥 Download Class Comparison Table (CSV)",
                        data=convert_df_to_csv(df_classes),
                        file_name="qmgr_gene_class_comparison.csv",
                        mime="text/csv", on_click="ignore"
                    )

        # ---------------------------------------------------------------------
        # TAB 5: Architecture & Breakpoints
        # ---------------------------------------------------------------------
        with tab5:
            st.subheader("🗺️ Breakpoint and Synteny Mapping")

            st.markdown("#### 1. Junction Breakpoint Frequency")
            df_bp = calculate_breakpoints(genomes, ref_genome, check_strand)

            fig5 = px.bar(
                df_bp,
                x="Gene Junction (Reference)",
                y="Breakpoint Frequency",
                color="Breakpoint Frequency",
                color_continuous_scale="Magma",
                title="Specific Synteny Breakpoints Relative to Reference",
            )
            show_plotly(fig5, "qmgr_breakpoints", use_container_width=True)

            st.dataframe(df_bp, use_container_width=True)

            st.markdown("---")
            st.markdown("#### 2. Unique Haplotype Pattern Summary")

            pattern_df = (
                pd.DataFrame(
                    list(haplo_map.items()), columns=["Specimen", "Haplotype Pattern"]
                )
                .groupby("Haplotype Pattern")["Specimen"]
                .apply(list)
                .reset_index()
            )
            pattern_df["Count"] = pattern_df["Specimen"].apply(len)
            pattern_df["Specimens List"] = pattern_df["Specimen"].apply(
                lambda x: ", ".join(x)
            )

            st.dataframe(
                pattern_df[["Haplotype Pattern", "Count", "Specimens List"]],
                use_container_width=True,
            )


if __name__ == "__main__":
    main()
