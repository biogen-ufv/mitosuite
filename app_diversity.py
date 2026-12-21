"""Nucleotide diversity & selection: per-gene pi, K2P, variable/informative sites, mean dN/dS and a
sliding-window pi along the concatenated PCG+rRNA alignment. Alignments and partitions download
ready for phylogenetics."""
import io

import plotly.graph_objects as go
import streamlit as st
from Bio import SeqIO

from common import bg, diversity, workspace
from common.plots import show_plotly


def _window_fig(res):
    win, parts = res["window"], res["partitions"]
    fig = go.Figure()
    for k, (g, a, b) in enumerate(parts):
        fig.add_vrect(x0=a, x1=b, fillcolor="#e0e7ff" if k % 2 else "#f8fafc", line_width=0, layer="below")
        fig.add_annotation(x=(a + b) / 2, y=1.02, yref="paper", text=g, showarrow=False,
                           textangle=-45, font=dict(size=10))
    fig.add_trace(go.Scatter(x=win["midpoint"], y=win["pi"], mode="lines", line=dict(color="#1E3A8A", width=1.6),
                             name="π"))
    fig.update_layout(title="Sliding-window nucleotide diversity (π) along the concatenated alignment",
                      xaxis_title="Alignment position (bp)", yaxis_title="π", height=430,
                      margin=dict(t=110), showlegend=False)
    return fig


def _bars(tab, col, title):
    fig = go.Figure(go.Bar(x=tab["gene"], y=tab[col], marker_color=["#1E3A8A" if t == "PCG" else "#ff7f0e"
                                                                      for t in tab["type"]]))
    fig.update_layout(title=title, yaxis_title=col, height=380)
    return fig


def _saturation_section(res):
    st.subheader("Substitution saturation")
    st.caption("Transitions (s) and transversions (v) of every pair of sequences against the K2P distance. "
               "Both rise linearly while unsaturated; transitions levelling off (or falling below "
               "transversions) at large distances means saturation, a common reason to drop or RY-code third "
               "codon positions before building trees.")
    genes = list(res["alignments"])
    c1, c2 = st.columns(2)
    g = c1.selectbox("Gene", genes, key="div_sat_gene")
    pcg = g in diversity.PCGS
    pos = c2.radio("Codon positions", ["all", "1+2", "3"] if pcg else ["all"], horizontal=True, key="div_sat_pos")
    sat = diversity.saturation(res["alignments"][g], pos)
    if sat.empty:
        st.info("No comparable pairs.")
        return
    d = sat.dropna(subset=["K2P"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["K2P"], y=d["transitions"], mode="markers", name="Transitions (s)",
                             marker=dict(color="#1E3A8A", size=6, symbol="x")))
    fig.add_trace(go.Scatter(x=d["K2P"], y=d["transversions"], mode="markers", name="Transversions (v)",
                             marker=dict(color="#ff7f0e", size=6, symbol="triangle-up")))
    fig.update_layout(title=f"Saturation plot: {g}" + ("" if pos == "all" else f", codon position {pos}"),
                      xaxis_title="K2P distance", yaxis_title="Proportion of sites", height=430)
    show_plotly(fig, f"saturation_{g}_{pos.replace('+', '')}", key="div_sat_fig")
    n_bad = int(sat["K2P"].isna().sum())
    if n_bad:
        st.warning(f"{n_bad} pair(s) past the K2P limit (distance undefined): strong saturation.")


def main():
    st.title("🧬 Nucleotide Diversity & Selection")
    st.caption("Per-gene alignments (PCGs codon-aware: protein alignment with MAFFT, back-translated), "
               "variable and parsimony-informative sites, nucleotide diversity π (Nei 1987), mean K2P "
               "distance, mean dN / mean dS (Nei–Gojobori) and sliding-window π: which genes are the best markers "
               "and where the hotspots are. The alignments and partitions also download for phylogenetics.")
    files = workspace.uploader("GenBank files (≥ 3 genomes)", type=["gb", "gbk", "gbff"],
                               accept_multiple_files=True, key="div_up")
    bg.watch("diversity", lambda res: st.session_state.__setitem__("div_res", res))
    if not files:
        if st.session_state.get("div_res"):
            _results()
        return
    recs = []
    for f in files:
        recs += list(SeqIO.parse(io.StringIO(f.getvalue().decode("utf-8", "replace")), "genbank"))
    if len(recs) < 3:
        st.warning("Select at least 3 annotated genomes.")
        return
    c1, c2, c3 = st.columns(3)
    window = c1.number_input("Window (bp)", 50, 2000, 300, 50, key="div_win")
    step = c2.number_input("Step (bp)", 5, 500, 25, 5, key="div_step")
    dnds = c3.checkbox("Mean dN / mean dS per PCG", len(recs) <= 30, key="div_dnds",
                       help="All pairs per gene; slow above ~30 genomes. dS saturates between distant taxa.")
    choice = bg.controls("diversity", default_background=len(recs) > 40 or (dnds and len(recs) > 20),
                         hint="About 1 min for 30 genomes with dN/dS; grows quickly with more genomes.")
    if st.button(f"▶ Run ({len(recs)} genomes)", type="primary", key="div_go", disabled=not choice.ok):
        if choice.background:
            bg.submit("diversity", "common.diversity:analyse",
                      dict(records=recs, window=int(window), step=int(step), with_dnds=bool(dnds)),
                      label=f"{len(recs)} genomes", email=choice.email)
        bar = st.progress(0.0)
        st.session_state["div_res"] = diversity.analyse(recs, window, step, dnds,
                                                        progress=lambda p, t: bar.progress(p, t))
        st.session_state.pop("bg_loaded_diversity", None)
        bar.empty()
    _results()


def _results():
    res = st.session_state.get("div_res")
    if not res:
        return
    bg.loaded_caption("diversity")
    tab = res["table"]
    st.dataframe(tab.style.format({"pi": "{:.4f}", "mean K2P": "{:.4f}", "Ts/Tv": "{:.2f}", "mean dN/dS": "{:.3f}"},
                                  na_rep="–"),
                 hide_index=True, use_container_width=True)
    best = tab.sort_values("pi", ascending=False).head(3)["gene"].tolist()
    st.caption(f"Most variable genes (π): {', '.join(best)}.")
    show_plotly(_window_fig(res), "sliding_window_pi", key="div_win_fig")
    a, b = st.columns(2)
    with a:
        show_plotly(_bars(tab, "pi", "Nucleotide diversity per gene"), "pi_per_gene", key="div_pi_fig")
    with b:
        if "mean dN/dS" in tab:
            st.caption("Mean dN / mean dS over all pairs (Nei–Gojobori with Jukes–Cantor; pairs with saturated dS "
                       "left out): a descriptive summary of constraint per gene, not a test of selection.")
            show_plotly(_bars(tab[tab.type == "PCG"], "mean dN/dS", "Mean dN / mean dS per PCG"), "dnds_per_gene",
                        key="div_dnds_fig")
        else:
            show_plotly(_bars(tab, "mean K2P", "Mean K2P distance per gene"), "k2p_per_gene", key="div_k2p_fig")
    _saturation_section(res)
    st.download_button("⬇ Alignments, concatenated matrix, partitions and tables (.zip)", diversity.bundle(res),
                       "diversity_alignments.zip", "application/zip", key="div_zip", on_click="ignore")
