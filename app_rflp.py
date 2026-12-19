"""MitoRFLP: PCR-RFLP marker design for species (or group) identification from mitochondrial
sequences, with a restriction-site presence/absence matrix and a dendrogram of the groups."""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from Bio import SeqIO

from common import bg, rflp, workspace
from common.genes import feature_name
from common.plots import show_matplotlib, show_plotly

K = "rflp_"


def _gel_figure(row, groups, gel: rflp.Gel):
    """Virtual agarose gel: one lane per group, bands on a log scale, 100-bp ladder."""
    ladder = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 2000]
    lanes = ["Ladder"] + groups
    fig = go.Figure()
    sizes_all = []
    for x, lane in enumerate(lanes):
        frags = ladder if lane == "Ladder" else rflp.parse_fragments(row[f"Fragments [{lane}]"])
        for f in frags:
            vis = lane == "Ladder" or f >= gel.min_visible
            sizes_all.append(f)
            fig.add_shape(type="line", x0=x - 0.32, x1=x + 0.32, y0=f, y1=f,
                          line=dict(color="#111827" if vis else "#D1D5DB", width=4 if lane != "Ladder" else 2))
        fig.add_trace(go.Scatter(x=[x] * len(frags), y=frags, mode="markers", marker=dict(size=1, opacity=0),
                                 hovertemplate=f"<b>{lane}</b><br>%{{y}} bp<extra></extra>", showlegend=False))
    top = max(max(sizes_all, default=1000), 1000) * 1.3
    fig.update_layout(
        title=f"Virtual gel: {row['Enzyme(s)']} (amplicon {row['Amplicon size (bp)']} bp)",
        yaxis=dict(type="log", range=[np.log10(max(10, gel.min_visible * 0.5)), np.log10(top)],
                   title="Fragment size (bp)"),
        xaxis=dict(tickmode="array", tickvals=list(range(len(lanes))),
                   ticktext=[lane if lane == "Ladder" else f"<i>{lane}</i>" for lane in lanes], tickangle=-35),
        plot_bgcolor="#F3F4F6", height=460, margin=dict(b=140))
    return fig


def _dendrogram(binary, metric, method):
    from scipy.cluster.hierarchy import dendrogram
    Z, D = rflp.cluster(binary, metric, method)
    n = len(binary)
    fig, ax = plt.subplots(figsize=(9, max(3.0, 0.42 * n + 1.2)))
    dendrogram(Z, labels=list(binary.index), orientation="left", ax=ax, color_threshold=0,
               above_threshold_color="#1E3A8A", leaf_font_size=10)
    for t in ax.get_yticklabels():
        t.set_fontstyle("italic")
    ax.set_xlabel(f"{rflp.DISTANCES[metric]} distance")
    ax.set_title(f"{rflp.METHODS[method].split(' (')[0]} dendrogram of restriction-site presence/absence "
                 f"({binary.shape[1]} loci)", fontsize=11)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return fig, Z, D


def _cluster_section(binary: pd.DataFrame, key: str):
    if binary.shape[0] < 3:
        st.info("A dendrogram needs at least 3 groups.")
        return
    c1, c2 = st.columns(2)
    metric = c1.selectbox("Distance", list(rflp.DISTANCES), format_func=rflp.DISTANCES.get, key=f"{key}_m")
    methods = [m for m in rflp.METHODS if m != "ward" or metric == "euclidean"]
    method = c2.selectbox("Clustering", methods, format_func=rflp.METHODS.get, key=f"{key}_c",
                          help="Ward is offered only with Euclidean distances.")
    fig, Z, D = _dendrogram(binary, metric, method)
    show_matplotlib(fig, "rflp_dendrogram", key=f"{key}_fig")
    nwk = rflp.to_newick(Z, list(binary.index))
    a, b, c = st.columns(3)
    a.download_button("⬇ Tree (Newick, for iTOL/FigTree)", nwk.encode(), "rflp_tree.nwk", "text/plain",
                      key=f"{key}_nwk", on_click="ignore")
    b.download_button("⬇ Distance matrix (CSV)", D.to_csv().encode(), "rflp_distances.csv", "text/csv",
                      key=f"{key}_dcsv", on_click="ignore")
    with c:
        from common import phylostudio
        phylostudio.render_phylostudio_handoff_widget(
            phylostudio.build_tree_handoff_payload(
                nwk, title="MitoRFLP Dendrogram (MitoSuite)", filename="rflp_tree", source="mitosuite",
            ),
            key=f"{key}_ps",
            button_label="🎨 Send to PhyloStudio",
            open_label="🚀 Open in PhyloStudio",
            fallback_filename="rflp_tree.phylocrex.json",
        )
    with st.expander("Distance matrix"):
        st.dataframe(D.style.format("{:.3f}"), use_container_width=True)


def _load_sequences():
    """[(id, header/organism, sequence)], source label, is_genbank."""
    files = workspace.uploader("Sequences (FASTA, aligned or not; or annotated GenBank)",
                               type=["fasta", "fa", "fas", "fna", "gb", "gbk", "gbff"],
                               accept_multiple_files=True, key=f"{K}up")
    if not files:
        return None, None
    fasta, gb = [], []
    for f in files:
        text = f.getvalue().decode("utf-8", "replace")
        if text.lstrip().upper().startswith("LOCUS"):
            gb += list(SeqIO.parse(io.StringIO(text), "genbank"))
        else:
            fasta += list(SeqIO.parse(io.StringIO(text), "fasta"))
    seqs = [(r.id, r.description, str(r.seq).upper()) for r in fasta]
    if gb:
        regions = sorted({feature_name(f) for r in gb for f in r.features
                          if f.type in ("CDS", "rRNA") and feature_name(f)})
        default = regions.index("COX1") + 1 if "COX1" in regions else 0
        region = st.selectbox("Region of the GenBank records", ["Whole sequence"] + regions, index=default,
                              key=f"{K}region", help="The gene is extracted from every record (5'→3').")
        got = rflp.records_from_genbank(gb, region)
        if len(got) < len(gb):
            st.warning(f"{len(gb) - len(got)} record(s) without {region} were left out.")
        seqs += [(i, org, s) for i, org, s in got]
    return seqs, bool(gb)


def _groups(seqs):
    c1, c2, c3 = st.columns([2, 1, 1])
    modes = {"genbank": "Genus + species from the header (GenBank style)", "first": "First word of the header",
             "field": "Field of the ID split by a delimiter", "one": "Each sequence is its own group"}
    mode = c1.selectbox("Group (species) of each sequence", list(modes), format_func=modes.get, key=f"{K}gmode",
                        help="For GenBank records the header is the organism name.")
    delim, idx = "_", 0
    if mode == "field":
        delim = c2.text_input("Delimiter", "_", key=f"{K}delim")
        idx = c3.number_input("Field (0 = first)", 0, 20, 0, key=f"{K}fidx")
    if mode == "one":
        return [s[0] for s in seqs]
    return [rflp.group_name(s[1], mode, delim, int(idx)) for s in seqs]


def main():
    st.title("✂️ MitoRFLP: PCR-RFLP Marker Design")
    st.caption("Finds restriction sites that are fixed within groups (species) and differ between them, "
               "designs flanking primers in conserved regions and simulates the digests (single or double) "
               "on every sequence. Enzymes, sites and cut positions from REBASE (Biopython), both strands; "
               "isoschizomers collapsed. Also a presence/absence matrix of the diagnostic sites and a "
               "dendrogram of the groups.")
    mode = st.radio("Input", ["Sequences", "Presence/absence matrix (CSV)"], horizontal=True, key=f"{K}mode")
    if mode.startswith("Presence"):
        up = st.file_uploader("Binary matrix: groups in rows, loci in columns (0/1), first column = group",
                              type=["csv", "tsv"], key=f"{K}csv")
        if up:
            text = up.getvalue().decode("utf-8", "replace")
            df = pd.read_csv(io.StringIO(text), sep="\t" if "\t" in text.splitlines()[0] else ",", index_col=0)
            df = df.apply(pd.to_numeric, errors="coerce")
            if df.isna().any().any() or not set(np.unique(df.values)) <= {0, 1}:
                st.error("The matrix must contain only 0 and 1 (groups in rows, first column = group name).")
                return
            st.dataframe(df, use_container_width=True)
            _cluster_section(df.astype(int), f"{K}csvc")
        return

    bg.watch("rflp", lambda res: st.session_state.__setitem__(f"{K}res", res))
    seqs, _ = _load_sequences()
    if not seqs:
        _results()
        return
    if len(seqs) < 2:
        st.warning("At least two sequences are needed.")
        return
    groups = _groups(seqs)
    summary = pd.Series(groups).value_counts()
    st.caption(f"{len(seqs)} sequences · {len(summary)} groups: "
               + ", ".join(f"*{g}* ({n})" for g, n in summary.items()))
    if len(summary) < 2:
        st.warning("At least two groups are needed.")
        return
    if (summary == 1).any():
        st.info("Groups with a single sequence cannot show intra-group variation: the markers found for them "
                "may not hold in other individuals. Use several sequences per group when you can.")

    with st.expander("⚙️ Enzymes, primers and gel", expanded=False):
        c1, c2, c3 = st.columns(3)
        commercial = c1.checkbox("Commercially available enzymes only", True, key=f"{K}comm")
        site_min, site_max = c1.slider("Recognition site length (bp)", 4, 8, (4, 8), key=f"{K}site")
        no_degenerate_site = c1.checkbox("Exclude enzymes with degenerate sites (N, R, Y…)", False, key=f"{K}nodeg")
        double = c1.checkbox("Try double digests", True, key=f"{K}double",
                             help="Pairs of enzymes in the same amplicon, only where no single enzyme already "
                                  "separates every group, and kept only when the pair separates more groups.")
        require_all = c1.checkbox("Only assays that separate every group", False, key=f"{K}all")
        pmin, pmax = c2.slider("Primer length (nt)", 15, 35, (18, 24), key=f"{K}plen")
        maxdeg = c2.number_input("Max. degenerate bases per primer", 0, 8, 2, key=f"{K}pdeg",
                                 help="IUPAC codes in the consensus of all sequences. Distant species need more.")
        tmin, tmax = c2.slider("Tm (°C)", 40.0, 75.0, (52.0, 65.0), 0.5, key=f"{K}tm")
        gmin, gmax = c2.slider("GC (%)", 20.0, 80.0, (40.0, 60.0), 1.0, key=f"{K}gc")
        amin, amax = c3.slider("Amplicon size (bp)", 80, 3000, (150, 800), 10, key=f"{K}amp")
        visible = c3.number_input("Smallest visible fragment (bp)", 0, 500, 50, 10, key=f"{K}vis")
        tol_bp = c3.number_input("Gel resolution: bp", 0, 100, 10, key=f"{K}tolbp")
        tol_pct = c3.number_input("Gel resolution: % of size", 0.0, 30.0, 5.0, 0.5, key=f"{K}tolpct",
                                  help="Two fragments are resolved when they differ by more than "
                                       "max(bp, % of the larger fragment).")
        max_res = c3.number_input("Assays to report (best)", 10, 2000, 300, 10, key=f"{K}max")

    choice = bg.controls("rflp", default_background=len(seqs) > 150,
                         hint="MAFFT and the double digests take longer with many or long sequences.")
    if st.button(f"▶ Find markers ({len(seqs)} sequences)", type="primary", key=f"{K}go", disabled=not choice.ok):
        kw = dict(seqs=[tuple(s) for s in seqs], groups=list(groups), commercial=commercial, site_min=int(site_min),
                  site_max=int(site_max), no_degenerate_site=no_degenerate_site,
                  rules=rflp.PrimerRules(pmin, pmax, int(maxdeg), tmin, tmax, gmin, gmax, amin, amax),
                  gel=rflp.Gel(int(visible), int(tol_bp), float(tol_pct)), double=double, require_all=require_all,
                  max_results=int(max_res))
        if choice.background:
            bg.submit("rflp", "common.rflp:analyse", kw, label=f"{len(seqs)} sequences, {len(set(groups))} groups",
                      email=choice.email)
        bar = st.progress(0.0, "Aligning…")
        try:
            st.session_state[f"{K}res"] = rflp.analyse(**kw, progress=lambda p, t: bar.progress(min(1.0, p), t))
            st.session_state.pop("bg_loaded_rflp", None)
        except Exception as exc:  # noqa: BLE001
            bar.empty()
            st.error(f"Analysis failed: {exc}")
            return
        bar.empty()
    _results()


def _results():
    if f"{K}res" not in st.session_state:
        return
    bg.loaded_caption("rflp")
    res = st.session_state[f"{K}res"]
    d, loci, assays, gel = res["d"], res["loci"], res["assays"], res["gel"]

    a, b, c, e = st.columns(4)
    a.metric("Alignment", f"{d.length:,} columns", help=f"Alignment: {res['how']}")
    b.metric("Enzymes tested", len(res["enz"]))
    c.metric("Diagnostic sites", len(loci), help=f"{res['n_intra']} polymorphic sites discarded: they vary "
                                                 "inside a group.")
    e.metric("Assays", len(assays))

    t1, t0, t2, t3 = st.tabs(["🧪 PCR-RFLP assays", "🔍 Enzyme survey", "📍 Diagnostic SNPs",
                              "🌳 Site matrix & dendrogram"])
    with t0:
        _survey_tab(res)
    with t1:
        if assays.empty:
            st.warning("No assay met the criteria. Typical causes: no conserved flanks for primers (raise the "
                       "number of degenerate bases or the amplicon size) or variation inside the groups.")
        else:
            st.dataframe(assays, use_container_width=True, hide_index=True)
            st.download_button("⬇ Assays (CSV)", assays.to_csv(index=False).encode(), "pcr_rflp_assays.csv",
                               "text/csv", key=f"{K}acsv", on_click="ignore")
            i = st.selectbox("Assay for the virtual gel", range(len(assays)), key=f"{K}gelsel",
                             format_func=lambda k: f"#{k + 1}: {assays.iloc[k]['Enzyme(s)']} · "
                                                   f"{assays.iloc[k]['Groups resolved']} · "
                                                   f"{assays.iloc[k]['Amplicon size (bp)']} bp")
            show_plotly(_gel_figure(assays.iloc[i], d.group_names, gel), "rflp_virtual_gel", key=f"{K}gelfig")
            st.caption(f"Grey bands are below the visible size ({gel.min_visible} bp). Patterns count as different "
                       f"only when the gel resolves them (more than max({gel.tol_bp} bp, {gel.tol_pct:g} %)).")
    with t2:
        snps = res["snps"]
        st.caption("Alignment columns where at least two groups are fixed for different bases. A group with "
                   "several bases at a column shows them separated by '/'.")
        if snps.empty:
            st.info("No column with fixed differences between groups.")
        else:
            st.dataframe(snps, use_container_width=True, hide_index=True)
            st.download_button("⬇ Diagnostic SNPs (CSV)", snps.to_csv(index=False).encode(), "rflp_snps.csv",
                               "text/csv", key=f"{K}scsv", on_click="ignore")
    with t3:
        if not loci:
            st.info("No diagnostic restriction site.")
        else:
            binary = rflp.binary_matrix(d, loci)
            st.caption(f"{binary.shape[1]} diagnostic sites (enzyme@first alignment column of the site): "
                       "1 = site present in every sequence of the group, 0 = absent from all.")
            st.dataframe(binary.iloc[:, :300], use_container_width=True)
            st.download_button("⬇ Presence/absence matrix (CSV)", binary.to_csv().encode(), "rflp_matrix.csv",
                               "text/csv", key=f"{K}bcsv", on_click="ignore")
            _cluster_section(binary, f"{K}clu")


def _survey_heatmap(survey, groups):
    """Sites per group for the enzymes that cut some groups only (most diagnostic first)."""
    sub = survey[survey["Status"] == "Sites in some groups"].head(80)
    if sub.empty:
        return None
    z, text = [], []
    for g in groups:
        col = sub[f"Sites [{g}]"].astype(str)
        z.append([float(v.split("–")[0]) for v in col])          # lower bound of the range
        text.append(list(col))
    fig = go.Figure(go.Heatmap(z=z, x=list(sub["Enzyme"]), y=[f"<i>{g}</i>" for g in groups], text=text,
                               texttemplate="%{text}", colorscale="Blues", zmin=0,
                               colorbar=dict(title="Sites"),
                               hovertemplate="%{x} · %{y}<br>%{text} site(s)<extra></extra>"))
    fig.update_layout(title="Recognition sites per group: enzymes with sites in some groups only",
                      xaxis=dict(tickangle=-60), height=max(320, 140 + 34 * len(groups)),
                      margin=dict(l=10, b=120))
    return fig


def _survey_tab(res):
    d = res["d"]
    if "survey" not in res:            # result from before the survey existed
        res["survey"] = rflp.enzyme_survey(d, res["enz"], res["loci"])
    survey = res["survey"]
    st.caption("Every enzyme tested against every sequence (whole input sequences, both strands). Sites are "
               "recognition sites; a range (e.g. 1–2) means the sequences of the group differ. Diagnostic sites "
               "are fixed within groups and differ between groups (the ones used for the assays).")
    counts = survey["Status"].value_counts()
    a, b, c = st.columns(3)
    a.metric("Sites in some groups", int(counts.get("Sites in some groups", 0)),
             help="Candidate markers: present in some groups, absent from others.")
    b.metric("Sites in every group", int(counts.get("Sites in every group", 0)))
    c.metric("No site", int(counts.get("No site", 0)),
             help="Enzymes that never cut these sequences (useful, e.g., for cloning).")
    show = st.multiselect("Show", ["Sites in some groups", "Sites in every group", "No site"],
                          ["Sites in some groups", "Sites in every group"], key=f"{K}svshow")
    q = st.text_input("Filter by enzyme name or site", "", key=f"{K}svq").strip().upper()
    view = survey[survey["Status"].isin(show)]
    if q:
        view = view[view["Enzyme"].str.upper().str.contains(q, regex=False)
                    | view["Site"].str.upper().str.replace("^", "").str.replace("_", "").str.contains(q, regex=False)
                    | view["Isoschizomers"].str.upper().str.contains(q, regex=False)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("⬇ Enzyme survey (CSV)", survey.to_csv(index=False).encode(), "rflp_enzyme_survey.csv",
                       "text/csv", key=f"{K}svcsv", on_click="ignore")
    fig = _survey_heatmap(survey, d.group_names)
    if fig is not None:
        show_plotly(fig, "rflp_enzyme_survey_heatmap", key=f"{K}svheat")

    st.subheader("Digest of the whole sequences")
    cut = survey[survey["Status"] != "No site"]["Enzyme"].tolist()
    if not cut:
        return
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox("Enzyme", cut, key=f"{K}svenz")
    lengths = [len(d.ungapped(i)) for i in range(len(d.ids))]
    circular = c2.checkbox("Circular molecules (complete mitogenomes)", min(lengths) >= 14000, key=f"{K}svcirc",
                           help="A circular molecule gives one fragment per cut; a linear one, cuts + 1.")
    enz = next(e for e in res["enz"] if e.name == name)
    rows = []
    for i, sid in enumerate(d.ids):
        pos, frags = rflp.digest_sequence(enz, d.ungapped(i), circular)
        rows.append({"Sequence": sid, "Group": d.groups[i], "Length (bp)": lengths[i], "Cuts": len(pos),
                     "Cut positions (first base after the cut)": ", ".join(map(str, pos[:60]))
                     + (" …" if len(pos) > 60 else ""),
                     "Fragments (bp)": rflp.fmt_pattern(frags[:40]) + (" …" if len(frags) > 40 else "")})
    tab = pd.DataFrame(rows)
    st.caption(f"{name}: {enz.enzyme.elucidate()}" + (f" · isoschizomers: {', '.join(enz.isoschizomers)}"
                                                       if enz.isoschizomers else "")
               + ". Positions are in each sequence's own coordinates (without gaps).")
    st.dataframe(tab, use_container_width=True, hide_index=True)
    st.download_button(f"⬇ {name} digest (CSV)", tab.to_csv(index=False).encode(), f"digest_{name}.csv",
                       "text/csv", key=f"{K}svdcsv", on_click="ignore")


def _rec(s):
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    return SeqRecord(Seq(s[2].replace("-", "")), id=s[0])
