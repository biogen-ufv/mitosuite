"""Species delimitation: are these mitochondrial sequences the same species?

ASAP, ABGD and mPTP (the authors' programs) on one alignment of a marker (COX1 by default), their
partitions side by side, the agreement for any two sequences, K2P distances and the barcode gap.
"""
import io
import os
import re
import shutil
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from Bio import SeqIO

from common import bg, delimit, workspace
from common.files import session_dir
from common.genes import feature_name
from common import delimit_plots as dplots
from common.plots import fig_to_bytes, show_matplotlib, show_plotly

K = "dlm_"
METHOD_INFO = {
    "ASAP": "ASAP — Assemble Species by Automatic Partitioning (Puillandre et al. 2021): distance-based, "
            "partitions ranked by ASAP-score (lower = better).",
    "ABGD": "ABGD — Automatic Barcode Gap Discovery (Puillandre et al. 2012): distance-based, barcode gap "
            "searched for a range of prior intraspecific divergences.",
    "mPTP": "mPTP — multi-rate Poisson Tree Processes (Kapli et al. 2017): tree-based (FastTree ML tree, "
            "midpoint-rooted), one coalescent rate per species; MCMC support replaces bPTP.",
    "PTP": "PTP — Poisson Tree Processes (Zhang et al. 2013), single coalescent rate for all species "
           "(mPTP --single); same tree and support as mPTP.",
    "Threshold": "Threshold clustering — MOTUs by single linkage at a fixed distance (the jMOTU idea, Jones et "
                 "al. 2011); the curve of MOTUs against the threshold shows where the natural gap lies.",
}
ALL_METHODS = ["ASAP", "ABGD", "mPTP", "PTP", "Threshold"]


_GENE_WORDS = re.compile(r"\s+(?:cytochrome|COI|COX1|CO1|CYTB|cytb|gene|partial|complete|mitochondri\w*|"
                         r"voucher\s*$)\b|\s*[;,]", re.I)


def _seq_name(rec) -> str:
    """The name of a FASTA sequence. An identifier first (accession, BOLD ID, Genus_species_1) is kept as it is;
    a header that starts with the species ('Accipiter nisus isolate 12 COI ...') keeps the species and the
    isolate, which the first word alone ('Accipiter') would cut, without the gene description."""
    first = rec.id
    if re.search(r"[\d:|_]", first) or " " not in rec.description.strip():
        return first
    name = _GENE_WORDS.split(rec.description.strip(), maxsplit=1)[0].strip()
    return re.sub(r"\s+", " ", name) or first


def _load():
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
    from ringmap.jobs import organism_from_header
    rows = [(_seq_name(r), organism_from_header(r.description) or "", str(r.seq).upper()) for r in fasta]
    if gb:
        regions = sorted({feature_name(f) for r in gb for f in r.features
                          if f.type in ("CDS", "rRNA") and feature_name(f)})
        default = regions.index("COX1") + 1 if "COX1" in regions else 0
        region = st.selectbox("Marker (gene extracted from every GenBank record)", ["Whole sequence"] + regions,
                              index=default, key=f"{K}region",
                              help="COX1 is the standard barcode; CYTB, 12S/16S or ND genes are used in some groups.")
        from common.rflp import records_from_genbank
        got = records_from_genbank(gb, region)
        if len(got) < len(gb):
            st.warning(f"{len(gb) - len(got)} record(s) without {region} were left out.")
        rows += got
    seqs, labels, seen = {}, {}, {}
    for rid, org, s in rows:
        n = rid
        if n in seen:                                   # duplicate IDs get a suffix
            seen[rid] += 1
            n = f"{rid}_{seen[rid]}"
        else:
            seen[rid] = 1
        seqs[n] = s
        if org:
            labels[n] = org
    return seqs, labels


def _settings(names):
    with st.expander("⚙️ Methods and settings", expanded=False):
        c1, c2 = st.columns(2)
        methods = c1.multiselect("Methods", ALL_METHODS, ["ASAP", "ABGD", "mPTP", "Threshold"], key=f"{K}meth",
                                 help="PTP is off by default: it shares mPTP's tree, and both together would weigh "
                                      "the tree twice in the majority partition.")
        dname = c2.selectbox("Distance (ASAP, ABGD)", list(delimit.DIST), key=f"{K}dist")
        st.markdown("**ABGD**")
        a1, a2, a3, a4 = st.columns(4)
        pmin = a1.number_input("Pmin (prior)", 0.0001, 0.1, 0.001, format="%.4f", key=f"{K}pmin")
        pmax = a2.number_input("Pmax (prior)", 0.001, 0.5, 0.1, format="%.3f", key=f"{K}pmax")
        steps = a3.number_input("Steps", 2, 50, 10, key=f"{K}steps")
        slope = a4.number_input("Relative gap width X", 0.1, 10.0, 1.5, key=f"{K}X")
        st.markdown("**mPTP / PTP**")
        r1, r2 = st.columns(2)
        root = r1.selectbox("Root of the tree", ["Midpoint"] + list(names), key=f"{K}root",
                            help="Midpoint rooting, or a sequence of another species as outgroup. (mPTP's own default, "
                                 "the longest branch, splits a distant species into singletons.)")
        mcmc = r2.number_input("MCMC steps for support (0 = off)", 0, 100_000_000, 1_000_000, step=500_000,
                               key=f"{K}mcmc", help="Two independent runs from random starts; 10% burn-in. "
                                                    "Raise it for large trees (and check the SD among runs).")
        st.markdown("**Threshold clustering**")
        thr = st.number_input("Distance threshold (%)", 0.1, 20.0, 2.0, step=0.5, key=f"{K}thr",
                              help="2–3% is the usual COI barcode threshold for animals (Hebert et al. 2003); the "
                                   "curve in Method details shows how the count changes with it.")
    return methods, delimit.DIST[dname], dict(pmin=pmin, pmax=pmax, steps=int(steps), slope=slope), \
        (None if root == "Midpoint" else root), int(mcmc), thr / 100


def _pair_section(res, labels):
    st.subheader("Are two sequences the same species?")
    names = list(res["alignment"])
    c1, c2 = st.columns(2)
    a = c1.selectbox("Sequence A", names, key=f"{K}pa")
    b = c2.selectbox("Sequence B", names, index=1 if len(names) > 1 else 0, key=f"{K}pb")
    if a == b:
        st.info("Choose two different sequences.")
        return
    rows, votes = [], []
    for m, p in res["parts"].items():
        same = p.get(a) is not None and p.get(a) == p.get(b)
        votes.append(same)
        rows.append({"Method": m, "Verdict": "Same species" if same else "Different species",
                     "Group of A": p.get(a), "Group of B": p.get(b)})
    d = res["dist"].loc[a, b]
    if not votes:
        st.warning("No method produced a partition.")
        return
    if all(votes):
        st.success(f"**Same species** according to all {len(votes)} method(s). K2P distance: {d:.2%}.")
    elif not any(votes):
        st.error(f"**Different species** according to all {len(votes)} method(s). K2P distance: {d:.2%}.")
    else:
        st.warning(f"**Methods disagree** ({sum(votes)} of {len(votes)} say same species). K2P distance: {d:.2%}. "
                   "Add more sequences of both lineages and of close species: delimitation needs sampling "
                   "within and between species.")
    rows = pd.DataFrame(rows)
    st.dataframe(rows, hide_index=True, use_container_width=True, column_config=_wide(rows))
    if labels.get(a) or labels.get(b):
        st.caption(f"Names in the input: A = {labels.get(a, '—')}, B = {labels.get(b, '—')}.")


def _gap_figs(gap):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gap["max intraspecific"], y=gap["nearest-neighbour distance"], mode="markers",
                             text=gap["sequence"], marker=dict(size=8, color="#1E3A8A"),
                             hovertemplate="%{text}<br>max intra %{x:.4f}<br>nearest neighbour %{y:.4f}<extra></extra>"))
    hi = float(np.nanmax([gap["max intraspecific"].max(), gap["nearest-neighbour distance"].max(), 0.01]))
    fig.add_trace(go.Scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(dash="dash", color="gray"),
                             name="1:1", hoverinfo="skip"))
    fig.update_layout(title="Barcode gap: points above the line have a gap", xaxis_title="Max intraspecific distance",
                      yaxis_title="Distance to nearest neighbour", height=450, showlegend=False)
    return fig


def _hist(dist, part):
    intra, inter = [], []
    names = list(dist.index)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            (intra if part.get(names[i]) == part.get(names[j]) else inter).append(dist.iat[i, j])
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=intra, name="intraspecific", marker_color="#2563eb", opacity=0.7, nbinsx=40))
    fig.add_trace(go.Histogram(x=inter, name="interspecific", marker_color="#f97316", opacity=0.7, nbinsx=40))
    fig.update_layout(barmode="overlay", title="Pairwise distances within and between species",
                      xaxis_title="Distance", yaxis_title="Pairs", height=400)
    return fig


def _summary_tab(res, labels, parts):
    if not res.get("tree"):
        st.warning("No tree for the summary figure: " + res["errors"].get("tree", "FastTree did not run."))
        return
    c1, c2, c3 = st.columns([3, 1, 1])
    opts = list(parts) + (["Names in input"] if labels and len(labels) == len(res["alignment"]) else [])
    cols = c1.multiselect("Columns", opts, opts, key=f"{K}figcols")
    show_names = c2.checkbox("Names from the input next to the IDs", bool(labels), key=f"{K}fignames")
    show_sup = c3.checkbox("mPTP support at the species", "mPTP" in res and "support" in res.get("mPTP", {}),
                           key=f"{K}figsup", disabled="support" not in res.get("mPTP", {}),
                           help="P(not split), the posterior that the species is not divided further.")
    if not cols:
        return
    allp = dict(parts)
    if "Names in input" in cols:
        allp["Names in input"] = labels
    sup = None
    if show_sup and "support" in res.get("mPTP", {}):
        p = parts["mPTP"]
        sup = {}
        for _, r in res["mPTP"]["support"].iterrows():
            members = tuple(n for n, g in p.items() if g == r["species"])
            if len(members) > 1:
                sup[members] = f"{r['P(not split)']:.2f}"
    fig = dplots.summary_figure(res["tree"], {m: allp[m] for m in cols}, res["idmap"],
                                labels if show_names else None, sup)
    pdf = fig_to_bytes(fig, "pdf")
    show_matplotlib(fig, "species_delimitation_summary", key=f"{K}sumfig")
    st.download_button("📄 PDF (vector)", pdf, "species_delimitation_summary.pdf", "application/pdf",
                       key=f"{K}sumpdf", on_click="ignore")
    st.caption("ML tree (FastTree GTR, rooted as in the analysis); each bar is one delimited species. Hatched bars: a "
               "species that is not a single block in this tree (distance methods can group sequences the tree "
               "separates). Orange numbers: mPTP posterior that the species is not split further.")


def _wide(df) -> dict:
    """column_config that gives text columns with long values (sequence and species names) room instead of
    cutting them with '…'."""
    data = df.data if hasattr(df, "data") else df
    cfg = {}
    for c in data.columns:
        if data[c].dtype == object:
            longest = data[c].dropna().astype(str).str.len().max() if len(data) else 0
            if longest and longest > 14:
                cfg[c] = st.column_config.TextColumn(str(c), width="large" if longest > 24 else "medium")
    return cfg


def _display_names(names, labels) -> dict:
    """Name shown in the figures: the species is added to an accession ('MN483000.1  Accipiter nisus')."""
    labels = labels or {}
    out = {}
    for n in names:
        lab = labels.get(n, "")
        out[n] = f"{n}  {lab}" if lab and lab not in n and lab.replace(" ", "_") not in n else n
    return out


def _program_tab(res, labels=None):
    import base64
    figs = dplots.program_svgs(res["work"], res["idmap"], _display_names(res["alignment"], labels),
                               res.get("tree"))
    if not figs:
        st.info("No graphics from the programs.")
        return
    st.caption("The programs' own graphics, with the sequence names restored. SVG is vector (any size); PNG is "
               "rendered at 4× for print.")
    for i, (m, title, svg) in enumerate(figs):
        with st.expander(title, expanded=i == 0):
            b64 = base64.b64encode(svg.encode()).decode()
            st.markdown(f'<div style="overflow-x:auto;background:white"><img src="data:image/svg+xml;base64,{b64}" '
                        f'style="max-width:100%"></div>', unsafe_allow_html=True)
            name = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
            c1, c2, _ = st.columns([1, 1, 4])
            c1.download_button("📐 SVG", svg, f"{name}.svg", "image/svg+xml", key=f"{K}psvg{i}", on_click="ignore")
            png = dplots.svg_to_png(svg)
            if png:
                c2.download_button("🖼 PNG (4×)", png, f"{name}.png", "image/png", key=f"{K}ppng{i}",
                                   on_click="ignore")


def _zip(res) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("alignment.fasta", "".join(f">{k}\n{v}\n" for k, v in res["alignment"].items()))
        z.writestr("partitions.csv", res["table"].to_csv(index=False))
        z.writestr("distances_K2P.csv", res["dist"].to_csv())
        z.writestr("partitions.spart", delimit.to_spart(res["parts"]))
        for m in ALL_METHODS:
            for f in res.get(m, {}).get("files", []):
                if os.path.exists(f):
                    z.write(f, f"{m}/{os.path.basename(f)}")
        z.writestr("ID_map.txt", "Programs ran on S0001.. names:\n" +
                   "".join(f"{s}\t{n}\n" for s, n in delimit.safe_ids(list(res["alignment"])).items()))
    return buf.getvalue()


def _store(res, labels):
    """Majority partition and the per-sequence table; then the result is kept for the page."""
    if res["parts"]:
        res["parts"]["Majority"] = delimit.majority_partition({m: p for m, p in res["parts"].items()})
    tab = pd.DataFrame({"sequence": list(res["alignment"])})
    if labels:
        tab["name in input"] = tab["sequence"].map(labels)
    for m, p in res["parts"].items():
        tab[m] = tab["sequence"].map(p)
    res["table"] = tab
    st.session_state[f"{K}res"] = (res, labels)


def main():
    st.title("🧬 Species Delimitation (ASAP · ABGD · mPTP)")
    st.caption("Do these mitochondrial sequences belong to one species or several? Molecular OTUs from a barcode "
               "marker with established methods (ASAP, ABGD, mPTP/PTP with Bayesian support, threshold "
               "clustering), run with the authors' programs, and their agreement.")
    miss = [t for t in ("asap", "abgd", "mptp") if not delimit.tools().get(t)]
    if miss:
        st.error(f"Not installed on this server: {', '.join(miss)} (rebuild the image).")
    bg.watch("delimit", lambda res: _store(res, st.session_state.get(f"{K}bg_labels") or {}))
    seqs, labels = _load()
    if not seqs and st.session_state.get(f"{K}res"):
        _results()
        return
    if not seqs:
        st.info("Upload sequences of one marker (≥ 4; several individuals per lineage give reliable results).")
        return
    st.write(f"**{len(seqs)}** sequences" + (f", {len(set(labels.values()))} names in the input" if labels else "") + ".")
    if len(seqs) < 4:
        st.warning("At least 4 sequences are needed.")
        return
    methods, dist, abgd_args, outgroup, mcmc, thr = _settings(list(seqs))
    choice = bg.controls("delimit", default_background=mcmc > 5_000_000 or len(seqs) > 300,
                         hint="mPTP support (MCMC) and large data sets can take from minutes to hours.")
    if st.button(f"▶ Delimit species ({len(seqs)} sequences)", type="primary", key=f"{K}go", disabled=not choice.ok):
        kw = dict(seqs=seqs, methods=methods, dist_model=dist, abgd_args=abgd_args, outgroup=outgroup, mcmc=mcmc,
                  threshold=thr)
        if choice.background:
            st.session_state[f"{K}bg_labels"] = labels
            bg.submit("delimit", "common.delimit:run_all", {**kw, "workdir": bg.WORKDIR},
                      label=f"{len(seqs)} sequences ({', '.join(methods)})", email=choice.email)
        bar = st.progress(0.0)
        work = os.path.join(str(session_dir("delimit")), "run")
        shutil.rmtree(work, ignore_errors=True)
        res = delimit.run_all(**kw, workdir=work, progress=lambda p, t: bar.progress(p, t))
        bar.empty()
        st.session_state.pop("bg_loaded_delimit", None)
        _store(res, labels)
    _results()


def _results():
    got = st.session_state.get(f"{K}res")
    if not got:
        return
    res, labels = got
    bg.loaded_caption("delimit")
    for m, e in res["errors"].items():
        st.error(f"{m} failed: {e}")
    parts = {m: p for m, p in res["parts"].items()}
    if not parts:
        return
    cols = st.columns(len(parts))
    for c, (m, p) in zip(cols, parts.items()):
        label = {"Majority": "Majority (> half of methods)",
                 "Threshold": f"Threshold ({res.get('Threshold', {}).get('threshold', 0):.1%})"}.get(m, m)
        c.metric(label, f"{len(set(p.values()))} species")
    if labels and len(labels) == len(res["alignment"]):
        st.caption("Match ratio with the names in the input (share of named species recovered exactly as one group): " +
                   ", ".join(f"{m} {delimit.match_labels(p, labels):.0%}" for m, p in parts.items()))

    t1, t5, t2, t3, t4, t6 = st.tabs(["🔎 Two sequences", "🌳 Summary figure", "📋 Partitions",
                                      "📏 Distances & barcode gap", "🧾 Method details", "🖼 Program graphics"])
    with t5:
        _summary_tab(res, labels, parts)
    with t6:
        _program_tab(res, labels)
    with t1:
        _pair_section(res, labels)
    with t2:
        st.dataframe(res["table"].sort_values(list(parts)[0]), hide_index=True, use_container_width=True,
                     column_config=_wide(res["table"]))
        co = delimit.coassignment({m: p for m, p in parts.items() if m != "Majority"})
        fig = go.Figure(go.Heatmap(z=co.values, x=list(co.columns), y=list(co.index), colorscale="Blues", zmin=0, zmax=1,
                                   colorbar=dict(title="share of<br>methods")))
        fig.update_layout(title="Pairs placed in the same species (share of methods)",
                          height=max(400, 14 * len(co) + 150), yaxis=dict(autorange="reversed"))
        show_plotly(fig, "delimitation_coassignment", key=f"{K}cofig")
        st.markdown("**Agreement between methods** — match ratio (Ahrens et al. 2016): 2 × groups identical in both "
                    "/ total groups; 1 = same partition.")
        mm = dict(parts)
        if labels and len(labels) == len(res["alignment"]):
            mm["Names in input"] = labels
        st.dataframe(delimit.match_matrix(mm).style.format("{:.2f}").background_gradient(cmap="Blues", vmin=0, vmax=1),
                     use_container_width=True)
        st.download_button("⬇ All partitions (SPART, for SPART Explorer / LIMES)", delimit.to_spart(res["parts"]),
                           "species_delimitation.spart", "text/plain", key=f"{K}spart", on_click="ignore",
                           help="SPART format (Miralles et al. 2022). LIMES computes further congruence indices (Ctax).")
        st.download_button("⬇ Partitions, distances, alignment and program outputs (.zip)", _zip(res),
                           "species_delimitation.zip", "application/zip", key=f"{K}zip", on_click="ignore")
    with t3:
        ref_opts = list(parts) + (["Names in the input"] if labels and len(labels) == len(res["alignment"]) else [])
        ref = st.selectbox("Species defined by", ref_opts, key=f"{K}gapref")
        part = labels if ref == "Names in the input" else parts[ref]
        gap = delimit.barcode_gap(res["dist"], part)
        n_gap = int((gap["barcode gap"] > 0).sum())
        st.markdown(f"**{n_gap} of {gap['barcode gap'].notna().sum()}** sequences have a barcode gap "
                    "(nearest other species farther than any conspecific).")
        a, b = st.columns(2)
        with a:
            show_plotly(_gap_figs(gap), "barcode_gap", key=f"{K}gapfig")
        with b:
            show_plotly(_hist(res["dist"], part), "distance_histogram", key=f"{K}histfig")
        order = dplots.leaf_order(res["tree"], res["idmap"]) if res.get("tree") else list(res["dist"].index)
        show_plotly(dplots.distance_heatmap(res["dist"], order, part,
                                            f"Pairwise distances in tree order (boxes: species by {ref})"),
                    "distance_heatmap", key=f"{K}dheat")
        st.dataframe(gap.style.format({"max intraspecific": "{:.4f}", "nearest-neighbour distance": "{:.4f}",
                                       "barcode gap": "{:.4f}"}, na_rep="–"), hide_index=True, use_container_width=True,
                     column_config=_wide(gap))
    with t4:
        for m in ALL_METHODS:
            if m not in res:
                continue
            st.markdown(f"**{METHOD_INFO[m]}**")
            if m == "ASAP":
                if res[m].get("tied"):
                    st.warning(f"The best ASAP-score is shared with partition(s) of {', '.join(map(str, res[m]['tied']))} "
                               "groups; the one with fewer groups is used. Compare the top partitions below.")
                st.dataframe(res[m]["table"].head(10), hide_index=True)
            elif m == "ABGD":
                st.caption(f"Chosen: {res[m]['chosen']}.")
                st.dataframe(res[m]["table"], hide_index=True)
            elif m == "Threshold":
                c = res[m]["curve"]
                fig = go.Figure(go.Scatter(x=c["threshold"] * 100, y=c["MOTUs"], mode="lines+markers",
                                           line=dict(shape="hv", color="#1E3A8A"), marker=dict(size=4)))
                fig.add_vline(x=res[m]["threshold"] * 100, line_dash="dash", line_color="#f97316")
                fig.update_layout(title="MOTUs against the distance threshold (a plateau = a natural gap)",
                                  xaxis_title="Threshold (%)", yaxis_title="MOTUs", height=380)
                show_plotly(fig, "motu_threshold_curve", key=f"{K}thrfig")
            else:
                st.json(res[m]["info"])
                if res[m].get("mcmc_error"):
                    st.warning(res[m]["mcmc_error"])
                if "support" in res[m]:
                    st.caption(f"MCMC: {res[m]['mcmc_info']}. P(not split) = posterior that the species is not divided "
                               "further; P(not merged) = posterior that it is not joined to its sister lineage.")
                    st.dataframe(res[m]["support"].style.format({"P(not split)": "{:.3f}", "P(not merged)": "{:.3f}"},
                                                                na_rep="–"), hide_index=True,
                                 column_config=_wide(res[m]["support"]))
                    post = res[m]["posterior"]
                    post = post[post["posterior"] > 0.001]
                    fig = go.Figure(go.Bar(x=post["species"], y=post["posterior"], marker_color="#1E3A8A"))
                    fig.update_layout(title=f"{m}: posterior of the number of species", xaxis_title="Species",
                                      yaxis_title="Posterior", height=320, xaxis=dict(dtick=1))
                    show_plotly(fig, f"{m.lower()}_posterior_species", key=f"{K}{m}post")
        st.caption("Citations: Puillandre N, Brouillet S, Achaz G (2021) Mol Ecol Resour 21:609–620 · Puillandre N, "
                   "Lambert A, Brouillet S, Achaz G (2012) Mol Ecol 21:1864–1877 · Kapli P et al. (2017) Bioinformatics "
                   "33:1630–1638 · Zhang J et al. (2013) Bioinformatics 29:2869–2876 (PTP) · Jones M, Ghoorah A, Blaxter M "
                   "(2011) PLoS ONE 6:e19259 (jMOTU) · Ahrens D et al. (2016) Syst Biol 65:478–494 (match ratio) · "
                   "Miralles A et al. (2022) Mol Ecol Resour 22:430–438 (SPART) · Price MN, Dehal PS, Arkin AP (2010) PLoS ONE 5:e9490 (FastTree).")
