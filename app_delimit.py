"""Species delimitation: are these mitochondrial sequences the same species?

ASAP, ABGD and mPTP (the authors' programs) on one alignment of a marker (COX1 by default), their
partitions side by side, the agreement for any two sequences, pairwise distances (the model given to ASAP/ABGD) and the barcode gap.
"""
import html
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

from common import bg, delimit, phylostudio, workspace
from common.files import session_dir
from common.genes import feature_name
from common import delimit_itol as ditol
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



def _dist_name(res) -> str:
    """Short name of the distance used (the one given to ASAP/ABGD)."""
    return str(res.get("dist_model", "K2P")).split(" (")[0]

def _seq_name(rec) -> str:
    """The name of a FASTA sequence. An identifier first (accession, BOLD ID, Genus_species_1) is kept as it is;
    a header that starts with the species ('Accipiter nisus isolate 12 COI ...') keeps the species and the
    isolate, which the first word alone ('Accipiter') would cut, without the gene description."""
    first = rec.id
    if re.search(r"[\d:|_]", first) or " " not in rec.description.strip():
        return first
    name = _GENE_WORDS.split(rec.description.strip(), maxsplit=1)[0].strip()
    return re.sub(r"\s+", " ", name) or first


def _gbk_rows(gb, region: str) -> list[tuple[str, str, str]]:
    """Extract (organism, organism, sequence) from GenBank records so tables and figures
    use only the GenBank source /organism feature (without underscores)."""
    from common.rflp import records_from_genbank
    out = []
    for _, org, s in records_from_genbank(gb, region):
        clean_org = dplots.clean_species_label(org)
        out.append((clean_org, clean_org, s))
    return out


def _build_inputs(rows: list[tuple[str, str, str]]) -> tuple[dict[str, str], dict[str, str]]:
    seqs, labels, seen = {}, {}, {}
    for rid, org, s in rows:
        base = rid.strip()
        n = base
        if n in seqs:                                   # duplicate names get a space-separated counter (no underscore)
            seen[base] = seen.get(base, 1) + 1
            n = f"{base} {seen[base]}"
            while n in seqs:
                seen[base] += 1
                n = f"{base} {seen[base]}"
        else:
            seen[base] = 1
        seqs[n] = s
        clean_org = dplots.clean_species_label(org)
        if clean_org:
            labels[n] = clean_org
    return seqs, labels


def _load():
    files = workspace.uploader("Sequences (FASTA, aligned or not; or annotated GenBank)",
                               type=["fasta", "fa", "fas", "fna", "gb", "gbk", "gbff"],
                               accept_multiple_files=True, key=f"{K}up")
    if not files:
        return None, None
    fasta, gb = [], []
    for f in files:
        text = f.getvalue().decode("utf-8", "replace")
        if text.lstrip("\ufeff \t\r\n").upper().startswith("LOCUS"):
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
        got = _gbk_rows(gb, region)
        if len(got) < len(gb):
            st.warning(f"{len(gb) - len(got)} record(s) without {region} were left out.")
        rows += got
    return _build_inputs(rows)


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
        st.success(f"**Same species** according to all {len(votes)} method(s). {_dist_name(res)} distance: {d:.2%}.")
    elif not any(votes):
        st.error(f"**Different species** according to all {len(votes)} method(s). {_dist_name(res)} distance: {d:.2%}.")
    else:
        st.warning(f"**Methods disagree** ({sum(votes)} of {len(votes)} say same species). {_dist_name(res)} distance: {d:.2%}. "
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


def _has_separate_ids(names, labels) -> bool:
    """True when at least one sequence ID is distinct from (and not a truncated prefix of) its organism label."""
    if not labels:
        return False
    for n in names:
        cn = dplots.clean_species_label(n).lower()
        cl = dplots.clean_species_label(labels.get(n, "")).lower()
        if cl and cl not in cn and not (cl.startswith(cn) and len(cn) >= 6):
            return True
    return False


def _itol_export_section(res, labels, parts, default_methods, show_names: bool, italic: bool):
    """Expandable iTOL export configurator and download controls."""
    with st.expander("🌳 Export to iTOL (with delimitation bars, distances, support & popups)", expanded=False):
        st.caption(
            "Generates a ready-to-upload bundle for [iTOL](https://itol.embl.de/upload.cgi): "
            "`tree.nwk` plus drag-and-drop datasets for clean species labels (no underscores), italic styling, "
            "per-method species delimitation strips, barcode-gap bars (the distance chosen), mPTP clade support, and interactive "
            "per-tip detail popups."
        )
        m_opts = list(parts)
        default_sel = [m for m in default_methods if m in m_opts] or m_opts
        ic1, ic2 = st.columns([2, 1])
        sel_methods = ic1.multiselect("Delimitation strips to include", m_opts, default_sel, key=f"{K}itol_meth")
        has_input_names = bool(labels) and len(labels) == len(res.get("alignment", {}))
        inc_input = ic2.checkbox("Input organism strip", value=has_input_names, disabled=not has_input_names,
                                 key=f"{K}itol_inp")
        o1, o2, o3 = st.columns(3)
        inc_gap = o1.checkbox("Barcode gap bars (distance %)", value=True, key=f"{K}itol_gap")
        inc_pop = o2.checkbox("Interactive tip popups", value=True, key=f"{K}itol_pop")
        has_sup = any("support" in res.get(m, {}) for m in ("mPTP", "PTP"))
        inc_sup = o3.checkbox("mPTP/PTP clade support", value=has_sup, disabled=not has_sup, key=f"{K}itol_sup")

        def _make_bundle_zip() -> bytes:
            return ditol.build_itol_zip(
                res, labels=labels, methods=sel_methods, show_labels=show_names, italic=italic,
                include_input_names=inc_input, include_barcode_gap=inc_gap,
                include_popups=inc_pop, include_support=inc_sup,
            )

        def _make_tree_nwk() -> bytes:
            bundle = ditol.build_itol_bundle(
                res, labels=labels, methods=sel_methods, show_labels=show_names, italic=italic,
                include_input_names=False, include_barcode_gap=False,
                include_popups=False, include_support=False,
            )
            return bundle["tree.nwk"].encode("utf-8")

        b1, b2, _ = st.columns([1.4, 1.2, 2.4])
        b1.download_button("🌳 Download iTOL bundle (.zip)", _make_bundle_zip, "species_delimitation_itol.zip",
                           "application/zip", key=f"{K}itol_zip_exp", on_click="ignore")
        b2.download_button("🌲 Tree only (tree.nwk)", _make_tree_nwk,
                           "species_delimitation_tree.nwk", "text/plain", key=f"{K}itol_nwk", on_click="ignore")
        st.caption(
            "Includes `tree.nwk`, `01_labels.txt`, `02_label_style_italic.txt`, one `DATASET_COLORSTRIP` per "
            "selected method, barcode-gap bars (the distance chosen), mPTP clade support (when MCMC ran), interactive tip popups, "
            "`summary_table.tsv`, and `README_iTOL.txt`."
        )


def _summary_tab(res, labels, parts):
    if not res.get("tree"):
        st.warning("No tree for the summary figure: " + res["errors"].get("tree", "FastTree did not run."))
        return
    names = list(res["alignment"])
    sep_ids = _has_separate_ids(names, labels)
    opts = list(parts) + (["Names in input"] if labels and len(labels) == len(names) else [])
    if sep_ids:
        c1, c2, c3, c4 = st.columns([2.6, 1, 1, 1])
        cols = c1.multiselect("Columns", opts, opts, key=f"{K}figcols")
        italic = c2.checkbox("Italic species names", True, key=f"{K}figitalic")
        show_names = c3.checkbox("Names next to IDs", True, key=f"{K}fignames")
        show_sup = c4.checkbox("mPTP support", "mPTP" in res and "support" in res.get("mPTP", {}),
                               key=f"{K}figsup", disabled="support" not in res.get("mPTP", {}),
                               help="P(not split), the posterior that the species is not divided further.")
    else:
        c1, c2, c3 = st.columns([3, 1, 1])
        cols = c1.multiselect("Columns", opts, opts, key=f"{K}figcols")
        italic = c2.checkbox("Italic species names", True, key=f"{K}figitalic")
        show_names = True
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
                                labels=labels, support=sup, show_labels=show_names, italic=italic)
    pdf = fig_to_bytes(fig, "pdf")
    show_matplotlib(fig, "species_delimitation_summary", key=f"{K}sumfig")
    sel_part_methods = [m for m in cols if m in parts]
    inc_inp_col = "Names in input" in cols
    d1, d2, d3 = st.columns([1.0, 1.3, 1.7])
    d1.download_button("📄 PDF (vector)", pdf, "species_delimitation_summary.pdf", "application/pdf",
                       key=f"{K}sumpdf", on_click="ignore", use_container_width=True)
    d2.download_button(
        "🌳 Export to iTOL (.zip)",
        data=lambda: ditol.build_itol_zip(
            res, labels=labels, methods=sel_part_methods,
            show_labels=show_names, italic=italic, include_input_names=inc_inp_col,
        ),
        file_name="species_delimitation_itol.zip", mime="application/zip",
        key=f"{K}sumitol", on_click="ignore", use_container_width=True,
    )
    with d3:
        ps_sig = f"{res.get('work', '')}|{','.join(sel_part_methods)}|{show_names}|{inc_inp_col}|{len(names)}"
        phylostudio.render_phylostudio_handoff_widget(
            lambda: ditol.build_phylostudio_payload(
                res, labels=labels, methods=sel_part_methods,
                show_labels=show_names, include_input_names=inc_inp_col,
            ),
            key=f"{K}ps_summary",
            button_label="🎨 Send to PhyloStudio",
            open_label="🚀 Open in PhyloStudio (new tab)",
            fallback_filename="species_delimitation_phylostudio.phylocrex.json",
            sig_hint=ps_sig,
        )
    st.caption("ML tree (FastTree GTR, rooted as in the analysis); each bar is one delimited species. Hatched bars: a "
               "species that is not a single block in this tree (distance methods can group sequences the tree "
               "separates). Orange numbers: mPTP posterior that the species is not split further.")
    _itol_export_section(res, labels, parts, [m for m in cols if m in parts], show_names, italic)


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


def _display_names(names, labels, show_labels: bool = True) -> dict:
    """Clean tip name shown in figures (underscores removed; organism added to accession IDs without duplicating)."""
    labels = labels or {}
    return {n: dplots.format_tip_label(n, labels.get(n, ""), show_label=show_labels) for n in names}


def _program_tab(res, labels=None):
    import base64
    italic = st.session_state.get(f"{K}figitalic", True)
    figs = dplots.program_svgs(res["work"], res["idmap"], _display_names(res["alignment"], labels),
                               res.get("tree"), italic=italic)
    if not figs:
        st.info("No graphics from the programs.")
        return
    st.caption("The programs' own graphics, with the sequence names restored. SVG is vector (any size); PNG is "
               "rendered at 4× for print.")
    has_cairo = False
    try:
        import cairosvg  # noqa: F401
        has_cairo = True
    except ImportError:
        pass
    for i, (m, title, svg) in enumerate(figs):
        with st.expander(title, expanded=i == 0):
            b64 = base64.b64encode(svg.encode()).decode()
            st.markdown(f'<div style="overflow-x:auto;background:white"><img src="data:image/svg+xml;base64,{b64}" '
                        f'style="max-width:100%"></div>', unsafe_allow_html=True)
            name = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_").lower()
            c1, c2, _ = st.columns([1, 1, 4])
            c1.download_button("📐 SVG", svg, f"{name}.svg", "image/svg+xml", key=f"{K}psvg{i}", on_click="ignore")
            if has_cairo:
                c2.download_button("🖼 PNG (4×)", data=lambda s=svg: dplots.svg_to_png(s) or b"",
                                   file_name=f"{name}.png", mime="image/png", key=f"{K}ppng{i}",
                                   on_click="ignore")


def _zip(res, labels=None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("alignment.fasta", "".join(f">{k}\n{v}\n" for k, v in res["alignment"].items()))
        z.writestr("partitions.csv", res["table"].to_csv(index=False))
        z.writestr(f"distances_{_dist_name(res).replace(' ', '_')}.csv", res["dist"].to_csv())
        z.writestr("partitions.spart", delimit.to_spart(res["parts"]))
        for m in ALL_METHODS:
            for f in res.get(m, {}).get("files", []):
                if os.path.exists(f):
                    z.write(f, f"{m}/{os.path.basename(f)}")
        z.writestr("ID_map.txt", "Programs ran on S0001.. names:\n" +
                   "".join(f"{s}\t{n}\n" for s, n in delimit.safe_ids(list(res["alignment"])).items()))
        if res.get("tree") and os.path.exists(res["tree"]):
            try:
                for fname, content in ditol.build_itol_bundle(res, labels=labels).items():
                    z.writestr(f"iTOL/{fname}", content)
            except Exception:
                pass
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
        co_names = list(co.index)
        italic = st.session_state.get(f"{K}figitalic", True)
        co_ticks = [f"<i>{html.escape(dplots.clean_species_label(n))}</i>" if italic
                    else html.escape(dplots.clean_species_label(n)) for n in co_names]
        fig = go.Figure(go.Heatmap(z=co.values, x=co_names, y=co_names, colorscale="Blues", zmin=0, zmax=1,
                                   colorbar=dict(title="share of<br>methods")))
        fig.update_layout(title="Pairs placed in the same species (share of methods)",
                          height=max(440, 14 * len(co) + 180),
                          yaxis=dict(autorange="reversed", tickmode="array", tickvals=co_names, ticktext=co_ticks,
                                     automargin=True),
                          xaxis=dict(tickmode="array", tickvals=co_names, ticktext=co_ticks, tickangle=-60,
                                     automargin=True))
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
        st.download_button("⬇ Partitions, distances, alignment, iTOL and program outputs (.zip)",
                           data=lambda: _zip(res, labels),
                           file_name="species_delimitation.zip", mime="application/zip", key=f"{K}zip",
                           on_click="ignore")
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
                                            f"Pairwise distances in tree order (boxes: species by {ref})",
                                            italic=st.session_state.get(f"{K}figitalic", True)),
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
                if res[m].get("slope_used") and res[m].get("slope_requested") and res[m]["slope_used"] < res[m]["slope_requested"] - 1e-9:
                    st.info(
                        f"ABGD found no barcode gap at X = {res[m]['slope_requested']:g} and automatically "
                        f"re-ran with relative gap width X = {res[m]['slope_used']:g}."
                    )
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
