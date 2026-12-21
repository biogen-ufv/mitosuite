"""MitoHaplo: haplotype networks (MJN, TCS-like, MSN, MST) and population statistics from complete or
partial mitochondrial sequences (FASTA, GenBank, NEXUS, PHYLIP)."""
from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import hashlib

from common import bg, workspace
from common.plots import show_plotly
from mitohaplo.analysis import (LoadedSequence, align_sequences,
                                build_polymorphic_sites_table, detect_mafft, export_haplotypes_fasta,
                                export_popart_nexus, generate_example_dataset, parse_population_table,
                                parse_populations_from_headers, parse_sequences)
from mitohaplo.run import analyse_and_build
from mitohaplo.network import compute_tcs_parsimony_limit, export_network_graphml
from mitohaplo.viz import (PALETTES, build_population_colors, draw_matplotlib_network, draw_plotly_network,
                           figure_to_bytes, plot_haplotype_composition, plot_mismatch_distribution,
                           plot_snp_density_along_genome)

K = "haplo_"
EXAMPLES = {
    "partial_coi": "Partial COI (36 samples, 658 bp, 4 basins) — synthetic",
    "complete_mito": "Complete mitogenomes (19 samples, 16.5 kb, 3 populations) — synthetic",
    "mixed_partial_complete": "Complete + partial sequences (12 samples) — synthetic",
}


@st.cache_data(show_spinner=False)
def _parse(text, filename):
    return parse_sequences(text, filename=filename)


@st.cache_data(show_spinner=False)
def _align(seq_tuples, method, reference_id, adjust_orientation, circular_rotate):
    loaded = [LoadedSequence(seq_id=i, description=d, sequence=s, raw_length=len(s), gc_percent=0.0,
                             n_ambiguous=0, n_gaps=s.count("-")) for i, d, s in seq_tuples]
    return align_sequences(loaded, method=method, reference_id=reference_id,
                           adjust_orientation=adjust_orientation, circular_rotate=circular_rotate)


def _tajima_text(d):
    if d is None:
        return "not computed (needs n ≥ 4 and S > 0)"
    if d < -1.5:
        return "clearly negative (expansion after a bottleneck, or purifying selection)"
    if d > 1.5:
        return "clearly positive (bottleneck, population structure or balancing selection)"
    return "close to neutrality"


def _input():
    """(text, filename, example population CSV or None)."""
    src = st.radio("Sequences", ["Files / workspace", "Paste FASTA", "Example data"], horizontal=True,
                   key=f"{K}src")
    if src == "Files / workspace":
        up = workspace.uploader("FASTA, GenBank, NEXUS or PHYLIP (aligned or not; complete or partial)",
                                type=["fasta", "fa", "fna", "fas", "gb", "gbk", "nex", "nexus", "phy", "phylip",
                                      "txt"], key=f"{K}up")
        if up is None:
            return None, None, None
        return up.getvalue().decode("utf-8", "replace"), up.name, None
    if src == "Paste FASTA":
        txt = st.text_area("FASTA", height=150, key=f"{K}paste",
                           placeholder=">Sample1|PopA\nATGCGTA...\n>Sample2|PopB\nATGCGCA...")
        return (txt, "pasted.fasta", None) if txt.strip() else (None, None, None)
    ex = st.selectbox("Example", list(EXAMPLES), format_func=EXAMPLES.get, key=f"{K}ex")
    fasta, csv = generate_example_dataset(ex)
    return fasta, f"example_{ex}.fasta", csv


def _populations(loaded, example_csv):
    ids = [s.seq_id for s in loaded]
    c1, c2, c3 = st.columns([2, 1, 1])
    src = c1.selectbox("Populations / groups (node colours)",
                       ["From the sequence headers", "Metadata table (CSV/TSV)", "One group"], key=f"{K}popsrc")
    warns = []
    if src == "From the sequence headers":
        rule = c2.selectbox("Rule", ["Separator", "Prefix before _ or -", "Regular expression"], key=f"{K}rule")
        if rule == "Separator":
            sep = c3.text_input("Separator", "|", key=f"{K}sep")
            fidx = c3.number_input("Field (0 = first)", 0, 10, 1, key=f"{K}fidx")
            pops = parse_populations_from_headers(loaded, "separator", sep or "|", int(fidx))
        elif rule.startswith("Prefix"):
            pops = parse_populations_from_headers(loaded, "prefix")
        else:
            pat = c3.text_input("Regex (group 1 = population)", r"\[pop=([^\]]+)\]", key=f"{K}regex")
            pops = parse_populations_from_headers(loaded, "regex", regex_pattern=pat)
    elif src.startswith("Metadata"):
        meta = c2.file_uploader("Table", type=["csv", "tsv", "txt"], key=f"{K}meta")
        if meta is not None:
            text = meta.getvalue().decode("utf-8", "replace")
            df = pd.read_csv(io.StringIO(text), sep="\t" if "\t" in text.splitlines()[0] else ",")
            if len(df.columns) < 2:
                st.warning("The table needs an ID column and a population column.")
                pops = {i: "Pop1" for i in ids}
            else:
                idc = c3.selectbox("ID column", list(df.columns), 0, key=f"{K}idc")
                popc = c3.selectbox("Population column", list(df.columns), 1, key=f"{K}popc")
                pops, warns = parse_population_table(df, idc, popc, ids)
        elif example_csv:
            pops, warns = parse_population_table(pd.read_csv(io.StringIO(example_csv)), "sequence_id",
                                                 "population", ids)
        else:
            pops = {i: "Pop1" for i in ids}
    else:
        pops = {i: "All" for i in ids}
    over = st.session_state.get(f"{K}overrides", {})
    for sid, p in over.items():
        if sid in pops and p:
            pops[sid] = p
    return pops, warns


def _feature_window(loaded, aligned_map, aln_len):
    """Alignment columns of an annotated region of the first GenBank record (its own coordinates are
    mapped through its aligned sequence)."""
    first = next((s for s in loaded if s.features), None)
    if first is None:
        return 1, aln_len
    labels = ["Whole alignment"] + [f"{f.name} ({f.feature_type} {f.start}–{f.end})" for f in first.features]
    ch = st.selectbox(f"Annotated region (coordinates of {first.seq_id})", labels, key=f"{K}feat")
    if ch == labels[0]:
        return 1, aln_len
    f = first.features[labels.index(ch) - 1]
    aln = aligned_map.get(first.seq_id, "")
    cols = [c for c, b in enumerate(aln) if b not in "-"]
    ungapped_len = len(first.sequence.replace("-", ""))
    if len(cols) != ungapped_len:
        st.warning("The reference sequence changed during alignment (reversed or rotated): the region cannot "
                   "be mapped; set the window by hand.")
        return 1, aln_len
    if f.end > len(cols) or f.start < 1:
        return 1, aln_len
    if f.start > f.end:          # feature across the origin
        st.info("The region crosses the origin of the circular genome: the whole alignment is used.")
        return 1, aln_len
    return cols[f.start - 1] + 1, cols[f.end - 1] + 1


@st.cache_data(show_spinner=False, max_entries=6)
def _compute(aligned_items, pops_items, aln_label, start, end, gap_policy, max_missing, term, warns, net_items):
    """Analysis + network, cached: changing only the figure does not compute them again."""
    r = analyse_and_build(dict(aligned_items), dict(pops_items), aln_label, start, end, gap_policy, max_missing,
                          term, list(warns), dict(net_items))
    return r["analysis"], r["network"]


def _apply_job(res: dict) -> None:
    """A finished background job: cached under its key (same inputs on the page) and kept for the job view."""
    st.session_state.setdefault(f"{K}store", {})[res["key"]] = (res["analysis"], res["network"])
    st.session_state[f"{K}jobview"] = res


def main():
    st.title("🕸️ MitoHaplo: Haplotype Networks")
    st.caption("Haplotype networks (median-joining, statistical-parsimony-like, minimum spanning) and population "
               "statistics from complete or partial mitochondrial sequences: Hd (Nei 1987), π, k, S, "
               "Watterson's θ, Tajima's D, pairwise Fst (Hudson et al. 1992), mismatch distribution and a "
               "DnaSP-style table of polymorphic sites. PopART-style figures (PNG/SVG/PDF), interactive "
               "network, NEXUS for PopART, GraphML.")

    bg.watch("haplo", _apply_job)
    text, filename, example_csv = _input()
    if not text:
        jv = st.session_state.get(f"{K}jobview")
        if jv and jv.get("loaded"):                 # a background job opened without the page's inputs
            st.divider()
            st.caption(f"Results of background job `{jv.get('job', '')}` ({len(jv['loaded'])} sequences, "
                       f"{jv['network'].method}). Load the sequences above to change the data or the network "
                       "options; the figure options below apply to this result.")
            _render(jv["analysis"], jv["network"], jv["loaded"], **_figure_settings())
        return
    try:
        loaded, parse_warn = _parse(text, filename)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read the sequences: {exc}")
        return
    lengths = [s.raw_length for s in loaded]
    st.caption(f"**{len(loaded)}** sequences ({min(lengths):,}–{max(lengths):,} bp)")
    pops, pop_warn = _populations(loaded, example_csv)
    ids = [s.seq_id for s in loaded]

    with st.expander("⚙️ Alignment and site filters", expanded=False):
        c1, c2 = st.columns(2)
        opts = {"auto": "Automatic (same length with gaps = aligned; otherwise MAFFT)", "none": "Already aligned",
                "star": "Reference-guided (Python, k-mer anchors)"}
        if detect_mafft():
            opts["mafft"] = "MAFFT --auto"
        method = c1.selectbox("Alignment", list(opts), format_func=opts.get, key=f"{K}aln")
        ref_id, adjust, rotate = None, True, False
        if method in ("star", "mafft") or (method == "auto" and len(set(lengths)) > 1):
            if method in ("auto", "star"):
                longest = max(range(len(loaded)), key=lambda i: loaded[i].raw_length)
                ref_id = c1.selectbox("Reference (reference-guided alignment)", ids, longest, key=f"{K}ref")
            adjust = c1.checkbox("Fix reverse-complemented sequences", True, key=f"{K}rc")
            rotate = c1.checkbox("Rotate circular mitogenomes to the reference start", False, key=f"{K}rot")
        gap_opts = {"complete_deletion": "Complete deletion (no gap, N or ambiguity; as PopART)",
                    "missing_threshold": "Allow missing data (partial sequences)",
                    "fifth_state": "Internal gaps as a 5th state"}
        gap_policy = c2.selectbox("Gaps and ambiguities", list(gap_opts), format_func=gap_opts.get, key=f"{K}gap")
        max_missing = 0.0
        if gap_policy != "complete_deletion":
            max_missing = c2.slider("Max. missing data per site (%)", 0, 80, 15, 5, key=f"{K}miss") / 100
        term = c2.checkbox("Terminal gaps are missing data (?)", True, key=f"{K}term",
                           help="Needed when partial sequences of different lengths are mixed.")

    with st.spinner("Aligning…"):
        try:
            aligned_map, aln_label, aln_warn = _align(tuple((s.seq_id, s.description, s.sequence) for s in loaded),
                                                      method, ref_id, adjust, rotate)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Alignment failed: {exc}")
            return
    aln_len = len(next(iter(aligned_map.values())))
    with st.expander("✂️ Region of the alignment", expanded=False):
        d0, d1 = _feature_window(loaded, aligned_map, aln_len)
        start, end = st.slider("Alignment columns (1-based, inclusive)", 1, max(2, aln_len), (d0, max(d0, d1)),
                               key=f"{K}win_{d0}_{d1}")

    with st.expander("🕸️ Network", expanded=True):
        c1, c2, c3 = st.columns(3)
        mlabels = {"MJN": "Median-joining (Bandelt et al. 1999)", "TCS": "Statistical parsimony-like (TCS)",
                   "MSN": "Minimum spanning network", "MST": "Minimum spanning tree"}
        net_method = c1.selectbox("Method", list(mlabels), format_func=mlabels.get, key=f"{K}meth")
        eps, tcs_prob, tcs_fixed, tcs_none = 0, 0.95, None, False
        if net_method == "MJN":
            eps = c2.slider("ε (reticulation tolerance)", 0, 3, 0, key=f"{K}eps",
                            help="0 is the most parsimonious network; larger values keep alternative links.")
        elif net_method == "TCS":
            mode = c2.radio("Connection limit", ["Probability (approximate)", "Fixed number of steps",
                                                 "No limit (as PopART)"], key=f"{K}tcsmode")
            if mode.startswith("Probability"):
                tcs_prob = c2.select_slider("Parsimony confidence", [0.90, 0.95, 0.99], 0.95, key=f"{K}tcsp",
                                            format_func=lambda x: f"{int(x * 100)}%")
            elif mode.startswith("Fixed"):
                tcs_fixed = c2.number_input("Max. mutational steps", 1, 500, 12, key=f"{K}tcsfix")
            else:
                tcs_none = True
            c2.caption("TCS here is the minimum spanning network restricted to the connection limit; the limit "
                       "from the probability approximates Templeton et al. (1992) and can be a few steps below "
                       "TCS 1.21. Unsampled intermediates appear as steps on the edges.")
        layouts = {"kamada_kawai": "Kamada-Kawai", "spring": "Spring", "spectral": "Spectral", "circular": "Circular"}
        layout = c3.selectbox("Layout", list(layouts), format_func=layouts.get, key=f"{K}lay")
        styles = {"hatch": "Hatch marks (PopART)", "number": "Numbers", "dots": "Dots (intermediates)",
                  "both": "Hatch marks + numbers", "none": "None"}
        mut_style = c3.selectbox("Mutations on edges", list(styles), format_func=styles.get, key=f"{K}mut")
        palette = c3.selectbox("Palette", list(PALETTES), key=f"{K}pal")
    with st.expander("🎨 Figure details", expanded=False):
        c1, c2, c3 = st.columns(3)
        scales = {"sqrt": "Square root (area ∝ frequency)", "log": "Logarithmic", "linear": "Linear"}
        node_scale = c1.selectbox("Node size scale", list(scales), format_func=scales.get, key=f"{K}scale")
        size_mult = c1.slider("Node size", 0.6, 1.8, 1.0, 0.1, key=f"{K}size")
        repulsion = c1.slider("Node spacing", 0.6, 2.5, 1.25, 0.05, key=f"{K}rep")
        weights = c2.checkbox("Edge length grows with mutations", False, key=f"{K}w")
        max_hatch = c2.slider("Numbers instead of hatch marks above", 4, 25, 12, key=f"{K}maxh")
        font = c2.slider("Font size", 7.0, 14.0, 9.5, 0.5, key=f"{K}font")
        show_labels = c3.checkbox("Haplotype labels", True, key=f"{K}lab")
        show_counts = c3.checkbox("Counts in labels (n=)", False, key=f"{K}cnt")
        show_mv = c3.checkbox("Median-vector labels", False, key=f"{K}mvl")
        seed = c3.number_input("Layout seed", 0, 9999, 42, key=f"{K}seed")
        dpi = c3.select_slider("PNG resolution (DPI)", [150, 300, 600], 300, key=f"{K}dpi")

    net = dict(method=net_method, epsilon=eps, tcs_probability=tcs_prob, tcs_fixed_limit=tcs_fixed,
               gap_as_fifth_state=gap_policy == "fifth_state", tcs_no_limit=tcs_none)
    warns_in = tuple(parse_warn + pop_warn + aln_warn)
    key = hashlib.sha1(repr(([(x.seq_id, x.sequence) for x in loaded], sorted(pops.items()), aln_label, start, end, gap_policy, max_missing,
                             term, sorted(net.items()))).encode()).hexdigest()[:16]
    store = st.session_state.setdefault(f"{K}store", {})
    if key not in store:
        heavy = net_method == "MJN" and len(loaded) >= 150
        st.markdown("**Haplotypes, statistics and network**")
        choice = bg.controls("haplo", default_background=heavy,
                             hint="The median-joining network takes minutes with hundreds of haplotypes (about "
                                  "2.5 min for 500); TCS and MSN take seconds.")
        if choice.background:
            if st.button("▶ Compute in the background", type="primary", key=f"{K}bggo", disabled=not choice.ok):
                bg.submit("haplo", "mitohaplo.run:analyse_and_build",
                          dict(aligned_map=dict(aligned_map), pops=dict(pops), aln_label=aln_label, start=int(start),
                               end=int(end), gap_policy=gap_policy, max_missing=float(max_missing), term=bool(term),
                               warns=list(warns_in), net=net, key=key, loaded=list(loaded)),
                          label=f"{len(loaded)} sequences, {net_method}", email=choice.email)
            return
        try:
            with st.spinner(f"Haplotypes and {net_method} network…"):
                store[key] = _compute(tuple(aligned_map.items()), tuple(sorted(pops.items())), aln_label, int(start),
                                      int(end), gap_policy, float(max_missing), bool(term), warns_in,
                                      tuple(sorted(net.items())))
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state.pop("bg_loaded_haplo", None)
    analysis, network = store[key]
    if st.session_state.get("bg_loaded_haplo"):
        bg.loaded_caption("haplo")
    _render(analysis, network, loaded, layout=layout, mut_style=mut_style, palette=palette, node_scale=node_scale, size_mult=size_mult, repulsion=repulsion, weights=weights, max_hatch=max_hatch, font=font, show_labels=show_labels, show_counts=show_counts, show_mv=show_mv, seed=seed, dpi=dpi)


def _figure_settings() -> dict:
    """The figure options alone (a background job opened without its inputs)."""
    with st.expander("🎨 Network figure", expanded=False):
        layouts = {"kamada_kawai": "Kamada-Kawai", "spring": "Spring", "spectral": "Spectral", "circular": "Circular"}
        layout = st.selectbox("Layout", list(layouts), format_func=layouts.get, key=f"{K}lay")
        styles = {"hatch": "Hatch marks (PopART)", "number": "Numbers", "dots": "Dots (intermediates)",
                  "both": "Hatch marks + numbers", "none": "None"}
        mut_style = st.selectbox("Mutations on edges", list(styles), format_func=styles.get, key=f"{K}mut")
        palette = st.selectbox("Palette", list(PALETTES), key=f"{K}pal")
    with st.expander("🎨 Figure details", expanded=False):
        c1, c2, c3 = st.columns(3)
        scales = {"sqrt": "Square root (area ∝ frequency)", "log": "Logarithmic", "linear": "Linear"}
        node_scale = c1.selectbox("Node size scale", list(scales), format_func=scales.get, key=f"{K}scale")
        size_mult = c1.slider("Node size", 0.6, 1.8, 1.0, 0.1, key=f"{K}size")
        repulsion = c1.slider("Node spacing", 0.6, 2.5, 1.25, 0.05, key=f"{K}rep")
        weights = c2.checkbox("Edge length grows with mutations", False, key=f"{K}w")
        max_hatch = c2.slider("Numbers instead of hatch marks above", 4, 25, 12, key=f"{K}maxh")
        font = c2.slider("Font size", 7.0, 14.0, 9.5, 0.5, key=f"{K}font")
        show_labels = c3.checkbox("Haplotype labels", True, key=f"{K}lab")
        show_counts = c3.checkbox("Counts in labels (n=)", False, key=f"{K}cnt")
        show_mv = c3.checkbox("Median-vector labels", False, key=f"{K}mvl")
        seed = c3.number_input("Layout seed", 0, 9999, 42, key=f"{K}seed")
        dpi = c3.select_slider("PNG resolution (DPI)", [150, 300, 600], 300, key=f"{K}dpi")
    return dict(layout=layout, mut_style=mut_style, palette=palette, node_scale=node_scale, size_mult=size_mult, repulsion=repulsion, weights=weights, max_hatch=max_hatch, font=font, show_labels=show_labels, show_counts=show_counts, show_mv=show_mv, seed=seed, dpi=dpi)


def _render(analysis, network, loaded, layout, mut_style, palette, node_scale, size_mult, repulsion, weights, max_hatch, font, show_labels, show_counts, show_mv, seed, dpi):
    colors = build_population_colors(analysis.populations, palette_name=palette)
    warns = analysis.warnings + network.warnings
    if warns:
        with st.expander(f"⚠️ Notes ({len(warns)})"):
            for w in warns:
                st.warning(w)

    stt = analysis.overall_stats
    m = st.columns(7)
    m[0].metric("Sequences (n)", stt.n_sequences)
    m[1].metric("Sites analysed", f"{stt.analyzed_length:,}")
    m[2].metric("Haplotypes (h)", stt.n_haplotypes)
    m[3].metric("Segregating sites (S)", stt.segregating_sites)
    m[4].metric("Hd", f"{stt.haplotype_diversity:.4f}")
    m[5].metric("π", f"{stt.nucleotide_diversity:.5f}")
    m[6].metric("Tajima's D", f"{stt.tajimas_d:.3f}" if stt.tajimas_d is not None else "n/a")

    t_net, t_div, t_hap, t_exp = st.tabs(["🕸️ Network", "📊 Diversity & populations",
                                          "🧬 Haplotypes & polymorphic sites", "📁 Sequences & export"])
    with t_net:
        k = st.columns(5)
        k[0].metric("Method", network.method)
        k[1].metric("Edges", network.n_edges)
        k[2].metric("Median vectors", network.n_median_vectors)
        k[3].metric("Mutational steps", network.total_mutations)
        if network.method == "TCS":
            k[4].metric("TCS limit", f"{network.parsimony_limit} steps" if network.parsimony_limit else "none")
        else:
            k[4].metric("Components", network.n_components)
        view = st.radio("View", ["Publication figure (pie charts)", "Interactive (zoom, mutations per edge)"],
                        horizontal=True, key=f"{K}view")
        title = st.text_input("Figure title", f"Haplotype network ({network.method}) — n={stt.n_sequences}, "
                                              f"h={stt.n_haplotypes}", key=f"{K}title")
        fig, pos = draw_matplotlib_network(
            network=network, populations=analysis.populations, pop_colors=colors, layout_name=layout,
            seed=int(seed), repulsion=repulsion, use_edge_weights=weights, node_scale=node_scale,
            node_size_mult=size_mult, mutation_style=mut_style, max_hatch_marks=max_hatch,
            show_labels=show_labels, show_counts_in_label=show_counts, show_median_labels=show_mv,
            font_size=font, title=title)
        if view.startswith("Publication"):
            st.pyplot(fig, use_container_width=True)
        else:
            st.plotly_chart(draw_plotly_network(network, analysis.populations, colors, pos=pos,
                                                node_scale=node_scale, title=title),
                            use_container_width=True, key=f"{K}plotly")
        png, svg, pdf = figure_to_bytes(fig, "png", int(dpi)), figure_to_bytes(fig, "svg"), figure_to_bytes(fig, "pdf")
        plt.close(fig)
        name = f"haplotype_network_{network.method.lower()}"
        d = st.columns(4)
        d[0].download_button(f"⬇ PNG ({dpi} DPI)", png, f"{name}.png", "image/png", key=f"{K}png", on_click="ignore")
        d[1].download_button("⬇ SVG", svg, f"{name}.svg", "image/svg+xml", key=f"{K}svg", on_click="ignore")
        d[2].download_button("⬇ PDF", pdf, f"{name}.pdf", "application/pdf", key=f"{K}pdf", on_click="ignore")
        d[3].download_button("⬇ GraphML (Cytoscape/Gephi)", export_network_graphml(network).encode(),
                             f"{name}.graphml", "application/xml", key=f"{K}gml", on_click="ignore")
        with st.expander("Edges and the mutations on each"):
            st.dataframe(network.edge_table, use_container_width=True, hide_index=True)

    with t_div:
        rows = [("Sequences (n)", stt.n_sequences), ("Sites analysed (bp)", f"{stt.analyzed_length:,}"),
                ("Alignment", analysis.alignment_method_used), ("Mean GC (%)", f"{stt.gc_mean:.2f}"),
                ("Haplotypes (h)", stt.n_haplotypes), ("Segregating sites (S)", stt.segregating_sites),
                ("Parsimony-informative sites", stt.parsimony_informative_sites),
                ("Singletons", stt.singleton_sites),
                ("Haplotype diversity Hd ± SD (Nei 1987)",
                 f"{stt.haplotype_diversity:.4f} ± {stt.haplotype_diversity_sd:.4f}"),
                ("Nucleotide diversity π", f"{stt.nucleotide_diversity:.6f}"),
                ("Mean pairwise differences k", f"{stt.mean_pairwise_diff:.3f}"),
                ("Watterson's θ (per sequence)", f"{stt.watterson_theta_seq:.3f}"),
                ("Watterson's θ (per site)", f"{stt.watterson_theta_site:.6f}"),
                ("Tajima's D", f"{stt.tajimas_d:.4f}: {_tajima_text(stt.tajimas_d)}" if stt.tajimas_d is not None
                 else "n/a (needs n ≥ 4 and S > 0)"),
                ("Approximate 95% parsimony limit for this length",
                 f"{compute_tcs_parsimony_limit(stt.analyzed_length, 0.95)} steps")]
        st.dataframe(pd.DataFrame(rows, columns=["Statistic", "Value"]).astype(str), use_container_width=True,
                     hide_index=True)
        st.caption("Tajima's D significance is not tested here (no coalescent simulations): read it as a trend.")
        st.subheader("Per population")
        st.dataframe(analysis.population_stats, use_container_width=True, hide_index=True)
        if len(analysis.populations) >= 2:
            st.subheader("Pairwise Fst (Hudson, Slatkin & Maddison 1992)")
            st.caption("Fst = 1 − Hw/Hb from mean pairwise differences; negative values (less differentiation "
                       "than within the populations) shown as 0; empty when a population has a single sequence "
                       "(no within-population diversity).")
            st.dataframe(analysis.pairwise_fst.style.format("{:.4f}", na_rep="—")
                         .background_gradient(cmap="YlOrRd", vmin=0, vmax=1), use_container_width=True)
            pv = getattr(analysis, "pairwise_fst_pvalues", None)
            if pv is not None and not pv.empty:
                st.markdown("**P-values** (999 permutations of the individuals between each pair of populations; "
                            "P = probability of an Fst at least as large by chance; with many pairs, correct for "
                            "multiple tests):")
                st.dataframe(pv.style.format("{:.3f}", na_rep="—"), use_container_width=True)
        a, b = st.columns(2)
        with a:
            show_plotly(plot_mismatch_distribution(analysis), "mismatch_distribution", key=f"{K}mm")
        with b:
            show_plotly(plot_haplotype_composition(analysis, colors), "haplotype_composition", key=f"{K}comp")
        if analysis.variable_positions:
            show_plotly(plot_snp_density_along_genome(analysis), "polymorphic_sites_density", key=f"{K}dens")

    with t_hap:
        hap_rows = []
        for h in analysis.haplotypes:
            r = {"Haplotype": h.haplotype_id, "n": h.count, "%": round(100 * h.count / stt.n_sequences, 2)}
            for p in analysis.populations:
                r[p] = h.population_counts.get(p, 0)
            r["Samples"] = ", ".join(h.sample_ids)
            hap_rows.append(r)
        hap_df = pd.DataFrame(hap_rows)
        st.dataframe(hap_df, use_container_width=True, hide_index=True)
        st.subheader("Samples (edit the population and apply)")
        sample_df = pd.DataFrame([{"Sample": s, "Haplotype": analysis.sample_to_haplotype[s],
                                   "Population": analysis.sample_to_population[s]}
                                  for s in analysis.sample_ids_order])
        edited = st.data_editor(sample_df, disabled=["Sample", "Haplotype"], use_container_width=True,
                                hide_index=True, key=f"{K}editor")
        b1, b2 = st.columns(2)
        if b1.button("✅ Apply edited populations", key=f"{K}apply"):
            st.session_state[f"{K}overrides"] = dict(zip(edited["Sample"], edited["Population"]))
            st.rerun()
        if b2.button("↩ Restore populations", key=f"{K}restore"):
            st.session_state.pop(f"{K}overrides", None)
            st.rerun()
        st.subheader("Mutational distances between haplotypes")
        st.dataframe(analysis.haplotype_distance_matrix.style.background_gradient(cmap="Blues"),
                     use_container_width=True)
        st.subheader("Polymorphic sites (DnaSP style: '.' = same base as H1)")
        if analysis.variable_positions:
            poly = build_polymorphic_sites_table(analysis)
            st.dataframe(poly.iloc[:, :102], use_container_width=True, hide_index=True)
            if poly.shape[1] > 102:
                st.caption(f"First 100 of {len(analysis.variable_positions)} sites; the CSV has all.")
        else:
            st.info("No polymorphic site among the sites kept.")

    with t_exp:
        st.dataframe(pd.DataFrame([{"ID": s.seq_id, "Population": analysis.sample_to_population.get(s.seq_id, ""),
                                    "Haplotype": analysis.sample_to_haplotype.get(s.seq_id, ""),
                                    "Length (bp)": s.raw_length, "GC (%)": round(s.gc_percent, 2),
                                    "Gaps": s.n_gaps, "Ambiguous": s.n_ambiguous} for s in loaded]),
                     use_container_width=True, hide_index=True)
        files = [("NEXUS for PopART (DATA + TRAITS)", export_popart_nexus(analysis), "mitohaplo_popart.nex"),
                 ("Haplotypes (FASTA)", export_haplotypes_fasta(analysis), "haplotypes.fasta"),
                 ("Haplotype table (CSV)", hap_df.to_csv(index=False), "haplotypes.csv"),
                 ("Samples → haplotypes (CSV)", sample_df.to_csv(index=False), "samples_haplotypes.csv"),
                 ("Haplotype distances (CSV)", analysis.haplotype_distance_matrix.to_csv(), "haplotype_distances.csv"),
                 ("Polymorphic sites (CSV)", build_polymorphic_sites_table(analysis).to_csv(index=False),
                  "polymorphic_sites.csv"),
                 ("Population statistics (CSV)", analysis.population_stats.to_csv(index=False), "population_stats.csv"),
                 ("Edges and mutations (CSV)", network.edge_table.to_csv(index=False), "network_edges.csv")]
        cols = st.columns(4)
        for n, (label, data, fname) in enumerate(files):
            cols[n % 4].download_button(f"⬇ {label}", data.encode(), fname, key=f"{K}dl{n}", on_click="ignore",
                                        use_container_width=True)
