"""The One RingMap Streamlit interface."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from . import __version__, export, genes, jobs, mapmodel, maps, notify, refdb, tools, viewer_ui
from .pipeline import Annotation, Params

GCODES = {
    2: "2 - Vertebrate Mitochondrial", 4: "4 - Mold/Protozoan/Coelenterate Mito",
    5: "5 - Invertebrate Mitochondrial", 9: "9 - Echinoderm/Flatworm Mitochondrial",
    13: "13 - Ascidian Mitochondrial", 14: "14 - Alternative Flatworm Mitochondrial",
    21: "21 - Trematode Mitochondrial", 24: "24 - Rhabdopleuridae Mitochondrial",
    33: "33 - Cephalodiscidae Mitochondrial", 3: "3 - Yeast Mitochondrial",
}
NO_ANCHOR = "(none: keep the original coordinates)"


def _my_jobs() -> list[str]:
    if "rm_my_jobs" not in st.session_state:
        st.session_state.rm_my_jobs = []
        q = st.query_params.get("job")
        if q:
            st.session_state.rm_my_jobs.append(q)
    return st.session_state.rm_my_jobs


_JOB_ACTIONS = None     # optional callback(job_id, job_dir) set by a host app (e.g. MitoSuite)


def render(job_actions=None) -> None:
    """job_actions: optional callable(job_id, job_dir) drawn under a finished job's downloads."""
    global _JOB_ACTIONS
    _JOB_ACTIONS = job_actions
    st.title("🧬 The One RingMap")
    st.caption(f"The One RingMap {__version__}: miniprot (PCG) · cmsearch+ARWEN+homologs consensus (tRNA) · "
               "Infernal (rRNA) · circular genome · rotation to the anchor gene")

    # A link with ?job=<id> (e-mail notices) opens the Jobs tab with that job selected. Decided once
    # per session, so submitting a job later (which also sets ?job=) does not switch tabs.
    if "rm_link_job" not in st.session_state:
        st.session_state["rm_link_job"] = st.query_params.get("job") or ""
        if st.session_state["rm_link_job"]:
            st.session_state["rm_jobsel"] = st.session_state["rm_link_job"]
    tab_names = ["➕ New annotation", "📋 Jobs", "📏 Benchmark", "⚙️ Environment"]
    t_new, t_jobs, t_bench, t_env = st.tabs(
        tab_names, default=tab_names[1] if st.session_state["rm_link_job"] else None)
    with t_new:
        _new_job()
    with t_jobs:
        _jobs_panel()
    with t_bench:
        _benchmark()
    with t_env:
        st.table(pd.DataFrame([{"tool": k, "path": v or "❌ not found"} for k, v in tools.available().items()]))
        st.write("Reference DBs:", [str(p) for p in refdb.list_dbs()] or "none")


def _params_form(key: str) -> Params | None:
    dbs = refdb.list_dbs()
    if not dbs:
        st.error(f"No reference DB in `{os.pathsep.join(map(str, refdb.DB_ROOTS))}`. Download one with `scripts/get_db.sh` "
                 "(MITOS2 refseq89m, Zenodo 4284483) or build it with `python -m ringmap build-db`.")
        return None
    c1, c2, c3 = st.columns(3)
    default_gc = 2
    db = c1.selectbox("Reference DB", dbs, format_func=lambda p: p.name, key=f"rm_{key}db")
    codes = list(GCODES)
    gcode = c2.selectbox("Genetic code", codes, index=codes.index(default_gc), format_func=GCODES.get,
                         key=f"rm_{key}gc")
    organism = c3.text_input("Organism (when the FASTA header names none)", "Unknown sp.", key=f"rm_{key}org",
                             help="Used for the sequences whose header has no species name, or for all of them "
                                  "when 'Species from each FASTA header' is off.")

    c4, c5, c6 = st.columns(3)
    circular = c4.checkbox("Circular genome (complete)", True, key=f"rm_{key}circ",
                           help="Searches genes across the origin and allows rotation.")
    anchor_opts = genes.ALL_GENES + [NO_ANCHOR]
    anchor = c5.selectbox("Anchor gene (position 1)", anchor_opts, index=anchor_opts.index("trnF"),
                          key=f"rm_{key}anchor", disabled=not circular,
                          help="The genome is rotated so this gene starts at position 1. Default: tRNA-Phe (trnF).")
    revcomp = c6.checkbox("Reverse-complement if the anchor is on the - strand", False, key=f"rm_{key}rc",
                          disabled=not circular)

    p = Params(db=str(db), gcode=gcode, circular=circular,
               anchor="" if (anchor == NO_ANCHOR or not circular) else anchor,
               anchor_revcomp=revcomp, organism=organism.strip() or "Unknown sp.")
    with st.expander("Advanced options"):
        a1, a2, a3 = st.columns(3)
        p.n_refs = a1.number_input("Closest references (miniprot)", 5, 500, 40, key=f"rm_{key}nref")
        p.taxon = a2.text_input("Lineage filter (DB built with build-db)", "", key=f"rm_{key}tax")
        p.splice = a3.checkbox("Allow introns (fungi/plants)", False, key=f"rm_{key}spl")
        b1, b2, b3 = st.columns(3)
        p.trna_tools = b1.multiselect("tRNA detectors", ["cmsearch", "arwen", "homolog", "trnascan"],
                                      ["cmsearch", "arwen", "homolog"], key=f"rm_{key}tt",
                                      help="homolog = curated tRNAs of the closest references (needs a DB "
                                           "built with build-db); tRNAscan-SE is optional (~5 s, no gain)")
        p.min_trna_votes = b2.number_input("Minimum votes per tRNA", 1, 3, 2, key=f"rm_{key}mv")
        p.control_min = b3.number_input("Minimum control region size (bp)", 50, 5000, 300, key=f"rm_{key}cr")
        c1, _c2, _c3 = st.columns(3)
        p.spacer_min = c1.number_input(
            "Minimum intergenic spacer annotated (bp)", 1, 5000, 50, key=f"rm_{key}sp",
            help="Non-coding stretches at least this long are annotated as a non-coding region. "
                 "This used to be the control region size above, so raising that size also hid "
                 "every short spacer, the ~70 bp ones between mitochondrial genes included.")
    return p


def _new_job() -> None:
    params = _params_form("n")
    if params is None:
        return
    map_style = st.radio(
        "🗺️ Circular map style", maps.available(), horizontal=True, key="rm_map_style", format_func=maps.LABELS.get,
        help="Map drawn for each genome and saved with the results. " + maps.HELP + " You can still see the finished "
             "job in the other styles, and change colours and layout there.")
    email = st.text_input(
        "📧 E-mail for notices (optional)", key="rm_email", placeholder="you@example.org",
        disabled=not notify.configured(),
        help="You get an e-mail when the job enters the queue, when it starts and when it ends "
             "(with the results attached, up to 15 MB)." if notify.configured() else
             "E-mail notices are disabled on this server (ANNOT_SMTP_USER / ANNOT_SMTP_PASSWORD not set).")
    email = email.strip()
    bad_email = bool(email) and not notify.valid_email(email)
    if bad_email:
        st.error("Invalid e-mail address.")
    up = st.file_uploader("FASTA / multi-FASTA", type=["fa", "fasta", "fas", "fna", "txt"], key="rm_up")
    pasted = st.text_area("…or paste the sequence(s)", height=100, key="rm_paste")
    text = up.getvalue().decode("utf-8", errors="replace") if up else pasted
    if not text.strip():
        return
    if not text.lstrip().startswith(">"):
        text = ">seq1\n" + text
    recs, warns = jobs.parse_fasta(text)
    for w in warns:
        st.warning(w)
    if not recs:
        st.error("No valid sequences.")
        return
    st.write(f"**{len(recs)}** sequence(s), {sum(len(s) for *_, s in recs):,} bp in total.")
    from_hdr = st.checkbox("Species from each FASTA header", True, key="rm_orghdr",
                           help="'[organism=Homo sapiens]' or the first 'Genus species' after the ID "
                                "(e.g. '>NC_012920.1 Homo sapiens mitochondrion'). Headers without a species "
                                "name get the organism of the form above.")
    orgs = [jobs.organism_from_header(desc) if from_hdr else None for _, desc, _ in recs]
    org_df = pd.DataFrame({"ID": [u for u, _, _ in recs], "Header": [d for _, d, _ in recs],
                           "Organism": [o or params.organism for o in orgs],
                           "Source": ["header" if o else "form" for o in orgs]})
    # Reset the editor when the sequences, header toggle, or fallback organism change.
    org_sig = hashlib.sha256(
        json.dumps([[[u, d] for u, d, _ in recs], from_hdr, params.organism]).encode()
    ).hexdigest()[:12]
    org_editor_key = f"rm_org_ed_{org_sig}"
    with st.expander(f"Organism of each sequence ({sum(o is not None for o in orgs)}/{len(recs)} from the headers)",
                     expanded=from_hdr and len(recs) > 1):
        st.caption("Double-click the **Organism** column to adjust any species name before submitting.")
        edited_orgs = st.data_editor(
            org_df,
            column_config={
                "Organism": st.column_config.TextColumn(
                    "Organism",
                    help="Species name used for this sequence. Leaving it empty falls back to the organism above.",
                ),
            },
            disabled=["ID", "Header", "Source"],
            num_rows="fixed",
            hide_index=True,
            use_container_width=True,
            key=org_editor_key,
        )
        org_overrides: dict[str, str] = {}
        for (uid, _, _), auto_org, raw_org in zip(recs, orgs, edited_orgs["Organism"]):
            val = "" if pd.isna(raw_org) else " ".join(str(raw_org).split())
            final_org = val or params.organism
            if final_org != (auto_org or params.organism):
                org_overrides[uid] = final_org
        if org_overrides:
            st.caption(f"✏️ {len(org_overrides)} species name(s) manually edited.")
    label = st.text_input("Job label (optional)", up.name if up else "", key="rm_lbl")
    if st.button("▶ Submit (runs in the background)", type="primary", key="rm_go", disabled=bad_email):
        mail = email if notify.configured() else ""
        jid, created = jobs.submit_once(
            text, params, label, mail,
            organism_from_headers=from_hdr,
            organism_overrides=org_overrides or None,
            map_style=map_style,
        )
        if jid not in _my_jobs():
            _my_jobs().append(jid)
        st.query_params["job"] = jid
        # The jobs panel may rerun the whole page right after this (auto-refresh starts), which
        # would erase a message drawn here: keep it in the session and draw it below.
        st.session_state["rm_submitted"] = {"jid": jid, "created": created, "email": mail, "text": hash(text)}
        st.session_state["rm_live"] = True
    sub = st.session_state.get("rm_submitted")
    if sub and sub.get("text") == hash(text):      # only while the same input is on screen
        jid = sub["jid"]
        if sub["created"]:
            st.success(f"✅ Job **{jid}** submitted. Follow it in the 📋 Jobs tab. You can close this page: "
                       f"the job keeps running, and the link with `?job={jid}` brings you back to it."
                       + (f" Notices will be sent to **{sub['email']}**." if sub["email"] else ""))
        else:
            st.info(f"This annotation was already submitted as job **{jid}** a few minutes ago, so it was "
                    "not started again (no extra e-mails). Follow it in the 📋 Jobs tab.")


ACTIVE = ("queued", "running")


def _jobs_panel() -> None:
    """Refreshes itself every 5 s only while a listed job is queued or running."""
    if st.session_state.get("rm_live", True):
        _jobs_live()
    else:
        _jobs_body()


@st.fragment(run_every=5)
def _jobs_live() -> None:
    _jobs_body(live=True)


def _jobs_body(live: bool = False) -> None:
    # only this session's jobs: the site is public and other users' genomes may be unpublished
    ids = list(dict.fromkeys(reversed(_my_jobs())))
    manual = st.text_input("Open job by ID", "")
    if manual.strip():
        ids = [manual.strip()] + [i for i in ids if i != manual.strip()]
    if not ids:
        st.session_state["rm_live"] = False
        st.info("No jobs in this session.")
        return
    rows = []
    for jid in ids:
        s = jobs.read_status(jid)
        if s:
            rows.append({"job": jid, "label": s.get("label", ""),
                         "state": s.get("state"), "progress": f"{s.get('done', 0) + s.get('failed', 0)}/{s.get('total', '?')}",
                         "message": (s.get("message") or "")[:80]})
    if not rows:
        st.warning("Job not found.")
        return
    active = any(r["state"] in ACTIVE for r in rows)
    if active != st.session_state.get("rm_live", True):
        st.session_state["rm_live"] = active
        if live and not active:
            st.rerun(scope="app")          # leave the auto-refresh mode once everything finished
    if not live and active:
        st.session_state["rm_live"] = True
        st.rerun(scope="app")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    opts = [r["job"] for r in rows]
    if st.session_state.get("rm_jobsel") not in opts:
        st.session_state.pop("rm_jobsel", None)
    sel = st.selectbox("Job details", opts, key="rm_jobsel")
    _job_detail(sel, live)


def _job_detail(jid: str, live: bool = False) -> None:
    d = jobs.JOBS_DIR / jid
    s = jobs.read_status(jid) or {}
    total = max(1, s.get("total", 1))
    st.progress((s.get("done", 0) + s.get("failed", 0)) / total,
                text=f"{s.get('state')}: {s.get('message', '')[:200]}")
    if s.get("state") == "failed" and not (d / "qc_summary.tsv").exists():
        st.code(s.get("message", ""))
    if not (d / "qc_summary.tsv").exists():
        return
    qc = pd.read_csv(d / "qc_summary.tsv", sep="\t")
    st.dataframe(qc, hide_index=True, width="stretch")
    issues = json.loads((d / "qc_issues.json").read_text()) if (d / "qc_issues.json").exists() else {}
    for uid, lst in issues.items():
        if lst:
            with st.expander(f"⚠️ {uid}: {len(lst)} item(s) to review"):
                st.markdown("\n".join(f"- {i}" for i in lst))
    for uid in qc.loc[qc.status == "error", "ID"] if "status" in qc else []:
        err = d / "results" / uid / "error.txt"
        with st.expander(f"❌ {uid}: error"):
            st.code(err.read_text() if err.exists() else "?")

    xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    rows = [[("results.zip", "⬇ Everything (.zip)", "application/zip"),
             ("all_annotations.gbk", "⬇ GenBank", "text/plain"),
             ("all_annotations.gff3", "⬇ GFF3", "text/plain"),
             ("all_annotations.tbl", "⬇ .tbl (table2asn)", "text/plain"),
             ("all_features.xlsx", "⬇ Feature table (Excel)", xlsx)],
            [("all_features.tsv", "⬇ Feature table (TSV)", "text/tab-separated-values"),
             ("all_proteins.faa", "⬇ Proteins", "text/plain"),
             ("all_cds.fna", "⬇ CDS (nt)", "text/plain"),
             ("all_rrna.fna", "⬇ rRNAs", "text/plain"),
             ("all_trna.fna", "⬇ tRNAs", "text/plain")]]
    for row in rows:
        for col, (fn, lbl, mime) in zip(st.columns(5), row):
            p = d / fn
            if p.exists():
                col.download_button(lbl, p.read_bytes(), file_name=export.job_file_name(d, fn), mime=mime,
                                    key=f"rm_dl{jid}{fn}", on_click="ignore")
    if _JOB_ACTIONS is not None and s.get("state") not in ACTIVE:
        if live:   # the panel refreshes every 5 s while another job runs: keep heavy sections out
            st.caption("More tools for this job (workspace, structures) appear when no job is running.")
        else:
            _JOB_ACTIONS(jid, d)

    ok = [u for u in qc.ID] if "ID" in qc else []
    if ok:
        uid = st.selectbox("View features", ok, key=f"rm_view{jid}")
        jp = d / "results" / uid / f"{uid}.json"
        if jp.exists():
            ann = Annotation.from_json(jp.read_text())
            df = pd.DataFrame([{"type": f.kind, "gene": f.name, "start": f.start + 1,
                                "end": (f.end - 1) % len(ann.seq) + 1, "strand": "+" if f.strand == 1 else "-",
                                "length": f.length, "stop": f.partial_stop or "", "evidence": f.source,
                                "notes": "; ".join(f.notes)} for f in ann.features])
            st.dataframe(df, hide_index=True, width="stretch", height=500)
            st.caption(" · ".join(ann.log[-3:]))
            rd = d / "results" / uid
            png, svg = rd / f"{uid}_map.png", rd / f"{uid}_map.svg"
            with st.expander("🗺️ Circular map", expanded=True):
                _map_panel(d, uid, ann, len(ok), jid, png, svg)
            if not png.exists() and (rd / f"{uid}_map.error.txt").exists():
                st.caption("Circular map not generated: " + (rd / f"{uid}_map.error.txt").read_text()[:300])
            val = d / "results" / uid / f"{uid}_table2asn.val.txt"
            if val.exists() and val.read_text().strip():
                with st.expander("table2asn validation"):
                    st.code(val.read_text()[:20000])


def _map_panel(job_dir: Path, uid: str, ann: Annotation, n_seqs: int, jid: str, png: Path, svg: Path) -> None:
    """The circular map in any style; starts with the one chosen when the job was submitted."""
    saved, styles = jobs.map_style(job_dir), maps.available()
    c1, c2 = st.columns([3, 1])
    style = c1.radio("Map style", styles, horizontal=True, key=f"rm_viz_{jid}_{uid}", format_func=maps.LABELS.get,
                     index=styles.index(saved) if saved in styles else 0,
                     help=maps.HELP + " The map in the .zip is the style chosen when the job was submitted.")
    try:
        if style == maps.STANDARD:
            _standard_map(job_dir, uid, ann, n_seqs, jid, *((png, svg) if saved == style else (None, None)))
            return
        legend = c2.checkbox("Show legend", value=True, key="rm_map_legend")
        opts = viewer_ui.settings(style, legend, prefix="rm_map_")
        genome = mapmodel.from_annotation(ann)
        stem = export.job_file_name(job_dir, f"map_{style}.svg", uid, n_seqs)[:-4]
        viewer_ui.show(opts, mapmodel.display_name(genome), f"rm_map_{jid}_{uid}", stem, f"{jid}|{uid}", genome=genome)
    except Exception as exc:
        st.error(f"The map could not be drawn: {exc}")


def _standard_map(job_dir: Path, uid: str, ann: Annotation, n_seqs: int, jid: str, png: Path | None,
                  svg: Path | None) -> None:
    """The standard map: the files of the job, or drawn now when the job was saved in another style."""
    if png is not None and png.exists():
        svg_bytes, png_bytes = svg.read_bytes() if svg.exists() else None, png.read_bytes()
    else:
        cache = st.session_state.setdefault("map_cache", {})
        key = f"standard|{jid}|{uid}"
        if key not in cache:
            if len(cache) >= 12:
                cache.pop(next(iter(cache)))
            cache[key] = maps.annotation_map(ann)
        svg_bytes, png_bytes = cache[key]
    st.image(png_bytes, width=700)
    m1, m2, _ = st.columns([1, 1, 3])
    m1.download_button("⬇ PNG", png_bytes, export.job_file_name(job_dir, "map.png", uid, n_seqs), "image/png",
                       key=f"rm_png{jid}{uid}", on_click="ignore")
    if svg_bytes:
        m2.download_button("⬇ SVG", svg_bytes, export.job_file_name(job_dir, "map.svg", uid, n_seqs), "image/svg+xml",
                           key=f"rm_svg{jid}{uid}", on_click="ignore")


def _benchmark() -> None:
    st.markdown("Compare the annotation with curated GenBank files (e.g. RefSeq). By default the record "
                "itself is **excluded** from the references (leave-one-out).")
    params = _params_form("b")
    if params is None:
        return
    up = st.file_uploader("Curated GenBank (.gb/.gbk, one or more records)", type=["gb", "gbk", "gbff", "txt"],
                          key="rm_bup")
    if not up or not st.button("▶ Run benchmark", key="rm_bgo"):
        return
    from . import benchmark
    with tempfile.NamedTemporaryFile("wb", suffix=".gb", delete=False) as fh:
        fh.write(up.getvalue())
    msgs = st.empty()
    log = []
    with st.spinner("Annotating and comparing…"):
        detail, summary = benchmark.run([fh.name], params,
                                        log=lambda m: (log.append(m), msgs.code("\n".join(log[-15:]))))
    Path(fh.name).unlink(missing_ok=True)
    st.subheader("Summary")
    st.dataframe(summary, hide_index=True, width="stretch")
    st.caption(f"Mean time per genome: {summary.attrs.get('seconds_per_genome')} s")
    bad = detail[(detail.status != "TP") | (detail.get("d5", 0).abs() > 0) | (detail.get("d3", 0).abs() > 0)]
    st.subheader("Discrepancies")
    st.dataframe(bad, hide_index=True, width="stretch")
    st.download_button("⬇ Per-gene table (.tsv)", detail.to_csv(sep="\t", index=False), "benchmark_per_gene.tsv", on_click="ignore")
