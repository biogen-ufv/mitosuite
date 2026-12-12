"""Consolidated report page: HTML / PDF / Excel for the workspace genomes (or uploaded GenBank)."""
import io
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from Bio import SeqIO

from common import bg, report, workspace


def _cm_dir() -> Path | None:
    try:
        from ringmap import refdb
        for db in refdb.list_dbs():
            if (Path(db) / "ncRNA").is_dir():
                return Path(db) / "ncRNA"
    except Exception:
        pass
    return None


def main():
    st.title("📑 Mitogenome Report")
    st.caption("One document with the summary, nucleotide composition, gene order, circular maps, gene "
               "tables (codons, anticodons, spacers/overlaps), tRNA/rRNA structures, RSCU and methods. "
               "Downloads as HTML, PDF and Excel (all tables).")
    files = workspace.uploader("GenBank file(s)", type=["gb", "gbk", "gbff"], accept_multiple_files=True,
                               key="rep_up")
    bg.watch("report", lambda out: st.session_state.__setitem__("rep_out", out))
    if not files and st.session_state.get("rep_out"):
        _results(st.session_state["rep_out"].get("title", "report"))
        return
    if not files:
        st.info("Add genomes to the 📁 Workspace (The One RingMap job page, NCBI search or the sidebar) or upload GenBank files.")
        return
    recs = []
    for f in files:
        recs += list(SeqIO.parse(io.StringIO(f.getvalue().decode("utf-8", "replace")), "genbank"))
    recs = [r for r in recs if any(x.type in ("CDS", "tRNA", "rRNA") for x in r.features)]
    if not recs:
        st.error("No annotated records (CDS/tRNA/rRNA) in the selection.")
        return
    c1, c2 = st.columns([3, 1])
    title = c1.text_input("Title", "Mitogenome report", key="rep_title")
    cm = _cm_dir()
    with_ss = c2.checkbox("tRNA/rRNA structures", value=len(recs) <= 20 and cm is not None,
                          disabled=cm is None, key="rep_ss",
                          help="Infernal model-guided structures (~5 s per genome).")
    choice = bg.controls("report", default_background=len(recs) > 10,
                         hint="About 5 s per genome with structures, plus the PDF.")
    if st.button(f"📑 Generate report ({len(recs)} genome(s))", type="primary", key="rep_go", disabled=not choice.ok):
        cm_arg = str(cm) if with_ss and cm else None
        if choice.background:
            bg.submit("report", "common.report:make", dict(records=recs, title=title, cm_dir=cm_arg),
                      label=f"{title} ({len(recs)} genomes)", email=choice.email)
        bar = st.progress(0.0, "Starting…")
        st.session_state["rep_out"] = report.make(recs, title, cm_arg, progress=lambda p, t: bar.progress(p, t))
        st.session_state.pop("bg_loaded_report", None)
        bar.empty()
    _results(title)


def _results(title):
    out = st.session_state.get("rep_out")
    if not out:
        return
    bg.loaded_caption("report")
    stem = "".join(c if c.isalnum() else "_" for c in title).strip("_") or "report"
    d1, d2, d3, _ = st.columns([1, 1, 1, 2])
    d1.download_button("⬇ HTML", out["html"], f"{stem}.html", "text/html", key="rep_dl_html", on_click="ignore")
    if out.get("pdf"):
        d2.download_button("⬇ PDF", out["pdf"], f"{stem}.pdf", "application/pdf", key="rep_dl_pdf",
                           on_click="ignore")
    else:
        d2.caption("PDF unavailable (headless Chrome not found or it failed).")
    d3.download_button("⬇ Excel (tables)", out["xlsx"], f"{stem}.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="rep_dl_xlsx", on_click="ignore")
    components.html(out["html"], height=900, scrolling=True)
