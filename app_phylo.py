"""🌳 Phylogenomics: hands the workspace genomes to MitoPhylo (separate service with MAFFT,
ModelTest-NG, IQ-TREE/MrBayes/BEAST and PhyloCREx). The genomes go through a shared folder
(data/handoff of MitoPhylo) under a random token valid for 24 h; MitoPhylo opens them with
?import=<token>, so nothing is downloaded and uploaded again."""
import os
import secrets
import time
from pathlib import Path

import streamlit as st

from common import workspace

HANDOFF = Path(os.getenv("MITOPHYLO_HANDOFF", "/handoff/mitophylo"))
URL = os.getenv("MITOPHYLO_URL", "https://biogen.crp.ufv.br/Mitophylo/").rstrip("/") + "/"
TTL = 24 * 3600


def _prune():
    now = time.time()
    for p in HANDOFF.glob("*.gb"):
        try:
            if now - p.stat().st_mtime > TTL:
                p.unlink()
        except OSError:
            pass


def main():
    st.title("🌳 Phylogenomics (MitoPhylo)")
    st.caption("Phylogenetic trees run in MitoPhylo, the lab's phylogenomics service: gene extraction, MAFFT "
               "alignment, concatenation and partitions, ModelTest-NG, IQ-TREE / MrBayes / BEAST and gene-order "
               "analysis on the tree (PhyloCREx), with its own queue and e-mail notices.")
    ws = workspace.genomes()
    if not ws:
        st.info("Add genomes to the 📁 Workspace first (The One RingMap job page, NCBI search or the sidebar).")
        st.link_button("Open MitoPhylo without genomes", URL)
        return
    sel = st.multiselect("Genomes to send", list(ws), default=list(ws), key="phylo_sel",
                         format_func=lambda i: f"{i} · {ws[i]['organism'][:40]} · {ws[i]['length']:,} bp")
    if len(sel) < 4:
        st.warning("A tree needs at least 4 genomes (an outgroup included).")
    if not HANDOFF.is_dir():
        st.error(f"Hand-off folder {HANDOFF} is not mounted: check docker-compose.yml.")
        return
    if st.button(f"🌳 Send {len(sel)} genome(s) to MitoPhylo", type="primary", disabled=not sel, key="phylo_go"):
        _prune()
        token = secrets.token_urlsafe(24)
        (HANDOFF / f"{token}.gb").write_text(workspace.as_text(sel))
        st.session_state["phylo_link"] = f"{URL}?import={token}"
    link = st.session_state.get("phylo_link")
    if link:
        st.success("Genomes ready in MitoPhylo (link valid for 24 h). They appear in "
                   "⚡ Automatic Pipeline → Module 1.")
        st.link_button("➡ Open MitoPhylo with these genomes", link, type="primary")
        st.code(link, language=None)
