"""The One RingMap Annotator page. The engine is the `ringmap` package in this folder
(CLI: python -m ringmap; DB building scripts in scripts/ringmap/)."""
import streamlit as st
from ringmap.ui import render

from common import structures, submission, workspace


def _job_actions(jid, job_dir):
    """Under a finished job: put its genomes in the workspace and open another module."""
    gbk = job_dir / "all_annotations.gbk"
    if not gbk.exists():
        return
    with st.container(border=True):
        st.markdown("**📁 Workspace**: use these annotations in the other MitoSuite modules")
        c1, c2 = st.columns([1, 3])
        if c1.button("➕ Add to workspace", key=f"rm_ws_add_{jid}", use_container_width=True):
            ids = workspace.add_text(gbk.read_text(), jid, "The One RingMap job")
            st.session_state["rm_ws_msg"] = f"{len(ids)} genome(s) added to the workspace."
            st.rerun()          # whole app, so the sidebar count updates
        if st.session_state.get("rm_ws_msg"):
            st.success(st.session_state.pop("rm_ws_msg"))
        with c2:
            if workspace.genomes():
                workspace.send_to_menu(f"rm_ws_{jid}")
    with st.expander("🧬 tRNA & rRNA secondary structures", expanded=False):
        structures.render(job_dir, f"rm_ss_{jid}")
    with st.expander("📤 GenBank submission (.sqn)", expanded=False):
        submission.render(job_dir, f"rm_sub_{jid}")


def main():
    render(job_actions=_job_actions)
