"""Background runs of the slow analyses of a page, on the RQ worker (rq_worker container).

A page keeps its own computation and display; this module only moves the computation to the worker:

    choice = bg.controls("delimit")                       # "now" / "background" + e-mail
    if st.button("▶ Run"):
        if choice.background:
            bg.submit("delimit", "common.delimit:run_all", dict(seqs=..., workdir=bg.WORKDIR), label=..., email=...)
        else:
            res = delimit.run_all(...)                    # as before
            st.session_state["res"] = res
    bg.watch("delimit", apply=lambda res: st.session_state.__setitem__("res", res))

On the worker the function runs with `progress(fraction, text)` when it accepts one; the result is pickled to
data/bgjobs/<job id>/result.pkl (kept BG_RETENTION_DAYS, default 7). E-mails: queued (common.jobs.enqueue),
started, finished and failed. The job appears in "📋 My Jobs", which opens it back in its page.
"""
from __future__ import annotations

import importlib
import inspect
import os
import pickle
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

DATA = Path(os.getenv("BG_DATA_DIR", Path(__file__).resolve().parent.parent / "data" / "bgjobs"))
RETENTION_DAYS = float(os.getenv("BG_RETENTION_DAYS", "7"))
WORKDIR = "<<bg-workdir>>"          # placeholder in kwargs: replaced by the job's own folder on the worker

# page -> (tool, what) used in the e-mails and in My Jobs
TOOLS = {
    "delimit": ("MitoSuite Species Delimitation", "species delimitation"),
    "diversity": ("MitoSuite Diversity", "diversity analysis"),
    "report": ("MitoSuite Mitogenome Report", "report"),
    "haplo": ("MitoSuite MitoHaplo", "haplotype network"),
    "rflp": ("MitoSuite MitoRFLP", "PCR-RFLP marker design"),
    "trna": ("MitoSuite tRNA Structures", "tRNA folding & LocARNA consensus"),
    "rrna": ("MitoSuite rRNA Structures", "rRNA folding & LocARNA consensus"),
    "smaug": ("MitoSuite smAUG", "hidden ORF scan & remote NCBI BLAST"),
    "repeats": ("MitoSuite Repeats", "RNAfold of whole sequences"),
}


def session_key(page: str) -> str:
    return f"bg_job_{page}"


# ------------------------------------------------------------------ worker side ---- #
def _resolve(path: str):
    mod, _, name = path.partition(":")
    return getattr(importlib.import_module(mod), name)


def _swap(v, workdir: str):
    if v == WORKDIR:
        return workdir
    if isinstance(v, dict):
        return {k: _swap(x, workdir) for k, x in v.items()}
    return v


def worker_run(target: str, params: dict, tool_name: str, what_name: str, label_name: str, user_email: str = "",
               notification_job_id: str = "") -> str:
    """Runs on the RQ worker: e-mails, progress in job.meta, result pickled to disk. Returns the result path."""
    from rq import get_current_job

    from common import notify
    tool, what, label = tool_name, what_name, label_name
    job = get_current_job()
    jid = notification_job_id or (job.id if job else str(int(time.time())))
    d = DATA / jid
    d.mkdir(parents=True, exist_ok=True)
    if user_email:
        notify.job_started(user_email, tool, what, jid, label)
    t0 = time.time()
    last = [0.0]

    def progress(frac, text=""):
        if job is None or time.time() - last[0] < 2:
            return
        last[0] = time.time()
        job.meta.update(progress=float(frac or 0), message=str(text)[:200])
        job.save_meta()

    fn = _resolve(target)
    kw = {k: _swap(v, str(d / "work")) for k, v in params.items()}
    if any(v == str(d / "work") for v in kw.values()):
        (d / "work").mkdir(exist_ok=True)
    if "progress" in inspect.signature(fn).parameters:
        kw["progress"] = progress
    result = fn(**kw)                       # an exception -> RQ failure -> common.jobs._failed e-mail
    tmp = d / "result.pkl.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(d / "result.pkl")
    if user_email:
        notify.job_finished(user_email, tool, what, jid, label, notify.format_duration(time.time() - t0),
                            retention_hours=int(RETENTION_DAYS * 24))
    return str(d / "result.pkl")


def cleanup() -> int:
    """Removes result folders older than BG_RETENTION_DAYS (called by common.maintenance)."""
    n = 0
    if RETENTION_DAYS <= 0 or not DATA.is_dir():
        return n
    now = time.time()
    for d in DATA.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > RETENTION_DAYS * 86400:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            pass
    return n


# -------------------------------------------------------------------- page side ---- #
@dataclass
class Choice:
    background: bool
    email: str
    ok: bool                                   # False when the e-mail is malformed


def controls(page: str, default_background: bool = False, hint: str = "") -> Choice:
    """Where to run: on the page (wait) or on the server queue (close the page, e-mail notices)."""
    import streamlit as st

    from common import notify
    from common.queue import get_queue
    conn, _ = get_queue()
    opts = ["Now (wait on this page)", "In the background (server queue: you can close the page)"]
    c1, c2 = st.columns([1, 1])
    mode = c1.radio("Run", opts, index=1 if default_background and conn else 0, key=f"bg_mode_{page}",
                    disabled=conn is None, help=hint or "Long analyses: the job keeps running on the server and is "
                                                       "listed in 📋 My Jobs, with e-mail notices when it enters "
                                                       "the queue, starts and finishes.")
    background = mode == opts[1] and conn is not None
    email = ""
    ok = True
    if conn is None:
        c1.caption("The server queue is not available now: the analysis runs on the page.")
    if background:
        email = c2.text_input("E-mail for notices (optional)", key=f"bg_email_{page}",
                              placeholder="you@institution.org").strip()
        ok = not email or notify.valid_email(email)
        if not ok:
            c2.error("This e-mail address does not look valid.")
    return Choice(background, email, ok)


def submit(page: str, func: str, kwargs: dict, label: str, email: str = "") -> str:
    """Puts the run on the queue, remembers it in the session (and My Jobs) and reruns the page."""
    import streamlit as st

    from common import jobs
    from common.queue import get_queue
    _, q = get_queue()
    if q is None:
        raise RuntimeError("The server queue is not available.")
    tool, what = TOOLS[page]
    job = jobs.enqueue(q, worker_run, tool=tool, what=what, label=label, page=page, email=email, timeout="12h",
                       ttl=int(RETENTION_DAYS * 86400), target=func, params=kwargs, tool_name=tool,
                       what_name=what, label_name=label)
    st.session_state[session_key(page)] = job.id
    st.session_state.pop(f"bg_loaded_{page}", None)
    st.rerun()
    return job.id


def load(job_id: str):
    p = DATA / job_id / "result.pkl"
    with open(p, "rb") as fh:
        return pickle.load(fh)


def watch(page: str, apply) -> None:
    """Status of this page's background job; when it is done, `apply(result)` puts the result where the page
    keeps the ones computed on the page, and the page is drawn again."""
    import streamlit as st
    jid = st.session_state.get(session_key(page))
    if not jid:
        return
    _status(page, jid, apply)


def _panel(page: str, jid: str, apply):
    import streamlit as st
    from rq.command import send_stop_job_command
    from rq.job import Job
    from rq.registry import StartedJobRegistry

    from common.queue import get_queue
    conn, q = get_queue()
    if conn is None:
        st.warning(f"Background job `{jid}`: the server queue is not reachable now.")
        return
    try:
        job = Job.fetch(jid, connection=conn)
        state = job.get_status(refresh=True)
    except Exception:
        job, state = None, "missing"
    if state == "missing" and (DATA / jid / "result.pkl").exists():
        state = "finished"
    box = st.container(border=True)
    if state in ("queued", "deferred", "scheduled"):
        pos = (job.get_position() if job else None)
        running = StartedJobRegistry(queue=q).count if q else 0
        ahead = (pos or 0) + running
        box.info(f"⏳ Job `{jid}` is in the queue" + (f" ({ahead} job(s) ahead)." if ahead else ".") +
                 " You can close the page: it is listed in 📋 My Jobs.")
    elif state == "started":
        m = job.meta or {}
        box.progress(min(1.0, float(m.get("progress") or 0.0)),
                     f"⚙️ Job `{jid}` running · {m.get('message', '')}")
        box.caption("You can close the page: the job keeps running on the server and is listed in 📋 My Jobs.")
    elif state == "finished":
        try:
            res = load(jid)
        except FileNotFoundError:
            box.error(f"The results of job `{jid}` are no longer on the server.")
            st.session_state.pop(session_key(page), None)
            return
        apply(res)
        st.session_state.pop(session_key(page), None)
        st.session_state[f"bg_loaded_{page}"] = jid
        st.rerun(scope="app")
    elif state in ("failed", "stopped", "canceled"):
        err = ""
        if job is not None and state == "failed":
            try:
                err = (job.latest_result().exc_string or "").strip().splitlines()[-1]
            except Exception:
                err = ""
        box.error(f"❌ Job `{jid}` {state}" + (f": {err}" if err else "."))
        if box.button("Dismiss", key=f"bg_dismiss_{page}"):
            st.session_state.pop(session_key(page), None)
            st.rerun(scope="app")
        return
    else:
        box.warning(f"Job `{jid}` not found (expired?).")
        st.session_state.pop(session_key(page), None)
        return
    if state in ("queued", "deferred", "scheduled", "started"):
        if box.button("⏹ Cancel this job", key=f"bg_cancel_{page}"):
            try:
                if state == "started":
                    send_stop_job_command(conn, jid)
                else:
                    job.cancel()
            except Exception as exc:  # noqa: BLE001
                box.error(f"Could not cancel: {exc}")
            st.session_state.pop(session_key(page), None)
            st.rerun(scope="app")


def _status(page, jid, apply):
    import streamlit as st

    @st.fragment(run_every=5)
    def frag():
        _panel(page, jid, apply)
    frag()


def loaded_caption(page: str) -> None:
    """A line under the results when they came from a background job."""
    import streamlit as st
    jid = st.session_state.get(f"bg_loaded_{page}")
    if jid:
        st.caption(f"Results of background job `{jid}`.")
