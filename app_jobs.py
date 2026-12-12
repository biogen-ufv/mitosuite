"""📋 My Jobs: every background job of this session (The One RingMap, SmithHunter, Mauve, Dfam and the background runs
of Delimitation, Diversity, Report, MitoHaplo, MitoRFLP, rRNA folding and Repeats folding), with state,
duration and a button that opens the results in their module; any job can be opened by ID."""
import time
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from common import jobs
from common.queue import get_queue

STATE_ICON = {"queued": "⏳ queued", "deferred": "⏳ queued", "scheduled": "⏳ queued", "started": "⚙️ running",
              "running": "⚙️ running", "finished": "✅ done", "done": "✅ done", "failed": "❌ failed",
              "stopped": "⏹ stopped", "canceled": "⏹ canceled"}


def _fmt(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60} min {sec % 60:02d} s" if sec >= 60 else f"{sec} s"


def _ringmap_rows(ids):
    from ringmap import jobs as rj
    rows = []
    for jid in ids:
        s = rj.read_status(jid)
        if not s:
            continue
        t0, t1 = s.get("started") or s.get("created"), s.get("finished") or time.time()
        rows.append({"kind": "ringmap", "id": jid, "tool": "The One RingMap annotation", "label": s.get("label", ""),
                     "state": STATE_ICON.get(s.get("state"), s.get("state")),
                     "progress": f"{s.get('done', 0) + s.get('failed', 0)}/{s.get('total', '?')}",
                     "submitted": datetime.fromtimestamp(s.get("created", time.time())).strftime("%Y-%m-%d %H:%M"),
                     "duration": _fmt(t1 - t0) if t0 else "", "page": "annotation"})
    return rows


def _smith_rows(ids):
    from smithhunter import jobs as sj
    rows = []
    for jid in ids:
        s = sj.read_status(jid)
        if not s:
            continue
        t0, t1 = s.get("started") or s.get("created"), s.get("finished") or time.time()
        rows.append({"kind": "smithhunter", "id": jid, "tool": "SmithHunter small RNAs", "label": s.get("label", ""),
                     "state": STATE_ICON.get(s.get("state"), s.get("state")),
                     "progress": f"{(s.get('progress') or 0):.0%}" if s.get("state") == "running" else "",
                     "submitted": datetime.fromtimestamp(s.get("created", time.time())).strftime("%Y-%m-%d %H:%M"),
                     "duration": _fmt(t1 - t0) if t0 else "", "page": "smithhunter"})
    return rows


def _rq_rows(entries, conn):
    from rq.job import Job
    rows = []
    for e in entries:
        try:
            j = Job.fetch(e["id"], connection=conn)
        except Exception:
            rows.append({**e, "state": "expired / not found", "progress": "", "submitted": "", "duration": ""})
            continue
        m = j.meta or {}
        def aware(t):
            return t.replace(tzinfo=timezone.utc) if t is not None and t.tzinfo is None else t
        t0, t1 = aware(j.started_at), aware(j.ended_at)
        dur = ((t1 or datetime.now(timezone.utc)) - t0).total_seconds() if t0 else None
        rows.append({"kind": "rq", "id": j.id, "tool": m.get("tool", e.get("tool", "")),
                     "label": m.get("label", e.get("label", "")),
                     "state": STATE_ICON.get(j.get_status(refresh=False), str(j.get_status(refresh=False))),
                     "progress": f"{m['progress']:.0%}" if m.get("progress") is not None and
                     j.get_status(refresh=False) == "started" else "", "submitted": aware(j.enqueued_at).astimezone().strftime("%Y-%m-%d %H:%M")
                     if j.enqueued_at else "",
                     "duration": _fmt(dur) if dur is not None else "", "page": m.get("page", e.get("page", ""))})
    return rows


def _open(row):
    if row["kind"] == "smithhunter":
        sm = st.session_state.setdefault("sh_my_jobs", [])
        if row["id"] not in sm:
            sm.append(row["id"])
        st.session_state["current_page"] = "smithhunter"
        st.query_params.pop("job", None)
        st.query_params["shjob"] = row["id"]
        st.rerun()
    if row["kind"] == "ringmap":
        rm = st.session_state.setdefault("rm_my_jobs", [])
        if row["id"] not in rm:
            rm.append(row["id"])
        st.session_state["current_page"] = "annotation"
        st.query_params["job"] = row["id"]
    else:
        key = jobs.RESULT_KEYS.get(row["page"])
        if key:
            st.session_state[key] = row["id"]
        st.session_state["current_page"] = row["page"] or "home"
        st.query_params.pop("job", None)
    st.rerun()


@st.fragment(run_every=10)
def _table(conn):
    rows = _ringmap_rows(list(dict.fromkeys(st.session_state.get("rm_my_jobs", []))))
    rows += _smith_rows(list(dict.fromkeys(st.session_state.get("sh_my_jobs", []))))
    rq_entries = [j for j in jobs._session() if j["kind"] == "rq"]
    if rq_entries:
        rows += _rq_rows(rq_entries, conn) if conn else [{**e, "state": "queue offline"} for e in rq_entries]
    if not rows:
        st.info("No background jobs in this session yet. Jobs you submit in The One RingMap, SmithHunter, Mauve, Dfam or 'In the background' in other modules appear here.")
        return
    df = pd.DataFrame(rows).sort_values("submitted", ascending=False)
    st.dataframe(df[["tool", "label", "state", "progress", "submitted", "duration", "id"]],
                 hide_index=True, use_container_width=True)
    c1, c2 = st.columns([3, 1])
    pick = c1.selectbox("Job", df["id"].tolist(), key="jobs_pick",
                        format_func=lambda i: next(f"{r['tool']} · {r['label']} · {r['state']} · {i[:13]}"
                                                   for r in rows if r["id"] == i))
    c2.write("")
    if c2.button("➡ Open results", key="jobs_open", use_container_width=True):
        _open(next(r for r in rows if r["id"] == pick))


def main():
    st.title("📋 My Jobs")
    st.caption("Background jobs of this browser session, refreshed every 10 s. Results stay on the server "
               "(The One RingMap/SmithHunter: 30 days; Mauve/Dfam: 24 h; other modules: 7 days). The e-mail notices link back here.")
    conn, _ = get_queue()
    pre = st.query_params.get("rqjob")
    if pre:
        jobs.remember("rq", pre)
    c1, c2 = st.columns([3, 1])
    manual = c1.text_input("Open a job by ID (The One RingMap job ID or the ID in the e-mail)", key="jobs_manual").strip()
    c2.write("")
    if c2.button("Add", key="jobs_add", use_container_width=True) and manual:
        from ringmap import jobs as rj
        from smithhunter import jobs as sj
        if sj.read_status(manual):
            st.session_state.setdefault("sh_my_jobs", []).append(manual)
        elif rj.read_status(manual):
            st.session_state.setdefault("rm_my_jobs", []).append(manual)
        else:
            jobs.remember("rq", manual)
    _table(conn)
