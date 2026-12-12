"""One job registry for every background analysis in MitoSuite.

RQ jobs (Mauve, Dfam, ...) are enqueued through `enqueue()`, which stores who/what in job.meta,
sends the "queued" e-mail, registers a failure callback (failure e-mail) and remembers the job in
the session; The One RingMap jobs keep their own runner and are read through ringmap.jobs. The "📋 My Jobs"
page (app_jobs.py) lists both kinds and opens a job in its module.
"""
from __future__ import annotations

import time
import uuid

import streamlit as st

from common import notify

# page key -> session key the module reads to show a job's results
RESULT_KEYS = {"mauve": "mauve_job_id", "dfam": "dfam_job_id",
               # pages with common.bg background runs: the page shows the job and loads its result
               **{p: f"bg_job_{p}" for p in ("delimit", "diversity", "report", "haplo", "rflp", "trna", "rrna", "repeats", "smaug")}}


def _session() -> list[dict]:
    return st.session_state.setdefault("ms_jobs", [])


def remember(kind: str, job_id: str, tool: str = "", label: str = "", page: str = "") -> None:
    if not any(j["id"] == job_id for j in _session()):
        _session().append({"kind": kind, "id": job_id, "tool": tool, "label": label, "page": page,
                           "created": time.time()})


def _failed(job, connection, type, value, traceback):            # RQ on_failure callback (worker)
    m = job.meta or {}
    if m.get("email"):
        notify.job_failed(m["email"], m.get("tool", "MitoSuite"), m.get("what", "analysis"), job.id,
                          m.get("label", ""), f"{type.__name__}: {value}")


def enqueue(q, func, *, tool: str, what: str, label: str, page: str, email: str = "",
            timeout: str = "4h", ttl: int = 24 * 3600, **kwargs):
    """Enqueues func(**kwargs, notification_job_id=..., user_email=...) with meta and notices."""
    from rq import Callback
    from rq.registry import StartedJobRegistry

    jid = str(uuid.uuid4())
    email = email.strip() if notify.valid_email(email or "") else ""
    ahead = len(q) + StartedJobRegistry(queue=q).count
    job = q.enqueue(func, **kwargs, user_email=email, notification_job_id=jid, job_id=jid,
                    job_timeout=timeout, result_ttl=ttl, failure_ttl=ttl,
                    meta={"tool": tool, "what": what, "label": label, "page": page, "email": email},
                    on_failure=Callback(_failed))
    if email:
        notify.job_queued(email, tool, what, jid, label, ahead)
    remember("rq", jid, tool, label, page)
    return job
