"""E-mail notices for background jobs (shared by the RQ-based modules: Mauve, Dfam).

SMTP settings come from the environment (.env): SMTP_SERVER, SMTP_PORT (587 = STARTTLS,
465 = SSL), SMTP_USER, SMTP_PASSWORD, SMTP_SENDER. Without server/user the notices are skipped.
A failure to send is logged and never fails the job.
"""
from __future__ import annotations

import os
import re
import smtplib
from datetime import datetime
from email.message import EmailMessage

_EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+$")


def _log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def smtp_config() -> dict:
    user = os.getenv("SMTP_USER", "")
    return {
        "server": os.getenv("SMTP_SERVER", ""),
        "port": int(os.getenv("SMTP_PORT", "587")),
        "user": user,
        "password": os.getenv("SMTP_PASSWORD", "").replace(" ", ""),
        "sender": os.getenv("SMTP_SENDER", user),
    }


def valid_email(addr: str) -> bool:
    """One plain address (no lists), so the form cannot be used to mail many people."""
    return bool(_EMAIL_RE.match((addr or "").strip()))


def send_email(to_email: str, subject: str, body: str) -> bool:
    cfg = smtp_config()
    to_email = (to_email or "").strip()
    if not cfg["server"] or not cfg["user"]:
        _log("SMTP credentials not set: e-mail skipped.")
        return False
    if not valid_email(to_email):
        _log(f"Invalid recipient {to_email!r}: e-mail skipped.")
        return False
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = cfg["sender"], to_email, subject
    msg.set_content(body)
    try:
        if cfg["port"] == 465:
            with smtplib.SMTP_SSL(cfg["server"], cfg["port"], timeout=30) as s:
                s.login(cfg["user"], cfg["password"])
                s.send_message(msg)
        else:
            with smtplib.SMTP(cfg["server"], cfg["port"], timeout=30) as s:
                s.starttls()
                s.login(cfg["user"], cfg["password"])
                s.send_message(msg)
        _log(f"E-mail '{subject}' sent to {to_email}.")
        return True
    except Exception as exc:  # never fail the job because of the mail
        _log(f"Failed to send e-mail to {to_email}: {exc}")
        return False


def _cap(text: str) -> str:
    """First letter up, the rest as written (rRNA, PCR-RFLP, RNAfold stay as they are)."""
    return text[:1].upper() + text[1:]


def format_duration(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60} min {seconds % 60}s" if seconds >= 60 else f"{seconds}s"


def job_link(job_id: str) -> str:
    base = os.getenv("ANNOT_PUBLIC_URL", "").rstrip("/")
    return f"{base}/?rqjob={job_id}" if base else ""


def _where(job_id: str) -> str:
    link = job_link(job_id)
    return (f"Follow it at: {link}" if link else
            f'Open MitoSuite -> "📋 My Jobs" -> "Open a job by ID" and enter {job_id}.')


def job_queued(to_email: str, tool: str, what: str, job_id: str, dataset_name: str, ahead: int) -> None:
    wait = ("It will start right away." if ahead <= 0 else
            f"{ahead} job(s) ahead of it in the queue; it starts when the worker is free.")
    send_email(to_email, f"⏳ {tool} - {_cap(what)} job queued (ID: {job_id})", f"""Hello,

Your {what} job for '{dataset_name}' was received and entered the queue.

- Job ID: {job_id}
- {wait}

{_where(job_id)}

You will get an e-mail when it starts and another when it finishes.

Best regards,
MitoSuite Team
""")


def job_started(to_email: str, tool: str, what: str, job_id: str, dataset_name: str) -> None:
    """`tool` e.g. "MitoSuite Mauve"; `what` e.g. "alignment"."""
    send_email(to_email, f"🚀 {tool} - {_cap(what)} job started (ID: {job_id})", f"""Hello,

Your {what} job for '{dataset_name}' has started.

- Job ID: {job_id}
- Server time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

You can close your browser: the job keeps running on the server.
{_where(job_id)}

You will get another e-mail when the job finishes.

Best regards,
MitoSuite Team
""")


def job_finished(to_email: str, tool: str, what: str, job_id: str, dataset_name: str,
                 duration: str, retention_hours: int = 24) -> None:
    send_email(to_email, f"🧬 {tool} - {_cap(what)} job completed (ID: {job_id})", f"""Hello,

Your {what} job for '{dataset_name}' has finished.

- Job ID: {job_id}
- Total execution time: {duration}
- Data retention: the results stay available for {retention_hours} hours.

{_where(job_id)}

Best regards,
MitoSuite Team
""")


def job_failed(to_email: str, tool: str, what: str, job_id: str, dataset_name: str, error: str) -> None:
    send_email(to_email, f"❌ {tool} - {_cap(what)} job failed (ID: {job_id})", f"""Hello,

Your {what} job for '{dataset_name}' stopped with an error.

- Job ID: {job_id}
- Error: {error[:800]}

Check the input files and try again; if the problem persists, reply to this message.

Best regards,
MitoSuite Team
""")
