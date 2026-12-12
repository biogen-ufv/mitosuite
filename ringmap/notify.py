"""E-mail notices for background jobs (queued / start / end).

SMTP settings come from the environment (in Docker: the .env file next to docker-compose.yml,
never baked into the image):

  ANNOT_SMTP_USER       sender account (e.g. a Google Workspace address)
  ANNOT_SMTP_PASSWORD   app password (spaces are ignored)
  ANNOT_SMTP_HOST       default smtp.gmail.com
  ANNOT_SMTP_PORT       default 465 (SSL); 587 uses STARTTLS
  ANNOT_SMTP_FROM       default = ANNOT_SMTP_USER
  ANNOT_PUBLIC_URL      optional, e.g. http://server:8502 -> the mail links to ?job=<id>

Without user/password the notices are silently disabled. A failure to send never fails the job.
"""
from __future__ import annotations

import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from pathlib import Path

EMAIL_RE = re.compile(r"^[^@\s,;]+@[^@\s,;]+\.[A-Za-z]{2,}$")
MAX_ATTACH = 15 * 1024 * 1024        # Gmail limit is 25 MB (base64 grows ~33%)


def valid_email(addr: str) -> bool:
    return bool(EMAIL_RE.match((addr or "").strip()))


def configured() -> bool:
    return bool(os.environ.get("ANNOT_SMTP_USER") and os.environ.get("ANNOT_SMTP_PASSWORD"))


def job_link(job_id: str) -> str:
    base = os.environ.get("ANNOT_PUBLIC_URL", "").rstrip("/")
    return f"{base}/?job={job_id}" if base else ""


def send(to: str, subject: str, body: str, attachments: list | None = None,
         timeout: int = 30) -> str | None:
    """Sends the message; returns None on success or the error text (never raises).
    attachments: paths, or (path, file name shown in the e-mail) pairs."""
    if not configured():
        return "SMTP not configured (ANNOT_SMTP_USER / ANNOT_SMTP_PASSWORD)"
    if not valid_email(to):
        return f"invalid address: {to!r}"
    user = os.environ["ANNOT_SMTP_USER"]
    password = os.environ["ANNOT_SMTP_PASSWORD"].replace(" ", "")
    host = os.environ.get("ANNOT_SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("ANNOT_SMTP_PORT", "465"))
    msg = EmailMessage()
    msg["From"] = f"The One RingMap <{os.environ.get('ANNOT_SMTP_FROM', user)}>"
    msg["To"] = to.strip()
    msg["Subject"] = subject
    msg.set_content(body)
    for a in attachments or []:
        p, name = (Path(a[0]), a[1]) if isinstance(a, tuple) else (Path(a), Path(a).name)
        if p.exists() and p.stat().st_size <= MAX_ATTACH:
            ctype = "application/zip" if p.suffix == ".zip" else "text/plain"
            maintype, subtype = ctype.split("/")
            msg.add_attachment(p.read_bytes(), maintype=maintype, subtype=subtype, filename=name)
    try:
        ctx = ssl.create_default_context()
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=timeout, context=ctx) as s:
                s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=timeout) as s:
                s.starttls(context=ctx)
                s.login(user, password)
                s.send_message(msg)
    except Exception as exc:          # network, auth, refused recipient...
        return f"{type(exc).__name__}: {exc}"
    return None


# ------------------------------------------------------------- messages --- #
def job_queued(to: str, job_id: str, label: str, n_seqs: int, ahead: int, slots: int) -> str | None:
    """ahead: jobs submitted earlier that are still queued or running; slots: jobs run at once."""
    link = job_link(job_id)
    wait = ("It will start right away." if ahead < slots else
            f"There {'is' if ahead == 1 else 'are'} {ahead} job(s) ahead of it; it starts when a slot frees up.")
    body = (f"Your job on The One RingMap was received and entered the queue.\n\n"
            f"Job: {job_id}\n" + (f"Label: {label}\n" if label else "") +
            f"Sequences: {n_seqs}\n\n{wait}\n" + (f"\nFollow it at: {link}\n" if link else
            f"\nFollow it in the Jobs tab (Open job by ID: {job_id}).\n") +
            "\nYou will get an e-mail when it starts and another when it finishes.\n")
    return send(to, f"[The One RingMap] Job queued: {label or job_id}", body)


def job_started(to: str, job_id: str, label: str, n_seqs: int) -> str | None:
    link = job_link(job_id)
    body = (f"Your job on The One RingMap has started.\n\n"
            f"Job: {job_id}\n" + (f"Label: {label}\n" if label else "") +
            f"Sequences: {n_seqs}\n" + (f"\nFollow it at: {link}\n" if link else
            f"\nFollow it in the Jobs tab (Open job by ID: {job_id}).\n") +
            "\nYou will get another e-mail when it finishes.\n")
    return send(to, f"[The One RingMap] Job started: {label or job_id}", body)


def job_finished(to: str, job_id: str, label: str, state: str, message: str, job_dir: Path,
                 summary_rows: list[dict] | None = None) -> str | None:
    link = job_link(job_id)
    lines = []
    for r in summary_rows or []:
        if r.get("status") == "ok":
            lines.append(f"  {r['ID']}: PCG {r.get('PCGs', '?')}, rRNA {r.get('rRNAs', '?')}, "
                         f"tRNA {r.get('tRNAs', '?')}, missing: {r.get('missing', '-')}, "
                         f"{r.get('n_issues', 0)} item(s) to review")
        else:
            lines.append(f"  {r['ID']}: ERROR {str(r.get('error', ''))[:200]}")
    zp = job_dir / "results.zip"
    attach = [job_dir / "qc_summary.tsv"]
    if zp.exists() and zp.stat().st_size <= MAX_ATTACH:
        from .export import job_file_name      # late import: export needs Biopython
        zname = job_file_name(job_dir, "results.zip")
        attach.append((zp, zname))
        files = f"The results ({zname}) and the QC summary are attached."
    else:
        files = "The results are too large to attach: download them from the Jobs tab."
    ok = state == "done"
    body = (f"Your job on The One RingMap {'has finished' if ok else 'FAILED'}.\n\n"
            f"Job: {job_id}\n" + (f"Label: {label}\n" if label else "") +
            f"Result: {message[:1500]}\n" + ("\n" + "\n".join(lines) + "\n" if lines else "") +
            (f"\n{files}\n" if ok else "") +
            (f"\nOpen it at: {link}\n" if link else f"\nJobs tab -> Open job by ID: {job_id}\n"))
    return send(to, f"[The One RingMap] Job {'finished' if ok else 'failed'}: {label or job_id}", body,
                attach if ok else None)
