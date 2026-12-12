"""File-based SmithHunter jobs (The One RingMap model).

Each job is data/smithhunter/jobs/<id>/ (inputs/, results/, job.json, status.json, summary.json, logs),
processed by a detached `python -m smithhunter run-job <dir>` that survives the browser tab closing and
Streamlit restarts. Stages are run again the same way (`run-stage`) when the user changes their parameters.
SMITH_MAX_JOBS slots (flock); the other jobs wait. Libraries are uploaded, given as ENA/SRA runs or as
BAM alignments; the genome and the transcripts can come from NCBI accessions.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import asdict
from pathlib import Path

from .pipeline import CASCADE, DATA_DIR, Params

JOBS_DIR = DATA_DIR / "jobs"
APP_DIR = Path(__file__).resolve().parent.parent
MAX_JOBS = int(os.environ.get("SMITH_MAX_JOBS", 1))
THREADS = int(os.environ.get("SMITH_THREADS", min(8, os.cpu_count() or 4)))
RUN_ACC = re.compile(r"^[SED]RR\d{5,}$")
NCBI_ACC = re.compile(r"^[A-Z]{1,6}_?\d{5,9}(\.\d+)?$")
_lock = threading.Lock()


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    tmp.replace(path)


def read_status(job_id: str) -> dict | None:
    if not re.fullmatch(r"sh-[\w-]+", job_id or ""):
        return None
    p = JOBS_DIR / job_id / "status.json"
    if not p.exists():
        return None
    for _ in range(3):
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            time.sleep(0.1)
    return None


def _update(d: Path, **kw) -> None:
    with _lock:
        p = d / "status.json"
        st = json.loads(p.read_text()) if p.exists() else {}
        st.update(kw, updated=time.time())
        _write_json(p, st)


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def job_config(job_id: str) -> dict:
    p = job_dir(job_id) / "job.json"
    return json.loads(p.read_text()) if p.exists() else {}


def busy(job_id: str) -> bool:
    return (read_status(job_id) or {}).get("state") in ("queued", "running")


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)


# ---------------------------------------------------------------- inputs ---- #
def prepare_targets(d: Path, mode: str, utr_kind: str = "3utr", min_utr: int = 30, min_orf: int = 150) -> str:
    """inputs/targets.fasta from inputs/targets_source.fasta (and .bed / .gff3):
    mode utr (already UTRs) | mrna (UTR beyond the longest ORF) | bed (UTR intervals of the transcripts)
    | gff (UTR features of a genome)."""
    from . import utr_extractor as ux
    inp = Path(d) / "inputs"
    src, out = inp / "targets_source.fasta", inp / "targets.fasta"
    if not src.exists():
        return "No nuclear sequences."
    if mode == "mrna":
        s = ux.extract_utrs_from_mrna_fasta(src, out, utr_type=utr_kind, min_orf_len=int(min_orf),
                                            min_utr_len=int(min_utr))
        msg = f"{s.extracted_count} {utr_kind.upper()}s from {s.total_transcripts} transcripts (longest ORF)"
    elif mode == "bed":
        s = ux.extract_utrs_from_bed(src, inp / "targets_source.bed", out, min_utr_len=int(min_utr))
        msg = f"{s.extracted_count} UTRs from {s.total_transcripts} BED intervals"
    elif mode == "gff":
        from .genomes import organelle_ids
        drop = organelle_ids(src)
        s = ux.extract_utrs_from_gff3(src, inp / "targets_source.gff3", out, utr_type=utr_kind,
                                      min_utr_len=int(min_utr), exclude=drop)
        msg = f"{s.extracted_count} {utr_kind.upper()}s from the GFF3 annotation" + \
            (f" (organelle sequences left out: {', '.join(sorted(drop))})" if drop else "")
    else:
        shutil.copyfile(src, out)
        from .io_utils import read_fasta
        msg = f"{len(read_fasta(out))} sequences used as they are"
    if mode != "utr":
        msg += f" (mean {s.mean_utr_len:.0f} nt)"
    _write_json(inp / "targets_info.json", {"mode": mode, "utr_kind": utr_kind, "min_utr": min_utr,
                                            "min_orf": min_orf, "message": msg})
    return msg


def _fetch_inputs(d: Path, cfg: dict, log) -> None:
    """Downloads of the job: ENA runs, the mitochondrial GenBank and nuclear transcripts from NCBI."""
    from .io_utils import download_ncbi_fasta, download_ncbi_genbank, download_sra_or_ncbi_srna
    inp = d / "inputs"
    accs = cfg.get("accessions", [])
    for i, acc in enumerate(accs):
        _update(d, progress=round(0.08 * i / max(1, len(accs)), 3), message=f"Downloading {acc} (ENA)")
        ok, msg, got = download_sra_or_ncbi_srna(acc, inp / "reads", log_fn=log)
        log(msg)
        if not ok:
            raise RuntimeError(msg)
        for extra in (got or [])[1:]:          # paired runs: the small RNA read is the first file (_1)
            Path(extra).unlink(missing_ok=True)
    if cfg.get("mito_accession") and not (inp / "mito.gb").exists():
        _update(d, message=f"Downloading {cfg['mito_accession']} (NCBI)")
        ok, msg, path = download_ncbi_genbank(cfg["mito_accession"], inp / "_ncbi")
        log(msg)
        if not ok:
            raise RuntimeError(msg)
        shutil.move(str(path), inp / "mito.gb")
    if cfg.get("transcript_accessions") and not (inp / "targets_source.fasta").exists():
        parts = []
        for acc in cfg["transcript_accessions"]:
            _update(d, message=f"Downloading {acc} (NCBI)")
            ok, msg, path = download_ncbi_fasta(acc, inp / "_ncbi")
            log(msg)
            if ok:
                parts.append(Path(path).read_text())
        if parts:
            (inp / "targets_source.fasta").write_text("".join(p if p.endswith("\n") else p + "\n" for p in parts))
    shutil.rmtree(inp / "_ncbi", ignore_errors=True)
    if cfg.get("nuclear_source") or cfg.get("targets_assembly"):
        from . import genomes

        def glog(msg):
            log(msg)
            _update(d, message=msg)
        if cfg.get("nuclear_source") and not (inp / "nuclear.fasta").exists():
            fna, _ = genomes.fetch(cfg["nuclear_source"], glog)
            genomes.link(fna, inp / "nuclear.fasta")
        if cfg.get("targets_assembly") and not (inp / "targets_source.fasta").exists():
            fna, gff = genomes.fetch(cfg["targets_assembly"], glog, annotation=True)
            genomes.link(gff, inp / "targets_source.gff3")
            genomes.link(fna, inp / "targets_source.fasta")
    t = cfg.get("targets") or {}
    if (inp / "targets_source.fasta").exists() and not (inp / "targets.fasta").exists():
        log(prepare_targets(d, t.get("mode", "utr"), t.get("utr_kind", "3utr"), t.get("min_utr", 30),
                            t.get("min_orf", 150)))


def create(files: dict[str, bytes], reads: dict[str, bytes], accessions: list[str], params: Params,
           label: str = "", email: str = "", bams: dict[str, bytes] | None = None, mito_accession: str = "",
           transcript_accessions: list[str] | None = None, targets: dict | None = None,
           nuclear_source: str = "", targets_assembly: str = "") -> str:
    """files: {"mito.gb"|"mito.fasta"|"annotation.gb|.gff3"|"targets_source.fasta"|"targets_source.bed|.gff3"
    |"nuclear.fasta": bytes}; reads / bams: {file name: bytes}; accessions: ENA/SRA runs; mito_accession and
    transcript_accessions: NCBI; targets: how to turn the nuclear sequences into UTRs (see prepare_targets).
    nuclear_source (NUMT filter) and targets_assembly (genome + GFF3 for the UTRs): an NCBI assembly accession
    or a link, downloaded by the job into a shared cache (genomes too large to upload)."""
    from common.notify import valid_email
    accs = [a.strip().upper() for a in accessions if a.strip()]
    bad = [a for a in accs if not RUN_ACC.match(a)]
    if bad:
        raise ValueError(f"Not ENA/SRA run accessions (SRR/ERR/DRR…): {', '.join(bad)}")
    tacc = [a.strip() for a in (transcript_accessions or []) if a.strip()]
    for a in [mito_accession.strip()] * bool(mito_accession.strip()) + tacc:
        if not NCBI_ACC.match(a):
            raise ValueError(f"Not an NCBI nucleotide accession: {a}")
    from .genomes import ASSEMBLY_ACC, check_source
    nuclear_source, targets_assembly = nuclear_source.strip(), targets_assembly.strip().upper()
    if nuclear_source and check_source(nuclear_source):
        raise ValueError(check_source(nuclear_source))
    if targets_assembly and not ASSEMBLY_ACC.match(targets_assembly):
        raise ValueError(f"Not an NCBI assembly accession (GCF_/GCA_ + 9 digits): {targets_assembly}")
    if targets_assembly:
        targets = {**(targets or {}), "mode": "gff"}
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jid = "sh-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = JOBS_DIR / jid
    (d / "inputs" / "reads").mkdir(parents=True)
    for name, data in files.items():
        (d / "inputs" / name).write_bytes(data)
    for name, data in reads.items():
        (d / "inputs" / "reads" / _safe(name)).write_bytes(data)
    if bams:
        (d / "inputs" / "bams").mkdir()
        for name, data in bams.items():
            (d / "inputs" / "bams" / _safe(name)).write_bytes(data)
    email = email.strip() if valid_email(email or "") else ""
    _write_json(d / "job.json", {"params": asdict(params), "label": label, "email": email, "accessions": accs,
                                 "mito_accession": mito_accession.strip(), "transcript_accessions": tacc,
                                 "targets": targets or {"mode": "utr"}, "nuclear_source": nuclear_source,
                                 "targets_assembly": targets_assembly})
    _update(d, state="queued", created=time.time(), label=label, message="queued", progress=0.0,
            n_libraries=len(reads) + len(accs) + len(bams or {}), notify=bool(email))
    _spawn(d, "run-job")
    return jid


def _spawn(d: Path, cmd: str) -> None:
    logf = open(d / "worker.log", "a")
    subprocess.Popen([sys.executable, "-m", "smithhunter", cmd, str(d)], cwd=APP_DIR,
                     stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ.copy())


def can_retrim(job_id: str) -> bool:
    d = job_dir(job_id)
    cfg = job_config(job_id)
    raw = [p for p in (d / "inputs" / "reads").glob("*") if p.is_file()] if (d / "inputs" / "reads").exists() else []
    return bool(raw) or bool(cfg.get("accessions"))


def launch_stages(job_id: str, first_stage: str, overrides: dict) -> None:
    """Runs `first_stage` and the stages after it again (CASCADE) with new parameters, in the background."""
    d = job_dir(job_id)
    if busy(job_id):
        raise RuntimeError("This job is already running.")
    cfg = job_config(job_id)
    params = Params.from_dict({**cfg.get("params", {}), **overrides})
    cfg["params"] = asdict(params)
    _write_json(d / "job.json", cfg)
    _write_json(d / "rerun.json", {"stages": CASCADE[first_stage], "requested": time.time()})
    _update(d, state="queued", message=f"queued: run again from '{first_stage}'", progress=0.0)
    _spawn(d, "run-stage")


def make_zip(d: Path) -> None:
    d = Path(d)
    tmp = d / "results.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted((d / "results").rglob("*")):
            if p.is_file() and not p.name.endswith((".bam", ".bai", ".bt2", ".sam", ".fastq.gz", ".fq.gz")) \
                    and "mito_idx" not in p.name and "_preview" not in p.parts:
                zf.write(p, str(p.relative_to(d / "results")))
        for extra in ("summary.json", "pipeline.log"):
            if (d / extra).exists():
                zf.write(d / extra, extra)
    tmp.replace(d / "results.zip")


# ---------------------------------------------------------------- notices --- #
def link(job_id: str) -> str:
    base = os.getenv("ANNOT_PUBLIC_URL", "").rstrip("/")
    return f"{base}/?shjob={job_id}" if base else ""


def _mail(to: str, job_id: str, subject: str, body: str) -> None:
    from common.notify import send_email
    where = f"Follow it at: {link(job_id)}" if link(job_id) else \
        'Open MitoSuite -> "📋 My Jobs" -> "Open a job by ID".'
    send_email(to, subject, f"Hello,\n\n{body}\n\n{where}\n\nBest regards,\nMitoSuite Team\n")


def _jobs_ahead(d: Path) -> int:
    n = 0
    for o in JOBS_DIR.iterdir():
        if o.is_dir() and o.name < d.name:
            n += (read_status(o.name) or {}).get("state") in ("queued", "running")
    return n


def _acquire_slot(d: Path):
    while True:
        for i in range(MAX_JOBS):
            fh = open(JOBS_DIR / f".slot{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        _update(d, message=f"waiting for a free slot ({_jobs_ahead(d)} job(s) ahead)")
        time.sleep(5)


# ---------------------------------------------------------------- worker ---- #
def _logger(d: Path):
    fh = open(d / "pipeline.log", "a")

    def log(msg: str) -> None:
        fh.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        fh.flush()
    return log, fh


def _cleanup(d: Path) -> None:
    """Raw reads and the nuclear genome are large and not needed any more; the trimmed reads stay, so the
    mapping and the filters can be run again."""
    for p in list((d / "inputs" / "reads").glob("*")) + [d / "inputs" / "nuclear.fasta"]:
        if p.is_file():
            p.unlink(missing_ok=True)


def run_job(path: str) -> None:
    from . import pipeline
    d = Path(path)
    cfg = json.loads((d / "job.json").read_text())
    params = Params.from_dict(cfg["params"])
    params.threads = THREADS
    email, label = cfg.get("email") or "", cfg.get("label") or ""
    if email:
        _mail(email, d.name, f"⏳ MitoSuite SmithHunter - job queued (ID: {d.name})",
              f"Your small RNA job '{label}' entered the queue ({_jobs_ahead(d)} job(s) ahead).")
    slot = _acquire_slot(d)
    log, log_fh = _logger(d)

    def progress(f: float, msg: str) -> None:
        _update(d, progress=round(0.1 + 0.9 * f, 3), message=msg)
        log(f"== {msg}")

    state, message = "failed", ""
    try:
        _update(d, state="running", started=time.time(), message="starting")
        if email:
            _mail(email, d.name, f"🚀 MitoSuite SmithHunter - job started (ID: {d.name})",
                  f"Your small RNA job '{label}' has started. You can close the browser.")
        _fetch_inputs(d, cfg, log)
        summary = pipeline.run(d, params, log=log, progress=progress)
        make_zip(d)
        _cleanup(d)
        state = "done"
        message = f"{summary.get('n_smithrnas', 0)} smithRNA(s) from {summary.get('n_clusters', 0)} clusters"
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        log(traceback.format_exc())
        raise
    finally:
        _update(d, state=state, finished=time.time(), message=message, progress=1.0 if state == "done" else None)
        slot.close()
        log_fh.close()
        if email:
            if state == "done":
                _mail(email, d.name, f"🧬 MitoSuite SmithHunter - job completed (ID: {d.name})",
                      f"Your small RNA job '{label}' has finished: {message}.")
            else:
                _mail(email, d.name, f"❌ MitoSuite SmithHunter - job failed (ID: {d.name})",
                      f"Your small RNA job '{label}' stopped with an error: {message[:800]}")


def run_stage_job(path: str) -> None:
    """Stages run again from the page (rerun.json); no e-mail, the user is on the page."""
    from . import pipeline
    d = Path(path)
    cfg = json.loads((d / "job.json").read_text())
    req = json.loads((d / "rerun.json").read_text())
    params = Params.from_dict(cfg["params"])
    params.threads = THREADS
    slot = _acquire_slot(d)
    log, log_fh = _logger(d)

    def progress(f: float, msg: str) -> None:
        _update(d, progress=round(0.05 + 0.95 * f, 3), message=msg)
        log(f"== {msg}")

    state, message = "failed", ""
    try:
        _update(d, state="running", started_stage=time.time(), message="starting")
        log(f"== Running again: {', '.join(req['stages'])}")
        if req["stages"][0] == "preprocess":
            if not any(p.is_file() for p in (d / "inputs" / "reads").glob("*")):
                _fetch_inputs(d, cfg, log)          # ENA runs are downloaded again
        summary = pipeline.run_stages(d, params, req["stages"], log=log, progress=progress)
        make_zip(d)
        if req["stages"][0] == "preprocess":
            _cleanup(d)
        state = "done"
        message = f"{summary.get('n_smithrnas', 0)} smithRNA(s) from {summary.get('n_clusters', 0)} clusters"
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        log(traceback.format_exc())
        raise
    finally:
        _update(d, state=state, finished=time.time(), message=message, progress=1.0 if state == "done" else None)
        slot.close()
        log_fh.close()
