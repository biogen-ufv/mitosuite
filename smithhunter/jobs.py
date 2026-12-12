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
JOB_ID = re.compile(r"sh-[A-Za-z0-9-]{1,64}")
# the only input files a job may be created with (see create)
INPUT_NAMES = {"mito.gb", "mito.fasta", "annotation.gb", "annotation.gff3", "targets_source.fasta",
               "targets_source.bed", "targets_source.gff3", "nuclear.fasta"}
_lock = threading.Lock()


def valid_id(job_id: str) -> bool:
    return bool(JOB_ID.fullmatch(job_id or ""))


def clean_label(label: str, limit: int = 120) -> str:
    """Job name without control characters (it goes to e-mail subjects and file listings)."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", str(label or "")).strip()[:limit]


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    tmp.replace(path)


def read_status(job_id: str) -> dict | None:
    if not valid_id(job_id):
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
    if not valid_id(job_id):
        raise ValueError(f"Not a SmithHunter job ID: {job_id!r}")
    return JOBS_DIR / job_id


def job_config(job_id: str) -> dict:
    p = job_dir(job_id) / "job.json"
    return json.loads(p.read_text()) if p.exists() else {}


def busy(job_id: str) -> bool:
    """Queued or running. A job whose worker died (container restart, out of memory) holds no lock and stops
    updating its status: after 2 minutes it is marked failed, so its stages can be run again."""
    st = read_status(job_id) or {}
    if st.get("state") not in ("queued", "running"):
        return False
    d = job_dir(job_id)
    if _running(d) or time.time() - float(st.get("updated") or 0) < 120:
        return True
    _update(d, state="failed", message="the worker stopped (server restart?); run the stages again",
            finished=time.time())
    return False


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)


def _save(data, path: Path) -> None:
    """Writes bytes, or streams a file-like object (a Streamlit upload) to disk without another copy in memory."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        path.write_bytes(data)
        return
    if hasattr(data, "seek"):
        data.seek(0)
    with open(path, "wb") as fh:
        shutil.copyfileobj(data, fh, 8 << 20)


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


def _check_paired_run(d: Path, acc: str, files: list[Path], log) -> None:
    """Paired ENA runs: the first file is used as the small RNA library. The read lengths of every file are
    logged, and a warning goes to the job when the first file does not look like small RNA (median > 50 nt,
    or longer reads than another file of the run)."""
    from .pipeline import update_summary
    from .preprocessing import inspect_fastq_lengths
    med = {}
    for f in files:
        try:
            med[f.name] = inspect_fastq_lengths(f, max_reads=20_000).median_len
        except Exception as exc:                  # a damaged mate does not stop the job
            log(f"Could not read {f.name}: {exc}")
    log(f"{acc}: paired run, {len(files)} files; median read lengths: "
        + ", ".join(f"{k} {v:.0f} nt" for k, v in med.items()) + f"; {files[0].name} is used")
    first = med.get(files[0].name)
    if first is not None and (first > 50 or any(v < first - 5 for v in med.values())):
        msg = (f"{acc} is a paired run and its first file ({files[0].name}, median {first:.0f} nt) may not be the "
               "small RNA read; check the run at ENA or upload the right FASTQ.")
        log("WARNING: " + msg)
        update_summary(d, lambda s: s["warnings"].append(msg) if msg not in s["warnings"] else None)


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
        if len(got or []) > 1:
            _check_paired_run(d, acc, [Path(x) for x in got], log)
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


def create(files: dict[str, bytes], reads: dict, accessions: list[str], params: Params,
           label: str = "", email: str = "", bams: dict | None = None, mito_accession: str = "",
           transcript_accessions: list[str] | None = None, targets: dict | None = None,
           nuclear_source: str = "", targets_assembly: str = "") -> str:
    """files: {"mito.gb"|"mito.fasta"|"annotation.gb|.gff3"|"targets_source.fasta"|"targets_source.bed|.gff3"
    |"nuclear.fasta": bytes}; reads / bams: {file name: bytes or a file-like object, streamed to disk}; accessions: ENA/SRA runs; mito_accession and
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
    bad = sorted(set(files) - INPUT_NAMES)
    if bad:
        raise ValueError(f"Unexpected input file name(s): {', '.join(bad)}")
    label = clean_label(label)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    jid = "sh-" + time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = JOBS_DIR / jid
    (d / "inputs" / "reads").mkdir(parents=True)
    for name, data in files.items():
        (d / "inputs" / name).write_bytes(data)
    for name, data in reads.items():
        _save(data, d / "inputs" / "reads" / _safe(name))
    if bams:
        (d / "inputs" / "bams").mkdir()
        for name, data in bams.items():
            _save(data, d / "inputs" / "bams" / _safe(name))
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
    if first_stage not in CASCADE:
        raise ValueError(f"Unknown stage: {first_stage}")
    if busy(job_id) or _running(d):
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
            if p.is_file() and not p.is_symlink() and not p.name.endswith((".bam", ".bai", ".bt2", ".sam", ".fastq.gz", ".fq.gz")) \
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


def _job_lock(d: Path):
    """Exclusive lock of one job folder, held while it runs: a second run of the same job (double click,
    a run-stage while run-job still works) stops at once instead of writing the same files."""
    fh = open(d / ".run.lock", "w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    return fh


def _running(d: Path) -> bool:
    fh = _job_lock(d)
    if fh is None:
        return True
    fh.close()
    return False


def _typical_duration(last: int = 20) -> float | None:
    """Median run time (s) of the last finished jobs, None before there are any."""
    runs = []
    for o in JOBS_DIR.iterdir() if JOBS_DIR.is_dir() else []:
        st = read_status(o.name) if o.is_dir() else None
        if st and st.get("state") == "done" and st.get("started") and st.get("finished"):
            runs.append((st["finished"], st["finished"] - st["started"]))
    runs = [t for _, t in sorted(runs)[-last:] if t > 0]
    return sorted(runs)[len(runs) // 2] if runs else None


def queue_message(ahead: int, typical: float | None) -> str:
    """'waiting for a free slot: N job(s) ahead (about M min)'."""
    msg = f"waiting for a free slot: {ahead} job(s) ahead"
    if typical and ahead:
        rounds = -(-ahead // max(1, MAX_JOBS))              # ceil: jobs ahead run MAX_JOBS at a time
        msg += f" (about {max(1, round(rounds * typical / 60))} min)"
    return msg


def _acquire_slot(d: Path):
    typical, checked = None, 0.0
    while True:
        for i in range(MAX_JOBS):
            fh = open(JOBS_DIR / f".slot{i}.lock", "w")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fh
            except BlockingIOError:
                fh.close()
        if time.time() - checked > 60:
            typical, checked = _typical_duration(), time.time()
        _update(d, message=queue_message(_jobs_ahead(d), typical))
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


FAILED_KEEP_DAYS = float(os.environ.get("SMITH_FAILED_KEEP_DAYS", 3))


def cleanup_failed_inputs(days: float = FAILED_KEEP_DAYS) -> int:
    """Failed jobs keep their large inputs (raw reads, uploaded BAMs, the nuclear genome link) for `days` days,
    long enough to fix a parameter and run them again; then those inputs go (the job itself stays until the
    usual retention, with its log and results so far). Returns how many jobs were cleaned."""
    if days <= 0 or not JOBS_DIR.is_dir():
        return 0
    now, n = time.time(), 0
    for d in JOBS_DIR.iterdir():
        st = read_status(d.name) if d.is_dir() else None
        if not st or st.get("state") != "failed" or st.get("inputs_removed"):
            continue
        if now - float(st.get("finished") or st.get("updated") or now) < days * 86400:
            continue
        lock = _job_lock(d)
        if lock is None:                                    # running again right now
            continue
        try:
            inp = d / "inputs"
            for p in [*(inp / "reads").glob("*"), *(inp / "bams").glob("*"), inp / "nuclear.fasta"]:
                if p.is_file() or p.is_symlink():
                    p.unlink(missing_ok=True)
            _update(d, inputs_removed=time.time())
            n += 1
        finally:
            lock.close()
    return n


def run_job(path: str) -> None:
    from . import pipeline
    d = Path(path)
    cfg = json.loads((d / "job.json").read_text())
    params = Params.from_dict(cfg["params"])
    params.threads = THREADS
    email, label = cfg.get("email") or "", clean_label(cfg.get("label") or "")
    run_lock = _job_lock(d)
    if run_lock is None:
        return                                    # another process already runs this job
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
        run_lock.close()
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
    if any(st not in pipeline.STAGE_FUNCS and st not in ("primers", "report") for st in req.get("stages", [])):
        raise ValueError(f"Unknown stage in rerun.json: {req.get('stages')}")
    run_lock = _job_lock(d)
    if run_lock is None:
        return                                    # another process already runs this job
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
        run_lock.close()
        log_fh.close()
