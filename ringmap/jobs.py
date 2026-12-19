"""File-based background jobs.

Each job is a directory under data/jobs/<id>/ processed by a *detached* process
(`python -m ringmap run-job <dir>`). It survives the browser tab closing and
Streamlit restarts. Concurrency is capped by ANNOT_MAX_JOBS slots (flock); extra
jobs wait in the queue. No Redis needed.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
from Bio import SeqIO

from . import export, maps, notify
from .cache import DATA_DIR, cached_annotate
from .pipeline import Params

JOBS_DIR = DATA_DIR / "jobs"
APP_DIR = Path(__file__).resolve().parent.parent
MAX_JOBS = int(os.environ.get("ANNOT_MAX_JOBS", 2))
MAX_THREADS = int(os.environ.get("ANNOT_THREADS", os.cpu_count() or 4))
VALID = set("ACGTNRYSWKMBDHV")


# ------------------------------------------------------------- input ------ #
def parse_fasta(text: str) -> tuple[list[tuple[str, str, str]], list[str]]:
    """-> ([(unique_id, description, seq)], warnings)"""
    recs, warns, used = [], [], set()
    for rec in SeqIO.parse(io.StringIO(text), "fasta"):
        seq = re.sub(r"\s", "", str(rec.seq)).upper()
        if not seq:
            warns.append(f"`{rec.id}`: empty sequence (skipped).")
            continue
        bad = set(seq) - VALID
        if bad:
            warns.append(f"`{rec.id}`: invalid characters {sorted(bad)} (skipped).")
            continue
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", rec.id)[:40] or "seq"
        uid, k = base, 1
        while uid in used:
            k += 1
            uid = f"{base}_{k}"
        if uid != base:
            warns.append(f"`{rec.id}`: duplicated ID, renamed to `{uid}`.")
        used.add(uid)
        if len(seq) < 5000:
            warns.append(f"`{rec.id}`: {len(seq)} bp. Too short for a complete mitogenome, so genes may be missing.")
        nf = seq.count("N") / len(seq)
        if nf > 0.05:
            warns.append(f"`{rec.id}`: {nf:.1%} Ns. Annotation in gap regions will be unreliable.")
        recs.append((uid, rec.description, seq))
    return recs, warns


_ORG_TAG = re.compile(r"\[organism=([^\]]+)\]", re.I)
_GENUS = re.compile(r"^[A-Z][a-z]+$")
_EPITHET = re.compile(r"^(?:[a-z][a-z-]+|sp\.|cf\.|aff\.|spp\.)$")
_NOT_EPITHET = {"mitochondrion", "mitochondrial", "complete", "partial", "genome", "isolate", "voucher",
                "strain", "chromosome", "sequence", "gene", "genes", "cytochrome", "haplotype", "clone",
                "mito", "mt", "mtdna", "mitogenome", "specimen", "culture", "unverified", "contig", "scaffold",
                "for", "from", "and", "with"}


def organism_from_header(description: str) -> str | None:
    """Species name written in a FASTA header, or None.

    '[organism=Homo sapiens]' wins; otherwise the first 'Genus species' pair of words after the ID
    ('NC_012920.1 Homo sapiens mitochondrion, complete genome' -> 'Homo sapiens'), keeping a
    subspecies ('Bos taurus indicus') and the name after 'sp.' / 'cf.' / 'aff.'; also IDs written
    with underscores ('Homo_sapiens_mt' -> 'Homo sapiens')."""
    m = _ORG_TAG.search(description or "")
    if m and m.group(1).strip():
        return m.group(1).strip()

    def scan(tokens):
        for i in range(len(tokens) - 1):
            g, e = tokens[i], tokens[i + 1].rstrip(",;")
            if _GENUS.match(g) and _EPITHET.match(e) and e not in _NOT_EPITHET:
                name = [g, e]
                nxt = tokens[i + 2].rstrip(",;") if i + 2 < len(tokens) else ""
                if e in ("sp.", "cf.", "aff.", "spp.") and nxt and nxt.lower() not in _NOT_EPITHET:
                    name.append(nxt)
                elif re.match(r"^[a-z]{3,}$", nxt) and nxt not in _NOT_EPITHET:
                    name.append(nxt)
                return " ".join(name)
        return None

    tokens = (description or "").split()
    return scan(tokens) or scan(" ".join(t.replace("_", " ") for t in tokens[:1]).split())


# ------------------------------------------------------------- status ----- #
_lock = threading.Lock()


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")


def valid_id(job_id: str) -> bool:
    """A plain folder name of JOBS_DIR: IDs come from links and text boxes."""
    return bool(_JOB_ID.fullmatch(job_id or ""))


def read_status(job_id: str) -> dict | None:
    if not valid_id(job_id):
        return None
    p = JOBS_DIR / job_id / "status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        time.sleep(0.1)
        return json.loads(p.read_text())


def _update(d: Path, **kw) -> None:
    with _lock:
        p = d / "status.json"
        st = json.loads(p.read_text()) if p.exists() else {}
        st.update(kw, updated=time.time())
        _write_json(p, st)


def list_jobs(limit: int = 50) -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    out = []
    for d in sorted(JOBS_DIR.iterdir(), reverse=True)[:limit]:
        s = read_status(d.name) if d.is_dir() else None
        if s:
            out.append({"id": d.name, **s})
    return out


def map_style(job_dir: Path) -> str:
    """Style of the circular map saved with a job."""
    try:
        return maps.valid(json.loads((Path(job_dir) / "job.json").read_text()).get("map_style"))
    except (OSError, ValueError):
        return maps.STANDARD


# ------------------------------------------------------------- submit ----- #
DEDUPE_SECONDS = int(os.environ.get("ANNOT_DEDUPE_SECONDS", 600))


def _clean_overrides(overrides: dict[str, str] | None, valid_ids: set[str] | None = None) -> dict[str, str]:
    """Normalize per-sequence organism overrides (collapse whitespace, drop empty/unknown IDs)."""
    if not overrides:
        return {}
    out: dict[str, str] = {}
    for k, v in overrides.items():
        uid = str(k)
        if valid_ids is not None and uid not in valid_ids:
            continue
        name = " ".join(str(v or "").split())
        if name:
            out[uid] = name
    return out


def _fingerprint(recs: list, params: Params, email: str, organism_from_headers: bool = False,
                 organism_overrides: dict[str, str] | None = None, map_style: str = maps.STANDARD) -> str:
    h = hashlib.sha256()
    for u, desc, s in recs:
        h.update((f"{u}\t{desc}\t{s}\n" if organism_from_headers else f"{u}\t{s}\n").encode())
    h.update(json.dumps(asdict(params), sort_keys=True, default=str).encode())
    if organism_overrides:
        h.update(json.dumps(organism_overrides, sort_keys=True).encode())
    if map_style != maps.STANDARD:
        h.update(f"map:{map_style}".encode())
    h.update(email.lower().encode())
    return h.hexdigest()


def _recent_duplicate(fp: str) -> str | None:
    """A job with the same sequences, parameters and e-mail created in the last
    DEDUPE_SECONDS that has not failed (a repeated click must not run it twice)."""
    now = time.time()
    for o in sorted(JOBS_DIR.iterdir(), reverse=True):
        if not o.is_dir():
            continue
        st = read_status(o.name) or {}
        if now - st.get("created", 0) > DEDUPE_SECONDS:
            continue
        try:
            same = json.loads((o / "job.json").read_text()).get("fingerprint") == fp
        except (OSError, ValueError):
            continue
        if same and st.get("state") != "failed":
            return o.name
    return None


def submit_once(fasta_text: str, params: Params, label: str = "", email: str = "",
                organism_from_headers: bool = True,
                organism_overrides: dict[str, str] | None = None,
                map_style: str = maps.STANDARD) -> tuple[str, bool]:
    """Like submit(), but an identical job submitted in the last DEDUPE_SECONDS is reused.
    map_style: the circular map saved with the job (maps.LABELS).
    Returns (job id, created now?)."""
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    recs, _ = parse_fasta(fasta_text)
    email = email.strip() if notify.valid_email(email) else ""
    overrides = _clean_overrides(organism_overrides, {u for u, _, _ in recs})
    map_style = maps.valid(map_style)
    fp = _fingerprint(recs, params, email, organism_from_headers, overrides, map_style)
    with open(JOBS_DIR / ".submit.lock", "w") as lock:      # two clicks at the same moment
        fcntl.flock(lock, fcntl.LOCK_EX)
        dup = _recent_duplicate(fp)
        if dup:
            return dup, False
        return _create(recs, params, label, email, fp, organism_from_headers, overrides, map_style), True


def submit(fasta_text: str, params: Params, label: str = "", email: str = "") -> str:
    """email: optional address that receives a notice when the job is queued, starts and ends.
    It is kept only in job.json (not in status.json, which the job list shows)."""
    return submit_once(fasta_text, params, label, email)[0]


def _create(recs: list, params: Params, label: str, email: str, fp: str,
            organism_from_headers: bool = True,
            organism_overrides: dict[str, str] | None = None, map_style: str = maps.STANDARD) -> str:
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = JOBS_DIR / jid
    d.mkdir()
    (d / "input.fasta").write_text("".join(f">{u} {desc}\n{s}\n" for u, desc, s in recs))
    meta = {"params": asdict(params), "label": label, "email": email, "fingerprint": fp,
            "organism_from_headers": organism_from_headers, "map_style": map_style}
    if organism_overrides:
        meta["organism_overrides"] = organism_overrides
    _write_json(d / "job.json", meta)
    _update(d, state="queued", total=len(recs), done=0, failed=0, created=time.time(),
            label=label, message="queued", notify=bool(email))
    logf = open(d / "worker.log", "w")
    subprocess.Popen([sys.executable, "-m", "ringmap", "run-job", str(d)], cwd=APP_DIR,
                     stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, env=os.environ.copy())
    return jid


def _jobs_ahead(d: Path) -> int:
    """Jobs created before this one that are still queued or running."""
    n = 0
    for o in JOBS_DIR.iterdir():
        if o.is_dir() and o.name < d.name:
            s = read_status(o.name) or {}
            n += s.get("state") in ("queued", "running")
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
        _update(d, message="waiting for a free slot")
        time.sleep(3)


# ------------------------------------------------------------- worker ----- #
def write_outputs(ann, out: Path, map_style: str = maps.STANDARD) -> None:
    out.mkdir(parents=True, exist_ok=True)
    sid = ann.seq_id.split()[0]
    (out / f"{sid}.gbk").write_text(export.to_genbank(ann))
    (out / f"{sid}.gff3").write_text(export.to_gff3(ann))
    (out / f"{sid}.tbl").write_text(export.to_tbl(ann))
    (out / f"{sid}.fasta").write_text(export.to_fasta_genome(ann))
    (out / f"{sid}_cds.fna").write_text(export.to_fasta_cds(ann))
    (out / f"{sid}_proteins.faa").write_text(export.to_fasta_cds(ann, proteins=True))
    (out / f"{sid}_rrna.fna").write_text(export.to_fasta_rna(ann, "rRNA"))
    (out / f"{sid}_trna.fna").write_text(export.to_fasta_rna(ann, "tRNA"))
    rows = pd.DataFrame(export.feature_rows(ann), columns=export.FEATURE_COLUMNS)
    rows.to_csv(out / f"{sid}_features.tsv", sep="\t", index=False)
    rows.to_excel(out / f"{sid}_features.xlsx", index=False, sheet_name="features")
    (out / f"{sid}.json").write_text(ann.to_json())
    try:
        maps.save(ann, map_style, out / f"{sid}_map.png", out / f"{sid}_map.svg")
    except Exception as exc:                     # the map is a bonus: never fail the annotation
        (out / f"{sid}_map.error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
    val = export.table2asn_validate(ann, out / "table2asn")
    if val is not None:
        (out / f"{sid}_table2asn.val.txt").write_text(val)


def _notify(d: Path, what: str, fn, *args) -> None:
    """Sends a notice; the outcome goes to worker.log and status.json, never fails the job."""
    err = fn(*args)
    print(f"e-mail ({what}): {'sent' if err is None else 'NOT sent: ' + err}", flush=True)
    _update(d, **{f"email_{what}": "sent" if err is None else "error"})


def run_job(job_dir: str) -> None:
    d = Path(job_dir)
    cfg = json.loads((d / "job.json").read_text())
    params = Params(**{k: v for k, v in cfg["params"].items() if k in Params.__dataclass_fields__})
    email, label = cfg.get("email") or "", cfg.get("label") or ""
    if email:
        n_in = sum(1 for line in open(d / "input.fasta") if line.startswith(">"))
        _notify(d, "queued", notify.job_queued, email, d.name, label, n_in,
                _jobs_ahead(d), MAX_JOBS)
    slot = _acquire_slot(d)
    summary: list[dict] = []
    try:
        recs = [(r.id, r.description, str(r.seq)) for r in SeqIO.parse(str(d / "input.fasta"), "fasta")]
        # species of each sequence: manual edit > FASTA header > form's organism
        from_hdr = cfg.get("organism_from_headers", False)
        overrides = _clean_overrides(cfg.get("organism_overrides"))
        organism = {uid: overrides.get(uid)
                    or (organism_from_header(desc[len(uid):]) if from_hdr else None)
                    or params.organism
                    for uid, desc, _ in recs}
        workers = max(1, min(len(recs), MAX_THREADS // 4))
        params.threads = max(1, MAX_THREADS // workers)
        _update(d, state="running", started=time.time(), message=f"{workers} sequence(s) in parallel")
        if email:
            _notify(d, "started", notify.job_started, email, d.name, label, len(recs))
        res_dir = d / "results"
        issues, records = {}, {}

        def one(uid, seq):
            ann, cached = cached_annotate(uid, seq, replace(params, organism=organism[uid]))
            write_outputs(ann, res_dir / uid, maps.valid(cfg.get("map_style")))
            return ann, cached

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, uid, seq): uid for uid, _, seq in recs}
            for fut in as_completed(futs):
                uid = futs[fut]
                st = read_status(d.name) or {}
                try:
                    ann, cached = fut.result()
                    row = {"ID": uid, "status": "ok", "cache": cached,
                           **{k: v for k, v in ann.qc.items() if k not in ("issues", "closest_refs")},
                           "n_issues": len(ann.qc.get("issues", [])),
                           "time_s": ann.timings.get("total"), "rotation": ann.log[-1] if ann.log else ""}
                    issues[uid] = ann.qc.get("issues", [])
                    records[uid] = "ok"
                    _update(d, done=st.get("done", 0) + 1)
                except Exception as exc:
                    row = {"ID": uid, "status": "error", "error": str(exc)[:500]}
                    (res_dir / uid).mkdir(parents=True, exist_ok=True)
                    (res_dir / uid / "error.txt").write_text(traceback.format_exc())
                    records[uid] = "error"
                    _update(d, failed=st.get("failed", 0) + 1)
                summary.append(row)

        order = {u: i for i, (u, _, _) in enumerate(recs)}
        summary.sort(key=lambda r: order[r["ID"]])
        pd.DataFrame(summary).to_csv(d / "qc_summary.tsv", sep="\t", index=False)
        _write_json(d / "qc_issues.json", issues)
        ok = [u for u, _, _ in recs if records.get(u) == "ok"]
        for ext, name in ((".gbk", "all_annotations.gbk"), (".gff3", "all_annotations.gff3"),
                          (".tbl", "all_annotations.tbl"), ("_proteins.faa", "all_proteins.faa"),
                          ("_cds.fna", "all_cds.fna"), ("_rrna.fna", "all_rrna.fna"),
                          ("_trna.fna", "all_trna.fna")):
            with open(d / name, "w") as fh:
                for u in ok:
                    p = res_dir / u / f"{u}{ext}"
                    if p.exists():
                        txt = p.read_text()
                        fh.write(txt if ext != ".gff3" or u == ok[0] else
                                 "\n".join(l for l in txt.splitlines() if not l.startswith("##gff-version")) + "\n")
        tabs = [pd.read_csv(res_dir / u / f"{u}_features.tsv", sep="\t") for u in ok
                if (res_dir / u / f"{u}_features.tsv").exists()]
        if tabs:
            allf = pd.concat(tabs, ignore_index=True)
            allf.to_csv(d / "all_features.tsv", sep="\t", index=False)
            with pd.ExcelWriter(d / "all_features.xlsx") as xw:
                allf.to_excel(xw, sheet_name="features", index=False)
                pd.DataFrame(summary).to_excel(xw, sheet_name="QC", index=False)
        with zipfile.ZipFile(d / "results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.name not in ("results.zip", "status.json", "job.json") \
                        and ".tmp" not in p.name:
                    # all_* files are named after the species the user gave (Homo_sapiens.gbk...)
                    arc = export.job_file_name(d, p.name) if p.parent == d and p.name.startswith("all_") \
                        and export.job_species(d) else str(p.relative_to(d))
                    zf.write(p, arc)
        state, message = ("done" if ok else "failed"), f"{len(ok)}/{len(recs)} annotated"
        _update(d, state=state, finished=time.time(), message=message)
    except Exception:
        state, message = "failed", traceback.format_exc()[-3000:]
        _update(d, state=state, finished=time.time(), message=message)
        raise
    finally:
        slot.close()
        if email:
            _notify(d, "finished", notify.job_finished, email, d.name, label, state,
                    message if state == "done" else message.strip().splitlines()[-1], d, summary)
