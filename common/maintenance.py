"""Housekeeping run from the app at most once an hour: old The One RingMap and SmithHunter jobs (ANNOT_JOB_RETENTION_DAYS,
default 30 days after they finish), SmithHunter's cached nuclear genomes and indexes unused as long,
the raw reads of failed SmithHunter jobs (SMITH_FAILED_KEEP_DAYS, default 3), smAUG's NCBI BLAST cache entries (SMAUG_BLAST_CACHE_DAYS, default 90) and MitoPhylo hand-off files (24 h).
Session temp dirs are pruned by common.files; RQ results expire in Redis by themselves."""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

STAMP = Path(os.getenv("ANNOT_DATA_DIR", "/app/data/ringmap")) / ".last_cleanup"


def run(force: bool = False) -> dict:
    now = time.time()
    try:
        if not force and STAMP.exists() and now - STAMP.stat().st_mtime < 3600:
            return {}
        STAMP.parent.mkdir(parents=True, exist_ok=True)
        STAMP.touch()
    except OSError:
        return {}
    removed = {"ringmap_jobs": 0, "handoff": 0}
    days = float(os.getenv("ANNOT_JOB_RETENTION_DAYS", "30"))
    jobs_dir = STAMP.parent / "jobs"
    if days > 0 and jobs_dir.is_dir():
        for d in jobs_dir.iterdir():
            st = d / "status.json"
            try:
                s = json.loads(st.read_text()) if st.exists() else {}
                end = s.get("finished") or (st.stat().st_mtime if st.exists() else d.stat().st_mtime)
                if s.get("state") in ("queued", "running"):
                    continue
                if now - end > days * 86400:
                    shutil.rmtree(d, ignore_errors=True)
                    removed["ringmap_jobs"] += 1
            except (OSError, ValueError):
                continue
    sh_dir = Path(os.getenv("SMITH_DATA_DIR", "/app/data/smithhunter")) / "jobs"
    removed["smithhunter_jobs"] = 0
    if days > 0 and sh_dir.is_dir():
        for d in sh_dir.iterdir():
            st = d / "status.json"
            try:
                s = json.loads(st.read_text()) if st.exists() else {}
                end = s.get("finished") or (st.stat().st_mtime if st.exists() else d.stat().st_mtime)
                if d.is_dir() and s.get("state") not in ("queued", "running") and now - end > days * 86400:
                    shutil.rmtree(d, ignore_errors=True)
                    removed["smithhunter_jobs"] += 1
            except (OSError, ValueError):
                continue
    try:                                         # large inputs of failed SmithHunter jobs (SMITH_FAILED_KEEP_DAYS)
        from smithhunter import jobs as sh_jobs
        removed["smithhunter_failed_inputs"] = sh_jobs.cleanup_failed_inputs()
    except Exception:
        pass
    try:                                         # SmithHunter's cached nuclear genomes and their indexes
        from smithhunter import genomes
        removed["smithhunter_genomes"] = genomes.cleanup(days)
    except Exception:
        pass
    try:                                         # smAUG's NCBI BLAST result cache
        from smaug.blast import cleanup_cache
        cache = Path(os.getenv("SMAUG_DATA_DIR", "/app/data/smaug")) / "blast_cache"
        removed["smaug_blast_cache"] = cleanup_cache(cache, float(os.getenv("SMAUG_BLAST_CACHE_DAYS", "90")))
    except Exception:
        pass
    try:                                         # results of background page analyses (common.bg)
        from common import bg
        removed["bg_jobs"] = bg.cleanup()
    except Exception:
        pass
    handoff = Path(os.getenv("MITOPHYLO_HANDOFF", "/handoff/mitophylo"))
    if handoff.is_dir():
        for p in handoff.glob("*.gb"):
            try:
                if now - p.stat().st_mtime > 86400:
                    p.unlink()
                    removed["handoff"] += 1
            except OSError:
                pass
    return removed
