"""Safe handling of uploaded file names and per-session working directories.

Uploaded file names come from the client unchanged (Streamlit does not sanitize them), so a
name such as "/app/main.py" or "../x" must never reach os.path.join. Every module that writes
user data to disk gets its own directory per browser session, outside the source tree.
"""
from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from pathlib import Path

WORK_ROOT = Path(os.environ.get("MITOSUITE_WORK_DIR", "/tmp/mitosuite"))
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")
MAX_AGE_H = float(os.environ.get("MITOSUITE_WORK_MAX_AGE_H", 24))


def safe_filename(name: str, default: str = "upload") -> str:
    """Base name only, restricted characters, no leading dot or dash."""
    base = os.path.basename(str(name).replace("\\", "/"))
    base = _SAFE.sub("_", base).lstrip(".-")[:150]
    return base or default


def unique_safe_names(names: list[str]) -> list[str]:
    """safe_filename() for each name, renaming repeats (a.fa, a_2.fa...)."""
    out, seen = [], set()
    for n in names:
        s = safe_filename(n)
        stem, ext = os.path.splitext(s)
        k, cand = 1, s
        while cand in seen:
            k += 1
            cand = f"{stem}_{k}{ext}"
        seen.add(cand)
        out.append(cand)
    return out


def session_dir(module: str) -> Path:
    """Working directory of this browser session for `module` (created on demand)."""
    import streamlit as st
    key = "_mitosuite_session_uid"
    if key not in st.session_state:
        st.session_state[key] = uuid.uuid4().hex
    d = WORK_ROOT / module / st.session_state[key]
    if not d.exists():
        _prune(d.parent)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune(parent: Path) -> None:
    """Removes other sessions' directories untouched for more than MAX_AGE_H hours."""
    if not parent.is_dir():
        return
    limit = time.time() - MAX_AGE_H * 3600
    for x in parent.iterdir():
        try:
            if x.is_dir() and x.stat().st_mtime < limit:
                shutil.rmtree(x, ignore_errors=True)
        except OSError:
            pass


def reset_dir(d: Path) -> Path:
    """Empties `d` (only this session's directory) and recreates it."""
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    return d
