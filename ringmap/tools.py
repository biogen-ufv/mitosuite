from __future__ import annotations

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

EXTRA_BIN_DIRS = [p for p in os.environ.get("ANNOT_EXTRA_BIN", "").split(os.pathsep) if p] + [
    "/opt/conda/envs/annot/bin", "/opt/conda/bin", "/usr/local/bin", "/usr/bin",
]

ENV_OVERRIDE = {
    "miniprot": "MINIPROT_BIN", "tRNAscan-SE": "TRNASCAN_BIN", "arwen": "ARWEN_BIN",
    "aragorn": "ARAGORN_BIN", "cmsearch": "CMSEARCH_BIN", "blastn": "BLASTN_BIN",
    "table2asn": "TABLE2ASN_BIN",
}


class ToolError(RuntimeError):
    pass


DISABLED = {t.strip() for t in os.environ.get("ANNOT_DISABLE_TOOLS", "").split(",") if t.strip()}


@lru_cache(maxsize=None)
def find(name: str) -> str | None:
    if name in DISABLED:
        return None
    env = ENV_OVERRIDE.get(name)
    if env and os.environ.get(env) and Path(os.environ[env]).exists():
        return os.environ[env]
    hit = shutil.which(name)
    if hit:
        return hit
    for d in EXTRA_BIN_DIRS:
        p = Path(d) / name
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return None


def require(name: str) -> str:
    p = find(name)
    if not p:
        raise ToolError(f"Executable '{name}' not found (set {ENV_OVERRIDE.get(name, 'PATH')}).")
    return p


def run(cmd: list, cwd: Path | str | None = None, timeout: int = 1800, stdout_path: Path | None = None
        ) -> subprocess.CompletedProcess:
    cmd = [str(c) for c in cmd]
    try:
        if stdout_path:
            with open(stdout_path, "w") as fh:
                proc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.PIPE, text=True, timeout=timeout)
        else:
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ToolError(f"Timeout ({timeout}s): {' '.join(cmd)}") from exc
    except OSError as exc:
        raise ToolError(f"Failed to run {cmd[0]}: {exc}") from exc
    if proc.returncode != 0:
        raise ToolError(f"{Path(cmd[0]).name} exited with code {proc.returncode}:\n{(proc.stderr or '')[-3000:]}")
    return proc


def available() -> dict[str, str | None]:
    return {t: find(t) for t in ("miniprot", "cmsearch", "tRNAscan-SE", "arwen", "aragorn",
                                 "blastn", "table2asn")}
