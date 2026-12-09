"""Configurações globais, detecção de ferramentas externas e execução segura de comandos."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT_DIR / "runs"

SUBDIRS = ("inputs", "trimmed", "alignments", "clusters", "precursors", "targets", "outputs", "logs")


@dataclass(frozen=True)
class ToolInfo:
    name: str
    binary: str
    required: bool
    purpose: str
    path: str | None


TOOL_SPECS: tuple[tuple[str, str, bool, str], ...] = (
    ("Bowtie2", "bowtie2", True, "sRNA alignment to mitochondrial and nuclear genomes"),
    ("Bowtie2-build", "bowtie2-build", True, "Reference genome FASTA indexing"),
    ("Samtools", "samtools", True, "BAM conversion, sorting, and indexing"),
    ("Cutadapt", "cutadapt", False, "3' adapter trimming and length filtering (recommended)"),
    ("fastp", "fastp", False, "Alternative fast trimming and read QC"),
    ("CD-HIT-EST", "cd-hit-est", False, "Optional sequence-identity redundancy collapse"),
    ("RNAhybrid", "RNAhybrid", False, "Nuclear target prediction (MFE, p-value, seed constraint)"),
    ("RNAcalibrate", "RNAcalibrate", False, "RNAhybrid p-values calibrated on the user's targets"),
    ("miRanda", "miranda", False, "Alternative nuclear target predictor"),
    ("RNAfold", "RNAfold", False, "Mitochondrial precursor hairpin secondary structure folding"),
)


def detect_tools() -> list[ToolInfo]:
    """Verifica disponibilidade das ferramentas bioinformáticas no PATH."""
    results: list[ToolInfo] = []
    for name, binary, required, purpose in TOOL_SPECS:
        results.append(
            ToolInfo(
                name=name,
                binary=binary,
                required=required,
                purpose=purpose,
                path=shutil.which(binary),
            )
        )
    return results


def has_tool(binary: str) -> bool:
    return shutil.which(binary) is not None


def make_workdir(runs_dir: Path = RUNS_DIR) -> Path:
    """Cria uma nova pasta de execução com a estrutura padronizada."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    workdir = runs_dir / f"smithhunterpy_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ensure_workdir_layout(workdir)
    return workdir


def ensure_workdir_layout(workdir: Path) -> Path:
    """Garante que todas as subpastas de uma execução existam."""
    for sub in SUBDIRS:
        (workdir / sub).mkdir(parents=True, exist_ok=True)
    return workdir


def list_existing_runs(runs_dir: Path = RUNS_DIR) -> list[Path]:
    """Lista execuções anteriores em ordem decrescente (mais recente primeiro)."""
    if not runs_dir.exists():
        return []
    return sorted(
        [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("smithhunterpy_")],
        key=lambda p: p.name,
        reverse=True,
    )


class CommandExecutionError(RuntimeError):
    """Erro detalhado quando um comando externo falha."""

    def __init__(self, cmd: list[str] | str, returncode: int, stderr: str = "", stdout: str = ""):
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout
        cmd_str = " ".join(cmd) if isinstance(cmd, list) else cmd
        detail = (stderr or stdout).strip()[:2000]
        super().__init__(f"Command failed (exit code {returncode}): {cmd_str}\n{detail}")


def run_command(
    cmd: list[str],
    cwd: Path | None = None,
    log_fn: Callable[[str], None] | None = None,
    stdin_text: str | None = None,
    stdout_path: Path | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Executa um comando externo sem shell=True (mais seguro e previsível)."""
    cmd_str = " ".join(str(x) for x in cmd)
    if log_fn:
        log_fn(f"$ {cmd_str}")

    if stdout_path is not None:
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stdout_path, "w", encoding="utf-8") as out_fh:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                input=stdin_text,
                stdout=out_fh,
                stderr=subprocess.PIPE,
                text=True,
            )
        stdout_val = ""
    else:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=stdin_text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout_val = proc.stdout or ""

    stderr_val = proc.stderr or ""
    if log_fn and stderr_val.strip():
        log_fn(stderr_val.strip()[:2000])

    if check and proc.returncode != 0:
        raise CommandExecutionError(cmd, proc.returncode, stderr=stderr_val, stdout=stdout_val)

    return proc
