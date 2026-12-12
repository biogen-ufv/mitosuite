"""Pré-processamento de bibliotecas sRNA-seq: QC de tamanho, remoção de adaptadores e filtragem."""
from __future__ import annotations

import gzip
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import has_tool, run_command
from .io_utils import ensure_dir, iter_fastq, sample_id_from_path

COMMON_SRNA_ADAPTERS: dict[str, str] = {
    "None / length filter only": "",
    "Illumina TruSeq Small RNA (3')": "TGGAATTCTCGGGTGCCAAGG",
    "NEBNext Small RNA (3')": "AGATCGGAAGAGCACACGTCT",
    "NEXTflex Small RNA (3')": "TGGAATTCTCGGGTGCCAAGG",
    "Illumina Small RNA v1.5 (3')": "ATCTCGTATGCCGTCTTCTGCTTG",
}


@dataclass
class LengthQC:
    sample: str
    path: Path
    sampled_reads: int
    min_len: int
    max_len: int
    mean_len: float
    median_len: float
    pct_above_35: float
    adapter_warning: bool
    length_counts: dict[int, int]


@dataclass
class PreprocessStats:
    sample: str
    input_path: Path
    output_path: Path
    tool_used: str
    reads_in: int
    reads_out: int
    pct_kept: float
    median_len_before: float
    median_len_after: float


def inspect_fastq_lengths(fastq_path: Path, max_reads: int = 100_000) -> LengthQC:
    """Inspeciona a distribuição de tamanhos de um FASTQ/FASTQ.GZ para QC de sRNAs."""
    counts: Counter[int] = Counter()
    lengths_sample: list[int] = []
    n = 0
    for _, seq, _ in iter_fastq(fastq_path):
        L = len(seq)
        counts[L] += 1
        lengths_sample.append(L)
        n += 1
        if n >= max_reads:
            break

    if n == 0:
        return LengthQC(
            sample=sample_id_from_path(fastq_path),
            path=fastq_path,
            sampled_reads=0,
            min_len=0,
            max_len=0,
            mean_len=0.0,
            median_len=0.0,
            pct_above_35=0.0,
            adapter_warning=False,
            length_counts={},
        )

    above_35 = sum(c for L, c in counts.items() if L > 35)
    pct_above_35 = (above_35 / n) * 100.0
    med = float(statistics.median(lengths_sample))
    mean = float(sum(lengths_sample) / n)
    adapter_warning = med > 35.0 or pct_above_35 >= 40.0

    return LengthQC(
        sample=sample_id_from_path(fastq_path),
        path=fastq_path,
        sampled_reads=n,
        min_len=min(counts),
        max_len=max(counts),
        mean_len=round(mean, 2),
        median_len=round(med, 2),
        pct_above_35=round(pct_above_35, 1),
        adapter_warning=adapter_warning,
        length_counts=dict(sorted(counts.items())),
    )


def _trim_3p_quality(seq: str, qual: str, min_qual: int) -> tuple[str, str]:
    """Remove bases de baixa qualidade na extremidade 3' (Phred+33)."""
    if min_qual <= 0 or not qual:
        return seq, qual
    end = len(qual)
    while end > 0 and (ord(qual[end - 1]) - 33) < min_qual:
        end -= 1
    return seq[:end], qual[:end]


def _trim_3p_adapter_python(seq: str, qual: str, adapter: str, min_overlap: int = 6) -> tuple[str, str]:
    """Remove adaptador 3' exato ou prefixo parcial na cauda 3' do read."""
    if not adapter:
        return seq, qual
    ad = adapter.upper()
    s_up = seq.upper()

    # 1. Busca ocorrência do prefixo de tamanho >= min_overlap dentro do read
    seed = ad[: max(min_overlap, min(10, len(ad)))]
    pos = s_up.find(seed)
    if pos != -1:
        return seq[:pos], qual[:pos]

    # 2. Busca sobreposição parcial na extremidade 3'
    max_ov = min(len(s_up), len(ad))
    for ov in range(max_ov, min_overlap - 1, -1):
        if s_up.endswith(ad[:ov]):
            return seq[:-ov], qual[:-ov]

    return seq, qual


def _python_trim_and_filter(
    in_fastq: Path,
    out_fastq: Path,
    adapter_3p: str,
    min_len: int,
    max_len: int,
    min_qual: int,
    discard_untrimmed: bool = False,
) -> tuple[int, int]:
    """Fallback em Python puro quando cutadapt/fastp não estão instalados."""
    ensure_dir(out_fastq.parent)
    reads_in = 0
    reads_out = 0
    opener = gzip.open if str(out_fastq).endswith(".gz") else open
    with opener(out_fastq, "wt", encoding="utf-8") as out_fh:
        for header, seq, qual in iter_fastq(in_fastq):
            reads_in += 1
            orig_len = len(seq)
            if adapter_3p:
                seq, qual = _trim_3p_adapter_python(seq, qual, adapter_3p)
                if discard_untrimmed and len(seq) == orig_len:
                    continue
            seq, qual = _trim_3p_quality(seq, qual, min_qual)
            if min_len <= len(seq) <= max_len:
                out_fh.write(f"@{header}\n{seq}\n+\n{qual}\n")
                reads_out += 1
    return reads_in, reads_out


def trim_and_filter_reads(
    in_fastq: Path,
    out_dir: Path,
    adapter_3p: str = "",
    min_len: int = 18,
    max_len: int = 30,
    min_qual: int = 20,
    threads: int = 4,
    tool: str = "auto",
    discard_untrimmed: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> PreprocessStats:
    """
    Executa trimming de adaptador 3', filtragem de qualidade e corte de tamanho (padrão 18-30 nt).
    Usa cutadapt (preferencial, como no SmithHunter), fastp ou fallback em Python puro.
    """
    ensure_dir(out_dir)
    sample = sample_id_from_path(in_fastq)
    out_fastq = out_dir / f"{sample}.trimmed.fastq.gz"

    qc_before = inspect_fastq_lengths(in_fastq, max_reads=50_000)

    chosen = tool
    if chosen == "auto":
        if has_tool("cutadapt"):
            chosen = "cutadapt"
        elif has_tool("fastp"):
            chosen = "fastp"
        else:
            chosen = "python"

    adapter_clean = adapter_3p.strip().upper().replace("U", "T")
    if not re.fullmatch(r"[ACGTNRYKMSWBDHV]{0,200}", adapter_clean):
        raise ValueError(f"The 3' adapter must be a DNA sequence (IUPAC letters), got: {adapter_3p[:60]!r}")

    if chosen == "fastp" and discard_untrimmed and adapter_clean:
        # fastp cannot drop the reads without the adapter: another trimmer does it
        chosen = "cutadapt" if has_tool("cutadapt") else "python"
        if log_fn:
            log_fn(f"fastp cannot discard untrimmed reads; using {chosen} for {in_fastq.name}.")

    if chosen == "cutadapt":
        if not has_tool("cutadapt"):
            raise RuntimeError("cutadapt not found in PATH.")
        cmd = [
            "cutadapt",
            "-j",
            str(max(1, int(threads))),
            "-m",
            str(int(min_len)),
            "-M",
            str(int(max_len)),
            "-q",
            str(int(min_qual)),
        ]
        if adapter_clean:
            cmd += ["-a", adapter_clean]
            if discard_untrimmed:
                cmd.append("--trimmed-only")
        cmd += ["-o", str(out_fastq), str(in_fastq)]
        try:
            run_command(cmd, log_fn=log_fn, check=True)
        except Exception as exc:
            # In restricted containers (e.g., Snap/Docker without /dev/shm), cutadapt -j > 1 fails on SemLock
            if int(threads) > 1 and "Permission denied" in str(exc):
                if log_fn:
                    log_fn("cutadapt multi-core failed due to /dev/shm permissions; retrying with -j 1.")
                cmd_single = list(cmd)
                j_idx = cmd_single.index("-j")
                cmd_single[j_idx + 1] = "1"
                run_command(cmd_single, log_fn=log_fn, check=True)
            else:
                raise
        reads_in = sum(1 for _ in iter_fastq(in_fastq))
        reads_out = sum(1 for _ in iter_fastq(out_fastq))

    elif chosen == "fastp":
        if not has_tool("fastp"):
            raise RuntimeError("fastp not found in PATH.")
        json_rep = out_dir / f"{sample}.fastp.json"
        html_rep = out_dir / f"{sample}.fastp.html"
        cmd = [
            "fastp",
            "-i",
            str(in_fastq),
            "-o",
            str(out_fastq),
            "-w",
            str(max(1, min(16, int(threads)))),
            "-q",
            str(int(min_qual)),
            "--length_required",
            str(int(min_len)),
            "--length_limit",
            str(int(max_len)),
            "-j",
            str(json_rep),
            "-h",
            str(html_rep),
        ]
        if adapter_clean:
            cmd += ["--adapter_sequence", adapter_clean]
        run_command(cmd, log_fn=log_fn, check=True)
        reads_in = sum(1 for _ in iter_fastq(in_fastq))
        reads_out = sum(1 for _ in iter_fastq(out_fastq))

    else:
        if log_fn:
            log_fn(
                f"Using built-in Python trimmer for {in_fastq.name} "
                "(install cutadapt or fastp for faster processing)."
            )
        reads_in, reads_out = _python_trim_and_filter(
            in_fastq=in_fastq,
            out_fastq=out_fastq,
            adapter_3p=adapter_clean,
            min_len=int(min_len),
            max_len=int(max_len),
            min_qual=int(min_qual),
            discard_untrimmed=discard_untrimmed,
        )

    qc_after = inspect_fastq_lengths(out_fastq, max_reads=50_000)
    pct_kept = (reads_out / reads_in * 100.0) if reads_in > 0 else 0.0

    return PreprocessStats(
        sample=sample,
        input_path=in_fastq,
        output_path=out_fastq,
        tool_used=chosen,
        reads_in=reads_in,
        reads_out=reads_out,
        pct_kept=round(pct_kept, 2),
        median_len_before=qc_before.median_len,
        median_len_after=qc_after.median_len,
    )
