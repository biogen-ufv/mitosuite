"""Alinhamento Bowtie2 (filtro nuclear/NUMT opcional + mapeamento mitocondrial) e leitura BAM fita-correta."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from .config import has_tool, run_command
from .io_utils import ensure_dir, reverse_complement, sample_id_from_path

try:
    import pysam
except Exception:
    pysam = None

_CIGAR_OP_RE = re.compile(r"(\d+)([MIDNSHP=X])")
_REF_CONSUMING_OPS = {"M", "D", "N", "=", "X"}
_BOWTIE2_TOTAL_RE = re.compile(r"^\s*(\d+)\s+reads;\s+of these:", re.MULTILINE)
_BOWTIE2_UNMAPPED_RE = re.compile(r"^\s*(\d+)\s+\([\d.]+%\)\s+aligned\s+0\s+times", re.MULTILINE)


@dataclass(frozen=True)
class MappedRead:
    chrom: str
    start: int          # 0-based inclusive
    end: int            # 0-based exclusive
    strand: str         # "+" ou "-"
    seq_rna: str        # Sempre na orientação biológica 5'->3' do RNA!
    read_name: str
    sample: str

    @property
    def length(self) -> int:
        return len(self.seq_rna)

    @property
    def pos_5p(self) -> int:
        """Posição 0-based do nucleotídeo 5' biológico do RNA."""
        return self.start if self.strand == "+" else (self.end - 1)

    @property
    def pos_3p(self) -> int:
        """Posição 0-based do nucleotídeo 3' biológico do RNA."""
        return (self.end - 1) if self.strand == "+" else self.start


@dataclass
class MappingStats:
    sample: str
    input_fastq: Path
    bam_path: Path
    total_reads: int
    nuclear_filtered_reads: int
    reads_to_mito: int
    mito_mapped_reads: int
    mito_mapping_rate_pct: float


def cigar_ref_length(cigar: str) -> int:
    """Calcula o número de bases consumidas na referência a partir da string CIGAR."""
    if not cigar or cigar == "*":
        return 0
    return sum(int(n) for n, op in _CIGAR_OP_RE.findall(cigar) if op in _REF_CONSUMING_OPS)


def parse_bowtie2_summary(stderr_text: str) -> tuple[int, int]:
    """Extrai (total_reads, mapped_reads) do resumo padrão do Bowtie2 em stderr."""
    m_tot = _BOWTIE2_TOTAL_RE.search(stderr_text)
    if not m_tot:
        return 0, 0
    total = int(m_tot.group(1))
    m_un = _BOWTIE2_UNMAPPED_RE.search(stderr_text)
    unmapped = int(m_un.group(1)) if m_un else 0
    return total, max(0, total - unmapped)


def _index_exists(index_prefix: Path) -> bool:
    return Path(f"{index_prefix}.1.bt2").exists() or Path(f"{index_prefix}.1.bt2l").exists()


def build_bowtie2_index(
    fasta_path: Path,
    index_prefix: Path,
    threads: int = 2,
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    """Constrói índice Bowtie2 se ainda não existir."""
    if not has_tool("bowtie2-build"):
        raise RuntimeError("bowtie2-build not found in PATH.")
    ensure_dir(index_prefix.parent)
    if _index_exists(index_prefix):
        if log_fn:
            log_fn(f"Existing Bowtie2 index found at {index_prefix}; skipping build.")
        return index_prefix
    run_command(
        ["bowtie2-build", "--threads", str(max(1, int(threads))), str(fasta_path), str(index_prefix)],
        log_fn=log_fn,
        check=True,
    )
    return index_prefix


def filter_nuclear_reads(
    fastq_path: Path,
    nuclear_index_prefix: Path,
    out_unmapped_fastq: Path,
    threads: int = 4,
    mismatches: int = 1,
    seed_len: int = 16,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[Path, int, int]:
    """
    Remove reads que mapeiam no genoma nuclear (filtro anti-NUMT / RNAs nucleares),
    mantendo apenas reads NÃO mapeados para a etapa mitocondrial.
    Retorna (out_unmapped_fastq, total_reads, nuclear_mapped_reads).
    """
    if not has_tool("bowtie2"):
        raise RuntimeError("bowtie2 not found in PATH.")
    ensure_dir(out_unmapped_fastq.parent)
    un_flag = "--un-gz" if str(out_unmapped_fastq).endswith(".gz") else "--un"
    cmd = [
        "bowtie2",
        "-x",
        str(nuclear_index_prefix),
        "-U",
        str(fastq_path),
        "--end-to-end",
        "-L",
        str(int(seed_len)),
        "-i",
        "S,1,0.5",
        "-N",
        str(min(1, max(0, int(mismatches)))),
        "-p",
        str(max(1, int(threads))),
        un_flag,
        str(out_unmapped_fastq),
        "-S",
        os.devnull,
    ]
    proc = run_command(cmd, log_fn=log_fn, check=True)
    total, mapped_nuc = parse_bowtie2_summary(proc.stderr or "")
    return out_unmapped_fastq, total, mapped_nuc


def map_reads_to_mito(
    fastq_path: Path,
    mito_index_prefix: Path,
    out_bam: Path,
    threads: int = 4,
    mode: str = "end-to-end",
    mismatches: int = 1,
    seed_len: int = 16,
    nuclear_index_prefix: Path | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> MappingStats:
    """
    Mapeia biblioteca sRNA no genoma mitocondrial (com filtro nuclear opcional),
    gera BAM ordenado/indexado e retorna estatísticas reais de mapeamento.
    """
    for tool in ("bowtie2", "samtools"):
        if not has_tool(tool):
            raise RuntimeError(f"{tool} not found in PATH.")

    ensure_dir(out_bam.parent)
    sample = sample_id_from_path(fastq_path)

    total_initial = 0
    nuclear_filtered = 0
    mito_input_fastq = fastq_path

    if nuclear_index_prefix is not None:
        unmapped_fq = out_bam.parent / f"{sample}.non_nuclear.fastq.gz"
        mito_input_fastq, total_initial, nuclear_filtered = filter_nuclear_reads(
            fastq_path=fastq_path,
            nuclear_index_prefix=nuclear_index_prefix,
            out_unmapped_fastq=unmapped_fq,
            threads=threads,
            mismatches=mismatches,
            seed_len=seed_len,
            log_fn=log_fn,
        )

    sam_tmp = out_bam.with_suffix(".sam")
    cmd = [
        "bowtie2",
        "-x",
        str(mito_index_prefix),
        "-U",
        str(mito_input_fastq),
        "-p",
        str(max(1, int(threads))),
        "-L",
        str(int(seed_len)),
        "-i",
        "S,1,0.5",
        "-N",
        str(min(1, max(0, int(mismatches)))),
    ]                       # default mode: the best alignment of each read (-k 1 took the first found)
    if mode == "local":
        cmd.append("--very-sensitive-local")
    else:
        cmd.append("--end-to-end")

    cmd += ["-S", str(sam_tmp)]

    try:
        proc = run_command(cmd, log_fn=log_fn, check=True)
        reads_to_mito, mito_mapped = parse_bowtie2_summary(proc.stderr or "")
        if total_initial == 0:
            total_initial = reads_to_mito

        # Converte apenas reads mapeados (-F 4) e ordena em BAM
        run_command(
            [
                "samtools",
                "sort",
                "-@",
                str(max(1, int(threads))),
                "-o",
                str(out_bam),
                str(sam_tmp),
            ],
            log_fn=log_fn,
            check=True,
        )
        run_command(["samtools", "index", str(out_bam)], log_fn=log_fn, check=True)
    finally:
        if sam_tmp.exists():
            sam_tmp.unlink(missing_ok=True)

    # Caso stderr do bowtie2 não tenha retornado contagem, usa contagem direta do BAM
    if mito_mapped == 0 and out_bam.exists():
        mito_mapped = count_bam_mapped_reads(out_bam)

    rate = (mito_mapped / total_initial * 100.0) if total_initial > 0 else 0.0
    return MappingStats(
        sample=sample,
        input_fastq=fastq_path,
        bam_path=out_bam,
        total_reads=total_initial,
        nuclear_filtered_reads=nuclear_filtered,
        reads_to_mito=reads_to_mito,
        mito_mapped_reads=mito_mapped,
        mito_mapping_rate_pct=round(rate, 3),
    )


CIRCULAR_PAD = 100


def circularized_reference(fasta_path: Path, out_fasta: Path, pad: int = CIRCULAR_PAD) -> dict[str, int]:
    """Writes each mitochondrial sequence with its first `pad` nt appended, so that reads across the
    origin of the circular genome map; returns {id: real length} for folding positions back."""
    from .io_utils import read_fasta, write_fasta, fasta_id_from_header
    recs, lengths = [], {}
    for h, seq in read_fasta(fasta_path):
        sid = fasta_id_from_header(h)
        lengths[sid] = len(seq)
        recs.append((sid, seq + seq[: min(pad, len(seq))]))
    write_fasta(recs, out_fasta)
    return lengths


def fold_circular(read: "MappedRead", lengths: dict[str, int] | None) -> "MappedRead":
    """Reads mapped wholly in the appended copy move to the start; reads across the origin keep
    start < L < end (end may pass L)."""
    if not lengths:
        return read
    L = lengths.get(read.chrom)
    if L and read.start >= L:
        return MappedRead(read.chrom, read.start - L, read.end - L, read.strand, read.seq_rna,
                          read.read_name, read.sample)
    return read


def collapse_bams(bam_paths: list[Path], lengths: dict[str, int] | None = None,
                  sample_names: list[str] | None = None,
                  log_fn: Callable[[str], None] | None = None, max_mismatches: int | None = None,
                  dropped: dict | None = None) -> tuple[list[tuple["MappedRead", int]], dict[str, int]]:
    """Distinct alignments of all BAMs with their counts (read names dropped), and mapped reads per
    sample (after the mismatch limit; the reads over it go to dropped[sample]). Positions folded onto the
    circular genome."""
    from collections import Counter
    c: Counter = Counter()
    mapped: dict[str, int] = {}
    for i, bam in enumerate(bam_paths):
        sname = sample_names[i] if sample_names else sample_id_from_path(bam)
        n, over = 0, []
        for r in iter_bam_alignments(bam, sample_name=sname, log_fn=log_fn, max_mismatches=max_mismatches,
                                     dropped=over):
            r = fold_circular(r, lengths)
            c[MappedRead(r.chrom, r.start, r.end, r.strand, r.seq_rna, "", r.sample)] += 1
            n += 1
        mapped[sname] = n
        if dropped is not None:
            dropped[sname] = over[0] if over else 0
    return list(c.items()), mapped


def count_bam_mapped_reads(bam_path: Path) -> int:
    """Conta alinhamentos primários mapeados em um arquivo BAM."""
    if not bam_path.exists():
        return 0
    if pysam is not None:
        count = 0
        with pysam.AlignmentFile(str(bam_path), "rb") as bf:
            for aln in bf.fetch(until_eof=True):
                if not aln.is_unmapped and not aln.is_secondary and not aln.is_supplementary:
                    count += 1
        return count
    if has_tool("samtools"):
        proc = run_command(["samtools", "view", "-c", "-F", "2308", str(bam_path)], check=True)
        return int((proc.stdout or "0").strip() or 0)
    return 0


def _mismatch_count(tags: dict) -> int | None:
    """Mismatches of an alignment: XM (bowtie2) or else NM (edit distance); None without either tag."""
    for t in ("XM", "NM"):
        if t in tags:
            try:
                return int(tags[t])
            except (TypeError, ValueError):
                return None
    return None


def iter_bam_alignments(
    bam_path: Path,
    sample_name: str | None = None,
    log_fn: Callable[[str], None] | None = None,
    max_mismatches: int | None = None,
    dropped: list | None = None,
    only_chroms: set | None = None,
) -> Iterator[MappedRead]:
    """
    Itera sobre alinhamentos primários mapeados de um BAM retornando sempre
    a sequência na orientação biológica 5'->3' do RNA (corrige fita reversa!).
    max_mismatches: alignments with more mismatches (XM, else NM tag) are skipped and counted in dropped[0];
    alignments without either tag are kept. only_chroms: alignments on other references are skipped (and not
    counted in dropped).
    """
    sname = sample_name or sample_id_from_path(bam_path)
    limit = None if max_mismatches is None or int(max_mismatches) < 0 else int(max_mismatches)

    def too_many(tags: dict) -> bool:
        if limit is None:
            return False
        n = _mismatch_count(tags)
        if n is not None and n > limit:
            if dropped is not None:
                dropped[0] += 1
            return True
        return False
    if dropped is not None and not dropped:
        dropped.append(0)
    if pysam is not None:
        with pysam.AlignmentFile(str(bam_path), "rb") as bf:
            for aln in bf.fetch(until_eof=True):
                if aln.is_unmapped or aln.is_secondary or aln.is_supplementary:
                    continue
                if only_chroms is not None and aln.reference_name not in only_chroms:
                    continue
                if limit is not None and too_many(dict(aln.get_tags())):
                    continue
                seq_fwd = aln.get_forward_sequence()
                if not seq_fwd:
                    continue
                chrom = aln.reference_name
                start = int(aln.reference_start)
                end = int(aln.reference_end) if aln.reference_end is not None else (start + len(seq_fwd))
                strand = "-" if aln.is_reverse else "+"
                yield MappedRead(
                    chrom=chrom,
                    start=start,
                    end=end,
                    strand=strand,
                    seq_rna=seq_fwd.upper(),
                    read_name=aln.query_name or "",
                    sample=sname,
                )
        return

    if not has_tool("samtools"):
        raise RuntimeError("Neither pysam nor samtools is available to read BAM files.")

    # -F 2308 exclui: unmapped (4) + secondary (256) + supplementary (2048)
    proc = run_command(["samtools", "view", "-F", "2308", str(bam_path)], log_fn=log_fn, check=True)
    for line in (proc.stdout or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 10:
            continue
        qname = parts[0]
        flag = int(parts[1])
        chrom = parts[2]
        pos_1based = int(parts[3])
        cigar = parts[5]
        seq_sam = parts[9].upper()
        if chrom == "*" or not seq_sam or seq_sam == "*":
            continue
        if only_chroms is not None and chrom not in only_chroms:
            continue
        if limit is not None and too_many({t[:2]: t[5:] for t in parts[11:] if len(t) > 5 and t[2] == ":"}):
            continue
        is_rev = bool(flag & 0x10)
        seq_rna = reverse_complement(seq_sam) if is_rev else seq_sam
        start = pos_1based - 1
        ref_len = cigar_ref_length(cigar) or len(seq_sam)
        end = start + ref_len
        yield MappedRead(
            chrom=chrom,
            start=start,
            end=end,
            strand="-" if is_rev else "+",
            seq_rna=seq_rna,
            read_name=qname,
            sample=sname,
        )


def extract_mapped_reads_to_fasta(
    bam_path: Path,
    out_fasta: Path,
    log_fn: Callable[[str], None] | None = None,
) -> Path:
    """Exporta reads mapeados em FASTA preservando a orientação 5'->3' biológica do RNA."""
    ensure_dir(out_fasta.parent)
    with open(out_fasta, "w", encoding="utf-8") as fh:
        for idx, read in enumerate(iter_bam_alignments(bam_path, log_fn=log_fn), start=1):
            rname = read.read_name or f"read_{idx}"
            fh.write(f">{rname}|{read.chrom}:{read.start}-{read.end}({read.strand})\n{read.seq_rna}\n")
    return out_fasta
