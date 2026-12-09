"""Extrator automático de 3' UTRs e 5' UTRs a partir de mRNAs (ORF) ou genoma + GFF3."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .io_utils import (
    ensure_dir,
    fasta_id_from_header,
    open_maybe_gzip,
    read_fasta,
    read_fasta_dict,
    reverse_complement,
    write_fasta,
)

_STOP_CODONS = {"TAA", "TAG", "TGA"}


@dataclass
class UTRExtractionStats:
    total_transcripts: int
    extracted_count: int
    utr_type: str
    mean_utr_len: float
    out_fasta: Path


def find_longest_orf(seq: str, min_orf_len: int = 150) -> tuple[int, int] | None:
    """
    Encontra a maior ORF canônica (ATG -> TAA/TAG/TGA) nos 3 quadros de leitura diretos.
    Retorna (start_idx, end_idx_exclusive_including_stop) ou None.
    """
    s = seq.upper().replace("U", "T")
    n = len(s)
    best: tuple[int, int] | None = None
    best_len = 0

    for frame in range(3):
        in_orf = False
        orf_start = 0
        for pos in range(frame, n - 2, 3):
            codon = s[pos : pos + 3]
            if not in_orf:
                if codon == "ATG":
                    in_orf = True
                    orf_start = pos
            else:
                if codon in _STOP_CODONS:
                    orf_end = pos + 3
                    length = orf_end - orf_start
                    if length >= min_orf_len and length > best_len:
                        best_len = length
                        best = (orf_start, orf_end)
                    in_orf = False
    return best


def extract_utrs_from_mrna_fasta(
    mrna_fasta: Path,
    out_fasta: Path,
    utr_type: str = "3utr",
    min_orf_len: int = 150,
    min_utr_len: int = 30,
    max_utr_len: int = 10000,
) -> UTRExtractionStats:
    """
    Extrai automaticamente 3' UTRs ou 5' UTRs a partir de um FASTA de mRNAs/transcritos
    detectando a maior ORF canônica em cada transcrito (ideal para organismos não-modelo).
    """
    recs = read_fasta(mrna_fasta)
    extracted: list[tuple[str, str]] = []
    lengths: list[int] = []

    for header, seq in recs:
        orf = find_longest_orf(seq, min_orf_len=min_orf_len)
        if orf is None:
            continue
        orf_start, orf_end = orf
        if utr_type == "5utr":
            utr = seq[:orf_start]
        else:
            utr = seq[orf_end:]
        if min_utr_len <= len(utr) <= max_utr_len:
            extracted.append((header, utr))
            lengths.append(len(utr))

    ensure_dir(out_fasta.parent)
    write_fasta(extracted, out_fasta)
    mean_len = (sum(lengths) / len(lengths)) if lengths else 0.0
    return UTRExtractionStats(
        total_transcripts=len(recs),
        extracted_count=len(extracted),
        utr_type=utr_type,
        mean_utr_len=round(mean_len, 1),
        out_fasta=out_fasta,
    )


def extract_utrs_from_gff3(
    genome_fasta: Path,
    gff3_path: Path,
    out_fasta: Path,
    utr_type: str = "3utr",
    min_utr_len: int = 30,
) -> UTRExtractionStats:
    """Extrai regiões explicitamente anotadas como three_prime_UTR ou five_prime_UTR de um GFF3."""
    genome = read_fasta_dict(genome_fasta, use_short_id=True)
    target_key = "three_prime_utr" if utr_type == "3utr" else "five_prime_utr"
    extracted: list[tuple[str, str]] = []
    lengths: list[int] = []
    seen_features = 0

    with open_maybe_gzip(gff3_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 9:
                continue
            chrom, _, ftype, s_str, e_str, _, strand, _, attrs = parts[:9]
            if ftype.lower() != target_key:
                continue
            seen_features += 1
            ref = genome.get(chrom)
            if not ref:
                continue
            start = max(0, int(s_str) - 1)
            end = min(len(ref), int(e_str))
            sub = ref[start:end]
            if strand == "-":
                sub = reverse_complement(sub)
            if len(sub) >= min_utr_len:
                fid = f"{chrom}_{start}_{end}"
                for k in ("Parent=", "ID=", "Name="):
                    i = attrs.find(k)
                    if i != -1:
                        fid = attrs[i + len(k) :].split(";")[0].strip()
                        break
                extracted.append((f"{fasta_id_from_header(fid)} {utr_type}:{chrom}:{start+1}-{end}({strand})", sub))
                lengths.append(len(sub))

    ensure_dir(out_fasta.parent)
    write_fasta(extracted, out_fasta)
    mean_len = (sum(lengths) / len(lengths)) if lengths else 0.0
    return UTRExtractionStats(
        total_transcripts=seen_features,
        extracted_count=len(extracted),
        utr_type=utr_type,
        mean_utr_len=round(mean_len, 1),
        out_fasta=out_fasta,
    )


def extract_utrs_from_bed(
    transcripts_fasta: Path,
    bed_path: Path,
    out_fasta: Path,
    min_utr_len: int = 20,
) -> UTRExtractionStats:
    """
    Extracts UTR sequences from a transcriptome FASTA using a BED file (3+ columns:
    transcript_id, start, end [, name, score, strand]) — native compatibility with
    the official SmithHunter `test_UTR.bed` input format.
    """
    seqs = read_fasta_dict(transcripts_fasta, use_short_id=True)
    extracted: list[tuple[str, str]] = []
    lengths: list[int] = []
    seen = 0

    with open_maybe_gzip(bed_path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            tid = parts[0].strip()
            try:
                start = max(0, int(parts[1]))
                end = int(parts[2])
            except ValueError:
                continue
            seen += 1
            ref = seqs.get(tid)
            if not ref:
                continue
            # Handle 1-based start=1 or 0-based BED conventions safely
            start0 = max(0, start - 1) if start == 1 else min(start, len(ref))
            end0 = min(len(ref), end)
            sub = ref[start0:end0]
            strand = parts[5].strip() if len(parts) >= 6 else "+"
            if strand == "-":
                sub = reverse_complement(sub)
            if len(sub) >= min_utr_len:
                name_tag = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else f"UTR_{seen}"
                extracted.append((f"{tid}__{start0+1}_{end0} {name_tag} {tid}:{start0+1}-{end0}({strand})", sub))
                lengths.append(len(sub))

    ensure_dir(out_fasta.parent)
    write_fasta(extracted, out_fasta)
    mean_len = (sum(lengths) / len(lengths)) if lengths else 0.0
    return UTRExtractionStats(
        total_transcripts=seen,
        extracted_count=len(extracted),
        utr_type="bed_utr",
        mean_utr_len=round(mean_len, 1),
        out_fasta=out_fasta,
    )

