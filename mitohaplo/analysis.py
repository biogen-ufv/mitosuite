"""MitoHaplo core: reading, aligning and filtering mitochondrial sequences (complete or partial),
collapsing them into haplotypes and population-genetic statistics (Hd, pi, k, S, PIS, Watterson's
theta, Tajima's D, pairwise Fst of Hudson et al. 1992), with PopART NEXUS and FASTA exports."""

from __future__ import annotations

import io
import math
import re
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from Bio import Align, SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

VALID_DNA = set("ACGT")
AMBIGUOUS_DNA = set("RYSWKMBDHVN?")


@dataclass
class MitoFeature:
    """Característica anotada extraída de um registro GenBank mitocondrial."""

    name: str
    feature_type: str
    start: int  # 1-based inclusive
    end: int  # 1-based inclusive
    strand: int


@dataclass
class LoadedSequence:
    """Representação interna de uma sequência mitocondrial carregada."""

    seq_id: str
    description: str
    sequence: str
    raw_length: int
    gc_percent: float
    n_ambiguous: int
    n_gaps: int
    features: List[MitoFeature] = field(default_factory=list)


@dataclass
class HaplotypeInfo:
    """Informações detalhadas de um haplótipo colapsado."""

    haplotype_id: str
    sequence: str  # sequência analisada (após filtragem de sítios)
    variable_sequence: str  # apenas os sítios polimórficos
    sample_ids: List[str]
    count: int
    population_counts: Dict[str, int]


@dataclass
class DiversityStats:
    """Estatísticas de diversidade genética de populações."""

    n_sequences: int
    analyzed_length: int
    n_haplotypes: int
    segregating_sites: int
    parsimony_informative_sites: int
    singleton_sites: int
    haplotype_diversity: float
    haplotype_diversity_sd: float
    nucleotide_diversity: float
    mean_pairwise_diff: float
    watterson_theta_seq: float
    watterson_theta_site: float
    tajimas_d: Optional[float]
    gc_mean: float


@dataclass
class AnalysisResult:
    """Resultado completo do processamento e análise mitocondrial."""

    aligned_sequences: Dict[str, str]  # seq_id -> sequência alinhada (na janela)
    filtered_sequences: Dict[str, str]  # seq_id -> sequência nos sítios mantidos
    kept_positions: List[int]  # posições 1-based no alinhamento original mantidas
    variable_positions: List[int]  # posições 1-based no alinhamento original que são polimórficas
    haplotypes: List[HaplotypeInfo]
    sample_to_haplotype: Dict[str, str]
    sample_to_population: Dict[str, str]
    populations: List[str]
    haplotype_distance_matrix: pd.DataFrame  # matriz h x h de diferenças mutacionais
    sample_distance_matrix: np.ndarray  # matriz n x n de diferenças
    sample_ids_order: List[str]
    overall_stats: DiversityStats
    population_stats: pd.DataFrame
    pairwise_fst: pd.DataFrame
    mismatch_counts: Counter
    alignment_method_used: str
    warnings: List[str] = field(default_factory=list)
    # permutation p-values of the pairwise Fst (individuals permuted between the two populations)
    pairwise_fst_pvalues: pd.DataFrame = field(default_factory=pd.DataFrame)


def detect_mafft() -> Optional[str]:
    """Retorna o caminho do executável MAFFT se disponível no sistema."""
    return shutil.which("mafft")


def _clean_sequence(raw: str) -> str:
    """Limpa espaços/quebras de linha e converte RNA (U) para DNA (T)."""
    cleaned = re.sub(r"\s+", "", raw.upper()).replace("U", "T")
    return cleaned


def _extract_genbank_features(record: SeqRecord) -> List[MitoFeature]:
    """Extrai genes, CDS, rRNA, tRNA e D-loop de um registro GenBank."""
    feats: List[MitoFeature] = []
    seen = set()
    for feat in record.features:
        ftype = feat.type
        if ftype not in {"CDS", "rRNA", "tRNA", "D-loop", "gene", "misc_feature"}:
            continue
        qual = feat.qualifiers
        try:                                   # MitoSuite standard names (COX1, ND5, rrnL, trnL2, CR...)
            from common.genes import feature_name
            label = feature_name(feat)
        except Exception:
            label = ""
        label = label or (
            qual.get("gene", [None])[0]
            or qual.get("product", [None])[0]
            or qual.get("note", [None])[0]
            or ftype
        )
        start = int(feat.location.start) + 1
        end = int(feat.location.end)
        strand = int(feat.location.strand or 1)
        key = (label, ftype, start, end)
        if ftype == "misc_feature" and label != "CR":
            continue
        if key not in seen and end > start:
            seen.add(key)
            feats.append(
                MitoFeature(
                    name=str(label),
                    feature_type=ftype,
                    start=start,
                    end=end,
                    strand=strand,
                )
            )
    return feats


def _infer_format(text: str, filename: Optional[str] = None) -> str:
    """Infere o formato do arquivo de sequências (fasta, genbank, nexus, phylip)."""
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in {".fa", ".fasta", ".fna", ".fas", ".ffn"}:
            return "fasta"
        if ext in {".gb", ".gbk", ".genbank"}:
            return "genbank"
        if ext in {".nex", ".nexus"}:
            return "nexus"
        if ext in {".phy", ".phylip"}:
            return "phylip-relaxed"

    stripped = text.lstrip()
    if stripped.startswith(">"):
        return "fasta"
    if stripped.upper().startswith("LOCUS"):
        return "genbank"
    if stripped.upper().startswith("#NEXUS"):
        return "nexus"
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    if re.match(r"^\d+\s+\d+$", first_line):
        return "phylip-relaxed"
    return "fasta"


def parse_sequences(
    text: str, filename: Optional[str] = None
) -> Tuple[List[LoadedSequence], List[str]]:
    """
    Faz parsing de sequências a partir de texto FASTA, GenBank, NEXUS ou PHYLIP.
    Retorna (lista de LoadedSequence, lista de avisos).
    """
    warnings: List[str] = []
    fmt = _infer_format(text, filename)
    handle = io.StringIO(text)

    records: List[SeqRecord] = []
    try:
        records = list(SeqIO.parse(handle, fmt))
    except Exception as exc:
        if fmt == "phylip-relaxed":
            try:
                records = list(SeqIO.parse(io.StringIO(text), "phylip"))
            except Exception:
                raise ValueError(f"Could not read the file as {fmt}: {exc}") from exc
        else:
            raise ValueError(f"Could not read the file as {fmt}: {exc}") from exc

    if not records:
        raise ValueError(
            "No valid sequence found. Check that the file is FASTA, GenBank, NEXUS or PHYLIP."
        )

    loaded: List[LoadedSequence] = []
    seen_ids: Dict[str, int] = {}

    for rec in records:
        seq_str = _clean_sequence(str(rec.seq))
        if not seq_str:
            warnings.append(f"Sequence '{rec.id}' is empty and was skipped.")
            continue

        base_id = rec.id.strip() or f"seq_{len(loaded) + 1}"
        if base_id in seen_ids:
            seen_ids[base_id] += 1
            unique_id = f"{base_id}_{seen_ids[base_id]}"
            warnings.append(
                f"Duplicate ID '{base_id}' renamed to '{unique_id}'."
            )
        else:
            seen_ids[base_id] = 1
            unique_id = base_id

        ungapped = seq_str.replace("-", "").replace("?", "")
        gc_count = ungapped.count("G") + ungapped.count("C")
        atgc_count = sum(ungapped.count(b) for b in "ACGT")
        gc_pct = (100.0 * gc_count / atgc_count) if atgc_count > 0 else 0.0
        n_gaps = seq_str.count("-")
        n_amb = sum(1 for c in seq_str if c not in VALID_DNA and c != "-")
        features = _extract_genbank_features(rec) if fmt == "genbank" else []

        loaded.append(
            LoadedSequence(
                seq_id=unique_id,
                description=rec.description.strip(),
                sequence=seq_str,
                raw_length=len(seq_str),
                gc_percent=gc_pct,
                n_ambiguous=n_amb,
                n_gaps=n_gaps,
                features=features,
            )
        )

    if len(loaded) < 2:
        raise ValueError("At least 2 sequences are needed.")

    return loaded, warnings


def parse_populations_from_headers(
    sequences: Sequence[LoadedSequence],
    mode: str = "separator",
    separator: str = "|",
    field_index: int = 1,
    regex_pattern: str = r"\[pop=([^\]]+)\]",
) -> Dict[str, str]:
    """Extrai população/grupo a partir do ID ou descrição FASTA."""
    mapping: Dict[str, str] = {}
    for s in sequences:
        pop = "Pop1"
        if mode == "separator":
            parts = s.seq_id.split(separator)
            if len(parts) <= field_index:
                parts = s.description.split(separator)
            if 0 <= field_index < len(parts) and parts[field_index].strip():
                pop = parts[field_index].strip().split()[0]
        elif mode == "regex":
            try:
                m = re.search(regex_pattern, s.description) or re.search(
                    regex_pattern, s.seq_id
                )
                if m:
                    pop = (m.group(1) if m.groups() else m.group(0)).strip()
            except re.error:
                pop = "Pop1"
        elif mode == "prefix":
            parts = re.split(r"[_\-\s|]+", s.seq_id)
            if parts and parts[0]:
                pop = parts[0]
        mapping[s.seq_id] = pop or "Pop1"
    return mapping


def parse_population_table(
    df: pd.DataFrame,
    id_col: str,
    pop_col: str,
    sequence_ids: Sequence[str],
    default_pop: str = "Unassigned",
) -> Tuple[Dict[str, str], List[str]]:
    """Mapeia IDs de sequência para populações a partir de um DataFrame."""
    warnings: List[str] = []
    lookup = {
        str(row[id_col]).strip(): str(row[pop_col]).strip()
        for _, row in df.iterrows()
        if pd.notna(row[id_col]) and pd.notna(row[pop_col])
    }
    mapping: Dict[str, str] = {}
    missing = 0
    for sid in sequence_ids:
        if sid in lookup and lookup[sid]:
            mapping[sid] = lookup[sid]
        else:
            mapping[sid] = default_pop
            missing += 1
    if missing > 0:
        warnings.append(
            f"{missing} sequence(s) not found in the metadata table; assigned to '{default_pop}'."
        )
    return mapping, warnings


def _kmer_positions(seq: str, k: int = 13) -> Dict[str, List[int]]:
    """Indexa posições de k-mers (sem caracteres ambíguos) para ancoragem rápida."""
    index: Dict[str, List[int]] = defaultdict(list)
    n = len(seq)
    for i in range(0, n - k + 1):
        km = seq[i : i + k]
        if set(km) <= VALID_DNA:
            index[km].append(i)
    return index


def _kmer_score(query: str, ref_kmers: Dict[str, List[int]], k: int = 13) -> int:
    """Conta k-mers da query presentes na referência."""
    hits = 0
    step = max(1, len(query) // 1500)
    for i in range(0, len(query) - k + 1, step):
        if query[i : i + k] in ref_kmers:
            hits += 1
    return hits


def _maybe_reverse_complement(
    query: str, ref_kmers: Dict[str, List[int]], k: int = 13
) -> Tuple[str, bool]:
    """Verifica se o complemento reverso alinha melhor com a referência."""
    fwd = _kmer_score(query, ref_kmers, k)
    rc = str(Seq(query).reverse_complement())
    rev = _kmer_score(rc, ref_kmers, k)
    if rev > fwd * 1.2 and rev >= 3:
        return rc, True
    return query, False


def _find_anchor_chain(
    ref: str,
    query: str,
    ref_index: Dict[str, List[int]],
    k: int = 13,
) -> List[Tuple[int, int]]:
    """
    Encontra cadeia colinear de âncoras k-mer (ref_pos, query_pos) usando
    maior subsequência crescente (LIS) ponderada por diagonal dominante.
    """
    matches: List[Tuple[int, int]] = []
    step = 1 if len(query) <= 4000 else max(1, len(query) // 2500)
    for q_pos in range(0, len(query) - k + 1, step):
        km = query[q_pos : q_pos + k]
        r_list = ref_index.get(km)
        if r_list and len(r_list) <= 3:  # ignora k-mers altamente repetitivos
            for r_pos in r_list:
                matches.append((r_pos, q_pos))

    if not matches:
        return []

    # Encontra a faixa de diagonal mais populosa para evitar ruído
    bin_size = max(50, int(0.05 * max(len(ref), len(query))))
    diag_bins: Counter = Counter()
    for r_pos, q_pos in matches:
        diag = r_pos - q_pos
        diag_bins[diag // bin_size] += 1

    best_bin = diag_bins.most_common(1)[0][0]
    filtered = [
        (r_pos, q_pos)
        for r_pos, q_pos in matches
        if abs((r_pos - q_pos) // bin_size - best_bin) <= 2
    ]
    filtered.sort(key=lambda x: (x[0], x[1]))

    # Subsequência estritamente crescente em ambos ref_pos e q_pos
    chain: List[Tuple[int, int]] = []
    for r_pos, q_pos in filtered:
        if not chain:
            chain.append((r_pos, q_pos))
        else:
            pr, pq = chain[-1]
            if r_pos >= pr + k and q_pos >= pq + k:
                chain.append((r_pos, q_pos))
    return chain


def _rotate_circular_to_ref(
    query: str, ref: str, ref_index: Dict[str, List[int]], k: int = 13
) -> Tuple[str, int]:
    """
    Para mitogenomas circulares completos com pontos de início diferentes,
    tenta encontrar o deslocamento circular ótimo em relação à referência.
    """
    if len(query) < 0.75 * len(ref) or len(ref) < 2000:
        return query, 0

    offsets: Counter = Counter()
    step = max(1, len(query) // 1200)
    q_len = len(query)
    for q_pos in range(0, q_len - k + 1, step):
        km = query[q_pos : q_pos + k]
        r_list = ref_index.get(km)
        if r_list and len(r_list) == 1:
            r_pos = r_list[0]
            # se query fosse rotacionada por shift, q_pos iria para (q_pos - shift) % q_len == r_pos
            shift = (q_pos - r_pos) % q_len
            offsets[shift // 25] += 1

    if not offsets:
        return query, 0

    best_bin, count = offsets.most_common(1)[0]
    shift_est = best_bin * 25
    # só rotaciona se o deslocamento for substancial (> 150 bp e < q_len - 150)
    if count >= 15 and 150 < shift_est < q_len - 150:
        # the estimate is good to ~25 bp: the first unique k-mer of the reference gives the exact start
        doubled = query + query[: k - 1]
        for r_pos in range(0, 600):
            km = ref[r_pos : r_pos + k]
            if len(ref_index.get(km, ())) != 1:
                continue
            q_pos = doubled.find(km)
            if q_pos < 0:
                continue
            exact = (q_pos - r_pos) % q_len
            if abs(exact - shift_est) <= 200:
                shift_est = exact
                break
        rotated = query[shift_est:] + query[:shift_est]
        return rotated, shift_est
    return query, 0


def _make_pair_aligner() -> Align.PairwiseAligner:
    """Cria alinhador semi-global com penalidade de gap terminal livre."""
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.5
    aligner.open_gap_score = -4.0
    aligner.extend_gap_score = -0.5
    aligner.end_open_gap_score = 0.0
    aligner.end_extend_gap_score = 0.0
    return aligner


def _pairwise_global_strings(
    ref_seg: str, qry_seg: str, free_ends: bool = False
) -> Tuple[str, str]:
    """Alinha dois segmentos curtos/médios e retorna (ref_alinhado, qry_alinhado)."""
    if not ref_seg and not qry_seg:
        return "", ""
    if not ref_seg:
        return "-" * len(qry_seg), qry_seg
    if not qry_seg:
        return ref_seg, "-" * len(ref_seg)

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.5
    aligner.open_gap_score = -4.0
    aligner.extend_gap_score = -0.5
    if free_ends:
        aligner.end_open_gap_score = 0.0
        aligner.end_extend_gap_score = 0.0
    else:
        aligner.end_open_gap_score = -4.0
        aligner.end_extend_gap_score = -0.5

    aln = next(iter(aligner.align(ref_seg, qry_seg)))
    r_blocks, q_blocks = aln.aligned
    out_r: List[str] = []
    out_q: List[str] = []
    r_cur = 0
    q_cur = 0

    for (r_s, r_e), (q_s, q_e) in zip(r_blocks, q_blocks):
        if r_s > r_cur:
            seg = ref_seg[r_cur:r_s]
            out_r.append(seg)
            out_q.append("-" * len(seg))
        if q_s > q_cur:
            seg = qry_seg[q_cur:q_s]
            out_r.append("-" * len(seg))
            out_q.append(seg)
        out_r.append(ref_seg[r_s:r_e])
        out_q.append(qry_seg[q_s:q_e])
        r_cur = r_e
        q_cur = q_e

    if r_cur < len(ref_seg):
        seg = ref_seg[r_cur:]
        out_r.append(seg)
        out_q.append("-" * len(seg))
    if q_cur < len(qry_seg):
        seg = qry_seg[q_cur:]
        out_r.append("-" * len(seg))
        out_q.append(seg)

    return "".join(out_r), "".join(out_q)


def _anchored_pairwise_align(
    ref: str, query: str, ref_index: Dict[str, List[int]], k: int = 13
) -> Tuple[str, str]:
    """
    Alinha query contra ref usando âncoras k-mer para escalar bem até
    genomas mitocondriais completos (~16–20 kb) e fragmentos parciais.
    """
    # Para sequências curtas, alinha diretamente com semi-global
    if len(ref) * len(query) <= 4_500_000:
        return _pairwise_global_strings(ref, query, free_ends=True)

    chain = _find_anchor_chain(ref, query, ref_index, k=k)
    if not chain:
        # Fallback: tenta k menor (k=9)
        idx9 = _kmer_positions(ref, k=9)
        chain = _find_anchor_chain(ref, query, idx9, k=9)
        k_used = 9
    else:
        k_used = k

    if not chain:
        # Sem âncoras suficientes: fallback truncado seguro
        return _pairwise_global_strings(ref, query, free_ends=True)

    out_r: List[str] = []
    out_q: List[str] = []
    r_cur = 0
    q_cur = 0

    for idx_i, (r_pos, q_pos) in enumerate(chain):
        r_gap = ref[r_cur:r_pos]
        q_gap = query[q_cur:q_pos]
        if idx_i == 0:
            # Região terminal esquerda (pode ser ausência de cobertura de genoma parcial)
            if len(q_gap) == 0:
                out_r.append(r_gap)
                out_q.append("-" * len(r_gap))
            elif len(r_gap) > len(q_gap) + 80:
                # Sequência parcial começando no meio do mitogenoma
                pad_len = len(r_gap) - len(q_gap) - 30
                pad_len = max(0, pad_len)
                out_r.append(r_gap[:pad_len])
                out_q.append("-" * pad_len)
                ar, aq = _pairwise_global_strings(
                    r_gap[pad_len:], q_gap, free_ends=True
                )
                out_r.append(ar)
                out_q.append(aq)
            else:
                ar, aq = _pairwise_global_strings(r_gap, q_gap, free_ends=True)
                out_r.append(ar)
                out_q.append(aq)
        else:
            if len(r_gap) * len(q_gap) <= 4_000_000:
                ar, aq = _pairwise_global_strings(r_gap, q_gap, free_ends=False)
                out_r.append(ar)
                out_q.append(aq)
            else:
                # Região interna muito grande e divergente: alinha ponta a ponta com padding
                mlen = max(len(r_gap), len(q_gap))
                out_r.append(r_gap + "-" * (mlen - len(r_gap)))
                out_q.append(q_gap + "-" * (mlen - len(q_gap)))

        # Adiciona a âncora exata
        out_r.append(ref[r_pos : r_pos + k_used])
        out_q.append(query[q_pos : q_pos + k_used])
        r_cur = r_pos + k_used
        q_cur = q_pos + k_used

    # Região terminal direita
    r_tail = ref[r_cur:]
    q_tail = query[q_cur:]
    if len(q_tail) == 0:
        out_r.append(r_tail)
        out_q.append("-" * len(r_tail))
    elif len(r_tail) > len(q_tail) + 80:
        sub_len = min(len(r_tail), len(q_tail) + 30)
        ar, aq = _pairwise_global_strings(r_tail[:sub_len], q_tail, free_ends=True)
        out_r.append(ar)
        out_q.append(aq)
        rem = r_tail[sub_len:]
        out_r.append(rem)
        out_q.append("-" * len(rem))
    else:
        ar, aq = _pairwise_global_strings(r_tail, q_tail, free_ends=True)
        out_r.append(ar)
        out_q.append(aq)

    return "".join(out_r), "".join(out_q)


def _merge_star_alignment(
    ref_id: str,
    ref_seq: str,
    pairwise_results: Dict[str, Tuple[str, str]],
) -> Dict[str, str]:
    """
    Combina alinhamentos par-a-par contra a referência (Center-Star MSA),
    preservando inserções relativas à referência.
    """
    ref_len = len(ref_seq)
    # max_ins[i] = maior inserção antes da posição i da referência (i de 0..ref_len)
    max_ins = [0] * (ref_len + 1)

    parsed_inserts: Dict[str, Tuple[List[str], List[str]]] = {}
    for sid, (aln_r, aln_q) in pairwise_results.items():
        ins_before = [""] * (ref_len + 1)
        base_at = ["-"] * ref_len
        r_idx = 0
        for rc, qc in zip(aln_r, aln_q):
            if rc == "-":
                ins_before[r_idx] += qc
            else:
                base_at[r_idx] = qc
                r_idx += 1
        for i in range(ref_len + 1):
            if len(ins_before[i]) > max_ins[i]:
                max_ins[i] = len(ins_before[i])
        parsed_inserts[sid] = (ins_before, base_at)

    msa: Dict[str, str] = {}
    # Monta a referência no MSA
    ref_parts: List[str] = []
    for i in range(ref_len):
        if max_ins[i] > 0:
            ref_parts.append("-" * max_ins[i])
        ref_parts.append(ref_seq[i])
    if max_ins[ref_len] > 0:
        ref_parts.append("-" * max_ins[ref_len])
    msa[ref_id] = "".join(ref_parts)

    # Monta cada query no MSA
    for sid, (ins_before, base_at) in parsed_inserts.items():
        q_parts: List[str] = []
        for i in range(ref_len):
            if max_ins[i] > 0:
                ins = ins_before[i]
                q_parts.append(ins + "-" * (max_ins[i] - len(ins)))
            q_parts.append(base_at[i])
        if max_ins[ref_len] > 0:
            ins = ins_before[ref_len]
            q_parts.append(ins + "-" * (max_ins[ref_len] - len(ins)))
        msa[sid] = "".join(q_parts)

    return msa


def _rotate_to_common_start(
    sequences: Sequence[LoadedSequence],
    reference_id: Optional[str],
    adjust_orientation: bool,
) -> Tuple[Dict[str, str], List[str]]:
    """Ungapped sequences with the circular genomes starting where the reference (chosen or longest) starts."""
    seqs = {s.seq_id: s.sequence.replace("-", "") for s in sequences}
    ref_id = reference_id if reference_id in seqs else max(seqs, key=lambda sid: len(seqs[sid]))
    ref = seqs[ref_id]
    k = 13 if len(ref) >= 1000 else 9
    index = _kmer_positions(ref, k=k)
    warnings: List[str] = []
    flipped = rotated = 0
    for sid, seq in seqs.items():
        if sid == ref_id:
            continue
        if adjust_orientation:
            seq, was_rc = _maybe_reverse_complement(seq, index, k=k)
            flipped += was_rc
        seq, shift = _rotate_circular_to_ref(seq, ref, index, k=k)
        rotated += shift > 0
        seqs[sid] = seq
    if flipped:
        warnings.append(f"{flipped} sequence(s) reverse-complemented to match the reference '{ref_id}'.")
    if rotated:
        warnings.append(f"{rotated} mitogenome(s) rotated to start where '{ref_id}' starts.")
    return seqs, warnings


def align_sequences(
    sequences: Sequence[LoadedSequence],
    method: str = "auto",
    reference_id: Optional[str] = None,
    adjust_orientation: bool = True,
    circular_rotate: bool = False,
) -> Tuple[Dict[str, str], str, List[str]]:
    """
    Alinha sequências mitocondriais completas ou parciais.

    method:
      - 'auto': se já tiverem o mesmo comprimento, mantém como alinhadas; senão usa MAFFT (se disponível) ou star alignment.
      - 'none': exige sequências já alinhadas (ou preenche com gaps à direita se necessário).
      - 'mafft': usa MAFFT externo.
      - 'star': alinhamento guiado por referência em Python (ancorado por k-mer).
    """
    warnings: List[str] = []
    lengths = {s.raw_length for s in sequences}

    # equal lengths alone do not make an alignment (same-size fragments with an indel); gaps do
    if method == "auto" and len(lengths) == 1 and any("-" in s.sequence for s in sequences):
        return (
            {s.seq_id: s.sequence for s in sequences},
            "Pre-aligned (identical lengths)",
            warnings,
        )

    if method == "none":
        if len(lengths) == 1:
            return (
                {s.seq_id: s.sequence for s in sequences},
                "Pre-aligned (not realigned)",
                warnings,
            )
        max_len = max(lengths)
        warnings.append(
            f"Sequences of different lengths ({min(lengths)}–{max_len} bp) not realigned: padded with '-' on the right."
        )
        return (
            {s.seq_id: s.sequence.ljust(max_len, "-") for s in sequences},
            "Right padding (no aligner)",
            warnings,
        )

    mafft_bin = detect_mafft()
    if method == "mafft" or (method == "auto" and mafft_bin is not None):
        if mafft_bin is None:
            warnings.append(
                "MAFFT not found; using the reference-guided alignment."
            )
        else:
            try:
                if circular_rotate:
                    to_align, notes = _rotate_to_common_start(sequences, reference_id, adjust_orientation)
                else:
                    to_align, notes = {s.seq_id: s.sequence.replace("-", "") for s in sequences}, []
                with tempfile.TemporaryDirectory() as tmpdir:
                    in_fa = Path(tmpdir) / "input.fasta"
                    with open(in_fa, "w", encoding="utf-8") as fh:
                        for s in sequences:
                            fh.write(f">{s.seq_id}\n{to_align[s.seq_id]}\n")
                    cmd = [mafft_bin, "--auto", "--quiet"]
                    if adjust_orientation:
                        cmd.append("--adjustdirection")
                    cmd.append(str(in_fa))
                    res = subprocess.run(
                        cmd, capture_output=True, text=True, check=True, timeout=3600
                    )
                    aligned_recs = list(SeqIO.parse(io.StringIO(res.stdout), "fasta"))
                    aligned_map: Dict[str, str] = {}
                    for r in aligned_recs:
                        rid = r.id
                        if rid.startswith("_R_"):
                            rid = rid[3:]
                            warnings.append(
                                f"MAFFT reverse-complemented '{rid}'."
                            )
                        aligned_map[rid] = _clean_sequence(str(r.seq))
                    if len(aligned_map) == len(sequences):
                        return aligned_map, "MAFFT (--auto)", notes + warnings
            except Exception as exc:
                warnings.append(
                    f"MAFFT failed ({exc}); using the reference-guided alignment."
                )

    # Alinhamento guiado por referência (Center-Star com âncoras k-mer)
    ungapped_seqs = {s.seq_id: s.sequence.replace("-", "") for s in sequences}
    if reference_id and reference_id in ungapped_seqs:
        ref_id = reference_id
    else:
        # Escolhe a sequência mais longa como referência
        ref_id = max(ungapped_seqs.keys(), key=lambda sid: len(ungapped_seqs[sid]))

    ref_seq = ungapped_seqs[ref_id]
    k_val = 13 if len(ref_seq) >= 1000 else 9
    ref_index = _kmer_positions(ref_seq, k=k_val)

    pairwise_results: Dict[str, Tuple[str, str]] = {}
    rc_count = 0
    rot_count = 0
    for s in sequences:
        if s.seq_id == ref_id:
            continue
        q_seq = ungapped_seqs[s.seq_id]
        if adjust_orientation:
            q_seq, was_rc = _maybe_reverse_complement(q_seq, ref_index, k=k_val)
            if was_rc:
                rc_count += 1
        if circular_rotate:
            q_seq, shift = _rotate_circular_to_ref(q_seq, ref_seq, ref_index, k=k_val)
            if shift > 0:
                rot_count += 1
        aln_r, aln_q = _anchored_pairwise_align(ref_seq, q_seq, ref_index, k=k_val)
        pairwise_results[s.seq_id] = (aln_r, aln_q)

    if rc_count > 0:
        warnings.append(
            f"{rc_count} sequence(s) reverse-complemented to match the reference '{ref_id}'."
        )
    if rot_count > 0:
        warnings.append(
            f"{rot_count} mitogenome(s) rotated to start where '{ref_id}' starts."
        )

    msa = _merge_star_alignment(ref_id, ref_seq, pairwise_results)
    # Preserva ordem original das sequências
    ordered_msa = {s.seq_id: msa[s.seq_id] for s in sequences}
    return (
        ordered_msa,
        f"Reference-guided alignment (reference: {ref_id})",
        warnings,
    )


def _mark_terminal_gaps(seq: str) -> str:
    """Converte gaps '-' nas extremidades (sequências parciais) em '?'."""
    n = len(seq)
    left = 0
    while left < n and seq[left] == "-":
        left += 1
    right = n - 1
    while right >= left and seq[right] == "-":
        right -= 1
    if left == 0 and right == n - 1:
        return seq
    if left > right:
        return "?" * n
    return ("?" * left) + seq[left : right + 1] + ("?" * (n - 1 - right))


def _compute_distance_between(
    seq_a: str, seq_b: str, gap_as_fifth_state: bool = False
) -> Tuple[int, int]:
    """
    Calcula (número de diferenças, número de sítios válidos comparados) entre duas sequências.
    """
    valid = VALID_DNA | {"-"} if gap_as_fifth_state else VALID_DNA
    diffs = 0
    compared = 0
    for ca, cb in zip(seq_a, seq_b):
        if ca in valid and cb in valid:
            compared += 1
            if ca != cb:
                diffs += 1
    return diffs, compared


def group_haplotypes(seqs: List[str], gap_as_fifth_state: bool = False) -> Tuple[List[int], List[str], int]:
    """Haplotype of each sequence (index), sequence of each haplotype, and how many sequences fitted more
    than one haplotype because of their missing data.

    Missing or ambiguous bases are not differences: a sequence joins the haplotype it agrees with at every
    site both know. The most complete sequences define the haplotypes first; one that fits several goes to
    the most frequent. The haplotype sequence takes the known bases of its members."""
    if not seqs:
        return [], [], 0
    valid = VALID_DNA | {"-"} if gap_as_fifth_state else VALID_DNA
    codes = np.array([ord(c) for c in valid], dtype=np.uint8)
    arr = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(len(seqs), -1)
    known = np.isin(arr, codes)
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, s in enumerate(seqs):
        groups[s].append(i)
    missing = (~known).sum(axis=1)
    labels = [0] * len(seqs)
    if not missing.any():
        for h, members in enumerate(groups.values()):
            for i in members:
                labels[i] = h
        return labels, list(groups), 0

    cons: List[np.ndarray] = []
    cons_known: List[np.ndarray] = []
    sizes: List[int] = []
    ambiguous = 0
    for members in sorted(groups.values(), key=lambda m: (missing[m[0]], -len(m), m[0])):
        a, ok = arr[members[0]], known[members[0]]
        fits = [h for h in range(len(cons)) if not np.any((cons[h] != a) & cons_known[h] & ok)]
        if fits:
            h = max(fits, key=lambda x: (sizes[x], -x))
            ambiguous += len(members) if len(fits) > 1 else 0
            new = ok & ~cons_known[h]
            cons[h][new] = a[new]
            cons_known[h] |= ok
            sizes[h] += len(members)
        else:
            h = len(cons)
            cons.append(a.copy())
            cons_known.append(ok.copy())
            sizes.append(len(members))
        for i in members:
            labels[i] = h
    return labels, [c.tobytes().decode("ascii") for c in cons], ambiguous


def compute_diversity_stats(
    seqs: List[str], gap_as_fifth_state: bool = False, haplotypes: Optional[Sequence[int]] = None
) -> Tuple[DiversityStats, np.ndarray, Counter]:
    """Calcula métricas padrão de diversidade mitocondrial para um conjunto de sequências.

    haplotypes: haplotype of each sequence (group_haplotypes); worked out here when not given.
    With missing data, k and theta use at each site the number of sequences that have it, and
    Tajima's D uses only the sites present in every sequence."""
    n = len(seqs)
    L = len(seqs[0]) if seqs else 0
    valid_chars = VALID_DNA | {"-"} if gap_as_fifth_state else VALID_DNA

    if n == 0 or L == 0:
        empty = DiversityStats(
            n_sequences=n,
            analyzed_length=L,
            n_haplotypes=0,
            segregating_sites=0,
            parsimony_informative_sites=0,
            singleton_sites=0,
            haplotype_diversity=0.0,
            haplotype_diversity_sd=0.0,
            nucleotide_diversity=0.0,
            mean_pairwise_diff=0.0,
            watterson_theta_seq=0.0,
            watterson_theta_site=0.0,
            tajimas_d=None,
            gc_mean=0.0,
        )
        return empty, np.zeros((n, n), dtype=float), Counter()

    # Contagem de haplótipos
    hap_counts = Counter(group_haplotypes(seqs, gap_as_fifth_state)[0] if haplotypes is None else haplotypes)
    h = len(hap_counts)

    # Diversidade haplotípica (Nei 1987)
    if n > 1:
        freqs = [c / n for c in hap_counts.values()]
        sum_f2 = sum(f * f for f in freqs)
        sum_f3 = sum(f * f * f for f in freqs)
        hd = (n / (n - 1)) * (1.0 - sum_f2)
        var_hd = (2.0 / (n * (n - 1))) * (
            2.0 * (n - 2) * (sum_f3 - sum_f2 * sum_f2) + sum_f2 - sum_f2 * sum_f2
        )
        hd_sd = math.sqrt(max(0.0, var_hd))
    else:
        hd = 0.0
        hd_sd = 0.0

    # Sítios segregantes, PIS e singletons (vetorizado por coluna)
    segregating = 0
    pis = 0
    singletons = 0
    seg_complete = 0          # segregating sites present in every sequence, and their pairwise differences
    k_complete = 0.0
    k_sites = 0.0             # sum over sites of the mean pairwise difference / of 1/a1, at each site's n
    theta_sites = 0.0
    harmonic = np.concatenate([[0.0, 0.0], np.cumsum(1.0 / np.arange(1, max(n, 2)))])      # a1 of n sequences
    arr = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8).reshape(n, L)
    valid_codes = np.array([ord(c) for c in valid_chars], dtype=np.uint8)

    for col in range(L):
        col_vals = arr[:, col]
        mask = np.isin(col_vals, valid_codes)
        valid_col = col_vals[mask]
        if valid_col.size < 2:
            continue
        uniq, cnts = np.unique(valid_col, return_counts=True)
        if uniq.size > 1:
            segregating += 1
            m = int(valid_col.size)
            site_diff = (m * m - int(np.sum(cnts.astype(np.int64) ** 2))) / (m * (m - 1))
            k_sites += site_diff
            theta_sites += 1.0 / harmonic[m]
            if m == n:
                seg_complete += 1
                k_complete += site_diff
            if np.sum(cnts >= 2) >= 2:
                pis += 1
            else:
                singletons += 1

    # Matriz de distâncias par-a-par e mismatch distribution
    dist_mat = np.zeros((n, n), dtype=float)
    mismatch: Counter = Counter()
    total_pi_terms = 0.0
    n_pairs = n * (n - 1) // 2

    # Vetorização rápida quando todas as entradas são válidas (complete deletion)
    is_valid_mat = np.isin(arr, valid_codes)
    all_valid = bool(np.all(is_valid_mat))

    for i in range(n):
        for j in range(i + 1, n):
            if all_valid:
                d = int(np.sum(arr[i] != arr[j]))
                comp = L
            else:
                both = is_valid_mat[i] & is_valid_mat[j]
                comp = int(np.sum(both))
                d = int(np.sum((arr[i] != arr[j]) & both)) if comp > 0 else 0
            dist_mat[i, j] = d
            dist_mat[j, i] = d
            mismatch[d] += 1
            if comp > 0:
                total_pi_terms += d / comp

    k_mean = k_sites
    pi = (total_pi_terms / n_pairs) if n_pairs > 0 else 0.0

    # Watterson's theta e Tajima's D
    if n >= 2:
        a1 = sum(1.0 / i for i in range(1, n))
        theta_w_seq = theta_sites
        theta_w_site = theta_w_seq / L if L > 0 else 0.0
    else:
        a1 = 0.0
        theta_w_seq = 0.0
        theta_w_site = 0.0

    tajimas_d: Optional[float] = None
    if n >= 4 and seg_complete > 0 and a1 > 0:
        a2 = sum(1.0 / (i * i) for i in range(1, n))
        b1 = (n + 1.0) / (3.0 * (n - 1.0))
        b2 = (2.0 * (n * n + n + 3.0)) / (9.0 * n * (n - 1.0))
        c1 = b1 - (1.0 / a1)
        c2 = b2 - ((n + 2.0) / (a1 * n)) + (a2 / (a1 * a1))
        e1 = c1 / a1
        e2 = c2 / (a1 * a1 + a2)
        var_d = e1 * seg_complete + e2 * seg_complete * (seg_complete - 1)
        if var_d > 0:
            tajimas_d = (k_complete - seg_complete / a1) / math.sqrt(var_d)

    # GC% médio
    gc_vals = []
    for s in seqs:
        atgc = sum(s.count(b) for b in "ACGT")
        if atgc > 0:
            gc_vals.append(100.0 * (s.count("G") + s.count("C")) / atgc)
    gc_mean = float(np.mean(gc_vals)) if gc_vals else 0.0

    stats = DiversityStats(
        n_sequences=n,
        analyzed_length=L,
        n_haplotypes=h,
        segregating_sites=segregating,
        parsimony_informative_sites=pis,
        singleton_sites=singletons,
        haplotype_diversity=hd,
        haplotype_diversity_sd=hd_sd,
        nucleotide_diversity=pi,
        mean_pairwise_diff=k_mean,
        watterson_theta_seq=theta_w_seq,
        watterson_theta_site=theta_w_site,
        tajimas_d=tajimas_d,
        gc_mean=gc_mean,
    )
    return stats, dist_mat, mismatch


def _compute_pairwise_fst(
    sample_ids: List[str],
    sample_to_pop: Dict[str, str],
    dist_mat: np.ndarray,
    analyzed_length: int,
) -> pd.DataFrame:
    """
    Calcula matriz de Fst par-a-par aproximado (Hudson et al. 1992) entre populações:
    Fst = 1 - (pi_within / pi_between), com valores truncados em [0, 1] na coluna exibida.
    """
    pops = sorted({sample_to_pop[sid] for sid in sample_ids})
    if len(pops) < 2 or analyzed_length == 0:
        return pd.DataFrame(index=pops, columns=pops, dtype=float).fillna(0.0)

    pop_indices: Dict[str, List[int]] = {p: [] for p in pops}
    for idx, sid in enumerate(sample_ids):
        pop_indices[sample_to_pop[sid]].append(idx)

    # pi médio intra-populacional (em diferenças brutas, já que L cancela)
    within: Dict[str, float] = {}
    for p, idxs in pop_indices.items():
        if len(idxs) < 2:
            within[p] = float("nan")       # undefined with a single sample
        else:
            vals = [
                dist_mat[idxs[a], idxs[b]]
                for a in range(len(idxs))
                for b in range(a + 1, len(idxs))
            ]
            within[p] = float(np.mean(vals)) if vals else 0.0

    mat = pd.DataFrame(0.0, index=pops, columns=pops)
    for i, p1 in enumerate(pops):
        for j in range(i + 1, len(pops)):
            p2 = pops[j]
            idx1 = pop_indices[p1]
            idx2 = pop_indices[p2]
            between_vals = [dist_mat[a, b] for a in idx1 for b in idx2]
            d_xy = float(np.mean(between_vals)) if between_vals else 0.0
            hw = 0.5 * (within[p1] + within[p2])
            if math.isnan(hw):
                fst = float("nan")
            elif d_xy > 0:
                fst = 1.0 - (hw / d_xy)
                fst = max(0.0, min(1.0, fst))
            else:
                fst = 0.0
            mat.loc[p1, p2] = round(fst, 4) if not math.isnan(fst) else fst
            mat.loc[p2, p1] = mat.loc[p1, p2]
    return mat


FST_PERMUTATIONS = 999


def _hudson_fst_raw(D: np.ndarray, in_a: np.ndarray) -> float:
    """Untruncated Hudson Fst of a two-population distance matrix; in_a marks population A."""
    a, b = np.where(in_a)[0], np.where(~in_a)[0]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    wa = D[np.ix_(a, a)][np.triu_indices(len(a), 1)].mean()
    wb = D[np.ix_(b, b)][np.triu_indices(len(b), 1)].mean()
    dxy = D[np.ix_(a, b)].mean()
    return 1.0 - 0.5 * (wa + wb) / dxy if dxy > 0 else float("nan")


def _pairwise_fst_pvalues(sample_ids: List[str], sample_to_pop: Dict[str, str], dist_mat: np.ndarray,
                          permutations: int = FST_PERMUTATIONS, seed: int = 12345) -> pd.DataFrame:
    """P(Fst >= observed) when the individuals of the two populations are permuted (Hudson, Boos &
    Kaplan 1992): (count + 1) / (permutations + 1). NaN when a population has fewer than 2 sequences."""
    pops = sorted({sample_to_pop[sid] for sid in sample_ids})
    idx = {p: [i for i, sid in enumerate(sample_ids) if sample_to_pop[sid] == p] for p in pops}
    out = pd.DataFrame(np.nan, index=pops, columns=pops)
    rng = np.random.default_rng(seed)
    for i, p1 in enumerate(pops):
        for p2 in pops[i + 1:]:
            members = idx[p1] + idx[p2]
            D = dist_mat[np.ix_(members, members)]
            lab = np.array([True] * len(idx[p1]) + [False] * len(idx[p2]))
            obs = _hudson_fst_raw(D, lab)
            if math.isnan(obs):
                continue
            hits = 0
            for _ in range(permutations):
                perm = rng.permutation(lab)
                v = _hudson_fst_raw(D, perm)
                hits += (not math.isnan(v)) and v >= obs - 1e-12
            out.loc[p1, p2] = out.loc[p2, p1] = (hits + 1) / (permutations + 1)
    return out


def analyze_mitochondrial_sequences(
    aligned_sequences: Dict[str, str],
    sample_to_population: Dict[str, str],
    alignment_method_used: str = "Pre-aligned",
    start_pos: int = 1,
    end_pos: Optional[int] = None,
    gap_policy: str = "complete_deletion",
    max_missing_fraction: float = 0.05,
    ignore_terminal_gaps: bool = True,
    initial_warnings: Optional[List[str]] = None,
) -> AnalysisResult:
    """
    Executa filtragem de sítios, colapso em haplótipos, matriz de distâncias e
    estatísticas de genética de populações.

    gap_policy:
      - 'complete_deletion': remove qualquer coluna com gap, N ou base ambígua (padrão PopART).
      - 'missing_threshold': mantém colunas com fração de missing/gaps <= max_missing_fraction.
      - 'fifth_state': trata gaps internos '-' como 5º estado; remove colunas com ambiguidades/terminais > max_missing_fraction.
    """
    warnings = list(initial_warnings or [])
    sample_ids = list(aligned_sequences.keys())
    aln_len = len(next(iter(aligned_sequences.values())))

    # Valida recorte de janela (1-based inclusivo)
    start_pos = max(1, min(start_pos, aln_len))
    end_pos = aln_len if end_pos is None else max(start_pos, min(end_pos, aln_len))

    windowed: Dict[str, str] = {}
    for sid in sample_ids:
        sub = aligned_sequences[sid][start_pos - 1 : end_pos]
        if ignore_terminal_gaps:
            sub = _mark_terminal_gaps(sub)
        windowed[sid] = sub

    win_len = end_pos - start_pos + 1
    n_seqs = len(sample_ids)
    gap_as_fifth = gap_policy == "fifth_state"
    valid_for_col = VALID_DNA | {"-"} if gap_as_fifth else VALID_DNA

    # Determina colunas mantidas
    kept_indices: List[int] = []
    kept_positions: List[int] = []
    effective_max_missing = (
        0.0 if gap_policy == "complete_deletion" else max_missing_fraction
    )

    mat_chars = [windowed[sid] for sid in sample_ids]
    for col in range(win_len):
        invalid_cnt = sum(1 for s in mat_chars if s[col] not in valid_for_col)
        if (invalid_cnt / n_seqs) <= effective_max_missing:
            kept_indices.append(col)
            kept_positions.append(start_pos + col)

    if not kept_indices:
        raise ValueError(
            "No site left after the gap / missing-data filters. To mix complete genomes with "
            "partial sequences, (1) restrict the window to the overlapping region, or "
            "(2) use 'Allow missing data' with a higher threshold."
        )

    dropped = win_len - len(kept_indices)
    if dropped > 0:
        warnings.append(
            f"{dropped} site(s) removed by the gap/ambiguity filter "
            f"({len(kept_indices)} of {win_len} sites kept in the window {start_pos}–{end_pos})."
        )

    filtered_sequences: Dict[str, str] = {}
    for sid in sample_ids:
        seq = windowed[sid]
        filtered_sequences[sid] = "".join(seq[i] for i in kept_indices)

    # Identifica sítios polimórficos entre as colunas mantidas
    var_local_indices: List[int] = []
    variable_positions: List[int] = []
    filt_list = [filtered_sequences[sid] for sid in sample_ids]
    for idx_k in range(len(kept_indices)):
        alleles = {s[idx_k] for s in filt_list if s[idx_k] in valid_for_col}
        if len(alleles) > 1:
            var_local_indices.append(idx_k)
            variable_positions.append(kept_positions[idx_k])

    n_missing_cells = sum(1 for s in filt_list for ch in s if ch not in valid_for_col)
    if n_missing_cells:
        warnings.append(
            f"{n_missing_cells} missing/ambiguous base(s) kept by the missing-data threshold: they do not count as "
            "differences, so a sequence joins the haplotype it agrees with at every site both have. "
            "Tajima's D uses only the sites present in every sequence of the group."
        )

    # Colapsa em haplótipos únicos
    labels, hap_seqs, n_ambiguous = group_haplotypes(filt_list, gap_as_fifth)
    label_of = dict(zip(sample_ids, labels))
    members_of: Dict[int, List[str]] = defaultdict(list)
    for sid in sample_ids:
        members_of[label_of[sid]].append(sid)
    if n_ambiguous:
        warnings.append(
            f"{n_ambiguous} sequence(s) fit more than one haplotype because of their missing data and were put in the "
            "most frequent one: the number of haplotypes and Hd depend on this choice. Lower the missing-data "
            "threshold or restrict the window to avoid it."
        )

    sorted_groups = sorted(
        ((hap_seqs[h], members) for h, members in members_of.items()), key=lambda kv: (-len(kv[1]), kv[1][0])
    )

    populations = sorted({sample_to_population.get(sid, "Pop1") for sid in sample_ids})
    haplotypes: List[HaplotypeInfo] = []
    sample_to_haplotype: Dict[str, str] = {}

    for idx_h, (hseq, members) in enumerate(sorted_groups, start=1):
        hid = f"H{idx_h}"
        var_seq = "".join(hseq[i] for i in var_local_indices) if var_local_indices else ""
        pop_cnt: Dict[str, int] = Counter(
            sample_to_population.get(m, "Pop1") for m in members
        )
        haplotypes.append(
            HaplotypeInfo(
                haplotype_id=hid,
                sequence=hseq,
                variable_sequence=var_seq,
                sample_ids=members,
                count=len(members),
                population_counts=dict(pop_cnt),
            )
        )
        for m in members:
            sample_to_haplotype[m] = hid

    # Matriz de distâncias mutacionais entre haplótipos
    h_ids = [h.haplotype_id for h in haplotypes]
    n_hap = len(haplotypes)
    h_dist = np.zeros((n_hap, n_hap), dtype=int)
    for i in range(n_hap):
        for j in range(i + 1, n_hap):
            d, _ = _compute_distance_between(
                haplotypes[i].sequence,
                haplotypes[j].sequence,
                gap_as_fifth_state=gap_as_fifth,
            )
            h_dist[i, j] = d
            h_dist[j, i] = d
    hap_dist_df = pd.DataFrame(h_dist, index=h_ids, columns=h_ids)

    # Estatísticas globais
    overall_stats, sample_dist_mat, mismatch_counts = compute_diversity_stats(
        filt_list, gap_as_fifth_state=gap_as_fifth, haplotypes=labels
    )

    # Estatísticas por população
    pop_rows = []
    for pop in populations:
        pop_seqs = [
            filtered_sequences[sid]
            for sid in sample_ids
            if sample_to_population.get(sid, "Pop1") == pop
        ]
        p_stats, _, _ = compute_diversity_stats(
            pop_seqs, gap_as_fifth_state=gap_as_fifth,
            haplotypes=[label_of[sid] for sid in sample_ids if sample_to_population.get(sid, "Pop1") == pop],
        )
        pop_rows.append(
            {
                "Population": pop,
                "n": p_stats.n_sequences,
                "Haplotypes (h)": p_stats.n_haplotypes,
                "Segregating sites (S)": p_stats.segregating_sites,
                "Hd": round(p_stats.haplotype_diversity, 4),
                "Hd SD": round(p_stats.haplotype_diversity_sd, 4),
                "π": round(p_stats.nucleotide_diversity, 6),
                "k": round(p_stats.mean_pairwise_diff, 3),
                "Tajima's D": (
                    round(p_stats.tajimas_d, 4)
                    if p_stats.tajimas_d is not None
                    else np.nan
                ),
            }
        )
    pop_stats_df = pd.DataFrame(pop_rows)

    # differences per site both sequences have: raw counts would shrink with the missing data
    usable = np.isin(np.frombuffer("".join(filt_list).encode("ascii"), dtype=np.uint8).reshape(n_seqs, -1),
                     [ord(c) for c in valid_for_col]).astype(np.int64)
    dist_per_site = sample_dist_mat / np.maximum(usable @ usable.T, 1)
    pairwise_fst = _compute_pairwise_fst(
        sample_ids,
        {sid: sample_to_population.get(sid, "Pop1") for sid in sample_ids},
        dist_per_site,
        len(kept_indices),
    )
    fst_p = _pairwise_fst_pvalues(
        sample_ids, {sid: sample_to_population.get(sid, "Pop1") for sid in sample_ids}, dist_per_site,
    ) if len(set(sample_to_population.get(sid, "Pop1") for sid in sample_ids)) >= 2 else pd.DataFrame()

    return AnalysisResult(
        aligned_sequences={sid: windowed[sid] for sid in sample_ids},
        filtered_sequences=filtered_sequences,
        kept_positions=kept_positions,
        variable_positions=variable_positions,
        haplotypes=haplotypes,
        sample_to_haplotype=sample_to_haplotype,
        sample_to_population={
            sid: sample_to_population.get(sid, "Pop1") for sid in sample_ids
        },
        populations=populations,
        haplotype_distance_matrix=hap_dist_df,
        sample_distance_matrix=sample_dist_mat,
        sample_ids_order=sample_ids,
        overall_stats=overall_stats,
        population_stats=pop_stats_df,
        pairwise_fst=pairwise_fst,
        mismatch_counts=mismatch_counts,
        alignment_method_used=alignment_method_used,
        warnings=warnings,
        pairwise_fst_pvalues=fst_p,
    )


def build_polymorphic_sites_table(result: AnalysisResult) -> pd.DataFrame:
    """
    Constrói tabela de sítios variáveis estilo DnaSP (mostrando '.' quando a base
    coincide com o haplótipo de referência H1).
    """
    if not result.variable_positions:
        return pd.DataFrame({"Haplotype": [h.haplotype_id for h in result.haplotypes]})

    ref_var = result.haplotypes[0].variable_sequence
    rows = []
    for idx, h in enumerate(result.haplotypes):
        row = {"Haplotype": h.haplotype_id, "n": h.count}
        for pos, base, ref_base in zip(
            result.variable_positions, h.variable_sequence, ref_var
        ):
            row[str(pos)] = base if idx == 0 else ("." if base == ref_base else base)
        rows.append(row)
    return pd.DataFrame(rows)


def export_haplotypes_fasta(result: AnalysisResult) -> str:
    """Exporta as sequências únicas dos haplótipos em formato FASTA."""
    lines = []
    for h in result.haplotypes:
        pop_summary = ";".join(
            f"{p}={c}" for p, c in sorted(h.population_counts.items())
        )
        lines.append(f">{h.haplotype_id} n={h.count} [{pop_summary}]")
        # Quebra em linhas de 80 caracteres
        for i in range(0, len(h.sequence), 80):
            lines.append(h.sequence[i : i + 80])
    return "\n".join(lines) + "\n"


def export_popart_nexus(result: AnalysisResult) -> str:
    """
    Exporta arquivo NEXUS pronto para importação no PopART, contendo blocos
    DATA (haplótipos) e TRAITS (frequência por população).
    """
    n_tax = len(result.haplotypes)
    n_char = result.overall_stats.analyzed_length
    pops = result.populations

    lines = [
        "#NEXUS",
        "",
        "BEGIN DATA;",
        f"  DIMENSIONS NTAX={n_tax} NCHAR={n_char};",
        "  FORMAT DATATYPE=DNA MISSING=? GAP=-;",
        "  MATRIX",
    ]
    for h in result.haplotypes:
        lines.append(f"    {h.haplotype_id:<10} {h.sequence}")
    lines.extend(["  ;", "END;", ""])

    if pops:
        safe_pops = [re.sub(r"[^A-Za-z0-9_]", "_", p) for p in pops]
        lines.extend(
            [
                "BEGIN TRAITS;",
                f"  Dimensions NTRAITS={len(pops)};",
                "  Format labels=yes missing=? separator=Comma;",
                f"  TraitLabels {' '.join(safe_pops)};",
                "  Matrix",
            ]
        )
        for h in result.haplotypes:
            counts = ",".join(str(h.population_counts.get(p, 0)) for p in pops)
            lines.append(f"    {h.haplotype_id:<10} {counts}")
        lines.extend(["  ;", "END;", ""])

    return "\n".join(lines)


def generate_example_dataset(mode: str = "partial_coi") -> Tuple[str, str]:
    """
    Gera um dataset mitocondrial sintético realista (FASTA + CSV de populações)
    com estrutura filogeográfica (expansão em estrela + linhagens divergentes + ciclo/reticulação).

    mode:
      - 'partial_coi': 36 sequências de 658 pb (região COI mitocondrial) em 4 bacias/populações
      - 'complete_mito': 18 genomas mitocondriais completos (~16.500 pb) em 3 populações
      - 'mixed_partial_complete': mistura de mitogenomas completos e fragmentos parciais (teste de alinhamento)
    """
    rng = np.random.default_rng(42)
    bases = np.array(list("ACGT"))
    # Composição típica de DNA mitocondrial de vertebrados (AT-rich ~56%)
    probs = [0.31, 0.27, 0.15, 0.27]

    def mutate(seq: str, positions: Sequence[int]) -> str:
        arr = list(seq)
        trans = {"A": "G", "G": "A", "C": "T", "T": "C"}
        for p in positions:
            arr[p] = trans[arr[p]]
        return "".join(arr)

    if mode == "complete_mito":
        length = 16500
        ancestral = "".join(rng.choice(bases, size=length, p=probs))
        # Linhagens de mitogenoma com mutações realistas espalhadas pelo genoma
        h_seqs = {
            "H1": ancestral,
            "H2": mutate(ancestral, [120, 4500]),
            "H3": mutate(ancestral, [980]),
            "H4": mutate(ancestral, [120, 4500, 8210, 12100]),
            "H5": mutate(ancestral, [3100, 6200, 9900, 14200, 15800]),
            "H6": mutate(ancestral, [3100, 6200, 9900, 14200, 15800, 16120]),
            "H7": mutate(ancestral, [3100, 6200, 9900, 14200, 15800, 7700, 11300]),
            "H8": mutate(ancestral, [980, 120]),  # cria reticulação com H1-H2-H3!
        }
        assignments = [
            ("H1", "Amazonia", 4),
            ("H1", "Parana", 1),
            ("H2", "Amazonia", 2),
            ("H2", "Parana", 2),
            ("H3", "Amazonia", 2),
            ("H4", "Parana", 2),
            ("H5", "SaoFrancisco", 2),
            ("H6", "SaoFrancisco", 2),
            ("H7", "SaoFrancisco", 1),
            ("H8", "Parana", 1),
        ]
    elif mode == "mixed_partial_complete":
        length = 2400
        ancestral = "".join(rng.choice(bases, size=length, p=probs))
        h_seqs = {
            "H1": ancestral,
            "H2": mutate(ancestral, [950]),
            "H3": mutate(ancestral, [950, 1180]),
            "H4": mutate(ancestral, [1040, 1290]),
            "H5": mutate(ancestral, [1040, 1290, 1410]),
        }
        # Algumas sequências são completas (2400 pb) e outras são parciais (região 700..1650)
        fasta_lines = []
        csv_lines = ["sequence_id,population"]
        idx = 1
        plan = [
            ("H1", "North", True),
            ("H1", "North", False),
            ("H1", "Centre", False),
            ("H2", "North", True),
            ("H2", "Centre", False),
            ("H2", "Centre", False),
            ("H3", "Centre", True),
            ("H3", "South", False),
            ("H4", "South", True),
            ("H4", "South", False),
            ("H5", "South", False),
            ("H5", "South", True),
        ]
        for hname, pop, is_full in plan:
            tag = "complete" if is_full else "partial"
            sid = f"Mito_{idx:02d}|{pop}|{tag}"
            seq = h_seqs[hname] if is_full else h_seqs[hname][700:1650]
            fasta_lines.append(f">{sid}\n{seq}")
            csv_lines.append(f"{sid},{pop}")
            idx += 1
        return "\n".join(fasta_lines) + "\n", "\n".join(csv_lines) + "\n"
    else:
        # partial_coi (658 pb) — padrão barcode mitocondrial
        length = 658
        ancestral = "".join(rng.choice(bases, size=length, p=probs))
        h_seqs = {
            "H1": ancestral,
            "H2": mutate(ancestral, [45]),
            "H3": mutate(ancestral, [112]),
            "H4": mutate(ancestral, [45, 112]),  # homoplasia/ciclo com H1, H2, H3
            "H5": mutate(ancestral, [230, 410]),
            "H6": mutate(ancestral, [230, 410, 505]),
            "H7": mutate(ancestral, [318, 490, 601]),
            "H8": mutate(ancestral, [318, 490, 601, 55]),
            "H9": mutate(ancestral, [318, 490, 601, 55, 189, 540]),
            "H10": mutate(ancestral, [45, 580]),
        }
        assignments = [
            ("H1", "Basin_North", 6),
            ("H1", "Basin_Centre", 3),
            ("H1", "Basin_East", 1),
            ("H2", "Basin_North", 3),
            ("H2", "Basin_Centre", 2),
            ("H3", "Basin_Centre", 3),
            ("H4", "Basin_Centre", 2),
            ("H4", "Basin_East", 1),
            ("H5", "Basin_East", 4),
            ("H6", "Basin_East", 2),
            ("H7", "Basin_South", 4),
            ("H8", "Basin_South", 3),
            ("H9", "Basin_South", 1),
            ("H10", "Basin_North", 1),
        ]

    fasta_lines = []
    csv_lines = ["sequence_id,population"]
    counter = 1
    for hname, pop, n_rep in assignments:
        for _ in range(n_rep):
            sid = f"Sample_{counter:02d}|{pop}"
            fasta_lines.append(f">{sid}\n{h_seqs[hname]}")
            csv_lines.append(f"{sid},{pop}")
            counter += 1

    return "\n".join(fasta_lines) + "\n", "\n".join(csv_lines) + "\n"
