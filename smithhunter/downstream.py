"""Downstream analyses: seed similarity to known miRNAs (miRBase), conservation in other mitochondrial genomes
and inverse correlation with nuclear RNA-seq."""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from .io_utils import (
    dna_to_rna,
    fasta_id_from_header,
    read_fasta,
    read_fasta_dict,
    reverse_complement,
    rna_to_dna,
    sample_id_from_path,
)
from .quantification import clean_target_id


# -------------------------
# 1. Comparação de Seed e Sequência com miRBase / MirGeneDB
# -------------------------
def _hamming(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def compare_with_mirbase(
    smith_fasta: Path,
    mirbase_fasta: Path,
    max_seed_mismatches: int = 1,
    min_full_identity: float = 0.75,
    max_hits_per_smith: int = 10,
) -> list[dict]:
    """
    Compara cada smithRNA (região seed nt 2-8 e sequência completa) contra um FASTA
    de miRNAs maduros conhecidos (ex.: mature.fa do miRBase ou MirGeneDB).
    """
    smith_recs = read_fasta(smith_fasta)
    mir_recs = read_fasta(mirbase_fasta)
    if not smith_recs or not mir_recs:
        return []

    # Pré-indexa miRNAs por 4-mers dentro da seed para acelerar bancos grandes (>40k miRNAs)
    mir_data: list[tuple[str, str, str, str]] = []
    seed_prefix_index: dict[str, list[int]] = defaultdict(list)
    seed_suffix_index: dict[str, list[int]] = defaultdict(list)

    for idx, (h, s) in enumerate(mir_recs):
        rna = dna_to_rna(s)
        if len(rna) < 8:
            continue
        seed = rna[1:8]  # posições 2-8 (7 nt)
        mid = fasta_id_from_header(h)
        mir_data.append((mid, h, rna, seed))
        pos_idx = len(mir_data) - 1
        seed_prefix_index[seed[:3]].append(pos_idx)
        seed_suffix_index[seed[3:]].append(pos_idx)

    hits: list[dict] = []
    for sh, ss in smith_recs:
        s_rna = dna_to_rna(ss)
        if len(s_rna) < 8:
            continue
        s_id = fasta_id_from_header(sh)
        s_seed = s_rna[1:8]

        # Se max_seed_mismatches <= 1, pelo menos a primeira metade (3 nt) OU a segunda metade (4 nt) da seed bate exato
        if max_seed_mismatches <= 1:
            cand_indices = set(seed_prefix_index.get(s_seed[:3], [])) | set(seed_suffix_index.get(s_seed[3:], []))
        else:
            cand_indices = set(range(len(mir_data)))

        smith_hits: list[dict] = []
        for idx in cand_indices:
            mid, mfull, m_rna, m_seed = mir_data[idx]
            seed_mm = _hamming(s_seed, m_seed)
            min_len = min(len(s_rna), len(m_rna))
            full_matches = sum(1 for a, b in zip(s_rna[:min_len], m_rna[:min_len]) if a == b)
            full_id = full_matches / max(1, min_len)

            if seed_mm <= max_seed_mismatches or full_id >= min_full_identity:
                if seed_mm == 0:
                    match_class = "Exact seed (7/7)"
                elif seed_mm == 1:
                    match_class = "Seed 1-mismatch (6/7)"
                else:
                    match_class = "Global identity"
                smith_hits.append(
                    {
                        "cluster_id": s_id,
                        "smith_seq": s_rna,
                        "smith_seed": s_seed,
                        "mirna_id": mid,
                        "mirna_description": mfull,
                        "mirna_seed": m_seed,
                        "seed_mismatches": seed_mm,
                        "full_identity_pct": round(full_id * 100.0, 1),
                        "match_class": match_class,
                    }
                )

        smith_hits.sort(key=lambda r: (r["seed_mismatches"], -r["full_identity_pct"]))
        hits.extend(smith_hits[:max_hits_per_smith])

    hits.sort(key=lambda r: (r["seed_mismatches"], -r["full_identity_pct"], r["cluster_id"]))
    return hits


# -------------------------
# 2. Conservação Evolutiva em mtDNAs de Outras Espécies
# -------------------------
def _best_circular_match(query_dna: str, genome_dna: str, k: int = 6) -> tuple[int, int, str]:
    """
    Encontra o melhor alinhamento sem gaps de `query_dna` em `genome_dna` (circular, fitas + e -).
    Retorna (melhor_mismatches, pos_1based_no_genoma, strand).
    """
    qlen = len(query_dna)
    glen = len(genome_dna)
    if qlen == 0 or glen < qlen:
        return qlen, 0, "+"

    best_mm = qlen
    best_pos = 0
    best_strand = "+"

    for strand, q in (("+", query_dna), ("-", reverse_complement(query_dna))):
        circ = genome_dna + genome_dna[: qlen - 1]
        # Índice k-mer rápido nas 3 fatias (início, meio, fim) da query
        offsets = sorted({0, max(0, qlen // 2 - k // 2), max(0, qlen - k)})
        cand_starts: set[int] = set()
        for off in offsets:
            sub = q[off : off + k]
            start_find = 0
            while True:
                idx = circ.find(sub, start_find)
                if idx == -1:
                    break
                st = idx - off
                if 0 <= st < glen:
                    cand_starts.add(st)
                start_find = idx + 1

        # Se nenhum k-mer bateu (alta divergência), faz varredura rápida apenas se genoma <= 40 kb
        if not cand_starts and glen <= 40000:
            cand_starts = set(range(glen))

        for st in cand_starts:
            window = circ[st : st + qlen]
            mm = _hamming(q, window)
            if mm < best_mm:
                best_mm = mm
                best_pos = st + 1
                best_strand = strand
                if best_mm == 0:
                    return 0, best_pos, best_strand

    return best_mm, best_pos, best_strand


def compare_cross_species_mtdna(
    smith_fasta: Path,
    species_mito_fastas: list[Path],
    max_mismatches: int = 3,
) -> tuple[list[dict], dict[str, dict[str, float]]]:
    """
    Avalia conservação de sequência dos smithRNAs nos genomas mitocondriais de outras espécies.
    Retorna:
      - rows: tabela detalhada por (smithRNA, espécie)
      - identity_matrix: {cluster_id: {especie: identity_pct}}
    """
    smith_recs = read_fasta(smith_fasta)
    if not smith_recs or not species_mito_fastas:
        return [], {}

    rows: list[dict] = []
    identity_matrix: dict[str, dict[str, float]] = {fasta_id_from_header(h): {} for h, _ in smith_recs}

    for sp_path in species_mito_fastas:
        sp_name = sample_id_from_path(sp_path)
        sp_seqs = read_fasta_dict(sp_path, use_short_id=True)
        if not sp_seqs:
            continue
        genome = max(sp_seqs.values(), key=len).upper().replace("U", "T")

        for sh, ss in smith_recs:
            cid = fasta_id_from_header(sh)
            q_dna = rna_to_dna(ss)
            mm, pos1, strand = _best_circular_match(q_dna, genome)
            id_pct = round(((len(q_dna) - mm) / max(1, len(q_dna))) * 100.0, 1)
            conserved = mm <= int(max_mismatches)
            identity_matrix[cid][sp_name] = id_pct
            rows.append(
                {
                    "cluster_id": cid,
                    "species": sp_name,
                    "identity_pct": id_pct,
                    "mismatches": mm,
                    "strand": strand,
                    "position_1based": pos1,
                    "conserved": conserved,
                }
            )

    return rows, identity_matrix


# -------------------------
# 3. Integração com RNA-seq Nuclear (Correlação Inversa)
# -------------------------
def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _ranks(vals: list[float]) -> list[float]:
    indexed = sorted(enumerate(vals), key=lambda t: t[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def integrate_nuclear_rnaseq(
    preds_rows: list[dict],
    smith_diff_rows: list[dict],
    rnaseq_rows: list[dict],
    target_col: str,
    lfc_col: str,
    padj_col: str | None = None,
    smith_lfc_thresh: float = 0.5,
    mrna_lfc_thresh: float = 0.5,
) -> tuple[list[dict], dict]:
    """
    Cruza alvos nucleares preditos com dados de expressão diferencial do RNA-seq nuclear
    para identificar pares com correlação inversa (smithRNA ↑ -> mRNA alvo ↓, ou vice-versa).
    """
    smith_lfc_map: dict[str, float] = {}
    for r in smith_diff_rows:
        cid = str(r.get("cluster_id", ""))
        val = r.get("log2FC")
        if cid and val is not None and not (isinstance(val, float) and math.isnan(val)):
            smith_lfc_map[cid] = float(val)

    mrna_map: dict[str, tuple[float, float | None, str]] = {}
    for r in rnaseq_rows:
        raw_id = str(r.get(target_col, "")).strip()
        if not raw_id:
            continue
        val = r.get(lfc_col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue
        try:
            lfc = float(val)
        except (TypeError, ValueError):
            continue
        padj_val: float | None = None
        if padj_col and r.get(padj_col) is not None:
            try:
                p = float(r[padj_col])
                if not math.isnan(p):
                    padj_val = p
            except (TypeError, ValueError):
                pass
        for key in {raw_id, clean_target_id(raw_id)}:
            if key:
                mrna_map[key] = (lfc, padj_val, raw_id)

    merged: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    xs: list[float] = []
    ys: list[float] = []

    for p in preds_rows:
        cid = str(p.get("cluster_id", ""))
        tid = str(p.get("target_id", ""))
        tdesc = str(p.get("target_description", tid))
        if cid not in smith_lfc_map:
            continue
        if (cid, tid) in seen_pairs:
            continue

        # UTRs extracted from transcripts carry their coordinates (ID__start_end); the RNA-seq table has the ID
        match = next((mrna_map[k] for k in (tid, clean_target_id(tdesc), clean_target_id(tid), tid.split("__")[0],
                                             clean_target_id(tdesc.split("__")[0])) if k and k in mrna_map), None)
        if match is None:
            continue

        seen_pairs.add((cid, tid))
        s_lfc = smith_lfc_map[cid]
        m_lfc, m_padj, orig_gene = match
        xs.append(s_lfc)
        ys.append(m_lfc)

        if s_lfc >= smith_lfc_thresh and m_lfc <= -mrna_lfc_thresh:
            quad = "Anti-correlated (smithRNA ↑ / Target ↓)"
            anti = True
        elif s_lfc <= -smith_lfc_thresh and m_lfc >= mrna_lfc_thresh:
            quad = "Anti-correlated (smithRNA ↓ / Target ↑)"
            anti = True
        elif s_lfc >= smith_lfc_thresh and m_lfc >= mrna_lfc_thresh:
            quad = "Co-upregulated (↑ / ↑)"
            anti = False
        elif s_lfc <= -smith_lfc_thresh and m_lfc <= -mrna_lfc_thresh:
            quad = "Co-downregulated (↓ / ↓)"
            anti = False
        else:
            quad = "Unchanged / NS"
            anti = False

        merged.append(
            {
                "cluster_id": cid,
                "target_id": tid,
                "rnaseq_gene": orig_gene,
                "smith_log2FC": round(s_lfc, 4),
                "mrna_log2FC": round(m_lfc, 4),
                "mrna_padj": round(m_padj, 6) if m_padj is not None else None,
                "energy": p.get("energy"),
                "quadrant": quad,
                "is_anticorrelated": anti,
            }
        )

    merged.sort(key=lambda r: (not r["is_anticorrelated"], -(abs(r["smith_log2FC"]) + abs(r["mrna_log2FC"]))))
    summary = {
        "n_pairs": len(merged),
        "n_anticorrelated": sum(1 for r in merged if r["is_anticorrelated"]),
        "pearson_r": round(_pearson(xs, ys), 4) if _pearson(xs, ys) is not None else None,
        "spearman_rho": round(_spearman(xs, ys), 4) if _spearman(xs, ys) is not None else None,
    }
    return merged, summary
