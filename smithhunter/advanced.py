"""Advanced smithRNA analyses: stem-loop RT-qPCR primers, isomiRs/NTAs, RNA editing,
tRF subtyping, retrograde mito-nuclear enrichment, network centrality, and synteny."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Iterable

from .alignment import MappedRead
from .annotation import MitoFeature, best_feature, load_mito_annotation
from .io_utils import (
    dna_to_rna,
    extract_circular_subseq,
    fasta_id_from_header,
    read_fasta_dict,
    reverse_complement,
    rna_to_dna,
)
from .quantification import clean_target_id
from .targets import evaluate_precursor_hairpins

# Universal stem-loop RT-qPCR scaffold (Chen et al., 2005 / Kramer, 2011)
STEM_LOOP_BACKBONE = "GTCGTATCCAGTGCAGGGTCCGAGGTATTCGCACTGGATACGAC"
UNIVERSAL_REVERSE_PRIMER = "GTGCAGGGTCCGAGGT"

# Curated core panel of conserved nuclear-encoded mitochondrial genes
# (OXPHOS Complexes I–V, mt-ribosome, mtDNA replication/transcription, fission/fusion, import)
CORE_MITOCARTA_GENES: frozenset[str] = frozenset(
    {
        # Complex I (NADH dehydrogenase)
        "NDUFA1", "NDUFA2", "NDUFA3", "NDUFA4", "NDUFA5", "NDUFA6", "NDUFA7", "NDUFA8",
        "NDUFA9", "NDUFA10", "NDUFA11", "NDUFA12", "NDUFA13", "NDUFAB1", "NDUFB1", "NDUFB2",
        "NDUFB3", "NDUFB4", "NDUFB5", "NDUFB6", "NDUFB7", "NDUFB8", "NDUFB9", "NDUFB10",
        "NDUFB11", "NDUFC1", "NDUFC2", "NDUFS1", "NDUFS2", "NDUFS3", "NDUFS4", "NDUFS5",
        "NDUFS6", "NDUFS7", "NDUFS8", "NDUFV1", "NDUFV2", "NDUFV3",
        # Complex II (Succinate dehydrogenase)
        "SDHA", "SDHB", "SDHC", "SDHD",
        # Complex III (Ubiquinol-cytochrome c reductase)
        "UQCRB", "UQCRC1", "UQCRC2", "UQCRFS1", "UQCRH", "UQCRQ", "UQCR10", "UQCR11", "CYC1", "CYCS",
        # Complex IV (Cytochrome c oxidase)
        "COX4I1", "COX4I2", "COX5A", "COX5B", "COX6A1", "COX6B1", "COX6C", "COX7A1",
        "COX7A2", "COX7B", "COX7C", "COX8A", "SCO1", "SCO2", "SURF1", "COX10", "COX11", "COX15",
        # Complex V (ATP synthase)
        "ATP5F1A", "ATP5F1B", "ATP5F1C", "ATP5F1D", "ATP5F1E", "ATP5PB", "ATP5MC1",
        "ATP5MC2", "ATP5MC3", "ATP5PD", "ATP5PF", "ATP5PO", "ATP5ME", "ATP5MF", "ATP5MG",
        # mtDNA replication, transcription & translation
        "TFAM", "TFB1M", "TFB2M", "POLG", "POLG2", "POLRMT", "TWNK", "SSBP1", "MTERF1",
        "TUFM", "TSFM", "GFM1", "MRPL1", "MRPL2", "MRPL3", "MRPL4", "MRPL10", "MRPL11",
        "MRPL12", "MRPL13", "MRPL14", "MRPL15", "MRPL16", "MRPL19", "MRPL20", "MRPL23",
        "MRPS2", "MRPS5", "MRPS6", "MRPS7", "MRPS9", "MRPS10", "MRPS11", "MRPS12", "MRPS15",
        # Import, dynamics, stress & TCA cycle
        "TOMM20", "TOMM22", "TOMM40", "TOMM70", "TIMM23", "TIMM44", "TIMM50", "HSPA9", "HSPD1",
        "MFN1", "MFN2", "OPA1", "DNM1L", "FIS1", "PINK1", "PRKN", "VDAC1", "VDAC2", "VDAC3",
        "SLC25A4", "SLC25A5", "SLC25A6", "CS", "ACO2", "IDH2", "IDH3A", "OGDH", "MDH2", "FH",
        "SOD2", "PRDX3", "LONP1", "CLPP", "CLPX", "PPARGC1A", "NRF1", "NFE2L2", "SIRT3",
    }
)


# -------------------------
# 1. Experimental Validation: Stem-Loop RT-qPCR Primer & Northern/ISH Probe Designer
# -------------------------
def estimate_tm(seq: str) -> float:
    """Estimates oligo melting temperature (°C) using salt-adjusted Wallace/Marmur-Doty formula."""
    s = rna_to_dna(seq.strip())
    n = len(s)
    if n == 0:
        return 0.0
    a = s.count("A")
    t = s.count("T")
    g = s.count("G")
    c = s.count("C")
    if n < 14:
        return round(2.0 * (a + t) + 4.0 * (g + c), 1)
    gc_pct = ((g + c) / n) * 100.0
    # Standard salt-adjusted formula (50 mM Na+)
    tm = 64.9 + 41.0 * (g + c - 16.4) / n
    # Clamp sanity for very short/long oligos
    return round(max(20.0, min(95.0, tm if n >= 14 else 64.9 + 0.41 * gc_pct)), 1)


def gc_content(seq: str) -> float:
    s = rna_to_dna(seq.strip())
    if not s:
        return 0.0
    return round(((s.count("G") + s.count("C")) / len(s)) * 100.0, 1)


def design_stem_loop_primers(
    smith_records: list[tuple[str, str]],
    target_tm: float = 60.0,
) -> list[dict]:
    """
    Designs stem-loop RT-qPCR primers (Chen et al., 2005) and complementary Northern/ISH probes
    for candidate smithRNAs:
      - Stem-loop RT primer: universal hairpin backbone + 6-nt 3' reverse complement
      - Specific forward primer: 5' sequence (excluding 3' 6-nt overlap) with 5' GC clamp tuned to ~60 °C
      - Universal reverse primer: GTGCAGGGTCCGAGGT
      - Northern/ISH probe: full reverse complement DNA/LNA oligo
    """
    tail_pool = "GCGCACACGCTAGCG"
    designs: list[dict] = []

    for header, seq in smith_records:
        cid = fasta_id_from_header(header)
        dna = rna_to_dna(seq.strip())
        if len(dna) < 14:
            continue

        # 3' 6-nt overhang for specific RT priming
        anchor_3p = dna[-6:]
        rt_primer = STEM_LOOP_BACKBONE + reverse_complement(anchor_3p)

        # Forward primer core = 5' portion excluding the 6-nt RT overlap
        fwd_core = dna[:-6] if len(dna) > 16 else dna[:-4]
        fwd_primer = fwd_core
        t_idx = 0
        while estimate_tm(fwd_primer) < (target_tm - 1.5) and len(fwd_primer) < 26 and t_idx < len(tail_pool):
            fwd_primer = tail_pool[t_idx] + fwd_primer
            t_idx += 1

        probe = reverse_complement(dna)

        designs.append(
            {
                "cluster_id": cid,
                "mature_rna_5to3": dna_to_rna(dna),
                "length_nt": len(dna),
                "stem_loop_rt_primer": rt_primer,
                "forward_primer": fwd_primer,
                "forward_tm_C": estimate_tm(fwd_primer),
                "forward_gc_pct": gc_content(fwd_primer),
                "universal_reverse_primer": UNIVERSAL_REVERSE_PRIMER,
                "reverse_tm_C": estimate_tm(UNIVERSAL_REVERSE_PRIMER),
                "northern_ish_probe": probe,
                "probe_tm_C": estimate_tm(probe),
                "probe_gc_pct": gc_content(probe),
            }
        )

    return designs


# -------------------------
# 2. isomiR, 5' Seed Shifting, 3' Non-Templated Additions (NTAs) & RNA Editing / SNVs
# -------------------------
def analyze_isomirs_and_editing(
    reads: Iterable[MappedRead],
    clusters_rows: list[dict],
    mito_seqs: dict[str, str],
    min_edit_freq: float = 0.05,
    min_alt_reads: int = 3,
) -> tuple[list[dict], list[dict]]:
    """
    Analyzes per-cluster isomiR heterogeneity (5' seed shifting, 3' length variation,
    3' non-templated U/A additions) and recurrent RNA editing / SNVs (e.g., A-to-I / A>G, C-to-U).
    Returns (isomir_summary_rows, editing_snv_rows).
    """
    by_chrom_strand: dict[tuple[str, str], list[dict]] = defaultdict(list)
    cluster_reads: dict[str, list[MappedRead]] = defaultdict(list)
    cluster_meta: dict[str, dict] = {}

    for row in clusters_rows:
        cid = str(row["cluster_id"])
        cluster_meta[cid] = row
        by_chrom_strand[(str(row["chrom"]), str(row["strand"]))].append(row)

    # Assign reads (MappedRead or (MappedRead, count)) to the cluster they overlap most, same strand,
    # >= 50% of the read inside it (the clustering rule)
    for item in reads:
        r, w = item if isinstance(item, tuple) else (item, 1)
        genome_len = len(mito_seqs.get(r.chrom, "")) if mito_seqs else 0
        cands = by_chrom_strand.get((r.chrom, r.strand))
        if not cands:
            continue
        best_cid: str | None = None
        best_ov = 0
        shift = 0
        for row in cands:
            # a cluster across the origin ends past the genome length: the read may lie on its second half
            for k in ((0, genome_len) if genome_len and int(row["end"]) > genome_len else (0,)):
                ov = min(r.end + k, int(row["end"])) - max(r.start + k, int(row["start"]))
                if ov > best_ov:
                    best_ov, shift = ov, k
                    best_cid = str(row["cluster_id"])
        if best_cid is not None and best_ov >= 0.5 * (r.end - r.start):
            if shift:
                r = MappedRead(r.chrom, r.start + shift, r.end + shift, r.strand, r.seq_rna, r.read_name, r.sample)
            cluster_reads[best_cid].append((r, w))

    default_chrom = next(iter(mito_seqs.keys())) if mito_seqs else ""
    isomir_rows: list[dict] = []
    editing_rows: list[dict] = []

    for cid, meta in cluster_meta.items():
        rlist = cluster_reads.get(cid, [])
        total = sum(w for _, w in rlist)
        if total == 0:
            continue

        chrom = str(meta["chrom"])
        strand = str(meta["strand"])
        peak_5p = int(meta["peak_5p"])
        peak_3p = int(meta["peak_3p"])
        rep_seq_dna = rna_to_dna(str(meta.get("rep_seq", "")))
        ref_genome = mito_seqs.get(chrom) or mito_seqs.get(default_chrom, "")

        # Extract genomic reference template spanning canonical locus + 3 nt 3' overhang
        canon_len = len(rep_seq_dna)
        if ref_genome and canon_len > 0:
            if strand == "+":
                ref_canon = extract_circular_subseq(ref_genome, peak_5p, peak_5p + canon_len, "+")
            else:
                ref_canon = extract_circular_subseq(ref_genome, peak_5p - canon_len + 1, peak_5p + 1, "-")
        else:
            ref_canon = rep_seq_dna

        canonical_cnt = 0
        shift_5p_cnt = 0
        var_3p_cnt = 0
        nta_u_cnt = 0
        nta_a_cnt = 0
        nta_other_cnt = 0
        distinct_5p: set[int] = set()
        distinct_seqs: set[str] = set()

        # Per-position base counts relative to canonical 5' start (for RNA editing / SNV scan)
        pos_counts: list[Counter[str]] = [Counter() for _ in range(max(canon_len, 1))]

        for r, w in rlist:
            rdna = rna_to_dna(r.seq_rna)
            distinct_5p.add(r.pos_5p)
            distinct_seqs.add(rdna)

            shifted_5p = r.pos_5p != peak_5p
            shifted_3p = r.pos_3p != peak_3p
            if shifted_5p:
                shift_5p_cnt += w
            if shifted_3p:
                var_3p_cnt += w
            if not shifted_5p and not shifted_3p:
                canonical_cnt += w

            # Check 3' non-templated addition (mismatch at final 1–2 bases of biological 3' end vs genomic reference)
            if ref_genome and len(rdna) >= 10:
                if strand == "+":
                    ref_for_read = extract_circular_subseq(ref_genome, r.start, r.start + len(rdna), "+")
                else:
                    ref_for_read = extract_circular_subseq(ref_genome, r.end - len(rdna), r.end, "-")

                if len(ref_for_read) == len(rdna) and rdna[-1] != ref_for_read[-1]:
                    tail_base = rdna[-1]
                    if tail_base == "T":
                        nta_u_cnt += w
                    elif tail_base == "A":
                        nta_a_cnt += w
                    else:
                        nta_other_cnt += w

            # Accumulate base frequencies for reads aligned at canonical 5' end (clean positional frame)
            if r.pos_5p == peak_5p and len(rdna) >= canon_len:
                for p_idx in range(canon_len):
                    base = rdna[p_idx]
                    if base in ("A", "C", "G", "T"):
                        pos_counts[p_idx][base] += w

        nta_total = nta_u_cnt + nta_a_cnt + nta_other_cnt
        isomir_rows.append(
            {
                "cluster_id": cid,
                "total_reads": total,
                "n_distinct_isoforms": len(distinct_seqs),
                "n_distinct_5p_ends": len(distinct_5p),
                "canonical_pct": round((canonical_cnt / total) * 100.0, 2),
                "seed_shift_5p_pct": round((shift_5p_cnt / total) * 100.0, 2),
                "var_3p_pct": round((var_3p_cnt / total) * 100.0, 2),
                "nta_3p_total_pct": round((nta_total / total) * 100.0, 2),
                "nta_3p_U_pct": round((nta_u_cnt / total) * 100.0, 2),
                "nta_3p_A_pct": round((nta_a_cnt / total) * 100.0, 2),
                "nta_3p_other_pct": round((nta_other_cnt / total) * 100.0, 2),
            }
        )

        # Call recurrent RNA editing / SNVs relative to reference mtDNA
        for p_idx in range(min(canon_len, len(ref_canon))):
            ref_b = ref_canon[p_idx]
            if ref_b not in ("A", "C", "G", "T"):
                continue
            counts_p = pos_counts[p_idx]
            depth = sum(counts_p.values())
            if depth < min_alt_reads:
                continue
            for alt_b, alt_cnt in counts_p.items():
                if alt_b == ref_b:
                    continue
                freq = alt_cnt / depth
                if alt_cnt >= min_alt_reads and freq >= min_edit_freq:
                    ref_rna = "U" if ref_b == "T" else ref_b
                    alt_rna = "U" if alt_b == "T" else alt_b
                    sub_label = f"{ref_rna}>{alt_rna}"
                    # a mismatch to the reference: editing, heteroplasmy, NUMT reads and sequencing
                    # errors all look alike here; only the substitution type is suggestive
                    if ref_b == "A" and alt_b == "G":
                        edit_class = "A>G mismatch (possible A-to-I editing)"
                    elif ref_b == "C" and alt_b == "T":
                        edit_class = "C>U mismatch (possible C-to-U editing)"
                    else:
                        edit_class = f"mismatch ({sub_label})"
                    pos_1 = p_idx + 1
                    editing_rows.append(
                        {
                            "cluster_id": cid,
                            "pos_in_smithrna": pos_1,
                            "in_seed_2_8": 2 <= pos_1 <= 8,
                            "ref_base": ref_rna,
                            "alt_base": alt_rna,
                            "substitution": sub_label,
                            "edit_class": edit_class,
                            "alt_reads": alt_cnt,
                            "depth": depth,
                            "frequency_pct": round(freq * 100.0, 2),
                        }
                    )

    isomir_rows.sort(key=lambda r: -r["total_reads"])
    editing_rows.sort(key=lambda r: (not r["in_seed_2_8"], -r["frequency_pct"], -r["alt_reads"]))
    return isomir_rows, editing_rows


# -------------------------
# 3. Fine-Grained tRF / rRF Subtype Classification
# -------------------------
def classify_trf_subtypes(
    clusters_rows: list[dict],
    mito_features: list[MitoFeature],
    genome_len: int | None = None,
) -> list[dict]:
    """
    Classifies mitochondrial smithRNAs into fine-grained origin subtypes:
      - tRNA overlaps: 5'-tRF, 5'-tRF-half, 3'-tRF, 3'-tRF-half, i-tRF, tRF-antisense
      - rRNA overlaps: 5'-rRF, 3'-rRF, i-rRF, rRF-antisense
      - PCG / D-loop / Intergenic
    """
    out: list[dict] = []
    for row in clusters_rows:
        item = dict(row)
        c_start = int(item.get("start", 0))
        c_end = int(item.get("end", c_start + 1))
        c_strand = str(item.get("strand", "+"))
        c_len = max(1, c_end - c_start)

        best_feat, best_ov = best_feature(c_start, c_end, c_strand, mito_features, genome_len)
        if best_feat is None or best_ov <= 0:
            item["sncrna_subtype"] = "Intergenic"
            out.append(item)
            continue

        same_strand = best_feat.strand == c_strand
        f_len = max(1, best_feat.end - best_feat.start)

        if best_feat.strand == "+":
            dist_5p = c_start - best_feat.start
            dist_3p = best_feat.end - c_end
        else:
            dist_5p = best_feat.end - c_end
            dist_3p = c_start - best_feat.start

        if best_feat.feature_type == "tRNA":
            if not same_strand:
                subtype = "tRF-antisense"
            elif dist_5p <= 5:
                subtype = "5'-tRF-half" if c_len >= 28 else "5'-tRF"
            elif dist_3p <= 5:
                subtype = "3'-tRF-half" if c_len >= 28 else "3'-tRF"
            else:
                subtype = "i-tRF"
        elif best_feat.feature_type == "rRNA":
            if not same_strand:
                subtype = "rRF-antisense"
            elif dist_5p <= max(10, int(0.05 * f_len)):
                subtype = "5'-rRF"
            elif dist_3p <= max(10, int(0.05 * f_len)):
                subtype = "3'-rRF"
            else:
                subtype = "i-rRF"
        elif best_feat.feature_type == "PCG":
            subtype = "PCG-sense" if same_strand else "PCG-antisense"
        elif best_feat.feature_type == "D-loop":
            subtype = "D-loop"
        else:
            subtype = best_feat.feature_type

        item["sncrna_subtype"] = subtype
        out.append(item)
    return out


# -------------------------
# 4. Retrograde Mito-Nuclear Signaling Enrichment Test (Exact Fisher Test)
# -------------------------
def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact_greater(a: int, b: int, c: int, d: int) -> tuple[float, float]:
    """
    Exact one-sided Fisher test (H1: odds ratio > 1, enrichment) on a 2x2 table:
      [[a, b],
       [c, d]]
    Returns (odds_ratio, p_value).
    """
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    if total == 0 or row1 == 0 or col1 == 0:
        return 1.0, 1.0

    # Haldane-Anscombe adjustment for display when a cell is 0
    if b == 0 or c == 0:
        odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
    else:
        odds_ratio = (a * d) / (b * c)

    max_k = min(row1, col1)
    denom = _log_comb(total, col1)
    pval = 0.0
    for k in range(a, max_k + 1):
        p = math.exp(_log_comb(row1, k) + _log_comb(row2, col1 - k) - denom)
        pval += p
    return round(odds_ratio, 4), min(1.0, max(0.0, pval))


def test_retrograde_enrichment(
    predicted_targets: list[str],
    background_genes: list[str] | None = None,
    mitocarta_genes: set[str] | frozenset[str] | None = None,
    default_background_size: int = 20000,
) -> dict:
    """
    Tests whether predicted nuclear targets of smithRNAs are statistically enriched
    in nuclear-encoded mitochondrial genes (retrograde mito-nuclear signaling hypothesis).
    """
    mito_panel = {g.strip().upper() for g in (mitocarta_genes or CORE_MITOCARTA_GENES) if g.strip()}
    pred_clean = {clean_target_id(t).upper() for t in predicted_targets if clean_target_id(t)}

    matched_mito = sorted(pred_clean & mito_panel)
    a = len(matched_mito)
    b = len(pred_clean) - a

    if background_genes:
        bg_clean = {clean_target_id(g).upper() for g in background_genes if clean_target_id(g)} | pred_clean
        bg_mito = bg_clean & mito_panel
        c = max(0, len(bg_mito) - a)
        d = max(0, (len(bg_clean) - len(bg_mito)) - b)
        bg_total = len(bg_clean)
        bg_mito_total = len(bg_mito)
    else:
        bg_total = max(default_background_size, len(pred_clean) + len(mito_panel))
        bg_mito_total = max(len(mito_panel), a)
        c = max(0, bg_mito_total - a)
        d = max(0, (bg_total - bg_mito_total) - b)

    odds_ratio, pval = fisher_exact_greater(a, b, c, d)
    obs_pct = (a / max(1, len(pred_clean))) * 100.0
    exp_pct = (bg_mito_total / max(1, bg_total)) * 100.0

    return {
        "n_predicted_targets": len(pred_clean),
        "n_retrograde_hits": a,
        "observed_pct": round(obs_pct, 3),
        "expected_pct": round(exp_pct, 3),
        "background_size": bg_total,
        "mitocarta_panel_size": len(mito_panel),
        "odds_ratio": odds_ratio,
        "fisher_pvalue": round(pval, 6),
        "significant_005": pval <= 0.05,
        "matched_genes": matched_mito,
    }


# -------------------------
# 5. Regulatory Network Centrality & Convergent Nuclear Targets (Brandes Algorithm)
# -------------------------
def analyze_network_topology(
    preds_rows: list[dict],
    min_convergent_regulators: int = 2,
) -> tuple[list[dict], list[dict]]:
    """
    Computes bipartite regulatory network centrality metrics (degree, normalized Brandes
    betweenness centrality, mean MFE, hub score) and identifies convergent nuclear targets
    co-regulated by multiple distinct smithRNAs.
    Returns (smith_hub_rows, convergent_target_rows).
    """
    adj: dict[str, set[str]] = defaultdict(set)
    smith_to_targets: dict[str, dict[str, float]] = defaultdict(dict)
    target_to_smiths: dict[str, dict[str, float]] = defaultdict(dict)
    target_desc: dict[str, str] = {}

    for r in preds_rows:
        cid = str(r.get("cluster_id", "")).strip()
        tid = str(r.get("target_id", "")).strip()
        if not cid or not tid:
            continue
        energy = float(r["energy"]) if r.get("energy") is not None else -15.0
        s_node = f"S::{cid}"
        t_node = f"T::{tid}"
        adj[s_node].add(t_node)
        adj[t_node].add(s_node)
        if tid not in smith_to_targets[cid] or energy < smith_to_targets[cid][tid]:
            smith_to_targets[cid][tid] = energy
        if cid not in target_to_smiths[tid] or energy < target_to_smiths[tid][cid]:
            target_to_smiths[tid][cid] = energy
        target_desc.setdefault(tid, str(r.get("target_description", tid)))

    nodes = list(adj.keys())
    n_nodes = len(nodes)
    betweenness: dict[str, float] = {v: 0.0 for v in nodes}

    # Exact Brandes unweighted betweenness centrality (cap for very large graphs to stay fast)
    if 3 <= n_nodes <= 1500:
        for s in nodes:
            stack: list[str] = []
            pred: dict[str, list[str]] = {v: [] for v in nodes}
            sigma: dict[str, float] = {v: 0.0 for v in nodes}
            dist: dict[str, int] = {v: -1 for v in nodes}
            sigma[s] = 1.0
            dist[s] = 0
            queue: list[str] = [s]
            q_head = 0
            while q_head < len(queue):
                v = queue[q_head]
                q_head += 1
                stack.append(v)
                for w in adj[v]:
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta: dict[str, float] = {v: 0.0 for v in nodes}
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    if sigma[w] > 0:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != s:
                    betweenness[w] += delta[w]

        norm_factor = max(1.0, (n_nodes - 1) * (n_nodes - 2))
        for v in betweenness:
            betweenness[v] = round(betweenness[v] / norm_factor, 6)

    smith_hubs: list[dict] = []
    for cid, tmap in smith_to_targets.items():
        deg = len(tmap)
        mean_mfe = sum(tmap.values()) / max(1, deg)
        best_mfe = min(tmap.values())
        bw = betweenness.get(f"S::{cid}", 0.0)
        hub_score = round(deg * abs(mean_mfe) / 20.0, 3)
        smith_hubs.append(
            {
                "cluster_id": cid,
                "degree_targets": deg,
                "betweenness": bw,
                "mean_mfe": round(mean_mfe, 2),
                "best_mfe": round(best_mfe, 2),
                "hub_score": hub_score,
            }
        )
    smith_hubs.sort(key=lambda r: (-r["degree_targets"], -r["betweenness"], r["mean_mfe"]))

    convergent: list[dict] = []
    for tid, smap in target_to_smiths.items():
        n_reg = len(smap)
        if n_reg < min_convergent_regulators:
            continue
        mean_mfe = sum(smap.values()) / n_reg
        best_mfe = min(smap.values())
        convergent.append(
            {
                "target_id": tid,
                "target_description": target_desc.get(tid, tid),
                "n_regulators": n_reg,
                "betweenness": betweenness.get(f"T::{tid}", 0.0),
                "mean_mfe": round(mean_mfe, 2),
                "best_mfe": round(best_mfe, 2),
                "regulating_smithrnas": ", ".join(sorted(smap.keys())),
            }
        )
    convergent.sort(key=lambda r: (-r["n_regulators"], r["best_mfe"], -r["betweenness"]))
    return smith_hubs, convergent


# -------------------------
# 6. Cross-Species Synteny & Precursor Structural Conservation
# -------------------------
def enrich_conservation_with_synteny_and_structure(
    conservation_rows: list[dict],
    ref_clusters_rows: list[dict],
    species_mito_fastas: dict[str, Path],
    species_annot_files: dict[str, Path],
    out_dir: Path,
    flank: int = 50,
    run_rnafold: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    """
    Enriches cross-species sequence conservation rows with:
      1. Mitochondrial gene synteny (compares ortholog feature_type/gene against reference locus)
      2. Orthologous precursor hairpin MFE via RNAfold (when enabled and RNAfold is available)
    """
    ref_map = {str(r["cluster_id"]): r for r in ref_clusters_rows}
    sp_len: dict[str, int] = {}
    for sp, fa in species_mito_fastas.items():
        seqs = read_fasta_dict(fa, use_short_id=True) if fa and Path(fa).exists() else {}
        sp_len[sp] = max((len(v) for v in seqs.values()), default=0)
    sp_features: dict[str, list[MitoFeature]] = {}
    for sp, apath in species_annot_files.items():
        if apath and apath.exists():
            sp_features[sp] = load_mito_annotation(apath)

    enriched: list[dict] = []
    by_species_fold: dict[str, list[dict]] = defaultdict(list)

    for row in conservation_rows:
        item = dict(row)
        cid = str(item["cluster_id"])
        sp = str(item["species"])
        pos1 = int(item.get("position_1based") or 0)
        strand = str(item.get("strand", "+"))
        ref_row = ref_map.get(cid, {})
        q_len = int(ref_row.get("rep_len", 22))
        start0 = max(0, pos1 - 1)
        end0 = start0 + q_len

        feats = sp_features.get(sp, [])
        if feats and pos1 > 0:
            # same rule as the reference smithRNAs: largest circular overlap, ties to the same strand
            best_f, _ = best_feature(start0, end0, strand, feats, sp_len.get(sp) or None)
            sp_ftype = best_f.feature_type if best_f else "Intergenic"
            sp_gene = best_f.name if best_f else "Intergenic"
            ref_ftype = str(ref_row.get("mito_feature_type", ""))
            ref_gene = str(ref_row.get("mito_gene", ""))
            syntenic = bool(ref_ftype and sp_ftype == ref_ftype and (not ref_gene or ref_gene.lower() == sp_gene.lower() or sp_ftype == "tRNA"))
            item["ortholog_feature_type"] = sp_ftype
            item["ortholog_gene"] = sp_gene
            item["syntenic_conserved"] = syntenic
        else:
            item["ortholog_feature_type"] = None
            item["ortholog_gene"] = None
            item["syntenic_conserved"] = None

        item["ortholog_precursor_mfe"] = None
        item["ortholog_hairpin_like"] = None
        enriched.append(item)

        if run_rnafold and item.get("conserved") and pos1 > 0 and sp in species_mito_fastas:
            by_species_fold[sp].append(
                {
                    "cluster_id": f"{cid}__{sp}",
                    "chrom": sp,
                    "start": start0,
                    "end": end0,
                    "strand": strand,
                }
            )

    if run_rnafold and by_species_fold:
        mfe_lookup: dict[tuple[str, str], tuple[float, bool]] = {}
        for sp, fold_rows in by_species_fold.items():
            sp_fa = species_mito_fastas.get(sp)
            if not sp_fa or not sp_fa.exists():
                continue
            try:
                res = evaluate_precursor_hairpins(
                    clusters_rows=fold_rows,
                    mito_fasta=sp_fa,
                    out_dir=out_dir / f"ortho_fold_{sp}",
                    flank_up=flank,
                    flank_down=flank,
                    log_fn=log_fn,
                )
                for r in res:
                    orig_cid = r.cluster_id.rsplit("__", 1)[0]
                    mfe_lookup[(orig_cid, sp)] = (round(r.mfe, 2), r.hairpin_like)
            except Exception as e:
                if log_fn:
                    log_fn(f"Skipping ortholog RNAfold for {sp}: {e}")

        for item in enriched:
            hit = mfe_lookup.get((str(item["cluster_id"]), str(item["species"])))
            if hit:
                item["ortholog_precursor_mfe"] = hit[0]
                item["ortholog_hairpin_like"] = hit[1]

    return enriched
