"""Strand-specific genomic quantification, RPM normalization, PyDESeq2 / Welch DE, and GO enrichment."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable

from .alignment import count_bam_mapped_reads, iter_bam_alignments
from .io_utils import sample_id_from_path

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None

try:
    from gprofiler import GProfiler
    GP_AVAILABLE = True
except Exception:
    GProfiler = None
    GP_AVAILABLE = False

try:
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats
    PYDESEQ2_AVAILABLE = True
except Exception:
    DeseqDataSet = None
    DeseqStats = None
    PYDESEQ2_AVAILABLE = False

_GENE_TAG_RE = re.compile(r"(?:\bgene=|\bgene_symbol:|\bGN=)([A-Za-z0-9._-]+)")
_PIPE_ACC_RE = re.compile(r"^(?:ref|gb|emb|dbj|sp|tr)\|([^|]+)\|")
_VERSIONED_ACC_RE = re.compile(r"^((?:ENS[A-Z]*[GTP]|NM_|NR_|XM_|XR_|NC_)[A-Za-z0-9_]+)\.\d+$")


def count_bam_overlaps_for_clusters(
    bam_paths: list[Path],
    clusters_meta: list[dict],
    log_fn: Callable[[str], None] | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """
    Counts reads in each BAM file overlapping smithRNA cluster loci on the same reference
    and strand (+/-). Multi-overlapping reads are assigned to the cluster with maximum overlap.
    Returns (counts {cluster_id: {sample_id: count}}, lib_sizes {sample_id: total_mapped_reads}).
    """
    by_chrom_strand: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    counts: dict[str, dict[str, int]] = {}
    samples: list[str] = []
    lib_sizes: dict[str, int] = {}

    for p in bam_paths:
        sid = sample_id_from_path(p)
        if sid not in samples:
            samples.append(sid)

    for row in clusters_meta:
        cid = str(row["cluster_id"])
        chrom = str(row["chrom"])
        strand = str(row["strand"])
        start = int(row["start"])
        end = int(row["end"])
        by_chrom_strand[(chrom, strand)].append((start, end, cid))
        counts[cid] = {s: 0 for s in samples}

    for key in by_chrom_strand:
        by_chrom_strand[key].sort(key=lambda item: (item[0], item[1]))

    for bam_path in bam_paths:
        sid = sample_id_from_path(bam_path)
        if log_fn:
            log_fn(f"Counting strand-specific genomic overlaps in {bam_path.name} (sample: {sid})...")
        total_mapped = 0
        for read in iter_bam_alignments(bam_path, sample_name=sid, log_fn=log_fn):
            total_mapped += 1
            intervals = by_chrom_strand.get((read.chrom, read.strand))
            if not intervals:
                continue
            best_cid: str | None = None
            best_ov = 0
            for c_start, c_end, cid in intervals:
                if c_start >= read.end:
                    break
                if c_end <= read.start:
                    continue
                ov = min(read.end, c_end) - max(read.start, c_start)
                if ov > best_ov:
                    best_ov = ov
                    best_cid = cid
            if best_cid is not None:
                counts[best_cid][sid] += 1

        lib_sizes[sid] = total_mapped if total_mapped > 0 else count_bam_mapped_reads(bam_path)

    return counts, lib_sizes


def count_collapsed_for_clusters(
    collapsed: list,
    clusters_meta: list[dict],
    sample_names: list[str],
    genome_lengths: dict[str, int] | None = None,
    min_read_overlap: float = 0.5,
) -> dict[str, dict[str, int]]:
    """Reads of each cluster per sample from collapsed alignments [(MappedRead, count)]: same strand,
    at least `min_read_overlap` of the read inside the cluster (the clustering rule), circular
    coordinates; a read fitting several clusters goes to the one it overlaps most."""
    from .annotation import circular_overlap
    by_cs: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    counts: dict[str, dict[str, int]] = {}
    for row in clusters_meta:
        cid = str(row["cluster_id"])
        by_cs[(str(row["chrom"]), str(row["strand"]))].append((int(row["start"]), int(row["end"]), cid))
        counts[cid] = {s: 0 for s in sample_names}
    for r, w in collapsed:
        best, best_ov = None, 0
        L = (genome_lengths or {}).get(r.chrom)
        for c_start, c_end, cid in by_cs.get((r.chrom, r.strand), ()):
            ov = circular_overlap(r.start, r.end, c_start, c_end, L)
            if ov > best_ov:
                best, best_ov = cid, ov
        if best is not None and best_ov >= min_read_overlap * (r.end - r.start):
            counts[best][r.sample] = counts[best].get(r.sample, 0) + w
    return counts


def compute_rpm(
    counts: dict[str, dict[str, int]],
    sample_names: list[str],
    library_sizes: dict[str, int],
) -> dict[str, dict[str, float]]:
    """Computes Reads Per Million (RPM) normalized by actual library size."""
    rpm: dict[str, dict[str, float]] = {}
    for cid, row in counts.items():
        rpm[cid] = {}
        for s in sample_names:
            denom = library_sizes.get(s, 0)
            if denom <= 0:
                denom = sum(counts[k].get(s, 0) for k in counts) or 1
            rpm[cid][s] = (row.get(s, 0) / float(denom)) * 1e6
    return rpm


def benjamini_hochberg(pvalues: list[float | None]) -> list[float | None]:
    """Computes Benjamini-Hochberg adjusted p-values (FDR)."""
    indexed = [(i, float(p)) for i, p in enumerate(pvalues) if p is not None and not math.isnan(p)]
    m = len(indexed)
    out: list[float | None] = [None] * len(pvalues)
    if m == 0:
        return out

    indexed.sort(key=lambda item: item[1])
    adjusted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        pval = indexed[rank_idx][1]
        val = min(running_min, (pval * m) / rank)
        running_min = val
        adjusted[rank_idx] = min(1.0, max(0.0, val))

    for (orig_idx, _), adj in zip(indexed, adjusted):
        out[orig_idx] = adj
    return out


def _welch_pvalue(x: list[float], y: list[float]) -> float | None:
    """Two-sided Welch's t-test p-value when >= 2 replicates exist per group."""
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return None

    if scipy_stats is not None:
        try:
            res = scipy_stats.ttest_ind(x, y, equal_var=False)
            p = float(res.pvalue)
            return None if math.isnan(p) else p
        except Exception:
            pass

    mx = sum(x) / nx
    my = sum(y) / ny
    vx = sum((v - mx) ** 2 for v in x) / (nx - 1)
    vy = sum((v - my) ** 2 for v in y) / (ny - 1)
    se = math.sqrt(vx / nx + vy / ny)
    if se == 0.0:
        return 1.0 if mx == my else 0.0
    t_stat = abs(mx - my) / se
    return math.erfc(t_stat / math.sqrt(2.0))


def compute_differential_expression(
    rpm: dict[str, dict[str, float]],
    group1: list[str],
    group2: list[str],
    pseudocount: float = 1.0,
) -> list[dict]:
    """
    Computes meanRPM_G1, meanRPM_G2, log2FC (Group 2 vs Group 1), Welch's t-test p-value
    (when >= 2 replicates per group), and Benjamini-Hochberg FDR (padj).
    """
    rows: list[dict] = []
    pvals: list[float | None] = []

    for cid, sample_map in rpm.items():
        vals1 = [float(sample_map.get(s, 0.0)) for s in group1]
        vals2 = [float(sample_map.get(s, 0.0)) for s in group2]
        m1 = (sum(vals1) / len(vals1)) if vals1 else 0.0
        m2 = (sum(vals2) / len(vals2)) if vals2 else 0.0
        log2fc = math.log2((m2 + pseudocount) / (m1 + pseudocount))

        l1 = [math.log2(v + pseudocount) for v in vals1]
        l2 = [math.log2(v + pseudocount) for v in vals2]
        pval = _welch_pvalue(l1, l2) if (len(l1) >= 2 and len(l2) >= 2) else None
        pvals.append(pval)

        rows.append(
            {
                "cluster_id": cid,
                "meanRPM_G1": round(m1, 3),
                "meanRPM_G2": round(m2, 3),
                "log2FC": round(log2fc, 4),
                "pvalue": round(pval, 6) if pval is not None else None,
                "de_method": "Welch_RPM",
            }
        )

    padjs = benjamini_hochberg(pvals)
    for row, padj in zip(rows, padjs):
        row["padj"] = round(padj, 6) if padj is not None else None

    rows.sort(key=lambda r: (-abs(r["log2FC"]), -(r["meanRPM_G1"] + r["meanRPM_G2"])))
    return rows


def compute_pydeseq2_differential(
    counts: dict[str, dict[str, int]],
    rpm: dict[str, dict[str, float]],
    group1: list[str],
    group2: list[str],
    log_fn: Callable[[str], None] | None = None,
) -> tuple[list[dict], str]:
    """
    Runs Negative Binomial differential expression via PyDESeq2 (DESeq2 Wald test + dispersion
    shrinkage + BH-FDR) when PyDESeq2 is installed and both groups have >= 2 distinct replicates.
    Falls back cleanly to Welch's t-test on log2(RPM+1) otherwise.
    Returns (rows, method_status_message).
    """
    g1_clean = [s for s in group1 if s not in set(group2)]
    g2_clean = [s for s in group2 if s not in set(group1)]

    if not PYDESEQ2_AVAILABLE:
        return (
            compute_differential_expression(rpm, group1, group2),
            "PyDESeq2 not installed — used Welch's t-test on log2(RPM+1). Install with `pip install pydeseq2` for Negative Binomial DE.",
        )
    if len(g1_clean) < 2 or len(g2_clean) < 2:
        return (
            compute_differential_expression(rpm, group1, group2),
            "PyDESeq2 requires >= 2 distinct replicates per group — used RPM log2FC / Welch fallback.",
        )

    try:
        import pandas as pd

        ordered_samples = g1_clean + g2_clean
        # PyDESeq2 expects samples as rows and genes/smithRNAs as columns (non-negative integers)
        df_c = pd.DataFrame.from_dict(counts, orient="index")[ordered_samples].fillna(0).astype(int)
        # Keep rows with at least 1 read across selected samples
        active = df_c[df_c.sum(axis=1) > 0]
        if active.shape[0] < 2:
            return (
                compute_differential_expression(rpm, group1, group2),
                "Too few expressed features for PyDESeq2 dispersion estimation — used Welch fallback.",
            )

        counts_T = active.T
        metadata = pd.DataFrame(
            {"condition": ["Group1"] * len(g1_clean) + ["Group2"] * len(g2_clean)},
            index=ordered_samples,
        )
        dds = DeseqDataSet(counts=counts_T, metadata=metadata, design_factors="condition", quiet=True)
        dds.deseq2()
        stat_res = DeseqStats(dds, contrast=["condition", "Group2", "Group1"], quiet=True)
        stat_res.summary()
        res_df = stat_res.results_df

        rows: list[dict] = []
        for cid in counts.keys():
            smap = rpm.get(cid, {})
            m1 = sum(float(smap.get(s, 0.0)) for s in g1_clean) / len(g1_clean)
            m2 = sum(float(smap.get(s, 0.0)) for s in g2_clean) / len(g2_clean)
            if cid in res_df.index:
                r = res_df.loc[cid]
                lfc = float(r["log2FoldChange"]) if pd.notna(r["log2FoldChange"]) else 0.0
                pv = float(r["pvalue"]) if pd.notna(r["pvalue"]) else None
                pa = float(r["padj"]) if pd.notna(r["padj"]) else None
            else:                                          # not tested (no reads in these samples)
                lfc, pv, pa = None, None, None
            rows.append(
                {
                    "cluster_id": cid,
                    "meanRPM_G1": round(m1, 3),
                    "meanRPM_G2": round(m2, 3),
                    "log2FC": round(lfc, 4) if lfc is not None else None,
                    "pvalue": round(pv, 6) if pv is not None else None,
                    "padj": round(pa, 6) if pa is not None else None,
                    "de_method": "PyDESeq2_NB",
                }
            )
        rows.sort(key=lambda r: (r["padj"] if r["padj"] is not None else 1.0, -abs(r["log2FC"] or 0.0)))
        if log_fn:
            log_fn(f"PyDESeq2 Negative Binomial DE completed on {len(active)} features.")
        return rows, f"PyDESeq2 Negative Binomial Wald test completed ({len(g1_clean)} vs {len(g2_clean)} replicates)."
    except Exception as e:
        if log_fn:
            log_fn(f"PyDESeq2 failed ({e}); falling back to Welch's t-test.")
        return (
            compute_differential_expression(rpm, group1, group2),
            f"PyDESeq2 encountered an error ({e}) — fell back to Welch's t-test on log2(RPM+1).",
        )


# -------------------------
# Functional Enrichment (GO / KEGG via g:Profiler)
# -------------------------
def clean_target_id(raw_target: str) -> str:
    """
    Extracts a clean gene/transcript identifier from a FASTA header
    (e.g., 'ref|NM_000518.5| Homo sapiens ...' -> 'NM_000518', 'ENSMUST... gene=Hbb' -> 'Hbb').
    """
    text = str(raw_target or "").strip()
    if not text:
        return ""

    m_gene = _GENE_TAG_RE.search(text)
    if m_gene:
        return m_gene.group(1)

    token = text.split()[0]
    m_pipe = _PIPE_ACC_RE.match(token)
    if m_pipe:
        token = m_pipe.group(1)

    m_ver = _VERSIONED_ACC_RE.match(token)
    if m_ver:
        token = m_ver.group(1)

    return token


def clean_target_ids_for_go(raw_targets: list[str]) -> list[str]:
    """Cleans and deduplicates a list of target IDs preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in raw_targets:
        cid = clean_target_id(raw)
        if cid and cid not in seen:
            seen.add(cid)
            cleaned.append(cid)
    return cleaned


def perform_go_enrichment(
    raw_targets: list[str],
    species: str = "hsapiens",
    sources: list[str] | None = None,
    background: list[str] | None = None,
):
    """
    Runs functional enrichment via g:Profiler using cleaned IDs.
    Returns (DataFrame | None, message, cleaned_ids).
    """
    cleaned = clean_target_ids_for_go(raw_targets)
    if not cleaned:
        return None, "No valid target identifiers found for enrichment.", cleaned

    if not GP_AVAILABLE or GProfiler is None:
        return (
            None,
            "Package 'gprofiler-official' is not installed. Install with `pip install gprofiler-official`.",
            cleaned,
        )

    try:
        gp = GProfiler(return_dataframe=True)
        kw = {}
        bg = clean_target_ids_for_go(background or [])
        if len(bg) > len(cleaned):                 # statistical universe = the sequences searched
            kw = {"background": bg, "domain_scope": "custom"}
        res = gp.profile(
            organism=species.strip(),
            query=cleaned,
            sources=sources or ["GO:BP", "GO:MF", "GO:CC", "KEGG"],
            **kw,
        )
        if res is None or res.empty:
            return (
                None,
                (
                    f"No significantly enriched terms found for organism '{species}'. "
                    "Verify that target IDs match this organism in g:Profiler "
                    "(for non-model species, map targets to model orthologs/gene symbols first)."
                ),
                cleaned,
            )
        return res, "OK", cleaned
    except Exception as e:
        return None, f"g:Profiler query error: {e}", cleaned
