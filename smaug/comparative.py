"""Multi-sample comparative hidden ORF analysis engine for SMAUG (zero external dependencies).

Compares hidden mitochondrial ORFs across multiple genomes (from multi-GBK files,
multiple uploaded GenBank/FASTA files, or the MitoSuite Workspace):
  - Normalizes canonical mitochondrial host-gene names across annotation conventions
  - Computes per-sample ORF counts, genomic-context composition, and host-gene density (ORFs/kb)
  - Clusters homologous/syntenic hidden ORFs into Core, Shared, and Unique clusters
  - Computes pairwise Jaccard similarity matrices and similarity-ordered sample layouts
  - Exports comparative tables (TSV), conserved FASTA, annotated multi-GBK, and JSON
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Set, Tuple

from .annotator import _spreadsheet_safe, export_genbank
from .blast import ProgressCallback, _apply_blast_annotation, run_remote_blast
from .models import (
    AnalysisConfig,
    AnalysisResult,
    ComparativeAnalysisResult,
    ComparativeClusterMember,
    ConservedORFCluster,
    GeneFeature,
    GenomeRecord,
    HiddenORF,
    SampleComparativeMetrics,
)
from .parsers import clean_species_name, is_organism_derived_id
from .pipeline import run_analysis

# Standard vertebrate/metazoan canonical display ordering for comparative heatmaps
CANONICAL_HOST_ORDER: List[str] = [
    "rrnS (12S)",
    "rrnL (16S)",
    "ND1",
    "ND2",
    "COX1",
    "COX2",
    "ATP8",
    "ATP6",
    "COX3",
    "ND3",
    "ND4L",
    "ND4",
    "ND5",
    "ND6",
    "CYTB",
    "D-loop",
]

_GENE_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"^(?:mt-?)?(?:rnr1|rrns|rns|12s(?:[-_ ]*r?rna)?|s-?rrna|small\s+subunit.*)$", re.I), "rrnS (12S)"),
    (re.compile(r"^(?:mt-?)?(?:rnr2|rrnl|rnl|16s(?:[-_ ]*r?rna)?|l-?rrna|large\s+subunit.*)$", re.I), "rrnL (16S)"),
    (re.compile(r"^(?:mt-?)?(?:cox?[-_ ]?(?:1|i)|coi)$", re.I), "COX1"),
    (re.compile(r"^(?:mt-?)?(?:cox?[-_ ]?(?:2|ii)|coii)$", re.I), "COX2"),
    (re.compile(r"^(?:mt-?)?(?:cox?[-_ ]?(?:3|iii)|coiii)$", re.I), "COX3"),
    (re.compile(r"^(?:mt-?)?(?:cyt(?:ochrome)?[-_ ]?b|cob|cyb)$", re.I), "CYTB"),
    (re.compile(r"^(?:mt-?)?atp(?:ase)?[-_ ]?6$", re.I), "ATP6"),
    (re.compile(r"^(?:mt-?)?atp(?:ase)?[-_ ]?8$", re.I), "ATP8"),
    (re.compile(r"^(?:mt-?)?(?:nd|nad|nadh)[-_ ]?4l$", re.I), "ND4L"),
] + [
    (re.compile(rf"^(?:mt-?)?(?:nd|nad|nadh)[-_ ]?{i}$", re.I), f"ND{i}")
    for i in range(1, 7)
] + [
    # Control region: the main one and, in birds and other taxa, a second copy (rCR2, CR2, CR3)
    (re.compile(r"^(?:putative\s+)?(?:d[-_ ]?loop|control[-_ ]?region|cr|a[+\s-]*t[-_ ]?rich(?:\s+region)?)$", re.I), "D-loop"),
    (re.compile(r"^(?:putative\s+)?r?(?:d[-_ ]?loop|control[-_ ]?region|cr|a[+\s-]*t[-_ ]?rich(?:\s+region)?)\s*(\d+)$", re.I), "D-loop {0}"),
]


def canonical_host_gene_name(gene_name: Optional[str], gene_type: Optional[str] = None) -> str:
    """Normalize mitochondrial host-gene names across RefSeq/HGNC/MITOS/RingMap conventions."""
    if not gene_name:
        return "Intergenic"
    raw = gene_name.strip()
    if not raw or raw.lower() == "intergenic":
        return "Intergenic"
    for pat, target in _GENE_PATTERNS:
        m = pat.match(raw)
        if m:
            return target.format(*m.groups()) if m.groups() else target
    low = raw.lower()
    if (gene_type or "").lower() == "rrna":
        if "12s" in low or "small" in low or "s-rrna" in low or "rnr1" in low or "rrns" in low:
            return "rrnS (12S)"
        if "16s" in low or "large" in low or "l-rrna" in low or "rnr2" in low or "rrnl" in low:
            return "rrnL (16S)"
    if (gene_type or "").lower() in ("d-loop", "control_region"):
        return "D-loop"
    return raw


def _make_sample_ids_and_labels(genomes: List[GenomeRecord]) -> Tuple[List[str], Dict[str, str]]:
    """Assign unique sample IDs and clean scientific display labels (no underscores or truncated LOCUS prefixes)."""
    cleaned_orgs = [clean_species_name(g.organism or "") for g in genomes]
    org_counts = Counter(o.lower() for o in cleaned_orgs if o)

    seen_ids: Dict[str, int] = {}
    seen_labels: Dict[str, int] = {}
    sample_ids: List[str] = []
    labels: Dict[str, str] = {}

    for idx, (g, org) in enumerate(zip(genomes, cleaned_orgs), start=1):
        raw_acc = (g.accession or g.record_id or "").strip()
        distinct_acc = raw_acc if (raw_acc and not is_organism_derived_id(raw_acc, org)) else ""

        # Use distinct accession as internal sample_id when present; otherwise full organism slug
        # (never a 16-char truncated LOCUS prefix that can collide across sister species).
        base_id = re.sub(r"\s+", "_", distinct_acc or org or raw_acc or f"Sample_{idx}")
        cnt = seen_ids.get(base_id, 0) + 1
        seen_ids[base_id] = cnt
        sid = base_id if cnt == 1 else f"{base_id}_{cnt}"
        sample_ids.append(sid)

        if org:
            if org_counts[org.lower()] > 1 and distinct_acc:
                base_lbl = f"{org} ({distinct_acc})"
            else:
                base_lbl = org
        else:
            base_lbl = clean_species_name(g.name or raw_acc or f"Sample {idx}") or raw_acc or f"Sample {idx}"

        lcnt = seen_labels.get(base_lbl, 0) + 1
        seen_labels[base_lbl] = lcnt
        lbl = base_lbl if lcnt == 1 else f"{base_lbl} {lcnt}"
        while lbl in labels.values():
            lcnt += 1
            seen_labels[base_lbl] = lcnt
            lbl = f"{base_lbl} {lcnt}"
        labels[sid] = lbl

    return sample_ids, labels


def _peptide_identity_pct(seq_a: str, seq_b: str) -> float:
    """Fast ungapped sliding-window sequence identity percentage between two peptides."""
    if seq_a == seq_b:
        return 100.0
    la, lb = len(seq_a), len(seq_b)
    if la == 0 or lb == 0:
        return 0.0
    short, long_s = (seq_a, seq_b) if la <= lb else (seq_b, seq_a)
    ls, ll = len(short), len(long_s)
    best = 0
    span = ll - ls + 1
    for offset in range(span):
        matches = sum(1 for a, b in zip(short, long_s[offset : offset + ls]) if a == b)
        if matches > best:
            best = matches
            if best == ls:
                break
    return round((best / ll) * 100.0, 1)


def _kmers(seq: str, k: int) -> Set[str]:
    if len(seq) < k:
        return {seq}
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def _relative_genome_pos_pct(orf: HiddenORF, genome_len: int) -> float:
    if genome_len <= 0:
        return 0.0
    if orf.start <= orf.end:
        mid = 0.5 * (orf.start + orf.end)
    else:
        span = (genome_len - orf.start + 1) + orf.end
        mid = ((orf.start - 1 + 0.5 * span) % genome_len) + 1.0
    return round((mid / genome_len) * 100.0, 2)


# The " [2]" a second copy of a gene name carries, for reading the base name back out of it
_COPY_SUFFIX = re.compile(r"\s\[\d+\]$")


def host_gene_copy_names(genome: GenomeRecord) -> Dict[Tuple[str, int, int], str]:
    """A name per annotated feature, telling apart the copies that share one.

    Birds carry two control regions and every vertebrate two trnL and two trnS, all of them
    deposited under the same name. Counting them together put the ORFs of both into one column,
    so a gene present twice looked twice as dense as it is. Copies are numbered in the order they
    appear in the deposited genome, which is the same assumption the rest of the comparison makes
    of gene names. The key is `(canonical name, start, end)`."""
    by_name: Dict[str, List[GeneFeature]] = defaultdict(list)
    for feat in genome.features:
        by_name[canonical_host_gene_name(feat.name, feat.feature_type)].append(feat)
    out: Dict[Tuple[str, int, int], str] = {}
    for cname, feats in by_name.items():
        feats = sorted(feats, key=lambda f: (f.start, f.end))
        for i, feat in enumerate(feats, start=1):
            # The first copy keeps the plain name, so a genome carrying the gene once still
            # lines up with it; the further copies are numbered.
            label = cname if i == 1 else f"{cname} [{i}]"
            out[(cname, feat.start, feat.end)] = label
    return out


def host_gene_name_for_orf(orf: HiddenORF, copy_names: Dict[Tuple[str, int, int], str]) -> str:
    """The host-gene name of an ORF, pointing at the copy it actually sits in."""
    cname = canonical_host_gene_name(orf.primary_host_gene, orf.primary_host_type)
    if orf.host_overlaps:
        ov = orf.host_overlaps[0]
        return copy_names.get((cname, ov.gene_start, ov.gene_end), cname)
    return cname


def _host_gene_lengths(genome: GenomeRecord) -> Dict[str, int]:
    """Length in bp of each annotated feature, by name, copies counted apart."""
    copy_names = host_gene_copy_names(genome)
    lengths: Dict[str, int] = defaultdict(int)
    for feat in genome.features:
        cname = canonical_host_gene_name(feat.name, feat.feature_type)
        label = copy_names.get((cname, feat.start, feat.end), cname)
        lengths[label] += feat.length(genome.length)
    return dict(lengths)


def cluster_conserved_orfs(
    sample_order: List[str],
    sample_labels: Dict[str, str],
    results_by_sample: Dict[str, AnalysisResult],
    *,
    identity_threshold: float = 70.0,
) -> Tuple[List[ConservedORFCluster], Dict[Tuple[str, str], str]]:
    """Cluster hidden ORFs across samples by syntenic host-gene locus and peptide similarity.

    Algorithm:
      1. Partition ORFs into syntenic buckets: (canonical_host_gene, strand_relation).
      2. Collapse exact peptide matches inside each bucket in O(N).
      3. Run greedy centroid clustering with a 3-mer (or 2-mer for <12 aa) inverted index
         and ungapped sliding-window sequence identity >= `identity_threshold`.
      4. Build ConservedORFCluster records classified as Core (100%), Shared (>=2), or Unique (1).
    """
    total_samples = len(sample_order)
    min_len_ratio = max(0.60, min(0.95, (identity_threshold / 100.0) - 0.12))

    # Bucket -> aa_seq -> list of (sample_id, HiddenORF)
    buckets: Dict[Tuple[str, str], Dict[str, List[Tuple[str, HiddenORF]]]] = defaultdict(lambda: defaultdict(list))
    for sid in sample_order:
        res = results_by_sample[sid]
        copy_names = host_gene_copy_names(res.genome)
        for orf in res.orfs:
            # The copy of the gene the ORF sits in, not merely its name: ORFs inside the first
            # control region of a bird are not the same locus as those inside the second.
            chost = host_gene_name_for_orf(orf, copy_names)
            srel = orf.primary_host_strand_relation or ("intergenic" if chost == "Intergenic" else "sense")
            buckets[(chost, srel)][orf.aa_sequence.upper()].append((sid, orf))

    raw_clusters: List[Tuple[Tuple[str, str], str, List[Tuple[str, HiddenORF, float]]]] = []

    for bkey, seq_map in buckets.items():
        # Prioritize sequences found in more samples, higher MDP score, and longer length as centroids
        ordered_seqs = sorted(
            seq_map.keys(),
            key=lambda s: (
                -len({sid for sid, _ in seq_map[s]}),
                -max(o.mdp_score for _, o in seq_map[s]),
                -len(s),
                s,
            ),
        )

        centroids: List[str] = []
        centroid_members: List[List[Tuple[str, HiddenORF, float]]] = []
        kmer3_index: Dict[str, List[int]] = defaultdict(list)
        kmer2_index: Dict[str, List[int]] = defaultdict(list)

        for seq in ordered_seqs:
            seq_len = len(seq)
            entries = seq_map[seq]
            k_use = 3 if seq_len >= 12 else 2
            idx_map = kmer3_index if k_use == 3 else kmer2_index

            cand_counts: Dict[int, int] = defaultdict(int)
            for km in _kmers(seq, k_use):
                for cid in idx_map.get(km, ()):
                    cand_counts[cid] += 1

            best_cid = -1
            best_ident = 0.0
            if cand_counts:
                # Check top candidate centroids sharing k-mers first
                cands = sorted(cand_counts.items(), key=lambda kv: -kv[1])[:24]
                for cid, _shared_k in cands:
                    cseq = centroids[cid]
                    clen = len(cseq)
                    if min(seq_len, clen) / max(seq_len, clen) < min_len_ratio:
                        continue
                    ident = _peptide_identity_pct(seq, cseq)
                    if ident >= identity_threshold and ident > best_ident:
                        best_ident = ident
                        best_cid = cid
                        if ident == 100.0:
                            break

            if best_cid >= 0:
                for sid, orf in entries:
                    centroid_members[best_cid].append((sid, orf, best_ident))
            else:
                new_cid = len(centroids)
                centroids.append(seq)
                centroid_members.append([(sid, orf, 100.0) for sid, orf in entries])
                for km in _kmers(seq, 3):
                    kmer3_index[km].append(new_cid)
                if seq_len < 15:
                    for km in _kmers(seq, 2):
                        kmer2_index[km].append(new_cid)

        for rep_seq, mem_list in zip(centroids, centroid_members):
            raw_clusters.append((bkey, rep_seq, mem_list))

    # Build structured ConservedORFCluster objects
    built_clusters: List[Tuple[ConservedORFCluster, List[Tuple[str, str]]]] = []
    for (chost, srel), rep_seq, mem_list in raw_clusters:
        # Pick best ORF per sample for the cluster summary, while mapping every ORF in mem_list to cluster_id
        best_per_sample: Dict[str, Tuple[HiddenORF, float]] = {}
        all_orf_keys: List[Tuple[str, str]] = []
        for sid, orf, ident in mem_list:
            all_orf_keys.append((sid, orf.orf_id))
            prev = best_per_sample.get(sid)
            if prev is None or (ident, orf.mdp_score, orf.aa_length) > (prev[1], prev[0].mdp_score, prev[0].aa_length):
                best_per_sample[sid] = (orf, ident)

        n_samples = len(best_per_sample)
        if total_samples >= 2 and n_samples == total_samples:
            tier = "core"
        elif n_samples >= 2:
            tier = "shared"
        else:
            tier = "unique"

        members_dict: Dict[str, ComparativeClusterMember] = {}
        rep_sid = ""
        best_rep_rank = (-1.0, -1.0, -1)
        aa_lens: List[int] = []
        scores: List[float] = []
        idents: List[float] = []
        gravys: List[float] = []
        pis: List[float] = []
        contexts: Counter = Counter()
        host_types: Counter = Counter()
        frame_shifts: Counter = Counter()
        mdp_matches: Counter = Counter()

        for sid in sample_order:
            if sid not in best_per_sample:
                continue
            orf, ident = best_per_sample[sid]
            glen = results_by_sample[sid].genome.length
            blast_sum = ""
            if orf.top_blast_hit:
                bh = orf.top_blast_hit
                blast_sum = f"{bh.accession} ({bh.identity_pct:.0f}%, E={bh.evalue:.1e})"
            members_dict[sid] = ComparativeClusterMember(
                sample_id=sid,
                sample_label=sample_labels[sid],
                orf_id=orf.orf_id,
                start=orf.start,
                end=orf.end,
                rel_pos_pct=_relative_genome_pos_pct(orf, glen),
                strand=orf.strand,
                frame=orf.frame,
                aa_length=orf.aa_length,
                start_codon=orf.start_codon,
                stop_codon=orf.stop_codon,
                aa_sequence=orf.aa_sequence,
                mdp_score=orf.mdp_score,
                identity_to_rep=ident,
                host_gene=chost,
                genomic_context=orf.genomic_context,
                known_mdp_match=orf.known_mdp_match,
                blast_hit_summary=blast_sum,
            )
            aa_lens.append(orf.aa_length)
            scores.append(orf.mdp_score)
            idents.append(ident)
            gravys.append(orf.gravy)
            pis.append(orf.isoelectric_point)
            contexts[orf.genomic_context] += 1
            host_types[orf.primary_host_type or "Intergenic"] += 1
            if orf.primary_frame_shift is not None:
                frame_shifts[orf.primary_frame_shift] += 1
            if orf.known_mdp_match:
                mdp_matches[orf.known_mdp_match] += 1
            rank = (ident, orf.mdp_score, orf.aa_length)
            if rank > best_rep_rank:
                best_rep_rank = rank
                rep_sid = sid

        cons_pct = round((n_samples / max(1, total_samples)) * 100.0, 1)
        dom_ctx = contexts.most_common(1)[0][0] if contexts else "intergenic"
        dom_htype = host_types.most_common(1)[0][0] if host_types else "Intergenic"
        dom_fshift = frame_shifts.most_common(1)[0][0] if frame_shifts else None
        dom_mdp = mdp_matches.most_common(1)[0][0] if mdp_matches else None

        clust = ConservedORFCluster(
            cluster_id="",  # assigned after sorting
            conservation_tier=tier,
            sample_count=n_samples,
            total_samples=total_samples,
            conservation_pct=cons_pct,
            canonical_host_gene=chost,
            host_gene_type=dom_htype,
            genomic_context=dom_ctx,
            strand_relation=srel,
            primary_frame_shift=dom_fshift,
            representative_aa=rep_seq,
            representative_sample_id=rep_sid,
            mean_aa_length=round(statistics.mean(aa_lens), 1) if aa_lens else 0.0,
            min_aa_length=min(aa_lens) if aa_lens else 0,
            max_aa_length=max(aa_lens) if aa_lens else 0,
            mean_mdp_score=round(statistics.mean(scores), 1) if scores else 0.0,
            mean_identity_pct=round(statistics.mean(idents), 1) if idents else 100.0,
            mean_gravy=round(statistics.mean(gravys), 3) if gravys else 0.0,
            mean_pi=round(statistics.mean(pis), 2) if pis else 7.0,
            known_mdp_match=dom_mdp,
            members=members_dict,
        )
        built_clusters.append((clust, all_orf_keys))

    built_clusters.sort(
        key=lambda item: (
            -item[0].sample_count,
            -int(bool(item[0].known_mdp_match)),
            -item[0].mean_mdp_score,
            -item[0].mean_aa_length,
            item[0].canonical_host_gene,
            item[0].representative_aa,
        )
    )

    width = max(3, len(str(len(built_clusters))))
    clusters: List[ConservedORFCluster] = []
    orf_to_cluster: Dict[Tuple[str, str], str] = {}
    for idx, (clust, orf_keys) in enumerate(built_clusters, start=1):
        cid = f"CLUST_{idx:0{width}d}"
        clust.cluster_id = cid
        clusters.append(clust)
        for key in orf_keys:
            orf_to_cluster[key] = cid

    return clusters, orf_to_cluster


def _seriate_samples_by_similarity(
    sample_ids: List[str],
    jaccard_matrix: Dict[str, Dict[str, float]],
) -> List[str]:
    """Greedy nearest-neighbor seriation so similar samples sit adjacent in heatmaps."""
    if len(sample_ids) <= 2:
        return list(sample_ids)
    # Start with sample having highest mean Jaccard similarity to others
    start = max(
        sample_ids,
        key=lambda s: sum(jaccard_matrix[s][o] for o in sample_ids if o != s),
    )
    ordered = [start]
    remaining = [s for s in sample_ids if s != start]
    while remaining:
        last = ordered[-1]
        nxt = max(remaining, key=lambda s: (jaccard_matrix[last][s], -sample_ids.index(s)))
        ordered.append(nxt)
        remaining.remove(nxt)
    return ordered


def _order_host_genes(all_genes: Set[str], total_counts: Dict[str, int]) -> List[str]:
    """Order canonical mitochondrial host genes biologically first, then tRNAs/others, then Intergenic."""
    canon_rank = {g: i for i, g in enumerate(CANONICAL_HOST_ORDER)}

    def sort_key(gene: str) -> Tuple[int, int, str]:
        # Copies of one gene are named "NAME [i/n]" and belong beside the gene they copy
        base = _COPY_SUFFIX.sub("", gene)
        if base in canon_rank:
            return (0, canon_rank[base], gene)
        if base.startswith("D-loop"):  # a second control region sits next to the first
            return (0, canon_rank["D-loop"], gene)
        if gene == "Intergenic":
            return (3, 0, gene)
        if base.lower().startswith("trn"):
            return (1, -total_counts.get(gene, 0), gene)
        return (2, -total_counts.get(gene, 0), gene)

    return sorted(all_genes, key=sort_key)


def run_comparative_analysis(
    genomes: List[GenomeRecord],
    config: Optional[AnalysisConfig] = None,
    *,
    identity_threshold: float = 70.0,
    use_record_genetic_code: bool = True,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
    on_blast_progress: Optional[ProgressCallback] = None,
) -> ComparativeAnalysisResult:
    """Run SMAUG across multiple mitochondrial genomes and perform comparative ORF analysis."""
    if len(genomes) < 2:
        raise ValueError("Comparative analysis requires at least 2 mitochondrial genome records.")
    identity_threshold = max(40.0, min(100.0, float(identity_threshold)))
    base_cfg = config or AnalysisConfig.from_preset()

    sample_ids, sample_labels = _make_sample_ids_and_labels(genomes)
    results_by_sample: Dict[str, AnalysisResult] = {}
    warnings: List[str] = []
    n_total = len(genomes)

    per_blast_off = dataclasses.replace(base_cfg.blast, enabled=False)
    for idx, (sid, genome) in enumerate(zip(sample_ids, genomes), start=1):
        if on_progress:
            on_progress(idx - 1, n_total + 1, f"Scanning {sample_labels[sid]} ({idx}/{n_total})...")
        per_cfg = dataclasses.replace(
            base_cfg,
            genetic_code=(genome.genetic_code if (use_record_genetic_code and genome.genetic_code) else base_cfg.genetic_code),
            circular=(base_cfg.circular and genome.topology != "linear"),
            blast=per_blast_off,
        )
        res = run_analysis(genome, per_cfg, on_blast_progress=None, baseline_replicates=1)
        results_by_sample[sid] = res
        if not genome.features:
            warnings.append(f"{sample_labels[sid]}: no canonical gene annotations; ORFs classified as Intergenic.")
        for w in res.warnings:
            if "no canonical gene annotations" not in w:
                warnings.append(f"{sample_labels[sid]}: {w}")

    warnings.insert(0, (
        "Conservation is not independent evidence for ORFs inside protein-coding or rRNA genes: an "
        "alternative-frame or antisense ORF is kept across species largely because its host gene is "
        "conserved. Core/Shared clusters inside genes need evidence of their own (translation, "
        "selection on the peptide itself)."))
    if on_progress:
        on_progress(n_total, n_total + 1, "Clustering conserved ORFs & computing similarity matrices...")

    clusters, orf_to_cluster = cluster_conserved_orfs(
        sample_ids,
        sample_labels,
        results_by_sample,
        identity_threshold=identity_threshold,
    )

    # Cohort-level remote BLAST: query top prioritized conserved ORF cluster representatives ONCE
    # across the whole cohort instead of submitting separate per-genome BLAST batches for every sample.
    if base_cfg.blast.enabled and clusters:
        orf_lookup: Dict[Tuple[str, str], HiddenORF] = {
            (sid, o.orf_id): o
            for sid, res in results_by_sample.items()
            for o in res.orfs
        }
        cluster_orfs: Dict[str, List[HiddenORF]] = defaultdict(list)
        for key, cid in orf_to_cluster.items():
            orf_obj = orf_lookup.get(key)
            if orf_obj is not None:
                cluster_orfs[cid].append(orf_obj)

        rep_pairs: List[Tuple[ConservedORFCluster, HiddenORF]] = []
        for clust in clusters:
            rep_mem = clust.members.get(clust.representative_sample_id)
            rep_orf = orf_lookup.get((clust.representative_sample_id, rep_mem.orf_id)) if rep_mem else None
            if rep_orf is not None:
                rep_pairs.append((clust, rep_orf))

        if rep_pairs:
            if on_progress:
                n_q = min(len(rep_pairs), base_cfg.blast.max_queries)
                on_progress(
                    n_total,
                    n_total + 1,
                    f"Running cohort NCBI {base_cfg.blast.program} on top {n_q} prioritized conserved ORF cluster(s)...",
                )
            blast_warns = run_remote_blast(
                [o for _, o in rep_pairs],
                base_cfg.blast,
                on_progress=on_blast_progress,
                preserve_order=True,
            )
            for bw in blast_warns:
                warnings.append(
                    bw.replace("prioritized ORFs", "prioritized conserved ORF clusters")
                    .replace("lower-priority ORFs", "lower-priority clusters")
                )

            # Propagate each representative's BLAST annotation to all member ORFs in its cluster
            for clust, rep_orf in rep_pairs:
                for mem_orf in cluster_orfs.get(clust.cluster_id, ()):
                    if mem_orf is rep_orf:
                        continue
                    rep_label = f"{clust.cluster_id} ({rep_orf.orf_id} of {sample_labels[clust.representative_sample_id]})"
                    if rep_orf.blast_status in ("hit", "no_hit"):
                        _apply_blast_annotation(mem_orf, list(rep_orf.blast_hits), inferred_from=rep_label)
                    else:
                        mem_orf.blast_status = rep_orf.blast_status
                        if rep_orf.blast_status != "not_run":
                            mem_orf.blast_inferred_from = rep_label
                # Refresh member blast summaries and mean score on cluster
                for sid, mem in clust.members.items():
                    orf_obj = orf_lookup.get((sid, mem.orf_id))
                    if orf_obj and orf_obj.top_blast_hit:
                        bh = orf_obj.top_blast_hit
                        inferred = " inferred" if orf_obj.blast_inferred_from else ""
                        mem.blast_hit_summary = f"{bh.accession} ({bh.identity_pct:.0f}%, E={bh.evalue:.1e}{inferred})"
                        mem.mdp_score = orf_obj.mdp_score
                if clust.members:
                    clust.mean_mdp_score = round(
                        statistics.mean(m.mdp_score for m in clust.members.values()), 1
                    )

            for sid, res in results_by_sample.items():
                res.summary["blast_hits"] = sum(1 for o in res.orfs if o.blast_hits)

    # Sample cluster sets for pairwise Jaccard & shared counts
    sample_clusters: Dict[str, Set[str]] = {sid: set() for sid in sample_ids}
    sample_tier_counts: Dict[str, Counter] = {sid: Counter() for sid in sample_ids}
    for clust in clusters:
        for sid in clust.members:
            sample_clusters[sid].add(clust.cluster_id)
            sample_tier_counts[sid][clust.conservation_tier] += 1

    jaccard_matrix: Dict[str, Dict[str, float]] = {sid: {} for sid in sample_ids}
    shared_matrix: Dict[str, Dict[str, int]] = {sid: {} for sid in sample_ids}
    for s1 in sample_ids:
        c1 = sample_clusters[s1]
        for s2 in sample_ids:
            c2 = sample_clusters[s2]
            inter = len(c1 & c2)
            union = len(c1 | c2)
            shared_matrix[s1][s2] = inter
            jaccard_matrix[s1][s2] = round(inter / union, 4) if union > 0 else (1.0 if s1 == s2 else 0.0)

    ordered_samples = _seriate_samples_by_similarity(sample_ids, jaccard_matrix)

    # Host-gene matrices & per-sample metrics
    all_host_genes: Set[str] = set()
    total_host_counts: Counter = Counter()
    host_gene_matrix: Dict[str, Dict[str, int]] = {}
    host_gene_density_matrix: Dict[str, Dict[str, float]] = {}
    host_gene_top_score_matrix: Dict[str, Dict[str, float]] = {}
    sample_metrics: List[SampleComparativeMetrics] = []

    for sid in ordered_samples:
        res = results_by_sample[sid]
        genome = res.genome
        orfs = res.orfs
        g_kb = max(0.001, genome.length / 1000.0)
        feat_lens = _host_gene_lengths(genome)

        ctx_counts = Counter(o.genomic_context for o in orfs)
        start_counts = Counter(o.start_codon for o in orfs)
        h_counts: Counter = Counter()
        h_top_score: Dict[str, float] = {}
        copy_names = host_gene_copy_names(genome)
        for o in orfs:
            ch = host_gene_name_for_orf(o, copy_names)
            h_counts[ch] += 1
            total_host_counts[ch] += 1
            all_host_genes.add(ch)
            if o.mdp_score > h_top_score.get(ch, 0.0):
                h_top_score[ch] = o.mdp_score

        h_density: Dict[str, float] = {}
        for ch, cnt in h_counts.items():
            if ch == "Intergenic":
                # Intergenic length = genome length - annotated coding/RNA coverage approx
                ann_bp = sum(feat_lens.values())
                denom_kb = max(0.1, (genome.length - min(genome.length - 100, ann_bp)) / 1000.0)
            else:
                denom_kb = max(0.05, feat_lens.get(ch, 500) / 1000.0)
            h_density[ch] = round(cnt / denom_kb, 2)

        host_gene_matrix[sid] = dict(h_counts)
        host_gene_density_matrix[sid] = h_density
        host_gene_top_score_matrix[sid] = h_top_score

        aa_lens = [o.aa_length for o in orfs]
        stop_loci = {(o.strand, o.start if o.strand == -1 else o.end) for o in orfs}
        sample_metrics.append(
            SampleComparativeMetrics(
                sample_id=sid,
                display_label=sample_labels[sid],
                accession=genome.accession or genome.record_id,
                organism=genome.organism or genome.name,
                genome_length=genome.length,
                gc_content=genome.gc_content,
                genetic_code=res.config.genetic_code,
                canonical_features=len(genome.features),
                total_orfs=len(orfs),
                distinct_orf_loci=len(stop_loci),
                orf_density_per_kb=round(len(orfs) / g_kb, 2),
                inside_gene_orfs=sum(1 for o in orfs if o.primary_host_gene is not None),
                intergenic_orfs=sum(1 for o in orfs if o.primary_host_gene is None),
                forward_orfs=sum(1 for o in orfs if o.strand == 1),
                reverse_orfs=sum(1 for o in orfs if o.strand == -1),
                known_mdp_matches=sum(1 for o in orfs if o.known_mdp_match),
                blast_hits=sum(1 for o in orfs if o.blast_hits),
                mean_aa_length=round(statistics.mean(aa_lens), 1) if aa_lens else 0.0,
                median_aa_length=round(statistics.median(aa_lens), 1) if aa_lens else 0.0,
                max_aa_length=max(aa_lens) if aa_lens else 0,
                mean_mdp_score=round(statistics.mean(o.mdp_score for o in orfs), 1) if orfs else 0.0,
                mean_gravy=round(statistics.mean(o.gravy for o in orfs), 3) if orfs else 0.0,
                mean_pi=round(statistics.mean(o.isoelectric_point for o in orfs), 2) if orfs else 7.0,
                core_clusters=sample_tier_counts[sid]["core"],
                shared_clusters=sample_tier_counts[sid]["shared"],
                unique_clusters=sample_tier_counts[sid]["unique"],
                context_counts=dict(ctx_counts),
                host_gene_counts=dict(h_counts),
                host_gene_density=h_density,
                host_gene_lengths=feat_lens,
                start_codon_counts=dict(start_counts),
            )
        )

    host_gene_order = _order_host_genes(all_host_genes, dict(total_host_counts))

    # Global comparative summary
    core_count = sum(1 for c in clusters if c.conservation_tier == "core")
    shared_count = sum(1 for c in clusters if c.conservation_tier == "shared")
    unique_count = sum(1 for c in clusters if c.conservation_tier == "unique")
    total_orfs_all = sum(m.total_orfs for m in sample_metrics)
    mean_orfs = round(total_orfs_all / max(1, n_total), 1)
    mean_density = round(statistics.mean(m.orf_density_per_kb for m in sample_metrics), 2) if sample_metrics else 0.0

    # Pairwise off-diagonal Jaccard average
    off_diag = [
        jaccard_matrix[s1][s2]
        for i, s1 in enumerate(ordered_samples)
        for s2 in ordered_samples[i + 1 :]
    ]
    mean_jaccard = round(statistics.mean(off_diag) * 100.0, 1) if off_diag else 0.0

    top_hotspot = host_gene_order[0] if host_gene_order else "N/A"
    if total_host_counts:
        top_hotspot = total_host_counts.most_common(1)[0][0]

    summary = {
        "total_samples": n_total,
        "total_orfs_across_samples": total_orfs_all,
        "total_distinct_orf_loci": sum(m.distinct_orf_loci for m in sample_metrics),
        "mean_orfs_per_sample": mean_orfs,
        "mean_orf_density_per_kb": mean_density,
        "total_clusters": len(clusters),
        "core_clusters": core_count,
        "shared_clusters": shared_count,
        "unique_clusters": unique_count,
        "conserved_clusters": core_count + shared_count,
        "mean_pairwise_jaccard_pct": mean_jaccard,
        "top_hotspot_host_gene": top_hotspot,
        "total_known_mdp_matches": sum(m.known_mdp_matches for m in sample_metrics),
        "total_blast_hits": sum(m.blast_hits for m in sample_metrics),
        "identity_threshold": identity_threshold,
    }

    if on_progress:
        on_progress(n_total + 1, n_total + 1, "Comparative analysis complete!")

    return ComparativeAnalysisResult(
        samples=results_by_sample,
        sample_order=ordered_samples,
        sample_labels=sample_labels,
        sample_metrics=sample_metrics,
        clusters=clusters,
        orf_to_cluster=orf_to_cluster,
        host_gene_order=host_gene_order,
        host_gene_matrix=host_gene_matrix,
        host_gene_density_matrix=host_gene_density_matrix,
        host_gene_top_score_matrix=host_gene_top_score_matrix,
        jaccard_matrix=jaccard_matrix,
        shared_cluster_matrix=shared_matrix,
        identity_threshold=identity_threshold,
        config=base_cfg,
        summary=summary,
        warnings=warnings,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )


# ---------------------------------------------------------------------------
# Comparative Exporters (spreadsheet-safe TSV, FASTA, Multi-GBK, JSON)
# ---------------------------------------------------------------------------

def export_comparative_summary_tsv(comp: ComparativeAnalysisResult) -> str:
    """Export one-row-per-sample comparative summary metrics as TSV."""
    headers = [
        "sample_id", "display_label", "accession", "organism", "genome_length_bp",
        "gc_content_pct", "genetic_code", "canonical_features", "total_hidden_orfs",
        "distinct_orf_loci", "orf_density_per_kb", "inside_gene_orfs", "intergenic_orfs", "forward_orfs",
        "reverse_orfs", "core_clusters", "shared_clusters", "unique_clusters",
        "mean_aa_length", "median_aa_length", "max_aa_length", "mean_mdp_score",
        "mean_gravy", "mean_pi", "known_mdp_matches", "blast_hits",
    ]
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(headers)
    for m in comp.sample_metrics:
        row = [
            m.sample_id, m.display_label, m.accession, m.organism, m.genome_length,
            m.gc_content, m.genetic_code, m.canonical_features, m.total_orfs,
            m.distinct_orf_loci, m.orf_density_per_kb, m.inside_gene_orfs, m.intergenic_orfs, m.forward_orfs,
            m.reverse_orfs, m.core_clusters, m.shared_clusters, m.unique_clusters,
            m.mean_aa_length, m.median_aa_length, m.max_aa_length, m.mean_mdp_score,
            m.mean_gravy, m.mean_pi, m.known_mdp_matches, m.blast_hits,
        ]
        w.writerow([_spreadsheet_safe(v) for v in row])
    return buf.getvalue()


def export_comparative_clusters_tsv(comp: ComparativeAnalysisResult) -> str:
    """Export conserved/shared/unique ORF clusters with per-sample presence/identity columns."""
    headers = [
        "cluster_id", "conservation_tier", "sample_count", "total_samples",
        "conservation_pct", "canonical_host_gene", "host_gene_type",
        "genomic_context", "strand_relation", "primary_frame_shift",
        "mean_aa_length", "min_aa_length", "max_aa_length", "mean_mdp_score",
        "mean_identity_pct", "mean_gravy", "mean_pi", "known_mdp_match",
        "representative_aa",
    ] + [f"sample:{sid}" for sid in comp.sample_order]

    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(headers)
    for c in comp.clusters:
        row = [
            c.cluster_id, c.conservation_tier, c.sample_count, c.total_samples,
            c.conservation_pct, c.canonical_host_gene, c.host_gene_type,
            c.genomic_context, c.strand_relation,
            f"+{c.primary_frame_shift}" if c.primary_frame_shift is not None else "",
            c.mean_aa_length, c.min_aa_length, c.max_aa_length, c.mean_mdp_score,
            c.mean_identity_pct, c.mean_gravy, c.mean_pi, c.known_mdp_match or "",
            c.representative_aa,
        ]
        for sid in comp.sample_order:
            mem = c.members.get(sid)
            if mem:
                row.append(f"{mem.orf_id} ({mem.aa_length}aa, {mem.identity_to_rep:.0f}%id, {mem.start}..{mem.end})")
            else:
                row.append("")
        w.writerow([_spreadsheet_safe(v) for v in row])
    return buf.getvalue()


def export_comparative_all_orfs_tsv(comp: ComparativeAnalysisResult) -> str:
    """Export all hidden ORFs from every sample with cluster & conservation annotations."""
    headers = [
        "sample_id", "organism", "cluster_id", "conservation_tier", "cluster_conservation_pct",
        "orf_id", "canonical_host_gene", "primary_host_gene", "genomic_context",
        "host_summary", "start", "end", "strand", "frame", "aa_length", "nt_length",
        "start_codon", "stop_codon", "mdp_score", "gravy", "isoelectric_point",
        "molecular_weight_da", "known_mdp_match", "top_blast_hit", "aa_sequence",
    ]
    clust_map = {c.cluster_id: c for c in comp.clusters}
    buf = io.StringIO()
    w = csv.writer(buf, delimiter="\t", lineterminator="\n")
    w.writerow(headers)
    for sid in comp.sample_order:
        res = comp.samples[sid]
        org = res.genome.organism or res.genome.name
        for o in res.orfs:
            cid = comp.orf_to_cluster.get((sid, o.orf_id), "")
            clust = clust_map.get(cid)
            ch = canonical_host_gene_name(o.primary_host_gene, o.primary_host_type)
            top_bh = (
                f"{o.top_blast_hit.accession} ({o.top_blast_hit.identity_pct:.0f}%, E={o.top_blast_hit.evalue:.1e})"
                if o.top_blast_hit
                else ""
            )
            row = [
                sid, org, cid,
                clust.conservation_tier if clust else "",
                clust.conservation_pct if clust else 0.0,
                o.orf_id, ch, o.primary_host_gene or "Intergenic", o.genomic_context,
                o.host_summary, o.start, o.end, o.strand_symbol, f"{o.frame:+d}",
                o.aa_length, o.nt_length, o.start_codon, o.stop_codon, o.mdp_score,
                o.gravy, o.isoelectric_point, o.molecular_weight_da,
                o.known_mdp_match or "", top_bh, o.aa_sequence,
            ]
            w.writerow([_spreadsheet_safe(v) for v in row])
    return buf.getvalue()


def export_comparative_conserved_fasta(comp: ComparativeAnalysisResult, *, min_samples: int = 2) -> str:
    """Export representative amino-acid sequences of conserved ORF clusters in FASTA format."""
    lines: List[str] = []
    for c in comp.clusters:
        if c.sample_count < min_samples:
            continue
        header = (
            f">{c.cluster_id} tier={c.conservation_tier} "
            f"samples={c.sample_count}/{c.total_samples} ({c.conservation_pct:.0f}%) "
            f"host={c.canonical_host_gene} ctx={c.genomic_context} "
            f"mean_aa={c.mean_aa_length} score={c.mean_mdp_score}"
        )
        if c.known_mdp_match:
            header += f" mdp={c.known_mdp_match}"
        lines.append(header)
        seq = c.representative_aa
        for i in range(0, len(seq), 70):
            lines.append(seq[i : i + 70])
    return "\n".join(lines) + ("\n" if lines else "")


def export_comparative_multigbk(comp: ComparativeAnalysisResult) -> str:
    """Export all analyzed genomes with SMAUG hidden ORF annotations concatenated as a multi-GBK."""
    return "".join(export_genbank(comp.samples[sid]) for sid in comp.sample_order)


def export_comparative_json(comp: ComparativeAnalysisResult) -> str:
    """Export structured JSON for the complete comparative analysis."""
    return json.dumps(comp.to_dict(), indent=2, ensure_ascii=False)
