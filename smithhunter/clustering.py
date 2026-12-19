"""Clusterização fita-específica no mtDNA, filtros biológicos de smithRNA e suporte a CD-HIT-EST."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .alignment import MappedRead
from .config import has_tool, run_command
from .io_utils import ensure_dir, sanitize_filename, write_fasta

_CLSTR_MEMBER_RE = re.compile(r">(.+?)\.\.\.")


@dataclass
class SmithCluster:
    cluster_id: str
    chrom: str
    start: int          # 0-based inclusive
    end: int            # 0-based exclusive
    strand: str         # "+" ou "-"
    total_reads: int
    n_replicates: int
    peak_5p: int
    peak_3p: int
    conservation_5p: float
    conservation_3p: float
    rep_seq: str        # Sequência 5'->3' mais abundante (orientação biológica correta)
    rep_seq_reads: int
    rep_len: int
    sample_counts: dict[str, int] = field(default_factory=dict)
    pass_filter: bool = False
    filter_reasons: str = ""

    def to_row(self, sample_order: list[str] | None = None) -> dict:
        row = {
            "cluster_id": self.cluster_id,
            "chrom": self.chrom,
            "start": self.start,
            "end": self.end,
            "strand": self.strand,
            "total_reads": self.total_reads,
            "n_replicates": self.n_replicates,
            "peak_5p": self.peak_5p,
            "peak_3p": self.peak_3p,
            "conservation_5p": round(self.conservation_5p, 4),
            "conservation_3p": round(self.conservation_3p, 4),
            "rep_len": self.rep_len,
            "rep_seq_reads": self.rep_seq_reads,
            "rep_seq": self.rep_seq,
            "pass_filter": self.pass_filter,
            "filter_reasons": self.filter_reasons,
        }
        keys = sample_order if sample_order is not None else sorted(self.sample_counts.keys())
        for s in keys:
            row[f"count_{s}"] = self.sample_counts.get(s, 0)
        return row


@dataclass
class FilterParams:
    min_total_reads: int = 20
    min_reads_per_rep: int = 5
    min_replicates: int = 1
    min_5p_conservation: float = 0.70
    min_3p_conservation: float = 0.40
    boundary_tol: int = 2
    min_len: int = 18
    max_len: int = 30
    max_gap: int = 0


def _weighted(reads) -> Iterable[tuple[MappedRead, int]]:
    """Accepts MappedRead or (MappedRead, count)."""
    for r in reads:
        if isinstance(r, tuple):
            yield r
        else:
            yield r, 1


def collapse_reads(reads) -> list[tuple[MappedRead, int]]:
    """Identical alignments (sample, locus, strand, sequence) collapsed into counts: a library with
    millions of mitochondrial reads has only thousands of distinct ones."""
    c: Counter = Counter()
    for r, w in _weighted(reads):
        c[r] += w
    return list(c.items())


def _circle_cuts(reads: list, lengths: dict[str, int]) -> dict[str, tuple[int, int]]:
    """{chrom: (position where fewest reads pass, length)} for the chromosomes with reads across the origin."""
    crossing = {r.chrom for r, _ in _weighted(reads) if r.end > lengths.get(r.chrom, r.end)}
    out = {}
    for chrom in crossing:
        n = lengths[chrom]
        depth = [0] * (2 * n + 1)                         # reads that would be broken by a cut before p
        for r, w in _weighted(reads):
            if r.chrom == chrom and r.start < n and r.end - r.start < n:
                depth[r.start + 1] += w
                depth[r.end] -= w
        run, total = 0, []
        for d in depth:
            run += d
            total.append(run)
        out[chrom] = (min(range(n), key=lambda p: total[p] + total[p + n]), n)
    return out


def _shifted(r: MappedRead, cut: int, length: int) -> MappedRead:
    start = (r.start - cut) % length
    return MappedRead(r.chrom, start, start + r.end - r.start, r.strand, r.seq_rna, r.read_name, r.sample)


def cluster_mapped_reads(
    reads: Iterable,
    sample_names: list[str],
    params: FilterParams | None = None,
    genome_lengths: dict[str, int] | None = None,
) -> list[SmithCluster]:
    """
    Groups reads mapped to the mitochondrial genome by overlap on the same strand, measures the
    conservation of the 5' and 3' ends and applies the SmithHunter filters.

    reads: MappedRead or (MappedRead, count), e.g. from collapse_reads(). Greedy peak-seeded
    clustering: the most supported 5' end still unassigned seeds a cluster; its anchor is the modal
    read length at that 5' end; reads overlapping the anchor by >= 50% of the shorter one, or with a
    5' end within boundary_tol of the seed, join it. Only reads near the anchor are examined (sorted
    starts + bisect) and seeds come from a heap, so the cost grows with distinct reads, not with
    reads x clusters.

    genome_lengths ({chrom: length}, circular genomes): when reads cross the origin, the genome is cut where
    no read passes, so one locus is not split in two; such a cluster keeps start < length < end.
    """
    import bisect
    import heapq

    cfg = params or FilterParams()
    reads = list(reads)
    cuts = _circle_cuts(reads, genome_lengths or {})
    if cuts:
        reads = [(_shifted(r, *cuts[r.chrom]) if r.chrom in cuts else r, w) for r, w in _weighted(reads)]
    # distinct (start, end, seq) per chrom/strand with per-sample counts
    grouped: dict[tuple[str, str], dict[tuple[int, int, str], Counter]] = defaultdict(dict)
    for r, w in _weighted(reads):
        d = grouped[(r.chrom, r.strand)]
        key = (r.start, r.end, r.seq_rna)
        if key not in d:
            d[key] = Counter()
        d[key][r.sample] += w

    raw_clusters: list[tuple[str, str, int, int, list[tuple[tuple[int, int, str], Counter]]]] = []
    for (chrom, strand), entries_d in sorted(grouped.items()):
        entries = sorted(entries_d.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        starts = [k[0] for k, _ in entries]
        weight = [sum(c.values()) for _, c in entries]
        pos5 = [(k[0] if strand == "+" else k[1] - 1) for k, _ in entries]
        max_len = max((k[1] - k[0] for k, _ in entries), default=0)
        alive = [True] * len(entries)
        by5: dict[int, list[int]] = defaultdict(list)
        w5: Counter = Counter()
        for i, p in enumerate(pos5):
            by5[p].append(i)
            w5[p] += weight[i]
        heap = [(-w, p) for p, w in w5.items()]
        heapq.heapify(heap)
        while heap:
            negw, seed_5p = heapq.heappop(heap)
            if w5.get(seed_5p, 0) <= 0:
                continue
            if -negw != w5[seed_5p]:                      # stale entry: push the current weight
                heapq.heappush(heap, (-w5[seed_5p], seed_5p))
                continue
            seed_idx = [i for i in by5[seed_5p] if alive[i]]
            lens = Counter()
            for i in seed_idx:
                lens[entries[i][0][1] - entries[i][0][0]] += weight[i]
            modal_len = lens.most_common(1)[0][0]
            if strand == "+":
                anc_start, anc_end = seed_5p, seed_5p + modal_len
            else:
                anc_start, anc_end = seed_5p - modal_len + 1, seed_5p + 1
            lo = bisect.bisect_left(starts, anc_start - max_len)
            hi = bisect.bisect_left(starts, anc_end)
            members = []
            for i in range(lo, hi):
                if not alive[i]:
                    continue
                (r_start, r_end, _), _ = entries[i]
                ov = min(r_end, anc_end) - max(r_start, anc_start)
                min_l = max(1, min(r_end - r_start, anc_end - anc_start))
                if ov > 0 and (ov / min_l >= 0.50 or abs(pos5[i] - seed_5p) <= cfg.boundary_tol):
                    members.append(i)
            for i in members:
                alive[i] = False
                w5[pos5[i]] -= weight[i]
            if not members:                               # cannot happen (seed reads overlap), guard
                w5[seed_5p] = 0
                continue
            cl = [entries[i] for i in members]
            raw_clusters.append((chrom, strand, min(k[0] for k, _ in cl), max(k[1] for k, _ in cl), cl))

    raw_clusters.sort(key=lambda item: (-sum(sum(c.values()) for _, c in item[4]), item[0], item[2]))
    effective_min_reps = min(max(1, cfg.min_replicates), max(1, len(sample_names)))
    clusters: list[SmithCluster] = []

    for idx, (chrom, strand, start, end, cl) in enumerate(raw_clusters, start=1):
        sample_counter: Counter[str] = Counter()
        pos5_counts: Counter[int] = Counter()
        pos3_counts: Counter[int] = Counter()
        seq_counts: Counter[str] = Counter()
        for (r_start, r_end, seq), c in cl:
            w = sum(c.values())
            sample_counter.update(c)
            p5, p3 = (r_start, r_end - 1) if strand == "+" else (r_end - 1, r_start)
            pos5_counts[p5] += w
            pos3_counts[p3] += w
            seq_counts[seq] += w
        total = sum(sample_counter.values())
        sample_counts = {s: sample_counter.get(s, 0) for s in sample_names}
        for s, cnt in sample_counter.items():
            sample_counts.setdefault(s, cnt)
        n_reps = sum(1 for cnt in sample_counts.values() if cnt >= cfg.min_reads_per_rep)
        peak_5p, _ = pos5_counts.most_common(1)[0]
        cons_5p = sum(c for p, c in pos5_counts.items() if abs(p - peak_5p) <= cfg.boundary_tol) / total
        peak_3p, _ = pos3_counts.most_common(1)[0]
        cons_3p = sum(c for p, c in pos3_counts.items() if abs(p - peak_3p) <= cfg.boundary_tol) / total
        rep_seq, rep_seq_reads = seq_counts.most_common(1)[0]
        rep_len = len(rep_seq)
        if chrom in cuts:                                 # back to the coordinates of the genome
            cut, length = cuts[chrom]
            back = cut - length if start + cut >= length else cut
            start, end, peak_5p, peak_3p = start + back, end + back, peak_5p + back, peak_3p + back

        reasons: list[str] = []
        if total < cfg.min_total_reads:
            reasons.append(f"abundance<{cfg.min_total_reads}")
        if n_reps < effective_min_reps:
            reasons.append(f"replicates<{effective_min_reps}")
        if cons_5p < cfg.min_5p_conservation:
            reasons.append(f"cons5p<{cfg.min_5p_conservation:.2f}")
        if cons_3p < cfg.min_3p_conservation:
            reasons.append(f"cons3p<{cfg.min_3p_conservation:.2f}")
        if not (cfg.min_len <= rep_len <= cfg.max_len):
            reasons.append(f"length_outside_{cfg.min_len}_{cfg.max_len}")

        strand_tag = "plus" if strand == "+" else "minus"
        safe_chrom = sanitize_filename(chrom, fallback="mtDNA")
        cid = f"smith_{idx:04d}_{safe_chrom}_{strand_tag}_{(peak_5p % cuts[chrom][1] if chrom in cuts else peak_5p) + 1}"
        clusters.append(SmithCluster(
            cluster_id=cid, chrom=chrom, start=start, end=end, strand=strand, total_reads=total,
            n_replicates=n_reps, peak_5p=peak_5p, peak_3p=peak_3p, conservation_5p=cons_5p,
            conservation_3p=cons_3p, rep_seq=rep_seq, rep_seq_reads=rep_seq_reads, rep_len=rep_len,
            sample_counts=sample_counts, pass_filter=(len(reasons) == 0),
            filter_reasons="OK" if not reasons else "; ".join(reasons)))
    return clusters


def compute_strand_coverage(
    reads: Iterable[MappedRead],
    chrom_lengths: dict[str, int],
    bin_size: int = 50,
) -> dict[str, dict[str, list[float]]]:
    """
    Calcula cobertura média por bin ao longo do genoma mitocondrial separada por fita (+ e -).
    Retorna {chrom: {"positions": [...], "plus": [...], "minus": [...]}}.
    """
    out: dict[str, dict[str, list[float]]] = {}
    if bin_size < 1:
        bin_size = 1

    bins_plus: dict[str, list[int]] = {}
    bins_minus: dict[str, list[int]] = {}
    for chrom, length in chrom_lengths.items():
        nbins = max(1, (length + bin_size - 1) // bin_size)
        bins_plus[chrom] = [0] * nbins
        bins_minus[chrom] = [0] * nbins

    for r, w in _weighted(reads):
        if r.chrom not in bins_plus:
            continue
        target = bins_plus[r.chrom] if r.strand == "+" else bins_minus[r.chrom]
        length = chrom_lengths[r.chrom]
        b0 = max(0, (r.start % length) // bin_size)     # reads past the origin wrap around
        b1 = max(b0, (r.start % length + (r.end - r.start) - 1) // bin_size)
        for b in range(b0, b1 + 1):
            target[b % len(target)] += w

    for chrom, length in chrom_lengths.items():
        nbins = len(bins_plus[chrom])
        positions = [min(length, b * bin_size + bin_size // 2) for b in range(nbins)]
        out[chrom] = {
            "positions": positions,
            "plus": bins_plus[chrom],
            "minus": bins_minus[chrom],
        }
    return out


def export_presumptive_fasta(clusters: list[SmithCluster], out_fasta: Path, only_passing: bool = True) -> Path:
    """Exporta sequências 5'->3' dos smithRNAs presuntivos para FASTA (IDs limpos e compatíveis)."""
    selected = [c for c in clusters if (c.pass_filter or not only_passing)]
    records = [(c.cluster_id, c.rep_seq) for c in selected]
    return write_fasta(records, out_fasta)


# -------------------------
# Suporte opcional a CD-HIT-EST (com parsing real do .clstr)
# -------------------------
def parse_cd_hit_clstr(clstr_path: Path) -> dict[str, list[str]]:
    """
    Faz parsing completo de um arquivo .clstr gerado pelo cd-hit-est.
    Retorna dicionário {representative_id: [member_ids...]}.
    """
    if not clstr_path.exists():
        return {}
    clusters: dict[str, list[str]] = {}
    current_members: list[str] = []
    current_rep: str | None = None

    with open(clstr_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">Cluster"):
                if current_rep is not None:
                    clusters[current_rep] = current_members
                current_members = []
                current_rep = None
            else:
                m = _CLSTR_MEMBER_RE.search(line)
                if m:
                    member_id = m.group(1).strip()
                    current_members.append(member_id)
                    if line.endswith("*"):
                        current_rep = member_id
        if current_rep is not None:
            clusters[current_rep] = current_members
    return clusters


def run_cd_hit_est(
    in_fasta: Path,
    out_fasta: Path,
    identity: float = 0.90,
    word_size: int = 5,
    threads: int = 2,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[Path, Path, dict[str, list[str]]]:
    """
    Executa cd-hit-est para colapsar redundância de sequências e retorna
    (out_fasta, clstr_path, mapping {rep_id: [member_ids]}).
    Não faz cópia silenciosa em caso de falha.
    """
    if not has_tool("cd-hit-est"):
        raise RuntimeError("cd-hit-est not found in PATH.")
    ensure_dir(out_fasta.parent)
    cmd = [
        "cd-hit-est",
        "-i",
        str(in_fasta),
        "-o",
        str(out_fasta),
        "-c",
        f"{float(identity):.2f}",
        "-n",
        str(int(word_size)),
        "-T",
        str(max(1, int(threads))),
        "-M",
        "16000",
        "-d",
        "0",
    ]
    run_command(cmd, log_fn=log_fn, check=True)
    clstr_path = Path(f"{out_fasta}.clstr")
    if not out_fasta.exists() or not clstr_path.exists():
        raise RuntimeError("cd-hit-est finished without generating expected output files.")
    mapping = parse_cd_hit_clstr(clstr_path)
    return out_fasta, clstr_path, mapping
