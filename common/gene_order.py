"""Shared gene-order primitives for the Gene Order & Rearrangements tools (CREx, qGO, qMGR, Gene Order).

A genome is a circular list of signed genes: [(name, strand), ...] with strand +1 / -1
(0 = strand-neutral, e.g. spacers). The same circular genome can be written starting at any
gene and read from either strand, so every comparison here is invariant to rotation and to
reading the whole genome on the opposite strand:

* adjacencies are built from gene extremities (tail/head), so A(+) B(+) and B(-) A(-) are the
  same adjacency;
* `normalize` rotates/flips a genome to a canonical start (an anchor gene on the + strand);
* `dcj_distance` is the exact Double-Cut-and-Join distance between two circular signed genomes
  with the same gene content (Yancopoulos et al. 2005; Bergeron et al. 2006).
"""
from __future__ import annotations

import io
import re
from typing import Iterable

from Bio import SeqIO

from common.genes import feature_name, infer_leu_ser_anticodons
from ringmap.genes import PCGS

Gene = tuple[str, int]

# Preferred anchors for the canonical start (most conserved position in metazoan mtDNA first)
ANCHOR_PREFERENCE = ["COX1", "COX2", "COX3", "CYTB", "ATP6", "ND1", "ND2", "ND4", "ND5", "rrnL", "rrnS"]

_PCG_SET = set(PCGS)


# -----------------------------------------------------------------------------
# Signed genomes: orientation, rotation, canonical form
# -----------------------------------------------------------------------------
def flip(genome: list[Gene]) -> list[Gene]:
    """The same circular genome read on the opposite strand."""
    return [(g, -s) for g, s in reversed(genome)]


def rotate_to(genome: list[Gene], index: int) -> list[Gene]:
    return genome[index:] + genome[:index]


def choose_anchor(genomes: Iterable[list[Gene]], preference: Iterable[str] = ANCHOR_PREFERENCE) -> str | None:
    """A gene present exactly once in every genome (preferring conserved PCGs), or None."""
    genomes = list(genomes)
    if not genomes:
        return None
    counts = []
    for gen in genomes:
        c: dict[str, int] = {}
        for g, _ in gen:
            c[g] = c.get(g, 0) + 1
        counts.append(c)
    common = [g for g, n in counts[0].items() if n == 1 and all(c.get(g) == 1 for c in counts[1:])]
    if not common:
        return None
    for g in preference:
        if g in common:
            return g
    return sorted(common)[0]


def normalize(genome: list[Gene], anchor: str | None = None) -> list[Gene]:
    """Rotate/flip so the genome starts at `anchor` on the + strand. Without an anchor (or when
    the anchor is absent), returns the lexicographically smallest of all rotations of both
    readings, which is still a unique representative of the circular genome."""
    if not genome:
        return []
    if anchor is not None:
        idx = [i for i, (g, _) in enumerate(genome) if g == anchor]
        if len(idx) == 1:
            i = idx[0]
            if genome[i][1] < 0:
                genome = flip(genome)
                i = len(genome) - 1 - i
            return rotate_to(genome, i)
    candidates = []
    for gen in (genome, flip(genome)):
        for i in range(len(gen)):
            candidates.append(rotate_to(gen, i))
    return min(candidates, key=lambda x: [(g, s) for g, s in x])


def order_key(genome: list[Gene], signed: bool = True) -> tuple:
    """Hashable key of a normalized genome (use the same anchor for every genome compared)."""
    return tuple(genome) if signed else tuple(g for g, _ in genome)


# -----------------------------------------------------------------------------
# Adjacencies and breakpoints
# -----------------------------------------------------------------------------
def _left(g: Gene):
    name, s = g
    return (name, "h") if s < 0 else (name, "t")


def _right(g: Gene):
    name, s = g
    return (name, "t") if s < 0 else (name, "h")


def adjacency(a: Gene, b: Gene, signed: bool = True) -> frozenset:
    """Adjacency between consecutive genes a -> b, independent of the reading direction."""
    if signed:
        return frozenset((_right(a), _left(b)))
    return frozenset((("u", a[0]), ("u", b[0]))) if a[0] != b[0] else frozenset({("u2", a[0])})


def adjacencies(genome: list[Gene], signed: bool = True) -> list[frozenset]:
    """Circular list of adjacencies (adjacency i joins gene i and gene i+1)."""
    n = len(genome)
    if n < 2:
        return []
    return [adjacency(genome[i], genome[(i + 1) % n], signed) for i in range(n)]


def gene_adjacencies(genome: list[Gene], signed: bool = True) -> list[tuple[frozenset, frozenset]]:
    """For each gene, its (left, right) adjacencies."""
    adj = adjacencies(genome, signed)
    n = len(genome)
    if not adj:
        return [(frozenset(), frozenset()) for _ in genome]
    return [(adj[(i - 1) % n], adj[i]) for i in range(n)]


def count_breakpoints(a: list[Gene], b: list[Gene], signed: bool = True) -> int:
    """Adjacencies of b that are not adjacencies of a."""
    adj_a = set(adjacencies(a, signed))
    return sum(1 for x in adjacencies(b, signed) if x not in adj_a)


def breakpoint_distance(a: list[Gene], b: list[Gene], signed: bool = True) -> float:
    """Normalized breakpoint distance in [0, 1]: 1 - shared / max(#adjacencies)."""
    sa, sb = set(adjacencies(a, signed)), set(adjacencies(b, signed))
    m = max(len(sa), len(sb))
    if m == 0:
        return 0.0
    return 1.0 - len(sa & sb) / m


# -----------------------------------------------------------------------------
# DCJ distance
# -----------------------------------------------------------------------------
def dcj_distance(a: list[Gene], b: list[Gene]) -> int:
    """Exact DCJ distance between two circular unichromosomal signed genomes with the same set of
    unique genes: d = N - C, C = number of cycles of the adjacency graph."""
    ga, gb = [g for g, _ in a], [g for g, _ in b]
    if sorted(ga) != sorted(gb) or len(set(ga)) != len(ga):
        raise ValueError("DCJ distance needs the same set of unique genes in both genomes.")
    n = len(a)
    if n == 0:
        return 0
    if n == 1:
        return 0

    def partner_map(genome):
        m = {}
        for i in range(len(genome)):
            x, y = _right(genome[i]), _left(genome[(i + 1) % len(genome)])
            m[x] = y
            m[y] = x
        return m

    pa, pb = partner_map(a), partner_map(b)
    seen = set()
    cycles = 0
    for start in pa:
        if start in seen:
            continue
        cycles += 1
        x = start
        while True:
            seen.add(x)
            y = pa[x]
            seen.add(y)
            x = pb[y]
            if x == start:
                break
    return n - cycles


# -----------------------------------------------------------------------------
# GenBank extraction
# -----------------------------------------------------------------------------
def gene_class(name: str) -> str:
    if name in _PCG_SET:
        return "PCG"
    if name.startswith("trn"):
        return "tRNA"
    if name in ("rrnS", "rrnL"):
        return "rRNA"
    if name == "CR":
        return "CR"
    return "Other"


def record_display_name(record) -> str:
    """Organism, or the haplotype name written by the Gene Order de-duplication, or the id."""
    organism = record.annotations.get("organism", "").strip()
    if not organism or organism in (".", "-", "None"):
        m = re.search(r"Deduplicated species\s+([\w_]+)", record.description, re.IGNORECASE)
        if m:
            return m.group(1)
        return record.id if record.id and record.id != "." else record.name
    return organism


_TYPES = {"gene", "cds", "trna", "rrna", "d-loop", "misc_feature", "rep_origin"}


def record_gene_order(record, classes: Iterable[str] = ("PCG", "tRNA", "rRNA", "CR"),
                      suffix_duplicates: bool = True) -> list[Gene]:
    """Signed gene order of a GenBank record in coordinate order.

    The class (PCG/tRNA/rRNA/CR) comes from the standardized gene name, not from the feature
    type, so `gene` features of tRNAs/rRNAs are not taken for PCGs. A `gene` and its
    CDS/tRNA/rRNA (same name, overlapping) count once. Genuine extra copies of a gene get
    a suffix (trnL_2, CR_2) when `suffix_duplicates`, otherwise they are dropped."""
    classes = set(classes)
    found = []
    for feat in record.features:
        ftype = feat.type.lower()
        if ftype not in _TYPES or feat.location is None:
            continue
        name = feature_name(feat)
        if not name:
            continue
        if ftype in ("misc_feature", "rep_origin") and name != "CR":
            continue
        if gene_class(name) not in classes:
            continue
        # pieces, not start..end: a gene across the origin, join(16024..16569,1..576), does not cover the genome
        parts = sorted((int(p.start), int(p.end)) for p in feat.location.parts)
        strand = feat.location.strand if feat.location.strand in (1, -1) else 1
        found.append((parts, name, strand))
    found.sort(key=lambda x: (x[0][0][0], x[0][-1][1]))

    try:
        length = len(record.seq)
    except TypeError:
        length = 0
    circular = record.annotations.get("topology") != "linear"
    kept: list[tuple[list[tuple[int, int]], str, int]] = []
    for parts, name, strand in found:
        same = next((k for k in kept if k[1] == name and (
            any(a < e and s < b for a, b in parts for s, e in k[0])
            # one gene annotated as two features, one on each side of the origin
            or (circular and length and k[2] == strand and len(parts) == len(k[0]) == 1
                and k[0][0][0] == 0 and parts[-1][1] == length))), None)
        if same is None:
            kept.append((parts, name, strand))
        else:
            same[0].extend(parts)

    order: list[Gene] = []
    counts: dict[str, int] = {}
    for _, name, strand in kept:
        counts[name] = counts.get(name, 0) + 1
        if counts[name] > 1:
            if not suffix_duplicates:
                continue
            name = f"{name}_{counts[name]}"
        order.append((name, strand))
    return order


def parse_gene_orders(gbk_bytes: bytes, classes: Iterable[str] = ("PCG", "tRNA", "rRNA", "CR"),
                      suffix_duplicates: bool = True) -> dict[str, list[Gene]]:
    """{display name: signed gene order} for every record of a (multi-)GenBank file."""
    genomes: dict[str, list[Gene]] = {}
    text = gbk_bytes.decode("utf-8", errors="replace")
    for record in SeqIO.parse(io.StringIO(text), "genbank"):
        infer_leu_ser_anticodons(record)   # trnL1/L2, trnS1/S2 when the file does not say
        order = record_gene_order(record, classes, suffix_duplicates)
        if not order:
            continue
        name = record_display_name(record)
        if name in genomes:
            name = f"{name}_{record.id}"
        genomes[name] = order
    return genomes
