"""Features in circular coordinates.

Convention: `start` is 0-based on the + strand and lies in [0, L). `end = start + length`
can exceed L when the feature crosses the origin. All arithmetic (overlap,
rotation, reverse complement) is circular, so genes that span position 1
are handled without special cases.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation, SimpleLocation


@dataclass
class Feature:
    kind: str            # CDS | tRNA | rRNA | D-loop | misc_feature
    name: str            # canonical name (genes.ALL_GENES) or free text
    start: int
    length: int
    strand: int          # +1 / -1
    score: float = 0.0
    source: str = ""
    partial_stop: str = ""          # "", "T" or "TA" (stop completed by polyadenylation)
    anticodon_pos: int | None = None  # 0-based + strand position of the anticodon's 1st nt (5' end on the gene's strand)
    anticodon: str = ""
    notes: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    @property
    def end(self) -> int:
        return self.start + self.length

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Feature":
        return cls(**d)


def rc(s: str) -> str:
    return str(Seq(s).reverse_complement())


def circ_slice(seq: str, start: int, length: int) -> str:
    L = len(seq)
    start %= L
    if start + length <= L:
        return seq[start:start + length]
    return (seq + seq)[start:start + length] if length <= L else ""


def kept_positions(f: Feature, L: int) -> list[int]:
    """+ strand positions of the feature in + order, without the nucleotides skipped by a
    frameshift (evidence["skip"] = [(first skipped position, + strand, 0-based; n)])."""
    skip = {(p + i) % L for p, n in f.evidence.get("skip", []) for i in range(n)}
    return [(f.start + i) % L for i in range(f.length) if (f.start + i) % L not in skip]


def feature_seq(seq: str, f: Feature) -> str:
    if f.evidence.get("skip"):
        s = "".join(seq[i] for i in kept_positions(f, len(seq)))
    else:
        s = circ_slice(seq, f.start, f.length)
    return rc(s) if f.strand == -1 else s


def overlap(a: Feature, b: Feature, L: int, circular: bool = True) -> int:
    shifts = (-L, 0, L) if circular else (0,)
    return sum(max(0, min(a.end, b.end + s) - max(a.start, b.start + s)) for s in shifts)


def circ_dist(a: int, b: int, L: int) -> int:
    """Signed shortest circular distance b - a."""
    d = (b - a) % L
    return d - L if d > L // 2 else d


# ---- oriented coordinates (on the gene's own strand) ----------------------- #
def to_oriented(start: int, length: int, strand: int, L: int) -> int:
    """Start of the interval on the strand's own genome (rc for strand -1)."""
    return start % L if strand == 1 else (L - (start + length)) % L


def from_oriented(ostart: int, length: int, strand: int, L: int) -> int:
    return ostart % L if strand == 1 else (L - (ostart + length)) % L


def oriented_pos_to_plus(opos: int, strand: int, L: int) -> int:
    """Single position (0-based) on the oriented strand -> + strand."""
    return opos % L if strand == 1 else (L - 1 - opos) % L


# ---- Biopython conversion ----------------------------------------------- #
def to_location(f: Feature, L: int):
    if f.evidence.get("skip"):
        runs, cur = [], None
        for p in kept_positions(f, L):
            if cur is not None and p == cur[1]:
                cur[1] = p + 1
            else:
                cur = [p, p + 1]
                runs.append(cur)
        parts = [SimpleLocation(a, b, f.strand) for a, b in runs]
        if len(parts) == 1:
            return parts[0]
        return CompoundLocation(parts if f.strand == 1 else parts[::-1])
    if f.end <= L:
        return SimpleLocation(f.start, f.end, f.strand)
    a = SimpleLocation(f.start, L, f.strand)
    b = SimpleLocation(0, f.end - L, f.strand)
    return CompoundLocation([a, b] if f.strand == 1 else [b, a])


def from_location(loc, L: int) -> tuple[int, int, int]:
    """(start, length, strand) of a Biopython location; joins across the origin become a single
    circular interval; other joins (introns) are reduced to the overall span."""
    strand = loc.strand or 1
    parts = sorted(loc.parts, key=lambda p: int(p.start))
    if len(parts) == 2 and int(parts[0].start) == 0 and int(parts[1].end) == L:
        start = int(parts[1].start)
        return start, (L - start) + int(parts[0].end), strand
    start, end = int(parts[0].start), max(int(p.end) for p in parts)
    return start, end - start, strand


# ---- global transformations --------------------------------------------- #
def rotate(seq: str, feats: list[Feature], offset: int) -> tuple[str, list[Feature]]:
    L = len(seq)
    offset %= L
    for f in feats:
        f.start = (f.start - offset) % L
        if f.anticodon_pos is not None:
            f.anticodon_pos = (f.anticodon_pos - offset) % L
        if f.evidence.get("skip"):                 # frameshift positions are genome coordinates too
            f.evidence["skip"] = [((p - offset) % L, n) for p, n in f.evidence["skip"]]
    return seq[offset:] + seq[:offset], feats


def reverse_complement(seq: str, feats: list[Feature]) -> tuple[str, list[Feature]]:
    L = len(seq)
    for f in feats:
        f.start = (L - f.end) % L
        f.strand *= -1
        if f.anticodon_pos is not None:
            f.anticodon_pos = (L - 1 - f.anticodon_pos) % L
        if f.evidence.get("skip"):                 # skipped run p..p+n-1 -> L-p-n..L-p-1
            f.evidence["skip"] = [((L - p - n) % L, n) for p, n in f.evidence["skip"]]
    return rc(seq), feats


def apply_anchor(seq: str, feats: list[Feature], anchor: str, revcomp_if_minus: bool = False
                 ) -> tuple[str, list[Feature], str]:
    """Rotate the circular genome so the anchor gene starts at position 1.
    Returns (seq, feats, message)."""
    if not anchor:
        return seq, feats, ""
    hits = [f for f in feats if f.name == anchor]
    if not hits:
        return seq, feats, f"Anchor gene {anchor} was not found, so the genome was not rotated."
    a = max(hits, key=lambda f: f.score)
    if a.strand == -1 and revcomp_if_minus:
        seq, feats = reverse_complement(seq, feats)
    offset = a.start
    seq, feats = rotate(seq, feats, offset)
    return seq, feats, f"Genome rotated: {anchor} ({'+' if a.strand == 1 else '-'}) at position 1."


def sort_features(feats: list[Feature]) -> list[Feature]:
    order = {"D-loop": 3, "misc_feature": 3, "rRNA": 1, "tRNA": 2, "CDS": 0}
    return sorted(feats, key=lambda f: (f.start, order.get(f.kind, 9)))
