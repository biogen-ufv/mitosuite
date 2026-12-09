"""ATP8 by ORF search next to ATP6.

ATP8 is short (~50 aa) and the least conserved mitochondrial protein: in spiders miniprot
finds no hit in about half of the genomes, even against the whole DB. Its position is very
constant, though: it ends right at the start of ATP6 (in spiders the TAA stop overlaps ATP6
by 1, 4 or 7 bp in 59 of 63 RefSeq records), on the same strand.

When ATP8 is missing and ATP6 was found, every ORF on that strand whose stop codon ends
between OV_MIN and OV_MAX bp around the ATP6 start is aligned to the ATP8 proteins of the
closest references (BLOSUM62). Each start codon of the ORF is a candidate; unaligned
N-terminal residues on either side are penalized, so the start that matches the references'
N-terminus (MPQL... in spiders) wins. The best candidate is accepted above MIN_SCORE.

Not searched when most of the closest references have no ATP8 (nematodes, flatworms,
some bivalves lack the gene): otherwise an ORF would always be found.
"""
from __future__ import annotations

from Bio.Align import PairwiseAligner, substitution_matrices

from . import genes
from .features import Feature, from_oriented, overlap, to_oriented
from .pcg import Oriented, translate

MIN_AA, MAX_AA = 30, 90
OV_MIN, OV_MAX = -60, 50      # ATP8 3' end relative to the ATP6 start (bp of overlap; < 0 = gap; vertebrates ~46;
                              # Pogonomyrmex ants: ATP8 stop ends 50-53 bp before ATP6)
TRNA_OVERLAP = 25            # tolerated overlap with a tRNA (predicted spider tRNA 3' ends overshoot)
MIN_SCORE = 40.0              # best alignment score (BLOSUM62) to accept a candidate
N_REFS = 20                   # closest references whose ATP8 are used
MIN_REFS_WITH_ATP8 = 0.5      # fraction of the 10 closest references that must have ATP8

_aligner = None


def _get_aligner() -> PairwiseAligner:
    global _aligner
    if _aligner is None:
        a = PairwiseAligner()
        a.mode = "global"
        a.substitution_matrix = substitution_matrices.load("BLOSUM62")
        a.open_gap_score, a.extend_gap_score = -10.0, -1.0
        # N-terminus must match (start choice): unaligned residues at the left end cost 1 each;
        # the C-terminus is fixed by ATP6 and may differ freely
        a.query_left_open_gap_score = a.query_left_extend_gap_score = -1.0
        a.target_left_open_gap_score = a.target_left_extend_gap_score = -1.0
        a.query_right_open_gap_score = a.query_right_extend_gap_score = 0.0
        a.target_right_open_gap_score = a.target_right_extend_gap_score = 0.0
        _aligner = a
    return _aligner


def _clean(p: str) -> str:
    return "".join(c for c in p.upper() if c in "ACDEFGHIKLMNPQRSTVWY")


def _blocks(f: Feature, b: Feature, L: int, circular: bool) -> bool:
    ov = overlap(f, b, L, circular)
    if b.kind != "tRNA":
        return ov > 0
    # a tRNA > 50% inside the ATP8 without the 3 detectors is dropped later by the pipeline
    # (drop_conflicting_trnas), so it does not block the ORF either
    doomed = ov > 0.5 * b.length and len(b.evidence.get("tools", [])) < 3
    return ov > TRNA_OVERLAP and not doomed


def rescue(seq: str, pcgs: list[Feature], others: list[Feature], gcode: int, circular: bool,
           db, ranked_accs: list[str], log=print) -> Feature | None:
    if any(f.name == "ATP8" and f.kind == "CDS" for f in pcgs):
        return None
    a6 = next((f for f in pcgs if f.name == "ATP6" and f.kind == "CDS"), None)
    if a6 is None or not ranked_accs:
        return None
    by_acc = {}
    for p in db.proteins.get("ATP8", []):
        by_acc.setdefault(p.acc, p)
    top = ranked_accs[:10]
    if sum(a in by_acc for a in top) < MIN_REFS_WITH_ATP8 * len(top):
        log("ATP8 not searched: most of the closest references have no ATP8.")
        return None
    refs = [_clean(by_acc[a].seq) for a in ranked_accs[:N_REFS] if a in by_acc]
    refs = [r for r in refs if len(r) >= 20]
    if not refs:
        return None

    L, s = len(seq), a6.strand
    O = Oriented(seq, s, circular)
    a6o = to_oriented(a6.start, a6.length, s, L)
    starts, stops = genes.start_codons(gcode), genes.stop_codons(gcode)
    blockers = [f for f in pcgs + others if f is not a6 and f.kind in ("CDS", "rRNA", "tRNA")]
    aln = _get_aligner()

    best = None
    for ov in range(OV_MIN, OV_MAX + 1):
        end = a6o + ov                       # oriented, exclusive end of ATP8 (stop included)
        if O.sub(end - 3, 3) not in stops:
            continue
        p = end - 6
        while end - p <= MAX_AA * 3 + 3:
            c = O.sub(p, 3)
            if c is None or c in stops:
                break
            n = end - p
            if c in starts and n >= MIN_AA * 3 + 3:
                start = from_oriented(p, n, s, L)
                f = Feature("CDS", "ATP8", start, n, s)
                if not any(_blocks(f, b, L, circular) for b in blockers):
                    prot = "M" + translate(O.sub(p + 3, n - 6), gcode)
                    sc = max(aln.score(prot, r) for r in refs)
                    if best is None or sc > best[0]:
                        best = (sc, f, ov)
            p -= 3
    if best is None or best[0] < MIN_SCORE:
        log(f"ATP8 not found by ORF search next to ATP6"
            + (f" (best score {best[0]:.0f} < {MIN_SCORE:.0f})." if best else "."))
        return None
    sc, f, ov = best
    f.score, f.source = sc, "orf-search"
    f.evidence = {"orf_score": round(sc, 1), "overlap_atp6": ov, "refs": len(refs)}
    f.notes.append(f"found by ORF search next to ATP6 (similarity to the closest references' ATP8: "
                   f"score {sc:.0f}); check the start codon")
    log(f"ATP8 rescued by ORF search next to ATP6 (score {sc:.0f}, {f.length} bp, overlap with ATP6 {ov} bp).")
    return f
