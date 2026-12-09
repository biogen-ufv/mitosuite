"""Control-region motif tools for the Repeats module.

* control-region coordinates from the annotation (workspace genomes / GenBank);
* IUPAC motif search with mismatches, on both strands, restricted to the control region(s);
* conserved sequence blocks: the control regions are aligned (MAFFT) and windows of high
  identity across all genomes are reported (candidate CSBs / ETAS / TAS), labelled when they
  contain a preset motif. Conserved blocks are the data-driven way to find these elements, since
  their consensus varies between lineages.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

from common.genes import feature_name

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT",
         "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}


def cr_ranges_from_gb(gb_text: str) -> dict[str, list[tuple[int, int]]]:
    """{record id: [(start0, end0_exclusive), ...]} of control regions (D-loop / CR features)."""
    out = {}
    for rec in SeqIO.parse(io.StringIO(gb_text), "genbank"):
        L = len(rec.seq)
        for f in rec.features:
            if f.type in ("D-loop", "misc_feature", "rep_origin", "misc_RNA") and feature_name(f) == "CR":
                for p in f.location.parts:
                    out.setdefault(rec.id, []).append((int(p.start), min(int(p.end), L)))
    return out


def _match(window: str, pat: str) -> int:
    return sum(c not in IUPAC.get(p, p) for c, p in zip(window, pat))


def find_motif(seq: str, pattern: str, max_mm: int = 0, both: bool = True,
               ranges: list[tuple[int, int]] | None = None) -> list[dict]:
    """Hits of an IUPAC pattern with up to max_mm mismatches; coordinates 1-based on seq."""
    seq, pat = seq.upper(), pattern.upper().strip()
    k = len(pat)
    if not k:
        return []
    regions = ranges or [(0, len(seq))]
    hits = []
    strands = [("+", pat)] + ([("-", str(Seq(pat).reverse_complement()))] if both else [])
    for strand, p in strands:
        if strand == "-" and p == pat:
            continue                                   # palindromic motif: one strand is enough
        for a, b in regions:
            for i in range(a, max(a, b - k + 1)):
                mm = _match(seq[i:i + k], p)
                if mm <= max_mm:
                    hits.append({"Start": i + 1, "End": i + k, "Strand": strand, "Mismatches": mm,
                                 "Sequence": seq[i:i + k]})
    return hits


def main_cr(seqs: dict[str, str], cr_map: dict) -> tuple[dict, dict]:
    """Longest control region of each genome: ({id: sequence}, {id: 0-based genome start}).
    A control region annotated across the origin of a circular genome (two parts, one ending at
    the last base and one starting at the first) is joined back into one sequence."""
    out, off = {}, {}
    for rid, rr in cr_map.items():
        if rid not in seqs or not rr:
            continue
        L, rr = len(seqs[rid]), sorted(set(rr))
        tail = [r for r in rr if r[1] == L]
        head = [r for r in rr if r[0] == 0]
        pieces = [(b - a, seqs[rid][a:b], a) for a, b in rr]
        if tail and head and tail[0] != head[0]:
            (a, _), (_, b) = tail[0], head[0]
            pieces.append((L - a + b, seqs[rid][a:] + seqs[rid][:b], a))
        _, out[rid], off[rid] = max(pieces, key=lambda x: x[0])
    return out, off


def conserved_blocks(cr_seqs: dict[str, str], min_len: int = 12, min_ident: float = 0.85,
                     presets: dict[str, str] | None = None,
                     offsets: dict[str, int] | None = None,
                     lengths: dict[str, int] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aligns the control regions and returns (blocks, identity profile). offsets: genome start
    of each control region, so block positions are given in genome coordinates."""
    offsets = offsets or {}
    from common.diversity import align_nt
    aln = align_nt(cr_seqs)
    names = list(aln)
    L = max(len(v) for v in aln.values())
    m = np.array([list(aln[n].ljust(L, "-")) for n in names])
    ident = np.zeros(L)
    for j in range(L):
        col = [c for c in m[:, j] if c in "ACGT"]
        if len(col) == len(names):                     # no gap: share of the most common base
            ident[j] = max(col.count(b) for b in "ACGT") / len(col)
    prof = pd.DataFrame({"column": np.arange(1, L + 1), "identity": ident})
    smooth = np.convolve(ident, np.ones(min_len) / min_len, mode="valid")
    good = smooth >= min_ident
    blocks, j = [], 0
    while j < len(good):
        if good[j]:
            k = j
            while k + 1 < len(good) and good[k + 1]:
                k += 1
            a, b = j, k + min_len                       # alignment columns [a, b)
            cons = "".join(max("ACGT", key=lambda x: list(m[:, c]).count(x)) for c in range(a, b))
            pos = {}
            for r, n in enumerate(names):
                before = sum(ch != "-" for ch in m[r, :a])
                p0 = before + offsets.get(n, 0)
                pos[n] = (p0 % lengths[n] if lengths and lengths.get(n) else p0) + 1   # across the origin
            label = ""
            for name, pat in (presets or {}).items():
                if pat and len(pat) >= 6 and find_motif(cons, pat, 0 if len(pat) <= 7 else 1, both=False):
                    label = (label + "/" if label else "") + name
            blocks.append({"block": f"B{len(blocks) + 1}", "alignment columns": f"{a + 1}-{b}", "length": b - a,
                           "mean identity": round(float(ident[a:b].mean()), 3), "consensus": cons,
                           "matches preset": label,
                           "start (genome coordinate)": "; ".join(f"{n}:{p}" for n, p in pos.items())})
            j = k + min_len
        else:
            j += 1
    return pd.DataFrame(blocks), prof
