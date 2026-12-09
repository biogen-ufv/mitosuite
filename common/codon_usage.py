"""Codon-usage statistics that depend on the genetic code (mitochondrial codes included).

- codons(): the in-frame codons of a CDS (codon_start honoured, incomplete codons dropped).
- enc_wright(): effective number of codons, Wright (1990) Gene 87:23-29, F = (n*sum p^2 - 1)/(n - 1)
  averaged per degeneracy class, Nc = sum over classes of (amino acids in class / mean F).
- enc_sun(): the improved Nc of Sun, Yang & Xia (2013) Mol Biol Evol 30:191-196: one pseudocount
  per codon, F = sum((n_i + 1)/(n + k))^2 averaged with weights n + k, and codon families that
  differ by more than the third base (Leu, Ser, Arg) split into separate families; defined for
  short genes (ATP8, ND4L) where Wright's estimate is unstable.
- enc_expected(): Wright's curve, 2 + s + 29 / (s^2 + (1 - s)^2), s = GC3s.
- gc3s(): GC at synonymous third positions (amino acids with one codon and stops excluded).
- fourfold_third(): A, T, G, C counts at fourfold-degenerate third positions (PR2, Sueoka 1995).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache

from genetic_codes import GENETIC_CODES


def table(code) -> dict:
    """Codon -> amino acid ('*' = stop) of an NCBI code id (or of a table given as a dict)."""
    if isinstance(code, dict):
        return code
    return GENETIC_CODES.get(int(code), GENETIC_CODES[1])["table"]


def codons(seq: str, codon_start: int = 1, tbl: dict | None = None, drop_stops: bool = True) -> list[str]:
    s = str(seq).upper().replace("U", "T")[max(int(codon_start or 1), 1) - 1:]
    out = [s[i:i + 3] for i in range(0, len(s) - 2, 3)]
    out = [c for c in out if len(c) == 3 and set(c) <= set("ACGT")]
    if drop_stops and tbl is not None:
        out = [c for c in out if tbl.get(c, "*") != "*"]
    return out


@lru_cache(maxsize=None)
def _families(items: tuple) -> dict:
    tbl = dict(items)
    aa = defaultdict(list)
    for c, a in tbl.items():
        if a != "*":
            aa[a].append(c)
    fam = defaultdict(list)                       # Sun et al.: split by the first two bases
    for a, cs in aa.items():
        groups = defaultdict(list)
        for c in cs:
            groups[c[:2]].append(c)
        if len(groups) == 1 or all(len(g) >= 2 for g in groups.values()):
            for k, g in groups.items():
                fam[(a, k)] = sorted(g)
        else:                                     # a lone codon (e.g. Ile ATA) stays with its amino acid
            fam[(a, "")] = sorted(cs)
    return {"aa": {a: sorted(cs) for a, cs in aa.items()}, "fam": dict(fam)}


def _layout(tbl: dict) -> dict:
    return _families(tuple(sorted(tbl.items())))


def _nc(groups: dict, F: dict, weights: dict | None = None) -> float:
    """Sum over degeneracy classes of (groups in the class / mean F of the class). A class with no
    estimable F counts as unbiased (F = 1/k), except the 3-fold class, which takes the mean of the
    2- and 4-fold F (Wright 1990)."""
    by_k = defaultdict(list)
    for g, cs in groups.items():
        by_k[len(cs)].append(g)
    mean = {}
    for k, gs in by_k.items():
        vals = [(F[g], (weights or {}).get(g, 1)) for g in gs if g in F]
        if k > 1 and vals:
            mean[k] = sum(f * w for f, w in vals) / sum(w for _, w in vals)
    if 3 in by_k and 3 not in mean and 2 in mean and 4 in mean:
        mean[3] = (mean[2] + mean[4]) / 2
    return sum(len(gs) if k == 1 else len(gs) / mean.get(k, 1 / k) for k, gs in by_k.items())


def enc_wright(cods: list[str], tbl: dict) -> float | None:
    lay = _layout(tbl)
    cnt = Counter(cods)
    F = {}
    for a, cs in lay["aa"].items():
        n = sum(cnt[c] for c in cs)
        if len(cs) > 1 and n > 1:
            F[a] = (n * sum((cnt[c] / n) ** 2 for c in cs) - 1) / (n - 1)
    if not F:
        return None
    F = {a: f for a, f in F.items() if f > 1e-6}
    return round(float(min(_nc(lay["aa"], F), sum(len(cs) for cs in lay["aa"].values()))), 2)


def enc_sun(cods: list[str], tbl: dict, split_families: bool = True) -> float | None:
    lay = _layout(tbl)
    groups = lay["fam"] if split_families else lay["aa"]
    cnt = Counter(cods)
    if not cods:
        return None
    F, W = {}, {}
    for g, cs in groups.items():
        if len(cs) > 1:
            n = sum(cnt[c] for c in cs) + len(cs)          # one pseudocount per codon
            F[g] = sum(((cnt[c] + 1) / n) ** 2 for c in cs)
            W[g] = n
    return round(float(min(_nc(groups, F, W), sum(len(cs) for cs in groups.values()))), 2)


def enc_expected(gc3s_frac):
    s = gc3s_frac
    return 2 + s + 29 / (s ** 2 + (1 - s) ** 2)


def gc3s(cods: list[str], tbl: dict) -> float | None:
    lay = _layout(tbl)
    syn = {c for cs in lay["aa"].values() if len(cs) > 1 for c in cs}
    third = [c[2] for c in cods if c in syn]
    return round(100 * sum(b in "GC" for b in third) / len(third), 2) if third else None


def fourfold_third(cods: list[str], tbl: dict) -> Counter:
    """Third-position bases of codons whose first two bases fix the amino acid for all four thirds."""
    ff = {c[:2] for c in tbl if len({tbl[c[:2] + b] for b in "ACGT"}) == 1 and tbl[c] != "*"}
    return Counter(c[2] for c in cods if c[:2] in ff)
