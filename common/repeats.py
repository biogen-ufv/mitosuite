"""Repeat finders for the Repeats module (pure Python, fast enough for whole mitogenomes).

- ssrs(): microsatellites as in MISA (Thiel et al. 2003; Beier et al. 2017): the smallest repeat
  unit (1-6 bp) with a minimum number of copies per unit size (default 10/6/5/5/5/5), mono-
  nucleotide runs included, and the motif class (unit and its reverse complement, all rotations
  collapsed, e.g. AC/GT) used in SSR surveys.
- palindromes(): maximal reverse-complement palindromes (each centre reported once, at its
  longest), the seed of cruciform structures.
- hairpins(): maximal perfect inverted repeats with a loop (stem >= min_stem, loop 3-max_loop
  nt), one per outer boundary.
- dispersed_repeats(): REPuter-like maximal exact repeats >= min_len between two places of the
  sequence, forward (direct, F) and reverse-complement (inverted, P), with their distance.
All coordinates are 1-based and inclusive on the sequence given.
"""
from __future__ import annotations

from collections import defaultdict

COMP = str.maketrans("ACGTN", "TGCAN")
MISA_DEFAULT = {1: 10, 2: 6, 3: 5, 4: 5, 5: 5, 6: 5}
UNIT_NAME = {1: "mono", 2: "di", 3: "tri", 4: "tetra", 5: "penta", 6: "hexa"}


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def _primitive(u: str) -> bool:
    """False for units that are themselves repeats (ATAT = AT x 2)."""
    k = len(u)
    return not any(k % d == 0 and u == u[:d] * (k // d) for d in range(1, k))


def motif_class(unit: str) -> str:
    """Canonical SSR class: the smallest rotation of the unit and of its reverse complement."""
    rots = lambda u: [u[i:] + u[:i] for i in range(len(u))]
    a, b = min(rots(unit)), min(rots(revcomp(unit)))
    return f"{min(a, b)}/{max(a, b)}" if a != b else a


def ssrs(seq: str, min_copies: dict | None = None) -> list[dict]:
    mc = {**MISA_DEFAULT, **(min_copies or {})}
    s, L, out, i = seq.upper(), len(seq), [], 0
    while i < L:
        hit = None
        for k in range(1, 7):
            u = s[i:i + k]
            if len(u) < k or set(u) - set("ACGT") or not _primitive(u):
                continue
            j = i + k
            while s[j:j + k] == u:
                j += k
            n = (j - i) // k
            if n >= mc.get(k, 99):
                hit = (k, u, n, j)
                break
        if hit:
            k, u, n, j = hit
            out.append({"Start": i + 1, "End": j, "Unit": u, "Unit size": k, "Copies": n,
                        "SSR type": UNIT_NAME[k], "Motif class": motif_class(u), "Sequence": s[i:j]})
            i = j
        else:
            i += 1
    return out


def palindromes(seq: str, min_len: int = 10) -> list[dict]:
    s, L, out = seq.upper(), len(seq), []
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    for c in range(1, L):                       # centre between c-1 and c
        k = 0
        while c - 1 - k >= 0 and c + k < L and comp.get(s[c - 1 - k]) == s[c + k]:
            k += 1
        if 2 * k >= min_len:
            a, b = c - k, c + k
            out.append({"Start": a + 1, "End": b, "Length (bp)": b - a, "Arm (bp)": k, "Sequence": s[a:b]})
    return out


def hairpins(seq: str, min_stem: int = 8, max_loop: int = 20, min_loop: int = 3) -> list[dict]:
    s, L = seq.upper(), len(seq)
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}
    best = {}
    for i in range(1, L):                       # left stem ends at i (exclusive)
        for g in range(min_loop, max_loop + 1):
            r = i + g                           # right stem starts at r
            if r >= L or comp.get(s[i - 1]) != s[r]:
                continue
            k = 0
            while i - 1 - k >= 0 and r + k < L and comp.get(s[i - 1 - k]) == s[r + k]:
                k += 1
            if k >= min_stem:
                a, b = i - k, r + k
                if (a, b) not in best or best[(a, b)][0] < k:
                    best[(a, b)] = (k, g)
    out = []
    for (a, b), (k, g) in sorted(best.items()):
        out.append({"Start": a + 1, "End": b, "Length (bp)": b - a, "Stem (bp)": k, "Loop (nt)": g,
                    "Sequence": s[a:b]})
    return out


def dispersed_repeats(seq: str, min_len: int = 20, kinds=("F", "P"), max_hits: int = 5000) -> list[dict]:
    """Maximal exact repeats of >= min_len bp: F = direct copy, P = inverted (reverse-complement)
    copy. Tandem copies (overlapping or adjacent F) are left to TRF/SSR."""
    s, L = seq.upper(), len(seq)
    k = max(8, min(min_len, 16))
    index = defaultdict(list)
    for i in range(L - k + 1):
        w = s[i:i + k]
        if "N" not in w:
            index[w].append(i)
    rc = revcomp(s)
    seen, out = set(), []

    def add(kind, a1, b1, a2, b2):
        key = (kind, a1, b1, a2, b2) if (a1, b1) <= (a2, b2) else (kind, a2, b2, a1, b1)
        if key in seen:
            return
        seen.add(key)
        ln = b1 - a1
        out.append({"Type": "F (direct)" if kind == "F" else "P (inverted)", "Length (bp)": ln,
                    "Copy 1": f"{key[1] + 1}-{key[2]}", "Copy 2": f"{key[3] + 1}-{key[4]}",
                    "Distance (bp)": key[3] - key[2], "Sequence": s[key[1]:key[2]],
                    "_a": key[1]})

    if "F" in kinds:
        for w, pos in index.items():
            if len(pos) < 2 or len(pos) > 200:
                continue
            for x in range(len(pos)):
                for y in range(x + 1, len(pos)):
                    i, j = pos[x], pos[y]
                    if i > 0 and j > 0 and s[i - 1] == s[j - 1]:
                        continue                     # not left-maximal: found from an earlier seed
                    e = k
                    while j + e < L and s[i + e] == s[j + e]:
                        e += 1
                    if e >= min_len and i + e <= j:  # no overlap (tandem copies left out)
                        add("F", i, i + e, j, j + e)
                    if len(out) >= max_hits:
                        return out
    if "P" in kinds:
        for i in range(L - k + 1):
            w = rc[L - i - k:L - i]                  # reverse complement of s[i:i+k]
            for j in index.get(w, ()):
                if j <= i:
                    continue
                # s[i:i+e] pairs with revcomp(s[j-?]): extend outward (left of i, right of j+k)
                if i > 0 and j + k < L and s[i - 1] == revcomp(s[j + k]):
                    continue                         # not maximal on the outside
                e = k
                while i + e < L and j - (e - k) - 1 >= 0 and s[i + e] == revcomp(s[j - (e - k) - 1]):
                    e += 1
                a2 = j + k - e
                if e >= min_len and i + e <= a2:
                    add("P", i, i + e, a2, j + k)
                if len(out) >= max_hits:
                    return out
    for r in out:
        r.pop("_a", None)
    return sorted(out, key=lambda r: -r["Length (bp)"])
