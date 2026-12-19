"""Indels written the HGVS way: in a repeat, an insertion or deletion is placed at its most 3' position, as
in HGVS, MITOMAP and PhyloTree (315.1C, 8281-8289d). Aligners and VCF files use the most 5' one."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ACGT = set("ACGT")
_VAR = re.compile(r"^m\.(\d+)(?:_(\d+))?(?:([ACGTN]+)>([ACGTN]+)|(del|dup|ins)([ACGTN]*))$", re.I)


def shift_deletion(ref: str, start: int, length: int, limit: int | None = None) -> int:
    """0-based start of the most 3' equivalent deletion, its end never past `limit`."""
    end, limit = start + length, len(ref) if limit is None else min(limit, len(ref))
    while end < limit and ref[start] == ref[end] and ref[end] in ACGT:
        start, end = start + 1, end + 1
    return start


def shift_insertion(ref: str, pos: int, seq: str, limit: int | None = None) -> tuple[int, str]:
    """Most 3' equivalent insertion after the 1-based position `pos` (0 = before the first base)."""
    limit = len(ref) if limit is None else min(limit, len(ref))
    while pos < limit and seq and ref[pos] == seq[0] and seq[0] in ACGT:
        pos, seq = pos + 1, seq[1:] + seq[0]
    return pos, seq


def hgvs(pos: int, ref: str, alt: str) -> str:
    """pos: 1-based first reference base; for an insertion (ref "-"), the base before it."""
    ref, alt = ref.replace("-", ""), alt.replace("-", "")
    if ref and alt:
        return f"m.{pos}{ref}>{alt}"
    if alt:
        return f"m.{pos}_{pos + 1}ins{alt}"
    return f"m.{pos}del{ref}" if len(ref) == 1 else f"m.{pos}_{pos + len(ref) - 1}del{ref}"


def normalize(mutation: str, ref: str) -> str:
    """One spelling for the same indel: m.247GA>G, m.248del and m.248delA -> m.249delA (rCRS). Substitutions,
    and anything that does not agree with the reference or is not understood, come back unchanged."""
    text = str(mutation).strip()
    m = _VAR.match(text)
    if not m:
        return text
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    op, bases = (m.group(5) or "").lower(), (m.group(6) or "").upper()
    if not 1 <= a <= b <= len(ref):
        return text
    span = ref[a - 1:b]
    if m.group(3):
        old, new = m.group(3).upper(), m.group(4).upper()
        if len(old) == len(new) or ref[a - 1:a - 1 + len(old)] != old:
            return text
        while old and new and old[-1] == new[-1]:
            old, new = old[:-1], new[:-1]
        while old and new and old[0] == new[0]:
            old, new, a = old[1:], new[1:], a + 1
        if old and new:
            return text                          # deletion and insertion at once
        if new:
            return hgvs(*_ins(ref, a - 1, new))
        span = old
    elif op == "ins":
        return hgvs(*_ins(ref, a, bases)) if bases and b == a + 1 else text
    elif bases and bases != span:
        return text
    elif op == "dup":
        return hgvs(*_ins(ref, b, span))
    if set(span) - ACGT:
        return text
    start = shift_deletion(ref, a - 1, len(span))
    return hgvs(start + 1, ref[start:start + len(span)], "-")


def _ins(ref: str, pos: int, seq: str) -> tuple[int, str, str]:
    pos, seq = shift_insertion(ref, pos, seq)
    return pos, "-", seq


def load_table(path, ref: str) -> pd.DataFrame:
    """A variant database with one row per variant ("mutation"): rows broken in the source file (no
    m.<position>) left out, indels in one spelling, repeated entries of a variant joined with " | "."""
    df = pd.read_csv(Path(path), dtype=str, on_bad_lines="skip")
    if "mutation" not in df.columns:
        return df
    df = df[df["mutation"].str.match(r"\s*m\.\d", na=False)].copy()
    df["mutation"] = [normalize(m, ref) for m in df["mutation"]]
    info = [c for c in df.columns if c != "mutation"]
    return df.groupby("mutation")[info].agg(
        lambda v: " | ".join(sorted({x for x in v.dropna() if x}))).reset_index()
