"""Gene order (synteny) of the closest curated references applied to the tRNAs.

The DB keeps the gene order of every curated reference (featureProt/gene_order.tsv). Two uses:
  * filter: a weakly supported tRNA (single method or rescued) whose position is not seen in any
    of the closest references (none of its neighbours is within 2 genes of it there) is dropped;
  * search: an expected tRNA still missing is searched again, with relaxed thresholds, only in
    the stretch where most closest references put it (between the same two neighbouring genes).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from . import genes
from .features import Feature, circ_slice, overlap
from .tools import find, run

N_REFS = 10            # closest references whose gene order is consulted
MIN_INFORMATIVE = 3    # references that must contain the gene for a verdict
SLOT_MARGIN = 40       # bp searched beyond the neighbouring genes
SLOT_MAX = 1500        # longest stretch searched
MIN_LEN, MAX_LEN = 40, 110


def _orders(db, refs: list[str], keep_cr: bool = False) -> list[list[str]]:
    out = []
    for a in refs[:N_REFS]:
        o = db.gene_order.get(a.split(".")[0])
        if o:
            out.append([g for g, _ in o if keep_cr or g != "CR"])
    return out


def cr_support(prev: str, nxt: str, orders: list[list[str]]) -> float:
    """Fraction of the references (with an annotated CR) that have a CR right after `prev` or
    right before `nxt` (the genes flanking a non-coding stretch)."""
    with_cr = [o for o in orders if "CR" in o]
    if not with_cr:
        return 0.0
    hit = 0
    for o in with_cr:
        k = len(o)
        hit += any(o[i] == "CR" and (_same(o[i - 1], prev) or _same(o[(i + 1) % k], nxt)) for i in range(k))
    return hit / len(with_cr)


def _same(a: str, b: str) -> bool:
    return a == b or (a[:4] == b[:4] and (len(a) == 4 or len(b) == 4))


def synteny_score(name: str, left: str, right: str, orders: list[list[str]]) -> tuple[float | None, int]:
    """Fraction of references (containing `name`) where `left` or `right` lies within 2 genes of it."""
    n = hit = 0
    for o in orders:
        idx = [i for i, g in enumerate(o) if _same(g, name)]
        if not idx:
            continue
        n += 1
        k = len(o)
        near = {o[(i + d) % k] for i in idx for d in (-2, -1, 1, 2)}
        hit += any(_same(x, y) for x in (left, right) for y in near)
    return (hit / n if n else None), n


def _neighbours(feats: list[Feature], f: Feature) -> tuple[str, str]:
    i = feats.index(f)
    return feats[i - 1].name, feats[(i + 1) % len(feats)].name


def filter_trnas(feats: list[Feature], db, refs: list[str], log=print) -> list[Feature]:
    """Drops weak tRNAs placed where no close reference has them. Returns the kept features."""
    orders = _orders(db, refs)
    if len(orders) < MIN_INFORMATIVE:
        return feats
    genes_ = sorted((f for f in feats if f.kind in ("CDS", "tRNA", "rRNA")), key=lambda f: f.start)
    drop = set()
    for f in genes_:
        if f.kind != "tRNA":
            continue
        weak = len(f.evidence.get("tools", [])) <= 1 or any("rescued" in x for x in f.notes)
        sc, n = synteny_score(f.name, *_neighbours(genes_, f), orders)
        f.evidence["synteny"] = None if sc is None else round(sc, 2)
        if sc == 0 and n >= MIN_INFORMATIVE:
            if weak:
                drop.add(id(f))
                log(f"tRNA {f.name} at {f.start + 1} dropped: weak evidence and a position not seen in "
                    f"the {n} closest references.")
            else:
                f.notes.append("position differs from the closest references (gene order): check")
    return [f for f in feats if id(f) not in drop]


def expected_slot(name: str, orders: list[list[str]], present: dict[str, Feature]) -> tuple[str, str] | None:
    """Most common (previous gene, next gene) around `name` in the references, if both are present."""
    c = Counter()
    for o in orders:
        for i, g in enumerate(o):
            if _same(g, name):
                c[(o[i - 1], o[(i + 1) % len(o)])] += 1
    for (a, b), k in c.most_common():
        if k >= max(MIN_INFORMATIVE, len(orders) // 2) and a in present and b in present:
            return a, b
        break
    return None


def search_missing(seq: str, feats: list[Feature], db, refs: list[str], wd: Path, circular: bool,
                   log=print) -> list[Feature]:
    """Searches each missing tRNA in its expected slot (relaxed CM + homolog search). Returns new features."""
    if not db.is_metazoa:
        return []
    orders = _orders(db, refs)
    if len(orders) < MIN_INFORMATIVE:
        return []
    L = len(seq)
    trnas = [f for f in feats if f.kind == "tRNA"]
    have = {f.name for f in trnas} | {f.name[:4] for f in trnas if f.name[:4] in ("trnL", "trnS")}
    present = {}
    for f in feats:
        if f.kind in ("CDS", "tRNA", "rRNA"):
            present.setdefault(f.name, f)
    new = []
    for name in genes.TRNAS:
        if name in have:
            continue
        slot = expected_slot(name, orders, present)
        if not slot:
            continue
        a, b = present[slot[0]], present[slot[1]]
        lo, hi = a.end - SLOT_MARGIN, b.start + SLOT_MARGIN
        span = (hi - lo) % L if circular else hi - lo
        if span <= 0 or span > SLOT_MAX:
            # neighbours in the other order (gene on the - strand): try the other way round
            lo, hi = b.end - SLOT_MARGIN, a.start + SLOT_MARGIN
            span = (hi - lo) % L if circular else hi - lo
            if span <= 0 or span > SLOT_MAX:
                continue
        hit = _search_slot(seq, name, lo % L, span, db, refs, wd)
        if hit is None:
            continue
        start, length, strand, how = hit
        f = Feature("tRNA", name, start % L, length, strand, source=how)
        if any(overlap(f, g, L, circular) > 0.5 * min(f.length, g.length) for g in trnas + new):
            continue
        if any(o.kind in ("CDS", "rRNA") and overlap(f, o, L, circular) > 0.5 * f.length for o in feats):
            continue
        f.evidence = {"tools": [how], "synteny": 1.0}
        f.notes.append(f"found in its expected position (between {slot[0]} and {slot[1]} in the closest "
                       f"references) with relaxed thresholds: check")
        new.append(f)
        log(f"tRNA {name} found by synteny between {slot[0]} and {slot[1]} ({how}).")
    return new


def _search_slot(seq: str, name: str, lo: int, span: int, db, refs: list[str], wd: Path):
    """Best candidate for tRNA `name` in seq[lo:lo+span]: CM (E <= 10) or homolog blastn (E <= 10)."""
    win = circ_slice(seq, lo, span)
    fa = wd / f"syn_{name}.fa"
    fa.write_text(f">w\n{win}\n")
    best = None
    if db.trna_cm and find("cmsearch"):
        tbl = wd / f"syn_{name}.tbl"
        run([find("cmsearch"), "--cpu", 1, "--tblout", tbl, "-E", 10, "--noali", db.trna_cm, fa])
        for line in open(tbl):
            if line.startswith("#"):
                continue
            c = line.split()
            if c[2] != name:
                continue
            x, y = int(c[7]), int(c[8])
            s0, e0 = min(x, y) - 1, max(x, y)
            cand = (float(c[14]), lo + s0, e0 - s0, 1 if c[9] == "+" else -1, "cmsearch(synteny)")
            if MIN_LEN <= cand[2] <= MAX_LEN and (best is None or cand[0] > best[0]):
                best = cand
    seqs = [(a, n, s) for a, n, s in db.trna_refs(refs[:20]) if _same(n, name)]
    if seqs and find("blastn"):
        q = wd / f"syn_{name}_refs.fa"
        q.write_text("".join(f">{i}\n{s}\n" for i, (_, _, s) in enumerate(seqs)))
        out = run([find("blastn"), "-task", "blastn-short", "-query", q, "-subject", fa, "-evalue", 10,
                   "-dust", "no", "-soft_masking", "false", "-outfmt", "6 qstart qend sstart send bitscore qlen"]).stdout
        for line in out.splitlines():
            qs, qe, ss, se, bits, qlen = line.split("\t")
            qs, qe, ss, se, qlen, bits = int(qs), int(qe), int(ss), int(se), int(qlen), float(bits)
            if (qe - qs + 1) < 0.5 * qlen:
                continue
            if ss <= se:
                strand, a0, b0 = 1, ss - 1 - (qs - 1), se + (qlen - qe)
            else:
                strand, a0, b0 = -1, se - 1 - (qlen - qe), ss + (qs - 1)
            cand = (bits, lo + a0, b0 - a0, strand, "homolog(synteny)")
            if MIN_LEN <= cand[2] <= MAX_LEN and (best is None or cand[0] > best[0]):
                best = cand
    if best is None:
        return None
    _, start, length, strand, how = best
    return start, length, strand, how
