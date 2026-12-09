"""rRNAs: cmsearch with the MITOS rrnL/rrnS models (blastn against references as a fallback),
followed by boundary refinement against neighbouring genes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import genes
from .features import Feature, circ_dist
from .tools import find, run

ABUT_GAP = 60   # gaps <= this are closed (rRNA ends are defined by the tRNAs next to them)


def _parse_tbl(tbl: Path, L: int, offsets: dict[str, int] | None = None) -> list[Feature]:
    hits = []
    for line in open(tbl):
        if line.startswith("#"):
            continue
        c = line.split()
        off = (offsets or {}).get(c[0], 0)
        a, b = int(c[7]) + off, int(c[8]) + off
        lo, hi = min(a, b) - 1, max(a, b)
        if hi - lo > L:
            continue
        f = Feature("rRNA", c[2], lo % L, hi - lo, 1 if c[9] == "+" else -1, float(c[14]), "cmsearch")
        f.evidence = {"evalue": float(c[15]), "model_span": [int(c[5]), int(c[6])], "trunc": c[10]}
        hits.append(f)
    return hits


def run_cmsearch(ext_fa: Path, cm: Path, L: int, threads: int, wd: Path,
                 model_cms: dict[str, Path] | None = None, window: int = 400) -> list[Feature]:
    """Two stages: (1) --hmmonly over the whole genome (~0.3 s) finds the loci;
    (2) full CM (secondary structure) of each model only on its own window, with --notrunc
    (the window contains the whole gene) -> exact bounds at ~1/8 of the time.
    Falls back to the full search when stage 1/2 misses a model."""
    exe = find("cmsearch")
    ext = "".join(l.strip() for l in open(ext_fa) if not l.startswith(">"))
    # stage 1 in parallel processes over 4 kb windows (step 2 kb, so any rRNA <= 2 kb lies whole
    # inside some window): cmsearch does not parallelize within one sequence, and AT-rich genomes
    # (insects) take ~4 s as a single sequence vs ~1.5 s like this
    chunk, step = 4000, 2000
    offsets = list(range(0, max(1, len(ext) - chunk + step), step)) or [0]

    def stage1(off: int) -> list[Feature]:
        fa, tbl = wd / f"rrna_hmm_{off}.fa", wd / f"rrna_hmm_{off}.tbl"
        fa.write_text(f">w\n{ext[off:off + chunk]}\n")
        run([exe, "--cpu", 1, "--hmmonly", "--tblout", tbl, "-E", "1e-3", "--noali", cm, fa])
        return _parse_tbl(tbl, len(ext), {"w": off})

    loci = {}
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for hs in ex.map(stage1, offsets):
            for h in hs:
                if h.name not in loci or h.score > loci[h.name].score:
                    loci[h.name] = h

    def stage2(name: str, h: Feature) -> list[Feature]:
        lo, hi = max(0, h.start - window), min(len(ext), h.end + window)
        fa, tbl = wd / f"rrna_win_{name}.fa", wd / f"rrna_win_{name}.tbl"
        fa.write_text(f">w\n{ext[lo:hi]}\n")
        run([exe, "--cpu", max(1, threads // 2), "--notrunc", "--acyk", "--tblout", tbl, "-E", "1e-3",
             "--noali", model_cms.get(name, cm), fa])
        return [x for x in _parse_tbl(tbl, L, {"w": lo}) if x.name == name]

    hits: list[Feature] = []
    if loci and model_cms:
        with ThreadPoolExecutor(max_workers=len(loci)) as ex:
            for r in ex.map(lambda kv: stage2(*kv), loci.items()):
                hits += r
    # models not found in stage 1/2 -> full search with that model only
    missing = [m for m in (model_cms or {}) if m not in {h.name for h in hits}]
    if not model_cms:
        tbl = wd / "rrna_cm_full.tbl"
        run([exe, "--cpu", threads, "--tblout", tbl, "-E", "1e-3", "--noali", cm, ext_fa])
        return _parse_tbl(tbl, L)
    for m in missing:
        tbl = wd / f"rrna_cm_full_{m}.tbl"
        run([exe, "--cpu", threads, "--tblout", tbl, "-E", "1e-3", "--noali", model_cms[m], ext_fa])
        hits += _parse_tbl(tbl, L)
    return hits


def run_blastn(ext_fa: Path, refs: dict[str, Path], L: int, threads: int) -> list[Feature]:
    hits = []
    for g, fas in refs.items():
        use_db = any(Path(str(fas) + ext).exists() for ext in (".nsq", ".nal"))
        cmd = [find("blastn"), "-query", ext_fa, "-evalue", "1e-10",
               "-outfmt", "6 qstart qend sstart send bitscore"]
        cmd += (["-db", fas, "-num_threads", threads, "-max_target_seqs", "50"] if use_db
                else ["-subject", fas])
        out = run(cmd).stdout
        hsps = []
        for line in out.splitlines():
            qs, qe, ss, se, bs = line.split("\t")
            strand = 1 if int(se) > int(ss) else -1
            hsps.append((int(qs) - 1, int(qe), strand, float(bs)))
        if not hsps:
            continue
        best = max(hsps, key=lambda h: h[3])
        grp = [h for h in hsps if h[2] == best[2] and h[0] < best[1] + 300 and h[1] > best[0] - 300]
        lo, hi = min(h[0] for h in grp), max(h[1] for h in grp)
        f = Feature("rRNA", g, lo % L, hi - lo, best[2], best[3], "blastn")
        hits.append(f)
    return hits


# closest references whose curated rRNA is aligned; benchmark (4 sets): 10 ~ 20, and weighting by
# rank/5 is more robust than keeping only the closest references (fewer large errors)
HOM_REFS = 10
HOM_SNAP = 30      # gap to the next gene closed after a homolog end (60-100 bp: worse in ants/spiders)
HOM_FLANK = 1200   # bp searched beyond each end of the CM hit


def homolog_ends(seq: str, r: Feature, refs: list[tuple[str, str]], wd: Path, circular: bool = True,
                 flank: int = HOM_FLANK) -> dict | None:
    """Curated rRNAs of the closest references (ranked, closest first) aligned with blastn to the
    region around the CM hit, on the hit's strand. Each reference projects the 5' and 3' ends of
    the gene (its unaligned ends are extrapolated from the outermost colinear HSPs); each end is
    the weighted median of the projections (weight = bitscore / (1 + rank / 5)).
    Returns {"start", "end"} in + strand coordinates of `seq` (end may exceed L), or None."""
    exe = find("blastn")
    if not exe or not refs:
        return None
    L = len(seq)
    lo = r.start - flank
    if not circular:
        lo = max(0, lo)
    hi = r.end + flank if circular else min(L, r.end + flank)
    if hi - lo >= L:
        lo, hi = r.start - (L - r.length) // 2, r.start - (L - r.length) // 2 + L - 1
    win = "".join(seq[i % L] for i in range(lo, hi))
    sub, qry = wd / f"rrna_hom_{r.name}_win.fa", wd / f"rrna_hom_{r.name}_refs.fa"
    sub.write_text(f">w\n{win}\n")
    qry.write_text("".join(f">{i}\n{s}\n" for i, (_, s) in enumerate(refs)))
    out = run([exe, "-task", "blastn", "-word_size", 7, "-query", qry, "-subject", sub, "-evalue", "1e-5",
               "-strand", "plus" if r.strand == 1 else "minus", "-dust", "no", "-soft_masking", "false",
               "-outfmt", "6 qseqid qstart qend sstart send bitscore qlen"]).stdout
    by_ref: dict[int, list] = {}
    for line in out.splitlines():
        qid, qs, qe, ss, se, bits, qlen = line.split("\t")
        by_ref.setdefault(int(qid), []).append((int(qs), int(qe), int(ss), int(se), float(bits), int(qlen)))
    p5, p3 = [], []      # (projected position in window coordinates, weight)
    for rank, hsps in by_ref.items():
        best = max(hsps, key=lambda h: h[4])
        qlen = best[5]
        # offset of the HSP on the gene's strand: subject position of query position 1
        def off(h):
            return (h[2] - h[0]) if r.strand == 1 else (h[2] + h[0])
        colin = [h for h in hsps if abs(off(h) - off(best)) <= 120 and h[4] >= 25]
        if sum(h[1] - h[0] + 1 for h in colin) < 0.3 * qlen:
            continue
        w = sum(h[4] for h in colin) / (1 + rank / 5.0)
        first, last = min(colin, key=lambda h: h[0]), max(colin, key=lambda h: h[1])
        if r.strand == 1:
            five, three = first[2] - 1 - (first[0] - 1), last[3] + (qlen - last[1])   # [five, three)
            p5.append((five, w)), p3.append((three, w))
        else:
            # minus strand: subject coords run backwards; 5' end of the gene = highest coordinate
            five, three = first[2] + (first[0] - 1), last[3] - 1 - (qlen - last[1])
            p5.append((five, w)), p3.append((three, w))
    if len(p5) < 2:
        return None

    def wmedian(v):
        v = sorted(v)
        tot, acc = sum(w for _, w in v), 0.0
        for x, w in v:
            acc += w
            if acc >= tot / 2:
                return x
        return v[-1][0]
    a, b = wmedian(p5), wmedian(p3)
    s0, e0 = (a, b) if r.strand == 1 else (b, a)
    if e0 - s0 < 100:
        return None
    return {"start": lo + s0, "end": lo + e0, "n_refs": len(p5)}


def find_rrnas(ext_fa: Path, L: int, cm: Path | None, refs: dict[str, Path], threads: int, wd: Path,
               log=print, model_cms: dict[str, Path] | None = None) -> list[Feature]:
    if cm and find("cmsearch"):
        hits = run_cmsearch(ext_fa, cm, L, threads, wd, model_cms)
    elif refs and find("blastn"):
        log("rRNA: no CM/cmsearch; using blastn against references (less precise bounds).")
        hits = run_blastn(ext_fa, refs, L, threads)
    else:
        log("rRNA: no method available.")
        return []
    out = []
    for g in genes.RRNAS:
        gh = sorted((h for h in hits if h.name == g), key=lambda h: -h.score)
        if gh:
            out.append(gh[0])
    return out


def apply_homologs(seq: str, rrnas: list[Feature], refs_for, wd: Path, circular: bool,
                   clen: dict[str, int] | None = None, log=print, mode: str = "") -> None:
    """Replaces the ends of each CM hit by the homolog projection (curated rRNAs of the closest
    references; mode "truncated": only the ends the CM did not reach). refs_for(gene) -> [(acc, seq)].
    Benchmark (leave-one-out, refseq238rev_m): rRNA ends <= 3 bp 50 -> 73% (classic11),
    84 -> 95% (caudata90), 22 -> 56% (araneae43); mean error 103 -> 25 bp in ants.
    The replaced sides are recorded in evidence["hom_sides"] (refine_bounds then does not extend
    them to the next gene, only closes small gaps)."""
    import os
    # ANNOT_RRNA_HOM: "always" (default), "truncated" (only ends the CM did not reach), "off"
    mode = mode or os.environ.get("ANNOT_RRNA_HOM", "always")
    if mode == "off":
        return
    L = len(seq)
    for r in rrnas:
        refs = refs_for(r.name)[:HOM_REFS]
        h = homolog_ends(seq, r, refs, wd, circular)
        if not h:
            continue
        r.evidence["homolog"] = h
        span, n = r.evidence.get("model_span"), (clen or {}).get(r.name, 0)
        sides = []
        for side in ("left", "right"):
            five = (side == "left") == (r.strand == 1)
            if mode == "always" or not span or not n:
                use = True
            else:
                miss = span[0] - 1 if five else n - span[1]
                use = miss >= 0.03 * n
            if use:
                sides.append(side)
        if not sides:
            continue
        s0, e0 = r.start, r.end
        if "left" in sides:
            s0 = r.start + circ_dist(r.start % L, h["start"] % L, L) if circular else h["start"]
        if "right" in sides:
            e0 = r.end + circ_dist(r.end % L, h["end"] % L, L) if circular else h["end"]
        if e0 - s0 < 100:
            continue
        old = (r.start, r.end)
        r.start, r.length = (s0 % L if circular else s0), e0 - s0
        r.evidence["hom_sides"] = sides
        ends = "/".join(("5'" if (sd == "left") == (r.strand == 1) else "3'") for sd in sides)
        r.notes.append(f"{ends} end from {h['n_refs']} homologous rRNAs")
        log(f"rRNA {r.name}: ends {old[0] + 1}-{old[1]} -> {r.start + 1}-{r.end} "
            f"(homologs, sides {','.join(sides)})")


def refine_bounds(rrnas: list[Feature], others: list[Feature], L: int, circular: bool,
                  control: Feature | None = None, max_gap: int = 1000, keep_overlap: int = 20,
                  clen: dict[str, int] | None = None, small_gap: int = 30) -> None:
    """Curated rRNAs fill the whole space between their flanking genes (0 +/- 1 bp in RefSeq);
    the CM hit is local and often truncated at the ends. Each end is extended to the nearest gene
    (up to max_gap), except when the gap is the control region. Overlaps > keep_overlap with tRNAs
    are trimmed (also a whole tRNA confirmed by >= 2 methods inside the rRNA end)."""
    from .features import overlap as _ov

    def gap_is_control(a: int, n: int) -> bool:
        if control is None or n <= 0:
            return False
        return _ov(Feature("x", "gap", a % L, n, 1), control, L, circular) > 0.5 * n

    def truncated(r: Feature, side: str) -> bool:
        """Did the CM alignment miss >= 3% of the model at this end ('left'/'right' in + coordinates)?"""
        if side in r.evidence.get("hom_sides", ()):
            return False  # end already placed by the homologs
        span, n = r.evidence.get("model_span"), (clen or {}).get(r.name, 0)
        if not span or not n:
            return True   # no information (blastn): allow
        five = (side == "left") == (r.strand == 1)
        miss = span[0] - 1 if five else n - span[1]
        return miss >= 0.03 * n

    def can_extend(r: Feature, side: str, a: int, gap: int) -> bool:
        if gap <= small_gap:
            return True
        if side in r.evidence.get("hom_sides", ()):
            return gap <= HOM_SNAP and not gap_is_control(a, gap)
        return truncated(r, side) and not gap_is_control(a, gap)

    for r in rrnas:
        neigh = [o for o in others if o is not r and o.kind in ("CDS", "tRNA", "rRNA")]

        def max_in(o: Feature, r=r) -> int:
            # how far a neighbour may sit inside the rRNA end and still bound it: a whole tRNA
            # (+ margin) for tRNAs confirmed by >= 2 methods, 60 bp otherwise
            strong = o.kind == "tRNA" and len(o.evidence.get("tools", [])) >= 2
            return min(150 if strong else 60, r.length // 4 if strong else r.length // 3)
        dist = (lambda a, b: circ_dist(a % L, b % L, L)) if circular else (lambda a, b: b - a)
        # left end (+ strand coordinates): gap = r.start - o.end
        left = [(dist(o.end, r.start), o) for o in neigh]
        left = [g for g in left if -max_in(g[1]) <= g[0] <= max_gap]
        if left:
            gap, o = min(left, key=lambda g: g[0])
            if 0 < gap and can_extend(r, "left", r.start - gap, gap):
                r.start = (r.start - gap) % L if circular else r.start - gap
                r.length += gap
                r.notes.append("end extended to the neighbouring gene")
            elif gap < -keep_overlap and o.kind == "tRNA":
                r.start = (r.start - gap) % L if circular else r.start - gap
                r.length += gap
        right = [(dist(r.end, o.start), o) for o in neigh]
        right = [g for g in right if -max_in(g[1]) <= g[0] <= max_gap]
        if right:
            gap, o = min(right, key=lambda g: g[0])
            if 0 < gap and can_extend(r, "right", r.end, gap):
                r.length += gap
                r.notes.append("end extended to the neighbouring gene")
            elif gap < -keep_overlap and o.kind == "tRNA":
                r.length += gap
