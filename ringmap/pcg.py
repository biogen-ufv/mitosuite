"""Protein-coding genes: miniprot (replaces MitoZ's tblastn + GeneWise) + start/stop refinement.

Strategy
  1. pass 1: all COX1/CYTB proteins in the DB -> rank the closest references
     (accessions) by alignment score. Gives clade specificity with no taxonomy needed;
  2. pass 2: all 13 proteins from the N closest accessions;
  3. pass 3: genes not found -> that gene's full set (distant taxa);
  4. per gene: best locus; expected start/end from where the alignment begins/ends
     in the references (qs/qe); start codon = valid codon closest to the expected start
     (penalizing alternative codons and overlap with tRNA/rRNA); stop = first in-frame
     stop, or a partial T/TA stop when the full one would overlap the next tRNA/rRNA.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import genes
from .features import Feature, circ_dist, circ_slice, from_oriented, overlap, rc, to_oriented
from . import refdb
from .refdb import RefDB, RefProtein
from .tools import require, run

MAX_UP_CODONS = 80
MIN_SCORE, MIN_COV = 60, 0.6   # weakest true hit in the benchmark: score 131, coverage 0.92
TOP_CLUSTERS = 20      # pass 1b: clusters (per gene) expanded to all their members
MAX_DOWN_CODONS = 25
MIN_EXTRA_BP = 18     # full stop >= 6 codons beyond the references' end -> consider a partial T/TA stop
REF_STOPS_N = 10           # closest references whose stop kind (complete/partial) is consulted
REF_START_MAJORITY = 0.5   # start codon used by >= this fraction of the closest references: preferred
PARTIAL_REFS_FULL = 0.5    # complete stop kept over the next gene when > this fraction of them has it
START_PENALTY = {"ATG": 0.0, "ATA": 0.3, "ATT": 0.3, "ATC": 0.6, "GTG": 1.0, "TTG": 1.2}


@dataclass
class Hit:
    gene: str
    pid: str
    acc: str
    start: int     # + strand, circular
    length: int
    strand: int
    score: float
    identity: float
    qs: int
    qe: int
    qlen: int
    frame_start: int = -1   # + strand start (circular) of the longest frameshift-free segment
    frame_len: int = 0
    fshifts: tuple = ()     # frameshifts of the alignment: (nt offset from its 5' end on the gene strand, n nt)

    def as_feature(self) -> Feature:
        return Feature("CDS", self.gene, self.start, self.length, self.strand, self.score)


def _frameshifts(cg: str) -> tuple:
    """Frameshifts of a miniprot alignment (cg CIGAR, gene orientation): (nt offset from the
    5' end of the alignment, n extra nucleotides) for each F operation (nucleotides in the genome
    that the protein skips, e.g. the extra nt of bird and turtle ND3)."""
    out, off = [], 0
    for n, op in re.findall(r"(\d+)([MIDFGNUV])", cg):
        n = int(n)
        if op in "MD":
            off += 3 * n
        elif op == "F":
            out.append((off, n))
            off += n
        elif op in "GNUV":
            off += n
    return tuple(out)


def run_miniprot(ext_fa: Path, prots: list[RefProtein], gcode: int, threads: int, wd: Path,
                 L: int, tag: str, splice: bool = False) -> list[Hit]:
    if not prots:
        return []
    faa = wd / f"{tag}.faa"
    qlen = {}
    with open(faa, "w") as fh:
        for p in prots:
            fh.write(f">{p.pid}\n{p.seq}\n")
            qlen[p.pid] = len(p.seq)
    cmd = [require("miniprot"), "-t", threads, "-T", gcode, "--gff", "--outn=5", "--outs=0.9", "--outc=0.3"]
    if not splice:
        cmd.append("-S")
    out = run(cmd + [ext_fa, faa]).stdout
    hits, by_id = [], {}
    cg = ""
    for line in out.splitlines():
        if line.startswith("##PAF"):
            m = re.search(r"\tcg:Z:(\S+)", line)
            cg = m.group(1) if m else ""
            continue
        if line.startswith("#"):
            continue
        c = line.split("\t")
        if len(c) < 9:
            continue
        attrs = dict(kv.split("=", 1) for kv in c[8].split(";") if "=" in kv)
        if c[2] == "CDS":
            h = by_id.get(attrs.get("Parent"))
            s0, e = int(c[3]) - 1, int(c[4])
            if h is not None and e - s0 > h.frame_len:
                h.frame_start, h.frame_len = s0 % L, e - s0
            continue
        if c[2] != "mRNA":
            continue
        tgt = attrs.get("Target", "").split()
        if len(tgt) < 3:
            continue
        pid, qs, qe = tgt[0], int(tgt[1]), int(tgt[2])
        s0, e = int(c[3]) - 1, int(c[4])
        if e - s0 > L:
            continue
        gene, acc, _ = pid.split("|")
        h = Hit(gene, pid, acc, s0 % L, e - s0, 1 if c[6] == "+" else -1,
                float(c[5]), float(attrs.get("Identity", 0)), qs, qe, qlen[pid])
        h.fshifts = _frameshifts(cg)
        cg = ""
        hits.append(h)
        by_id[attrs.get("ID")] = h
    return hits


def closest_accessions(hits: list[Hit], n: int) -> list[str]:
    best = defaultdict(lambda: defaultdict(float))
    for h in hits:
        best[h.acc][h.gene] = max(best[h.acc][h.gene], h.score)
    ranked = sorted(best, key=lambda a: sum(best[a].values()), reverse=True)
    return ranked[:n]


def search(ext_fa: Path, db: RefDB, gcode: int, threads: int, wd: Path, L: int,
           n_refs: int = 40, taxon: str = "", splice: bool = False, log=print,
           exclude_accs: list | None = None, refs_ready=None) -> dict[str, list[Hit]]:
    """refs_ready: optional concurrent.futures.Future, set to the ranked closest accessions as
    soon as pass 1 ends (the tRNA homolog detector waits on it)."""
    try:
        return _search(ext_fa, db, gcode, threads, wd, L, n_refs, taxon, splice, log, exclude_accs,
                       refs_ready)
    finally:
        if refs_ready is not None and not refs_ready.done():
            refs_ready.set_result([])


def _search(ext_fa, db, gcode, threads, wd, L, n_refs, taxon, splice, log, exclude_accs, refs_ready):
    prots = db.proteins
    if db.is_metazoa:
        prots = {g: l for g, l in prots.items() if g in genes.PCGS}
    if exclude_accs:
        ex = {a.split(".")[0] for a in exclude_accs}
        prots = {g: [p for p in lst if p.acc.split(".")[0] not in ex] for g, lst in prots.items()}
    if taxon:
        filt = {g: [p for p in lst if taxon.lower() in p.lineage.lower()] for g, lst in prots.items()}
        if sum(map(len, filt.values())) == 0:
            log(f"Taxon filter '{taxon}' matched no references (DB has no lineage?): ignored.")
        else:
            prots = {g: l for g, l in filt.items() if l}
    seed = [p for g in ("COX1", "CYTB") for p in prots.get(g, [])]
    if not seed:
        seed = [p for lst in prots.values() for p in lst]
    clusters = refdb.seed_clusters(db, threads=threads) if len(seed) > 3000 else None
    if clusters:
        # pass 1a: one representative per 90%-identity cluster; pass 1b: all members of the
        # best clusters -> same ranking of the closest references, ~5x fewer proteins
        avail = {p.pid: p for p in seed}
        reps, members = [], {}
        for rep, mem in clusters.items():
            mem = [m for m in mem if m in avail]
            if mem:
                r = rep if rep in avail else mem[0]
                reps.append(avail[r])
                members[r] = mem
        h0 = run_miniprot(ext_fa, reps, gcode, threads, wd, L, "pass1a", splice)
        best: dict[str, float] = {}
        for h in h0:
            best[h.pid] = max(best.get(h.pid, 0), h.score)
        top = []
        for g in ("COX1", "CYTB"):
            top += sorted((r for r in best if r.startswith(g + "|")), key=lambda r: -best[r])[:TOP_CLUSTERS]
        sub = [avail[m] for r in top for m in members.get(r, [r])]
        h1 = run_miniprot(ext_fa, sub, gcode, threads, wd, L, "pass1b", splice)
        log(f"miniprot pass 1: {len(reps)} representatives -> {len(sub)} proteins from the "
            f"{len(top)} best clusters.")
    else:
        h1 = run_miniprot(ext_fa, seed, gcode, threads, wd, L, "pass1", splice)
    ranked = closest_accessions(h1, n_refs)
    accs = set(ranked)
    if refs_ready is not None and not refs_ready.done():
        refs_ready.set_result(ranked)
    log(f"miniprot pass 1: {len(h1)} hits; {len(accs)} closest references selected.")

    p2 = [p for lst in prots.values() for p in lst if p.acc in accs]
    hits = run_miniprot(ext_fa, p2, gcode, threads, wd, L, "pass2", splice) if p2 else []
    by_gene: dict[str, list[Hit]] = defaultdict(list)
    for h in hits + [h for h in h1 if h.acc in accs]:
        by_gene[h.gene].append(h)

    missing = [g for g in prots if not by_gene.get(g)]
    if missing:
        p3 = [p for g in missing for p in prots[g]]
        for h in run_miniprot(ext_fa, p3, gcode, threads, wd, L, "pass3", splice):
            by_gene[h.gene].append(h)
        log(f"miniprot pass 3 (full set) for: {', '.join(missing)}")
    return dict(by_gene)


def best_locus(hits: list[Hit], L: int, circular: bool) -> tuple[list[Hit], list[list[Hit]]]:
    """Top-scoring locus plus the other loci (possible duplications or paralogs)."""
    rest = sorted(hits, key=lambda h: h.score, reverse=True)
    loci = []
    while rest:
        b = rest[0]
        bf = b.as_feature()
        grp = [h for h in rest if h.strand == b.strand and
               overlap(bf, h.as_feature(), L, circular) >= 0.5 * min(h.length, b.length)]
        loci.append(grp)
        ids = {id(h) for h in grp}
        rest = [h for h in rest if id(h) not in ids]
    return loci[0], loci[1:]


class Oriented:
    """Genome viewed on one strand; positions are unbounded ints (circular)."""

    def __init__(self, seq: str, strand: int, circular: bool):
        self.g = seq if strand == 1 else rc(seq)
        self.L = len(seq)
        self.circular = circular

    def sub(self, i: int, n: int) -> str | None:
        if self.circular:
            return circ_slice(self.g, i % self.L, n)
        if i < 0 or i + n > self.L:
            return None
        return self.g[i:i + n]


def refine(seq: str, gene: str, locus: list[Hit], blockers: list[Feature], gcode: int,
           circular: bool, median_len: int | None, neighbours: list[Feature] | None = None,
           ref_stops: list[str] | None = None, ref_starts: list[str] | None = None,
           allow_skips: bool | None = None) -> Feature:
    """ref_stops / ref_starts: stop kinds ("TAA"/"T"/"TA") and start codons of this gene in the
    closest curated references. A frameshift shared by the closest references' alignments is
    used only when the continuous reading ends in a premature stop and the reading that skips the
    extra nucleotide(s) does not (allow_skips=None: decide; True/False: force)."""
    if allow_skips is None:
        args = (seq, gene, locus, blockers, gcode, circular, median_len, neighbours, ref_stops, ref_starts)
        f0 = refine(*args, allow_skips=False)
        if not any("premature stop" in n for n in f0.notes) or not locus[0].fshifts:
            return f0
        f1 = refine(*args, allow_skips=True)
        return f1 if f1.evidence.get("skip") and not any("premature stop" in n for n in f1.notes) else f0
    L = len(seq)
    best = locus[0]
    strand = best.strand
    G = Oriented(seq, strand, circular)
    starts, stops = genes.start_codons(gcode), genes.stop_codons(gcode)
    penalty = dict(START_PENALTY)
    known = [c for c in (ref_starts or []) if len(c) == 3]
    if len(known) >= 3:
        # the start codon most used by the closest curated references costs nothing, and a
        # non-canonical one (e.g. TTA of spider COX1) becomes a candidate when it is the majority
        top, n = Counter(known).most_common(1)[0]
        if n >= REF_START_MAJORITY * len(known) and top not in stops:
            starts = set(starts) | {top}
            penalty[top] = 0.0

    o_best = to_oriented(best.start, best.length, strand, L)
    near = (lambda x: o_best + circ_dist(o_best, x, L)) if circular else (lambda x: x)
    if best.frame_len:
        anchor = near(to_oriented(best.frame_start, best.frame_len, strand, L))
        o_best = o_best + (anchor - o_best) % 3   # 1st position >= alignment start in the frame of the main segment
    # frameshift shared by most of the closest references' alignments (e.g. the extra, untranslated
    # nucleotide of bird and turtle ND3): the reading skips it
    skips = _agreed_frameshifts(locus[:10], strand, L, near) if allow_skips else []
    # frame with the fewest stops across the aligned region (fixes alignments that begin
    # in the wrong frame because of a frameshift reported inside a single segment)
    span_end = to_oriented(best.start, best.length, strand, L)
    span_end = near(span_end) + best.length
    if skips:
        span_end = skips[0][0]          # before the frameshift the alignment frame is the right one

    def n_stops(p0: int) -> int:
        return sum(1 for q in range(p0, span_end - 2, 3) if (G.sub(q, 3) or "") in stops)

    o_best = min((o_best, o_best + 1, o_best + 2), key=lambda p0: (n_stops(p0), p0 != o_best))
    top = locus[:10]
    exp_start = statistics.median(
        near(to_oriented(h.start, h.length, strand, L)) - 3 * (h.qs - 1) for h in top)
    exp_end = statistics.median(
        near(to_oriented(h.start, h.length, strand, L)) + h.length + 3 * (h.qlen - h.qe) for h in top)

    # blockers (tRNA/rRNA) in this strand's oriented frame
    blk = []
    for b in blockers:
        bs = near(to_oriented(b.start, b.length, strand, L))
        blk.append((bs, bs + b.length))
    nxt_all = blk + [(near(to_oriented(o.start, o.length, strand, L)),) * 2 for o in (neighbours or [])]

    def blk_overlap(a: int, b: int) -> int:
        return sum(max(0, min(b, be) - max(a, bs)) for bs, be in blk)

    notes = []
    # ---- start ----
    cands = []
    for k in range(0, MAX_UP_CODONS + 1):
        p = o_best - 3 * k
        c = G.sub(p, 3)
        if c is None:
            break
        if k > 0 and c in stops:
            break
        if c in starts:
            cands.append(p)
    # downstream: an in-frame stop invalidates every candidate before it (the alignment may begin
    # inside the previous gene, e.g. a tRNA, with a stop right before the true start), but the
    # search goes on after it; if no start follows the stop, the earlier candidates are kept
    before_stop: list[int] = []
    for k in range(1, MAX_DOWN_CODONS + 1):
        p = o_best + 3 * k
        c = G.sub(p, 3)
        if c is None:
            break
        if c in stops:
            before_stop = before_stop or cands
            cands = []
            continue
        if c in starts:
            cands.append(p)
    if not cands and before_stop:
        cands = before_stop

    def cost(p: int) -> float:
        c = G.sub(p, 3)
        ov = blk_overlap(p, max(p, o_best) + 3)
        return abs(p - exp_start) / 3 + penalty.get(c, 1.5) + ov / 3

    if cands:
        ostart = min(cands, key=cost)
    else:
        ostart = o_best
        notes.append("no valid start codon near the alignment; start taken from the alignment")
    start_codon = G.sub(ostart, 3) or ""

    # ---- stop ----
    max_len = int(max(exp_end - ostart, best.length) * 1.6) + 300
    skips = [(p, n) for p, n in skips if p > ostart + 3]
    pending = list(skips)
    q, first_stop = ostart + 3, None
    while q - ostart < max_len:
        if pending and q + 3 > pending[0][0]:
            p, n = pending.pop(0)
            q = q + n if q >= p else q    # codon spanning the skipped nucleotide(s)
            if q < p + n:
                c = (G.sub(q, p - q) or "") + (G.sub(p + n, 3 - (p - q)) or "")
                q += 3 + n
                if c in stops:
                    first_stop = q - 3
                    break
                continue
        c = G.sub(q, 3)
        if c is None:
            break
        if c in stops:
            first_stop = q
            break
        q += 3
    shift = sum(n for p, n in skips if first_stop is None or p < first_stop)
    base = ostart + shift              # codon phase after the skipped nucleotide(s)

    partial = ""
    if first_stop is None:
        oend = ostart + ((o_best + best.length - ostart) // 3) * 3
        notes.append("no in-frame stop codon found")
    elif first_stop < exp_end - 90:
        oend = first_stop + 3
        notes.append(f"premature stop at codon {(first_stop - ostart) // 3 + 1} "
                     f"(expected ~{int((exp_end - ostart) // 3)}): possible frameshift or pseudogene")
    else:
        oend = first_stop + 3
        # (a) the full stop would invade the next tRNA/rRNA -> partial T/TA stop right before it
        down = sorted(bs for bs, be in blk if exp_end - 60 <= bs < first_stop + 3 and bs > ostart)
        done = False
        if down:
            nxt = down[0]
            c0 = base + 3 * ((nxt - base) // 3)
            r = nxt - c0
            frag = G.sub(c0, r) if r else ""
            # ... unless most close references end this gene with a complete stop overlapping the
            # next gene (spiders, whose tRNAs overlap their neighbours)
            known = [k for k in (ref_stops or []) if k]
            refs_full = len(known) >= 3 and sum(k == "TAA" for k in known) > PARTIAL_REFS_FULL * len(known)
            if ((r == 1 and frag == "T") or (r == 2 and frag == "TA")) and not refs_full:
                oend, partial, done = nxt, frag, True
            elif refs_full and r in (1, 2):
                notes.append("complete stop codon overlapping the next gene, as in the closest references")
        # (b) the full stop makes the protein >= 10 aa longer than the references and there is an
        #     in-frame T/TA near the expected end -> partial stop (curation criterion, e.g. annelids)
        if not done and first_stop + 3 - exp_end >= MIN_EXTRA_BP:
            best_c = None
            for c in range(base + 3 * int((exp_end - 15 - base) // 3), int(exp_end) + 16, 3):
                if c <= ostart or c >= first_stop:
                    continue
                cod = G.sub(c, 3) or ""
                if not cod.startswith("T"):
                    continue
                starts_next = {bs for bs, *_ in nxt_all}
                opts = [1] + ([2] if cod.startswith("TA") else [])
                for k in opts:
                    abut = (c + k) in starts_next
                    if k == 2 and not abut:
                        continue          # with no adjacent gene, curators use T
                    cand = (0 if abut else 1, abs(c - exp_end), c, k)
                    best_c = min(best_c, cand) if best_c else cand
            if best_c:
                _, _, c, k = best_c
                oend, partial = c + k, ("TA" if k == 2 else "T")
                notes.append(f"full stop codon {(first_stop + 3 - c) // 3} codons downstream; "
                             "partial stop chosen by length relative to the references")

    if skips and first_stop is not None:
        for p, n in skips:
            if p < oend:
                notes.append(f"frameshift: {n} nt at position {from_oriented(p, n, strand, L) + 1} not "
                             "translated (skipped by the alignments of the closest references; "
                             "frameshift mechanism unknown, cf. Mindell et al. 1998 for bird ND3): check")
    else:
        skips = []
    length = oend - ostart
    f = Feature("CDS", gene, from_oriented(ostart, length, strand, L), length, strand,
                score=best.score, source="miniprot", partial_stop=partial,
                evidence={"identity": best.identity, "best_ref": best.pid, "n_hits": len(locus),
                          "start_codon": start_codon,
                          "start_vs_expected": int(round(ostart - exp_start)),
                          "start_cands": [(int(round(c - exp_start)), G.sub(c, 3)) for c in cands],
                          "expected_aa": int(round((exp_end - exp_start) / 3)),
                          "median_ref_aa": median_len})
    if skips:
        f.evidence["skip"] = [(from_oriented(p, n, strand, L), n) for p, n in skips if p < oend]
    f.notes.extend(notes)
    if partial:
        f.notes.append("TAA stop codon is completed by the addition of 3' A residues to the mRNA")
    return f


def annotate_pcgs(seq: str, hits_by_gene: dict[str, list[Hit]], blockers: list[Feature], gcode: int,
                  circular: bool, db: RefDB, log=print) -> list[Feature]:
    L = len(seq)
    feats: list[Feature] = []
    loci = {}
    for gene, hits in hits_by_gene.items():
        if not hits:
            continue
        b = max(hits, key=lambda h: h.score)
        cov = (b.qe - b.qs + 1) / b.qlen
        if b.score < MIN_SCORE or cov < MIN_COV:
            log(f"{gene} dropped: weak hit (score {b.score:.0f}, {cov:.0%} of the reference protein).")
            continue
        loci[gene] = best_locus(hits, L, circular)
    rough = {g: lc[0][0].as_feature() for g, lc in loci.items()}
    for gene, (locus, others) in loci.items():
        neigh = [f for g, f in rough.items() if g != gene and f.strand == locus[0].strand]
        accs = list(dict.fromkeys(h.acc.split(".")[0] for h in locus))[:REF_STOPS_N]
        ref_stops = [db.stop_kind.get((a, gene), "") for a in accs] if db.stop_kind else None
        ref_starts = [db.start_codon.get((a, gene), "") for a in accs] if db.start_codon else None
        f = refine(seq, gene, locus, blockers, gcode, circular, db.median_len.get(gene), neigh,
                   ref_stops, ref_starts)
        feats.append(f)
        for o in others:
            c = _copy(seq, gene, o, f, locus, blockers, gcode, circular, db, neigh, ref_stops, ref_starts, L, log)
            if c is not None:
                feats.append(c)

    # conflicts: two genes on the same locus -> keep the higher score (real genes before copies)
    feats.sort(key=lambda f: (f.kind == "CDS" and "duplicated copy" not in " ".join(f.notes), f.score),
               reverse=True)
    kept: list[Feature] = []
    for f in feats:
        clash = next((k for k in kept if (k.strand == f.strand or f.kind == "pseudogene") and
                      overlap(k, f, L, circular) > 0.5 * min(k.length, f.length)), None)
        if clash:
            log(f"{f.name} dropped: overlaps {clash.name} (higher score).")
            continue
        kept.append(f)
    return kept


FS_AGREE = 0.5          # fraction of the closest references' alignments that must share a frameshift


def _agreed_frameshifts(top: list[Hit], strand: int, L: int, near) -> list[tuple[int, int]]:
    """Frameshifts of the best alignment (oriented position of the first skipped nt, n) that
    most of the top alignments report at the same place (+/- 3 nt)."""
    def pos(h):
        o = near(to_oriented(h.start, h.length, strand, L))
        return [(o + off, n) for off, n in h.fshifts]
    best = pos(top[0])
    if not best:
        return []
    others = [pos(h) for h in top]
    out = []
    for p, n in best:
        agree = sum(1 for ps in others if any(abs(p - q) <= 3 and m == n for q, m in ps))
        if agree >= max(2, FS_AGREE * len(top)):
            out.append((p, n))
    return sorted(out)


DUP_MIN_FRAC = 0.4      # a second locus scoring >= this fraction of the main one is a copy
DUP_INTACT = 0.9        # intact duplicate: score and reference coverage >= this, no premature stop
PSEUDO_MIN_COV = 0.3    # shorter partial copies (< 30% of the reference protein) are ignored


def _copy(seq, gene, other, main, locus, blockers, gcode, circular, db, neigh, ref_stops, ref_starts, L, log):
    """Second locus of a gene: an intact duplicated copy (CDS) or a pseudogene (partial similarity)."""
    b = other[0]
    ratio = b.score / max(1e-9, locus[0].score)
    cov = (b.qe - b.qs + 1) / b.qlen
    if ratio < DUP_MIN_FRAC or cov < PSEUDO_MIN_COV:
        return None
    hf = b.as_feature()
    if any(overlap(hf, x, L, circular) > 0.5 * hf.length for x in blockers):
        return None       # an alignment inside a tRNA/rRNA is noise, not a copy
    c = refine(seq, gene, other, blockers, gcode, circular, db.median_len.get(gene), neigh, ref_stops, ref_starts)
    bad = any(k in n for n in c.notes for k in ("premature", "no in-frame", "no valid"))
    if ratio >= DUP_INTACT and cov >= DUP_INTACT and not bad and 0.9 * main.length <= c.length <= 1.1 * main.length:
        c.notes.append(f"duplicated copy of {gene} ({ratio:.0%} of the alignment score of the other copy)")
        c.evidence["copy"] = "duplicate"
        log(f"{gene}: second intact copy at {c.start + 1} (duplicated region).")
        return c
    p = Feature("pseudogene", gene, hf.start, hf.length, hf.strand, score=b.score, source="miniprot")
    p.evidence = {"copy": "pseudogene", "score_ratio": round(ratio, 2), "ref_coverage": round(cov, 2),
                  "best_ref": b.pid}
    p.notes.append(f"pseudogene: partial copy of {gene} ({ratio:.0%} of the alignment score of the "
                   f"functional copy, {cov:.0%} of the reference protein)")
    log(f"{gene}: pseudogene (partial copy) at {p.start + 1}-{p.end}.")
    return p


def translate(nt: str, gcode: int) -> str:
    from Bio.Seq import Seq
    nt = nt[: len(nt) - len(nt) % 3]
    prot = str(Seq(nt).translate(table=gcode))
    return prot

