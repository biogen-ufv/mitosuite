"""tRNAs: consensus of independent detectors.

  * cmsearch + MITOS tRNA models (the same approach as MiTFi, the tRNA finder MitoZ uses)
  * ARWEN (or ARAGORN -mt as a fallback; same algorithm family, counts as 1 vote)
  * homolog: curated tRNAs of the closest references (ranked by the PCG search) aligned
    with blastn-short; name and bounds transferred. Essential for lineages whose tRNAs
    lack arms (spiders and other arachnids, nematodes), where the structural detectors fail.
  * tRNAscan-SE 2 (optional; -M vert for code 2, organellar -O for the rest)

Overlapping candidates are clustered. Identity comes from the anticodon (resolves
Leu/Ser by codon family), the best CM model and the names of the homologous references.
Bounds: each end is a weighted vote of the homologs (closer references weigh more), the
best CM hit and ARWEN; without homologs, the CM (MiTFi-like), then ARWEN, then tRNAscan-SE.
Each isotype gets the most reliable cluster; extra clusters are kept only if strong
(possible duplication).
"""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from . import genes
from .features import Feature, circ_dist, overlap
from .tools import ToolError, find, run

TRNASCAN_GCODE = {2: "gcode.vertmito", 3: "gcode.ystmito", 4: "gcode.othmito", 5: "gcode.invmito",
                  9: "gcode.echdmito", 13: "gcode.invmito", 14: "gcode.echdmito", 21: "gcode.echdmito"}
MIN_LEN, MAX_LEN = 40, 110
HOM_REFS = 20            # closest references whose tRNAs are aligned (spider benchmark: 10-40 similar)
HOM_RANK_SCALE = 5.0     # homolog weight = bitscore / (1 + rank / HOM_RANK_SCALE)
HOM_NAME_VOTE = 2.5      # name vote of the homologs (CM top hit = 1.5, ARWEN = 1.0)
CM_STRONG_E, CM_STRONG_W = 1e-6, 2.0   # bounds vote of a strong CM hit, x the best homolog
ARWEN_W = 1.0                          # bounds vote of ARWEN, x the best homolog
# after the vote, each end moves to the CM hit's end when that end lies <= CM_NEAR bp from the
# vote and the CM hit has E <= CM_NEAR_E: the homologs place the tRNA, the CM refines the end
# (curated references disagree by +/-1 bp, mostly at the 3' end). Benchmark: exact ends in ants
# 77.8 -> 81.1%, salamanders 82.9 -> 83.4%, unchanged in classic11/spiders. Letting the CM decide
# always (or with E <= 1e-3) helps ants more but costs spiders 3-6 points (wrong weak CM hits).
CM_NEAR, CM_NEAR_E = 3, 1e-4



def _hom_w(m: "Cand") -> float:
    return m.score / (1 + m.rank / HOM_RANK_SCALE)


@dataclass
class Cand:
    tool: str
    start: int
    length: int
    strand: int
    name: str | None
    score: float = 0.0
    evalue: float = 1.0
    anticodon: str = ""
    ac_offset: int | None = None   # 0-based position of the anticodon within the tRNA (5'->3')
    ref: str = ""                  # homolog: reference accession the bounds were transferred from
    rank: int = 0                  # homolog: closeness rank of that reference (0 = closest)

    @property
    def end(self) -> int:
        return self.start + self.length

    def feat(self) -> Feature:
        return Feature("tRNA", self.name or "trnX", self.start, self.length, self.strand, self.score)


@dataclass
class Cluster:
    members: list[Cand] = field(default_factory=list)

    @property
    def tools(self) -> set[str]:
        return {m.tool for m in self.members}

    def rep(self) -> Cand:
        for tool in ("cmsearch", "arwen", "trnascan", "homolog"):
            ms = [m for m in self.members if m.tool == tool]
            if ms:
                return max(ms, key=_hom_w if tool == "homolog" else (lambda m: m.score))
        return self.members[0]

    def homologs(self, name: str | None = None) -> list[Cand]:
        hs = [m for m in self.members if m.tool == "homolog"]
        if name:
            same = [m for m in hs if m.name and m.name[:4] == name[:4]]
            hs = same or hs
        return hs

    def name_options(self) -> list[str]:
        return [n for n, _ in self.name_votes().most_common()]

    def name_votes(self) -> Counter:
        votes = Counter()
        cms = sorted((m for m in self.members if m.tool == "cmsearch"), key=lambda m: -m.score)
        for i, m in enumerate(cms[:3]):
            if m.name:
                votes[m.name] += 1.5 if i == 0 else 0.4 / i
        top_cm = cms[0].name if cms and cms[0].name else ""
        for m in self.members:
            if m.tool not in ("cmsearch", "homolog") and m.name:
                # Leu/Ser subtype: the anticodon decides (the L1/L2 and S1/S2 CMs are nearly identical)
                same_aa_other_subtype = (top_cm[:4] == m.name[:4] and top_cm != m.name
                                         and m.name[3] in "LS")
                votes[m.name] += 2.0 if same_aa_other_subtype else 1.0
        w = Counter()
        for h in self.homologs():
            w[h.name] += _hom_w(h)
        if w:
            top = max(w.values())
            for n, x in w.items():
                v = HOM_NAME_VOTE * x / top
                if n in ("trnL", "trnS"):          # reference without subtype: support the family
                    subs = [k for k in votes if k[:4] == n] or [n + "1", n + "2"]
                    for k in subs:
                        votes[k] += v / len(subs)
                else:
                    votes[n] += v
        return votes

    def best_cm(self) -> Cand | None:
        cms = [m for m in self.members if m.tool == "cmsearch"]
        return max(cms, key=lambda m: m.score) if cms else None

    def confidence(self) -> float:
        cm = self.best_cm()
        hs = self.homologs()
        return len(self.tools) * 100 + (cm.score if cm else 0) + (0.2 * max(h.score for h in hs) if hs else 0)

    def bounds(self, name: str, L: int) -> tuple[int, int, int]:
        """(start, length, strand). With homologs, each end is the weighted mode of the homolog
        ends + best CM + ARWEN (each of the latter weighs as much as the best homolog)."""
        rep = self.rep()
        hs = [h for h in self.homologs(name) if h.strand == rep.strand]
        if not hs:
            return rep.start, rep.length, rep.strand
        ws = [(h, _hom_w(h)) for h in hs]
        mx = max(x for _, x in ws)
        cm = self.best_cm()
        if cm is not None and cm.strand == rep.strand:
            ws.append((cm, mx * (CM_STRONG_W if cm.evalue <= CM_STRONG_E else 1.0)))
        aw = [m for m in self.members if m.tool == "arwen" and m.strand == rep.strand]
        if aw:
            ws.append((aw[0], mx * ARWEN_W))
        s = rep.strand
        v5, v3 = Counter(), Counter()
        for c, x in ws:
            v5[c.start if s == 1 else (c.end - 1) % L] += x
            v3[(c.end - 1) % L if s == 1 else c.start] += x
        five, three = v5.most_common(1)[0][0], v3.most_common(1)[0][0]
        if cm is not None and cm.strand == s and cm.evalue <= CM_NEAR_E:
            near = CM_NEAR
            c3 = (cm.end - 1) % L if s == 1 else cm.start
            c5 = cm.start if s == 1 else (cm.end - 1) % L
            if abs(circ_dist(three, c3, L)) <= near:
                three = c3
            if abs(circ_dist(five, c5, L)) <= near:
                five = c5
        if s == 1:
            start, n = five, (three - five) % L + 1
        else:
            start, n = three, (five - three) % L + 1
        if not (MIN_LEN <= n <= MAX_LEN):
            return rep.start, rep.length, rep.strand
        return start, n, s


# ---------------------------------------------------------------- runners --- #
def _circ(s0: int, e: int, L: int) -> tuple[int, int]:
    return s0 % L, e - s0


def run_cmsearch(ext_fa: Path, cm: Path, L: int, threads: int, wd: Path, evalue: float = 1.0) -> list[Cand]:
    tbl = wd / "trna_cm.tbl"
    run([find("cmsearch"), "--cpu", threads, "--tblout", tbl, "-E", evalue, "--noali", cm, ext_fa])
    out = []
    for line in open(tbl):
        if line.startswith("#"):
            continue
        c = line.split()
        a, b, strand = int(c[7]), int(c[8]), 1 if c[9] == "+" else -1
        lo, hi = min(a, b) - 1, max(a, b)
        s, n = _circ(lo, hi, L)
        out.append(Cand("cmsearch", s, n, strand, c[2], float(c[14]), float(c[15])))
    return out


def _parse_trnascan(out_f: Path, L: int, gcode: int, offset: int = 0) -> list[Cand]:
    res = []
    for line in open(out_f):
        c = line.rstrip("\n").split("\t")
        if len(c) < 9 or not c[2].strip().isdigit():
            continue
        a, b = int(c[2]) + offset, int(c[3]) + offset
        strand = 1 if b >= a else -1
        lo, hi = min(a, b) - 1, max(a, b)
        ac = c[5].strip()
        name = genes.trna_from_anticodon(ac, gcode)
        if not name and c[4].strip().upper() in genes.AA1:
            name = "trn" + genes.AA1[c[4].strip().upper()]
        s, n = _circ(lo, hi, L)
        try:
            score = float(c[8])
        except ValueError:
            score = 0.0
        res.append(Cand("trnascan", s, n, strand, name, score, anticodon=ac.lower()))
    return res


def run_trnascan(ext_fa: Path, L: int, gcode: int, threads: int, wd: Path,
                 chunk: int = 2500, step: int = 2200) -> list[Cand]:
    """tRNAscan-SE in organellar mode (-O) is single-threaded (~18 s per genome): the genome is
    split into overlapping windows run in parallel (~2-3 s). Duplicates from the overlaps
    are removed in the consensus step."""
    exe = find("tRNAscan-SE")
    base = [exe, "-q", "-Q"]
    if gcode == 2:
        base += ["-M", "vert"]
    else:
        base += ["-O"]
        gfile = _trnascan_gcode(exe, gcode)
        if gfile:
            base += ["-g", gfile]
    ext = "".join(l.strip() for l in open(ext_fa) if not l.startswith(">"))
    offsets = list(range(0, max(1, len(ext) - (chunk - step)), step)) or [0]

    def one(off: int) -> list[Cand]:
        fa, out_f = wd / f"trnascan_{off}.fa", wd / f"trnascan_{off}.out"
        fa.write_text(f">c{off}\n{ext[off:off + chunk]}\n")
        run(base + ["-o", out_f, fa])
        return _parse_trnascan(out_f, L, gcode, off)

    res: list[Cand] = []
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for r in ex.map(one, offsets):
            res += r
    return res


def _trnascan_gcode(exe: str, gcode: int) -> str | None:
    fn = TRNASCAN_GCODE.get(gcode)
    if not fn:
        return None
    root = Path(exe).resolve().parent.parent
    for p in (root / "lib" / "tRNAscan-SE" / "gcode" / fn, root / "share" / "tRNAscan-SE" / "gcode" / fn):
        if p.exists():
            return str(p)
    return None


_ARW = re.compile(r"^\s*\d+\s+m?tRNA-(\w+|\?\S*)\s+(c?)\[(-?\d+),(\d+)\]\s+(\d+)\s+\((\w+)\)")


def run_arwen(ext_fa: Path, L: int, gcode: int, wd: Path, threads: int = 4,
              chunk: int = 2500, step: int = 2200) -> list[Cand]:
    """ARWEN is single-threaded: overlapping windows run in parallel (as for tRNA-scan)."""
    exe, tool = find("arwen"), "arwen"
    if exe:
        cmd = [exe, f"-gc{gcode}", "-w"]
    else:
        exe = find("aragorn")
        if not exe:
            return []
        cmd = [exe, "-mt", f"-gc{gcode}", "-l", "-w"]
    ext = "".join(l.strip() for l in open(ext_fa) if not l.startswith(">"))
    offsets = list(range(0, max(1, len(ext) - (chunk - step)), step)) or [0]

    def one(off: int) -> list[Cand]:
        fa = wd / f"arwen_{off}.fa"
        fa.write_text(f">c{off}\n{ext[off:off + chunk]}\n")
        out = run(cmd + [fa]).stdout
        res = []
        for line in out.splitlines():
            m = _ARW.match(line)
            if not m:
                continue
            _, comp, a, b, acpos, ac = m.groups()
            a, b = int(a), int(b)
            if a < 1 or b < a:          # tRNA crossing the end of the chunk (aragorn -c): ignore,
                continue                # the overlap between chunks covers it
            strand = -1 if comp else 1
            s, n = _circ(off + a - 1, off + b, L)
            name = genes.trna_from_anticodon(ac, gcode)
            res.append(Cand(tool, s, n, strand, name, 0.0, anticodon=ac.lower(), ac_offset=int(acpos) - 1))
        return res

    res: list[Cand] = []
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for r in ex.map(one, offsets):
            res += r
    return res


def run_homolog(ext_fa: Path, L: int, refs: list[tuple[str, str, str]], wd: Path,
                min_cov: float = 0.6, evalue: float = 1e-3) -> list[Cand]:
    """Curated tRNAs of the closest references (ranked accessions from the PCG search) aligned
    to the genome with blastn-short; name and bounds are transferred from each hit, extending
    the unaligned ends of the reference tRNA. Works where structure-based detectors fail
    (e.g. spiders, whose tRNAs lack the T and/or D arm)."""
    exe = find("blastn")
    if not exe or not refs:
        return []
    q = wd / "trna_refs.fa"
    order = list(dict.fromkeys(a for a, _, _ in refs))
    q.write_text("".join(f">{i}|{a}|{n}\n{s}\n" for i, (a, n, s) in enumerate(refs)))
    out = run([exe, "-task", "blastn-short", "-query", q, "-subject", ext_fa, "-evalue", evalue,
               "-dust", "no", "-soft_masking", "false", "-max_hsps", "2",
               "-outfmt", "6 qseqid qstart qend sstart send bitscore evalue qlen"]).stdout
    res = []
    for line in out.splitlines():
        qid, qs, qe, ss, se, bits, ev, qlen = line.split("\t")
        qs, qe, ss, se, qlen = int(qs), int(qe), int(ss), int(se), int(qlen)
        if (qe - qs + 1) < min_cov * qlen:
            continue
        _, acc, name = qid.split("|", 2)
        if ss <= se:
            strand, lo, hi = 1, ss - 1 - (qs - 1), se + (qlen - qe)
        else:
            strand, lo, hi = -1, se - 1 - (qlen - qe), ss + (qs - 1)
        if lo < 0:
            lo, hi = lo + L, hi + L
        s0, n = _circ(lo, hi, L)
        res.append(Cand("homolog", s0, n, strand, name, float(bits), float(ev), ref=acc,
                        rank=order.index(acc)))
    return res


# -------------------------------------------------------------- consensus --- #
CLUSTER_FRAC = 0.5        # overlap needed to join a cluster, as a fraction of ...
CLUSTER_OF = "max"        # ... the longer candidate (spider tRNAs overlap their neighbours)
VOTE_EVALUE = 0.01        # CM hits weaker than this only count for the rescue of missing isotypes
ALT_NAME_FRAC = 0.5       # a 2nd-best name is used (best one taken) only with >= this fraction of its votes
RESCUE_EVALUE = 1.0       # weakest CM-only hit accepted by the rescue (free position only)


def consensus(cands: list[Cand], L: int, circular: bool, min_votes: int = 2,
              strong_evalue: float = 1e-6, log=print, rescue: bool = True) -> list[Feature]:
    seen, uniq = set(), []
    for c in cands:
        if not (MIN_LEN <= c.length <= MAX_LEN):
            continue
        k = (c.tool, c.start, c.length, c.strand, c.name)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    uniq.sort(key=lambda c: (c.tool != "cmsearch", -c.score))

    clusters: list[Cluster] = []
    agg = min if CLUSTER_OF == "min" else max
    for c in uniq:
        cf = c.feat()
        for cl in clusters:
            r = cl.members[0]
            if r.strand == c.strand and overlap(r.feat(), cf, L, circular) >= CLUSTER_FRAC * agg(r.length, c.length):
                cl.members.append(c)
                break
        else:
            clusters.append(Cluster([c]))

    def votes(cl: Cluster) -> int:
        cm = cl.best_cm()
        return len(cl.tools) - (cm is not None and cm.evalue > VOTE_EVALUE)

    def accepted(cl: Cluster) -> bool:
        cm = cl.best_cm()
        return votes(cl) >= min_votes or (cm is not None and cm.evalue <= strong_evalue)

    good = sorted((cl for cl in clusters if accepted(cl)), key=lambda cl: -cl.confidence())
    taken: dict[str, Cluster] = {}
    used: set[int] = set()
    feats = []

    def emit(cl: Cluster, name: str, extra_note: str = "") -> None:
        used.add(id(cl))
        taken.setdefault(name, cl)
        opts = [n for n in cl.name_options() if n in genes.TRNAS]
        start, length, strand = cl.bounds(name, L)
        f = Feature("tRNA", name, start, length, strand,
                    score=cl.confidence(), source="+".join(sorted(cl.tools)))
        ac = next((m for m in cl.members if m.tool == "arwen" and m.ac_offset is not None), None)
        if ac:
            f.anticodon = ac.anticodon
            # absolute position of the anticodon's first base (5'->3' on the tRNA strand)
            pos = (ac.start + ac.ac_offset) % L if strand == 1 else (ac.end - 1 - ac.ac_offset) % L
            if 0 <= circ_dist(start, pos, L) % L < length:
                f.anticodon_pos = pos
        else:
            f.anticodon = next((m.anticodon for m in cl.members if m.anticodon), "")
        cm = cl.best_cm()
        f.evidence = {"tools": sorted(cl.tools), "cm_evalue": cm.evalue if cm else None,
                      "alt_names": [n for n in opts if n != name][:2]}
        hl = sorted(h.length for h in cl.homologs(name) if h.name and h.name[:4] == name[:4])
        if hl:
            f.evidence["hom_len"] = hl[len(hl) // 2]
        if extra_note:
            f.notes.append(extra_note)
        if len(cl.tools) == 1:
            f.notes.append("supported by a single method")
        feats.append(f)

    for cl in good:
        opts = [n for n in cl.name_options() if n in genes.TRNAS]
        if not opts:
            continue
        name = next((n for n in opts if n not in taken), None)
        if name is not None and name != opts[0]:
            # best name already used: a much weaker alternative name is not evidence of another
            # isotype -> this is a second copy of the best one (duplicated region, e.g. salamanders)
            # (except L1/L2, S1/S2: subtypes of the same family are barely told apart by the CMs)
            nv = cl.name_votes()
            if name[:4] != opts[0][:4] and nv[name] < ALT_NAME_FRAC * nv[opts[0]]:
                name = None
        if name is None:
            if votes(cl) < 3:
                continue
            emit(cl, opts[0], "putative duplicated tRNA")
        else:
            emit(cl, name)

    # rescue: expected isotypes still missing -> best remaining candidate (single method)
    if rescue:
        missing = [n for n in genes.TRNAS if n not in taken]
        rest = sorted((cl for cl in clusters if id(cl) not in used), key=lambda cl: -cl.confidence())
        def free(c: Cluster, n: str) -> bool:     # does not sit on top of an accepted tRNA
            f = Feature("tRNA", "x", *c.bounds(n, L))
            single = len(c.tools) == 1    # a single-method hit must also be free on the other strand
            return all(overlap(f, g, L, circular) <= 0.5 * min(f.length, g.length)
                       for g in feats if g.strand == f.strand or single)

        def eligible(c: Cluster) -> bool:
            cm = c.best_cm()
            return (cm is None or cm.evalue <= RESCUE_EVALUE or len(c.tools) > 1
                    or any(m.tool != "cmsearch" for m in c.members))

        # global greedy assignment: a cluster goes first to the missing isotype it ranks highest
        # (otherwise the alphabetically first missing isotype grabs a locus whose own best name
        # is another missing isotype, e.g. trnA taking the trnP of spiders)
        pairs = []
        for c in rest:
            if not eligible(c):
                continue
            opts = c.name_options()
            for n in missing:
                if n in opts:
                    pairs.append((opts.index(n), -c.confidence(), n, c))
        pairs.sort(key=lambda x: (x[0], x[1]))
        for _, _, n, cl in pairs:
            if n in taken or id(cl) in used or not free(cl, n):
                continue
            cm = cl.best_cm()
            weak = len(cl.tools) == 1 and cm is not None and cm.evalue > VOTE_EVALUE
            emit(cl, n, "rescued: expected isotype absent from the consensus"
                 + (f" (weak CM hit, E={cm.evalue:.2g}: check)" if weak else ""))
            log(f"tRNA {n} rescued ({'+'.join(sorted(cl.tools))}).")
    return feats


def find_trnas(ext_fa: Path, L: int, gcode: int, cm: Path | None, threads: int, wd: Path,
               circular: bool, tools=("cmsearch", "arwen", "homolog"), min_votes: int = 2,
               log=print, rescue: bool = True, homolog_refs=None) -> list[Feature]:
    """homolog_refs: callable returning [(accession, name, seq)] of the curated tRNAs of the
    closest references (it may block until the PCG search has ranked them)."""
    jobs = {}
    if "homolog" in tools and homolog_refs is not None and find("blastn"):
        jobs["homolog"] = (lambda: run_homolog(ext_fa, L, homolog_refs(), wd), ())
    if "cmsearch" in tools and cm and find("cmsearch"):
        jobs["cmsearch"] = (run_cmsearch, (ext_fa, cm, L, threads, wd))
    if "trnascan" in tools and find("tRNAscan-SE"):
        jobs["trnascan"] = (run_trnascan, (ext_fa, L, gcode, threads, wd))
    if "arwen" in tools and (find("arwen") or find("aragorn")):
        jobs["arwen"] = (run_arwen, (ext_fa, L, gcode, wd, threads))
    cands: list[Cand] = []
    used = []
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = {name: ex.submit(fn, *args) for name, (fn, args) in jobs.items()}
        for name, fut in futs.items():
            try:
                res = fut.result()
            except ToolError as exc:
                log(f"{name} failed: {exc}")
                continue
            if name == "homolog" and not res:
                log("tRNA homolog: no curated tRNAs for the closest references (DB without "
                    "featureNuc/trna.fas? rebuild it with build-db).")
                continue
            cands += res
            used.append(name)
    if not used:
        raise ToolError("No tRNA detector available (cmsearch/tRNAscan-SE/arwen/aragorn).")
    mv = min(min_votes, len(used))
    if "homolog" in used:
        log(f"tRNA homolog: {sum(c.tool == 'homolog' for c in cands)} hits from the closest references")
    log(f"tRNA: detectors {', '.join(used)}; {len(cands)} candidates; minimum votes = {mv}")
    feats = consensus(cands, L, circular, mv, log=log, rescue=rescue)
    if STEM_SHIFT:
        g = "".join(l.strip() for l in open(ext_fa) if not l.startswith(">"))[:L].upper()
        n = sum(refine_acceptor(g, f, circular) for f in feats)
        if n:
            log(f"tRNA: 3' end moved to the best acceptor stem in {n} tRNAs")
    return feats


# ------------------------------------------------------- acceptor stem --- #
# 3' end refined by the acceptor stem (MiTFi-like): positions tried on each side, pairing the new
# 7-bp stem must reach, and improvement needed to move. Benchmark (exact tRNA ends): ants
# 81.1 -> 84.2%, classic11 84.6 -> 85.8%, spiders +0.3, salamanders unchanged. +/-3 bp gains 0.6 in
# ants but loses <= 10 bp hits in spiders and ants; +/-1 bp gains less.
STEM_SHIFT, STEM_MIN, STEM_GAIN = 2, 5.0, 1.0
# tRNA much shorter than its homologs (e.g. ant trnT, 61 vs 72 bp): the 3' end is also searched up to
# the homologs' median length + STEM_LONG_EXTRA, accepting a stem with >= STEM_LONG_MIN pairs that
# beats the current one by >= STEM_LONG_GAIN. Benchmark: ants 84.2 -> 84.7%, classic11 85.8 -> 86.3%,
# spiders +0.1, salamanders unchanged, no loss at <= 10 bp (gain 0.5 lost <= 10 bp hits in ants).
STEM_LONG, STEM_LONG_MIN, STEM_LONG_GAIN, STEM_LONG_EXTRA = True, 6.0, 1.5, 6
_PAIR = {("G", "C"): 1.0, ("C", "G"): 1.0, ("A", "T"): 1.0, ("T", "A"): 1.0, ("G", "T"): 0.5, ("T", "G"): 0.5}


def stem_score(t: str) -> float:
    """Pairing of the 7-bp acceptor stem of a tRNA gene sequence t (5'->3' on its strand) whose
    last base is the discriminator: t[0:7] against t[-8:-1] reversed."""
    if len(t) < 20:
        return 0.0
    a, b = t[:7], t[-8:-1][::-1]
    return sum(_PAIR.get((x, y), 0.0) for x, y in zip(a, b))


def refine_acceptor(g: str, f: Feature, circular: bool) -> bool:
    """Moves the 3' end of tRNA f (5' end fixed) by up to STEM_SHIFT bp when another end gives a
    clearly better acceptor stem (the curated end is the discriminator base, after the stem).
    Returns True when the end was moved."""
    from .features import circ_slice, rc
    L = len(g)

    def seq_of(start: int, n: int) -> str:
        if not circular and (start < 0 or start + n > L):
            return ""
        s = circ_slice(g, start % L, n)
        return rc(s) if f.strand == -1 else s

    def with_shift(d: int) -> tuple[int, int]:
        # 3' end on the gene's strand: + strand -> right end; - strand -> left end
        return (f.start, f.length + d) if f.strand == 1 else (f.start - d, f.length + d)

    cur = stem_score(seq_of(f.start, f.length))
    best_d, best = 0, cur
    for d in range(-STEM_SHIFT, STEM_SHIFT + 1):
        if d == 0:
            continue
        st, n = with_shift(d)
        if not (MIN_LEN <= n <= MAX_LEN):
            continue
        sc = stem_score(seq_of(st, n))
        if sc > best or (sc == best and abs(d) < abs(best_d)):
            best_d, best = d, sc
    moved = best_d != 0 and best >= STEM_MIN and best - cur >= STEM_GAIN
    # much shorter than its homologs: look for the 3' end up to the homologs' length (+2)
    short = f.evidence.get("hom_len", 0) - f.length
    if STEM_LONG and short > STEM_SHIFT:
        base = best if moved else cur
        for d in range(STEM_SHIFT + 1, short + STEM_LONG_EXTRA + 1):
            st, n = with_shift(d)
            if n > MAX_LEN:
                break
            sc = stem_score(seq_of(st, n))
            if sc >= STEM_LONG_MIN and sc - base >= STEM_LONG_GAIN and (not moved or sc > best):
                best_d, best, moved = d, sc, True
    if not moved:
        return False
    st, n = with_shift(best_d)
    f.start, f.length = st % L if circular else st, n
    f.evidence["acceptor_shift"] = best_d
    return True
