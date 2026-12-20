"""Annotation pipeline: PCG (miniprot) || tRNA (consensus) || rRNA (cmsearch) -> refinement ->
control region -> rotation to the anchor gene -> QC."""
from __future__ import annotations

import hashlib
import os
import json
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import synteny, __version__, atp8, genes, pcg, refdb, rrna, trna
from .features import Feature, apply_anchor, feature_seq, overlap, sort_features

KNOWN_OVERLAPS = {frozenset(p) for p in (("ATP8", "ATP6"), ("ND4L", "ND4"), ("ND5", "ND6"),
                                         ("ATP6", "COX3"), ("CYTB", "ND6"))}


@dataclass
class Params:
    db: str = ""
    gcode: int = 5
    threads: int = 4
    circular: bool = True
    anchor: str = "trnF"            # "" = no rotation
    anchor_revcomp: bool = False    # reverse-complement if the anchor is on the - strand
    organism: str = "Unknown sp."
    taxon: str = ""
    n_refs: int = 40
    # tRNAscan-SE is optional: in the benchmark it did not change the result and it is the slowest detector
    trna_tools: list = field(default_factory=lambda: ["cmsearch", "arwen", "homolog"])
    min_trna_votes: int = 2
    control_min: int = 300
    spacer_min: int = 50      # shortest intergenic spacer annotated as a non-coding region
    splice: bool = False            # True for fungi/plants (introns)
    exclude_accs: list = field(default_factory=list)   # leave-one-out (benchmark)

    def cache_key(self, seq: str) -> str:
        d = asdict(self)
        d.pop("threads")
        h = hashlib.sha256(seq.upper().encode())
        h.update(json.dumps(d, sort_keys=True).encode())
        h.update(__version__.encode())
        return h.hexdigest()[:32]


@dataclass
class Annotation:
    seq_id: str
    seq: str
    features: list[Feature]
    params: Params
    log: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    qc: dict = field(default_factory=dict)
    original_length: int = 0

    def to_json(self) -> str:
        d = {"seq_id": self.seq_id, "seq": self.seq, "features": [f.to_dict() for f in self.features],
             "params": asdict(self.params), "log": self.log, "timings": self.timings, "qc": self.qc,
             "version": __version__}
        return json.dumps(d)

    @classmethod
    def from_json(cls, s: str) -> "Annotation":
        d = json.loads(s)
        return cls(d["seq_id"], d["seq"], [Feature.from_dict(f) for f in d["features"]],
                   Params(**{k: v for k, v in d["params"].items() if k in Params.__dataclass_fields__}),
                   d["log"], d["timings"], d["qc"])


# ---------------------------------------------------------------------------- #
CR_SIMILAR_COV = 0.3     # a secondary non-coding region is a duplicated CR when >= 30% of it aligns to CR1


def _gaps(feats: list[Feature], L: int, circular: bool) -> list[tuple[int, int]]:
    """Uncovered stretches (start, length), circular-aware, longest first."""
    cov = bytearray(L)
    for f in feats:
        for i in range(f.start, min(f.end, f.start + L)):
            cov[i % L] = 1
    if all(cov):
        return []
    s0 = cov.index(1) if (circular and 1 in cov) else 0
    order = [(s0 + i) % L for i in range(L)] if circular else list(range(L))
    out, cur = [], None
    for i in order:
        if not cov[i]:
            if cur is None:
                cur = [i, 0]
            cur[1] += 1
        elif cur is not None:
            out.append(tuple(cur))
            cur = None
    if cur is not None:
        out.append(tuple(cur))
    return sorted(out, key=lambda g: -g[1])


def _similar_fraction(a: str, b: str, wd: Path | None) -> tuple[float, float]:
    """(fraction of b covered by blastn HSPs against a, identity) - both strands."""
    from .tools import find, run
    exe = find("blastn")
    if not exe or wd is None:
        return 0.0, 0.0
    fa, fb = wd / "cr_a.fa", wd / "cr_b.fa"
    fa.write_text(f">a\n{a}\n")
    fb.write_text(f">b\n{b}\n")
    out = run([exe, "-query", fb, "-subject", fa, "-evalue", "1e-5", "-dust", "no",
               "-outfmt", "6 qstart qend pident length"]).stdout
    cov = bytearray(len(b))
    ids, n = 0.0, 0
    for line in out.splitlines():
        qs, qe, pid, ln = line.split("\t")
        for i in range(int(qs) - 1, int(qe)):
            cov[i] = 1
        ids += float(pid) * int(ln)
        n += int(ln)
    return sum(cov) / max(1, len(b)), (ids / n if n else 0.0)


CR_SLOT_MIN = 100       # a stretch where the closest references have a CR may be this short
CR_SLOT_SUPPORT = 0.5   # fraction of the references (with a CR) that must have one in that slot


def _flanks(st: int, n: int, feats: list[Feature], L: int) -> tuple[str, str]:
    genes_ = [f for f in feats if f.kind in ("CDS", "tRNA", "rRNA", "pseudogene")]
    if not genes_:
        return "", ""
    prev = min(genes_, key=lambda f: (st - f.end) % L)
    nxt = min(genes_, key=lambda f: (f.start - (st + n)) % L)
    return prev.name, nxt.name


def duplicated_cr_slots(gaps: list[tuple[int, int]], feats: list[Feature], L: int,
                        min_len: int) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """(CR, second CR) of the gene order that birds got from a tandem duplication:
    CYTB-trnT-[CR]-trnP-ND6-trnE-[CR2 or its remnant, rCR2]-trnF. The order of the genome itself is
    the evidence: many curated records leave one or both of these regions unannotated, so the
    references cannot be trusted to vote on them. Either genome strand; one flanking tRNA may be missing."""
    genes_ = sorted((f for f in feats if f.kind in ("CDS", "tRNA", "rRNA")), key=lambda f: f.start)

    def sides(g):
        a, b = _flanks(g[0], g[1], genes_, L)
        return {a, b}

    def nd6_between(g1, g2):        # only trnP, ND6 and trnE lie between the two regions
        for x, y in ((g1, g2), (g2, g1)):
            span = (y[0] - x[0] - x[1]) % L
            inside = [f.name for f in genes_ if (f.start - x[0] - x[1]) % L + f.length <= span + 20]
            if "ND6" in inside and set(inside) <= {"trnP", "ND6", "trnE"}:
                return True
        return False

    def one_of(names, *pairs):
        return any(names == set(p) for p in pairs)

    first = [g for g in gaps if g[1] >= min_len
             and one_of(sides(g), ("trnT", "trnP"), ("CYTB", "trnP"), ("trnT", "ND6"))]
    second = [g for g in gaps if one_of(sides(g), ("trnE", "trnF"), ("ND6", "trnF"), ("trnE", "rrnS"))]
    return next(((a, b) for a in first for b in second if nd6_between(a, b)), None)


def control_region(seq: str, feats: list[Feature], circular: bool, min_len: int, gcode: int,
                   wd: Path | None = None, secondary: bool = True,
                   orders: list[list[str]] | None = None, spacer_min: int | None = None) -> list[Feature]:
    """Non-coding regions. The control region is the non-coding stretch in the slot where the
    closest references have their CR (orders: their gene orders with "CR"), else the longest one
    >= min_len. Each other stretch is a control region ("control region 2", e.g. CR2 of birds) when
    >= 30% of it aligns to the first or the references have a CR in that slot (then >= 100 bp is
    enough), otherwise a "non-coding region" (intergenic spacer >= spacer_min), as misc_feature.
    Vertebrate genomes with the duplicated-CR order of birds (duplicated_cr_slots) get both regions
    whatever the references say; a second one that no longer resembles the first is the remnant, rCR2.

    `spacer_min` is how short an intergenic spacer may be and still be annotated; it defaults to
    `min_len`, which is the size asked of a control region. The two used to be the same number, so
    raising the control-region size to a sensible 300 bp also threw away every spacer below it,
    including the ~70 bp ones that matter between the genes of a mitogenome."""
    L = len(seq)
    spacer_min = min_len if spacer_min is None else max(1, spacer_min)
    allg = [g for g in _gaps(feats, L, circular) if g[1] >= min(min_len, CR_SLOT_MIN, spacer_min)]
    sup = {g: (synteny.cr_support(*_flanks(g[0], g[1], feats, L), orders) if orders else 0.0) for g in allg}
    dup = duplicated_cr_slots(allg, feats, L, min_len) if gcode == 2 else None
    gaps = [g for g in allg if g[1] >= min(min_len, spacer_min) or sup[g] >= CR_SLOT_SUPPORT
            or (dup and g in dup)]
    if not gaps:
        return []
    slotted = [g for g in gaps if sup[g] >= CR_SLOT_SUPPORT]
    first = max(slotted, key=lambda g: g[1]) if slotted else (gaps[0] if gaps[0][1] >= min_len else None)
    if dup:
        first = dup[0]
    if first is None:
        return []
    in_slot = sup[first] >= CR_SLOT_SUPPORT
    gaps = [first] + [g for g in gaps if g != first]
    kind = "D-loop" if gcode == 2 else "misc_feature"
    out = []
    main = Feature(kind, "control region", gaps[0][0], gaps[0][1], 1,
                   source="position of the closest references' control region" if in_slot
                   else "gene order (trnT-CR-trnP)" if dup else "largest non-coding region")
    main_seq = feature_seq(seq, main)
    at = sum(c in "AT" for c in main_seq) / max(1, main.length)
    main.notes.append(f"putative control region; A+T = {at:.1%}"
                      + (" (position of the control region in the closest references)" if in_slot else ""))
    out.append(main)
    k = 2
    rest = sorted(gaps[1:], key=lambda g: not (dup and g == dup[1]))      # the bird CR2 is numbered 2
    for st, n in rest if secondary else []:
        f = Feature(kind, "", st, n, 1)
        s_ = feature_seq(seq, f)
        at = sum(c in "AT" for c in s_) / max(1, n)
        frac, ident = _similar_fraction(main_seq, s_, wd)
        is_dup = bool(dup) and (st, n) == dup[1]
        # The references' votes can promote one further stretch, the one in their CR slot. A third
        # region that resembles nothing of the first is a non-coding region: "control region 3"
        # used to be handed out on slot support alone, to stretches with 0% alignment to CR1.
        by_slot = (k == 2 and sup.get((st, n), 0) >= CR_SLOT_SUPPORT
                   and (not dup or (st, n) == dup[1]))
        if is_dup and frac < CR_SIMILAR_COV:
            f.name, f.source = f"control region {k} (rCR2)", "gene order (trnE-rCR2-trnF)"
            f.notes.append(f"remnant of the duplicated control region (rCR2), between trnE and trnF; "
                           f"{frac:.0%} of it aligns to the control region; A+T = {at:.1%}")
            k += 1
        elif frac >= CR_SIMILAR_COV or by_slot:
            f.name = f"control region {k}"
            if frac >= CR_SIMILAR_COV:
                f.source = "similarity to the control region"
                f.notes.append(f"duplicated control region: {frac:.0%} of it aligns to the control region "
                               f"({ident:.0f}% identity); A+T = {at:.1%}")
            else:
                f.source = "position of the closest references' control region"
                f.notes.append(f"second control region: the closest references have one in this position "
                               f"({sup[(st, n)]:.0%} of them); {frac:.0%} aligns to the first; A+T = {at:.1%}")
            k += 1
        elif n < spacer_min:
            continue
        else:
            f.kind, f.name, f.source = "misc_feature", "non-coding region", "non-coding region"
            f.notes.append(f"intergenic spacer of {n} bp; A+T = {at:.1%}")
        out.append(f)
    return out


def drop_conflicting_trnas(trnas: list[Feature], others: list[Feature], L: int, circular: bool,
                           log=print) -> list[Feature]:
    """Drops tRNAs lying > 50% inside a gene: inside a CDS unless all 3 detectors agree; inside an
    rRNA only when a single method supports them (rRNA ends are the vaguer of the two: in spiders
    the predicted rrnL often swallows trnL1/trnV, so the rRNA is trimmed later instead)."""
    kept = []
    for t in trnas:
        n_tools = len(t.evidence.get("tools", []))
        worst = max(((overlap(t, o, L, circular), o) for o in others
                     if o.kind == "CDS" or n_tools < 2), default=(0, None), key=lambda x: x[0])
        if worst[0] > 0.5 * t.length and n_tools < 3:
            log(f"{t.name} at {t.start + 1} dropped: {worst[0]} bp inside {worst[1].name}.")
            continue
        kept.append(t)
    return kept


def run_qc(seq: str, feats: list[Feature], params: Params, db: refdb.RefDB | None) -> dict:
    L = len(seq)
    names = Counter(f.name for f in feats if f.kind in ("CDS", "tRNA", "rRNA"))
    metazoa = db.is_metazoa if db else True
    exp_pcg = genes.PCGS if metazoa else sorted({f.name for f in feats if f.kind == "CDS"})
    issues = []
    for f in feats:
        if f.kind != "CDS":
            continue
        nt = feature_seq(seq, f)
        r = len(f.partial_stop)
        if (len(nt) - r) % 3:
            issues.append(f"{f.name}: length {len(nt)} inconsistent with the reading frame")
        prot = pcg.translate(nt[: len(nt) - r], params.gcode)
        if "*" in prot[:-1]:
            issues.append(f"{f.name}: internal stop codon at aa {prot.index('*') + 1} (frameshift or pseudogene?)")
        med = f.evidence.get("median_ref_aa")
        aa = len(prot.rstrip("*"))
        if med and not (0.75 * med <= aa <= 1.25 * med):
            issues.append(f"{f.name}: {aa} aa vs reference median of {med} aa")
        sc = f.evidence.get("start_codon", "")
        if sc and not sc.startswith("AT"):
            issues.append(f"{f.name}: alternative start codon {sc}")
        for n in f.notes:
            if any(k in n for k in ("premature", "no valid", "no in-frame", "other similar", "partial:")):
                issues.append(f"{f.name}: {n}")
    for f in feats:
        if f.kind == "tRNA" and "supported by a single method" in f.notes:
            issues.append(f"{f.name}: single method only ({f.source})")
    genes_only = [f for f in feats if f.kind in ("CDS", "tRNA", "rRNA")]
    for i, a in enumerate(genes_only):
        for b in genes_only[i + 1:]:
            ov = overlap(a, b, L, params.circular)
            if ov > 20 and frozenset((a.name, b.name)) not in KNOWN_OVERLAPS:
                issues.append(f"overlap of {ov} bp between {a.name} and {b.name}")
    missing = [g for g in exp_pcg + list(genes.RRNAS) + (genes.TRNAS if metazoa else []) if g not in names]
    return {
        "length_bp": L,
        "PCGs": f"{sum(1 for g in exp_pcg if g in names)}/{len(exp_pcg)}",
        "rRNAs": f"{sum(1 for g in genes.RRNAS if g in names)}/2",
        "tRNAs": f"{sum(1 for f in feats if f.kind == 'tRNA')}/{22 if metazoa else '?'}",
        "missing": ", ".join(missing) or "-",
        "duplicated": ", ".join(sorted(n for n, c in names.items() if c > 1)) or "-",
        "pseudogenes": ", ".join(f.name for f in feats if f.kind == "pseudogene") or "-",
        "control_regions": sum(1 for f in feats if f.name.startswith("control region")),
        "noncoding_regions": ", ".join(f"{f.start + 1}-{f.end} ({f.length} bp)" for f in feats
                                       if f.name == "non-coding region") or "-",
        "partial_stops": ", ".join(f.name for f in feats if f.partial_stop) or "-",
        "issues": issues,
    }


# ---------------------------------------------------------------------------- #
def annotate(seq_id: str, seq: str, params: Params, workdir: Path | None = None) -> Annotation:
    seq = seq.upper()
    L = len(seq)
    logs: list[str] = []
    log = logs.append
    t0 = time.time()
    timings = {}
    db = refdb.load(params.db)
    own_wd = workdir is None
    wd = Path(tempfile.mkdtemp(prefix="ringmap_")) if own_wd else Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    try:
        ext_len = min(L, 3000) if params.circular else 0
        ext_fa = wd / "genome_ext.fa"
        ext_fa.write_text(f">g\n{seq}{seq[:ext_len]}\n")

        def timed(name, fn, *a, **k):
            t = time.time()
            r = fn(*a, **k)
            timings[name] = round(time.time() - t, 2)
            return r

        refs_ready: Future = Future()      # closest references, ranked by PCG pass 1
        with ThreadPoolExecutor(max_workers=3) as ex:
            f_p = ex.submit(timed, "pcg_search", pcg.search, ext_fa, db, params.gcode, params.threads, wd, L,
                            params.n_refs, params.taxon, params.splice, log, params.exclude_accs,
                            refs_ready)
            f_t = ex.submit(timed, "trna", trna.find_trnas, ext_fa, L, params.gcode, db.trna_cm,
                            params.threads, wd, params.circular, tuple(params.trna_tools),
                            params.min_trna_votes, log, db.is_metazoa,
                            lambda: db.trna_refs(refs_ready.result()[:trna.HOM_REFS]))
            f_r = ex.submit(timed, "rrna", rrna.find_rrnas, ext_fa, L, db.rrna_cm, db.rrna_nuc,
                            params.threads, wd, log, db.rrna_cms)
            trnas, rrnas, hits = f_t.result(), f_r.result(), f_p.result()

        if db.is_metazoa and rrnas and db.rrna_nuc:
            t = time.time()
            rrna.apply_homologs(seq, rrnas, lambda g: db.rrna_refs(g, refs_ready.result()), wd,
                                params.circular, db.cm_clen, log)
            timings["rrna_homolog"] = round(time.time() - t, 2)
        pcgs = pcg.annotate_pcgs(seq, hits, trnas + rrnas, params.gcode, params.circular, db, log)
        if db.is_metazoa:
            a8 = atp8.rescue(seq, pcgs, trnas + rrnas, params.gcode, params.circular, db,
                             refs_ready.result(), log)
            if a8 is not None:
                pcgs.append(a8)
        trnas = drop_conflicting_trnas(trnas, pcgs + rrnas, L, params.circular, log)
        # gene order of the closest references: drop misplaced weak tRNAs, search missing ones in
        # their expected slot. ANNOT_SYNTENY = both (default) | filter | search | off
        syn = os.environ.get("ANNOT_SYNTENY", "both")
        if db.is_metazoa and db.gene_order and syn != "off":
            refs = refs_ready.result()
            if syn in ("both", "filter"):
                trnas = [f for f in synteny.filter_trnas(pcgs + rrnas + trnas, db, refs, log) if f.kind == "tRNA"]
            if syn in ("both", "search"):
                trnas += synteny.search_missing(seq, pcgs + rrnas + trnas, db, refs, wd, params.circular, log)
        cr0 = control_region(seq, pcgs + rrnas + trnas, params.circular, params.control_min, params.gcode,
                             secondary=False)
        rrna.refine_bounds(rrnas, trnas + pcgs + rrnas, L, params.circular, cr0[0] if cr0 else None,
                           clen=db.cm_clen)
        feats = pcgs + rrnas + trnas
        orders = synteny._orders(db, refs_ready.result(), keep_cr=True) if db.gene_order else None
        feats += control_region(seq, feats, params.circular, params.control_min, params.gcode, wd,
                                orders=orders, spacer_min=params.spacer_min)

        if not params.circular:
            for f in feats:
                if f.kind in ("CDS", "tRNA", "rRNA") and (f.start <= 3 or f.end >= L - 3):
                    f.notes.append("partial: truncated at the end of the sequence")
        if params.circular and params.anchor:
            seq, feats, msg = apply_anchor(seq, feats, params.anchor, params.anchor_revcomp)
            log(msg)
        feats = sort_features(feats)
        timings["total"] = round(time.time() - t0, 2)
        ann = Annotation(seq_id, seq, feats, params, logs, timings, original_length=L)
        ann.qc = run_qc(seq, feats, params, db)
        ann.qc["closest_refs"] = list(refs_ready.result()[:20])
        return ann
    finally:
        if own_wd:
            shutil.rmtree(wd, ignore_errors=True)
