"""Accuracy benchmark against curated GenBank files (e.g. RefSeq).

For each reference record: annotate the sequence (no rotation), match genes by
canonical name, and measure 5'/3' bound deviations on the gene's strand.
Output: per-gene table and a summary by type (sensitivity, precision, exact bounds,
<=3 bp, <=10 bp, mean |delta|, time per genome).
"""
from __future__ import annotations

import gzip
import statistics
import time
from dataclasses import replace

import pandas as pd
from Bio import SeqIO

import re

from . import genes
from .cache import cached_annotate
from .features import Feature, circ_dist, from_location, overlap
from .pipeline import Params


def genbank_to_features(rec, gcode: int) -> list[Feature]:
    L = len(rec.seq)
    feats = []
    for f in rec.features:
        kind = {"CDS": "CDS", "tRNA": "tRNA", "rRNA": "rRNA", "D-loop": "D-loop"}.get(f.type)
        if f.type == "misc_feature" and re.search(r"control|D-loop|CR\b",
                                                  " ".join(f.qualifiers.get("note", [])), re.I):
            kind = "misc_feature"
        if not kind:
            continue
        q = f.qualifiers
        raw = (q.get("gene") or q.get("product") or q.get("note") or ["?"])[0]
        ac = None
        if "anticodon" in q:
            m = re.search(r"seq:([acgtu]{3})", q["anticodon"][0], re.I)
            ac = m.group(1) if m else None
        cr = (q.get("codon_recognized") or [None])[0]
        if kind == "tRNA":
            name = genes.resolve_trna(q.get("product", []) + q.get("gene", []), ac, cr,
                                      q.get("note", []), gcode) or raw
        elif kind in ("CDS", "rRNA"):
            name = genes.normalize((q.get("gene") or q.get("product") or ["?"])[0], gcode=gcode)
            if name not in genes.ALL_GENES and q.get("product"):
                name = genes.normalize(q["product"][0], gcode=gcode)
        else:
            name = "control region"
        s, n, strand = from_location(f.location, L)
        feat = Feature(kind, name, s, n, strand, source="reference")
        if kind == "CDS":
            r = n % 3
            if r:
                feat.partial_stop = "T" if r == 1 else "TA"
                feat.notes.append("TAA stop codon is completed by the addition of 3' A residues to the mRNA")
        feats.append(feat)
    return feats


def _gcode(rec, default: int) -> int:
    for f in rec.features:
        if f.type == "CDS" and "transl_table" in f.qualifiers:
            return int(f.qualifiers["transl_table"][0])
    return default


def compare(truth, pred, L: int, circular: bool = True) -> list[dict]:
    rows = []
    used = set()
    def same(p, t) -> bool:
        # a truth "trnL"/"trnS" without subtype (no anticodon in the record) accepts L1/L2, S1/S2
        return p.name == t.name or (t.name in ("trnL", "trnS") and p.name[:4] == t.name)

    for t in truth:
        cands = [p for p in pred if same(p, t) and id(p) not in used]
        best = max(cands, key=lambda p: overlap(p, t, L, circular), default=None)
        if best is None or overlap(best, t, L, circular) == 0:
            rows.append({"gene": t.name, "type": t.kind, "status": "FN"})
            continue
        used.add(id(best))
        ds, de = circ_dist(t.start, best.start, L), circ_dist(t.end % L, best.end % L, L)
        d5, d3 = (ds, de) if t.strand == 1 else (-de, -ds)
        rows.append({"gene": t.name, "type": t.kind, "status": "TP", "d5": d5, "d3": d3,
                     "strand_ok": best.strand == t.strand})
    for p in pred:
        if id(p) not in used and p.kind in ("CDS", "tRNA", "rRNA"):
            rows.append({"gene": p.name, "type": p.kind, "status": "FP"})
    return rows


def compare_cr(truth: list[Feature], pred: list[Feature], L: int, circular: bool = True) -> list[dict]:
    """Control regions (CR, CR2...): each curated CR is matched to the predicted control region
    that overlaps it most. Only records with a curated CR are scored (FP = predicted CR with no
    curated one). Rows have type "CR" and stay out of the "ALL" summary."""
    t_cr = [f for f in truth if f.kind in ("D-loop", "misc_feature") and f.length >= 100]
    if not t_cr:
        return []
    p_cr = [f for f in pred if f.name.startswith("control region")]
    rows, used = [], set()
    for t in sorted(t_cr, key=lambda f: -f.length):
        best = max((p for p in p_cr if id(p) not in used), key=lambda p: overlap(p, t, L, circular), default=None)
        if best is None or overlap(best, t, L, circular) == 0:
            rows.append({"gene": "control region", "type": "CR", "status": "FN"})
            continue
        used.add(id(best))
        rows.append({"gene": "control region", "type": "CR", "status": "TP",
                     "d5": circ_dist(t.start, best.start, L), "d3": circ_dist(t.end % L, best.end % L, L),
                     "strand_ok": True})
    rows += [{"gene": "control region", "type": "CR", "status": "FP"} for p in p_cr if id(p) not in used]
    return rows


def run(gbk_files: list[str], params: Params, use_cache: bool = False,
        log=print, leave_one_out: bool = True, workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    from concurrent.futures import ThreadPoolExecutor

    recs = []
    for path in gbk_files:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as fh:
            recs += list(SeqIO.parse(fh, "genbank"))

    def one(rec):
        gcode = _gcode(rec, params.gcode)
        p = replace(params, gcode=gcode, anchor="",
                    circular=rec.annotations.get("topology", "circular") == "circular",
                    exclude_accs=[rec.id] if leave_one_out else [])
        truth = [f for f in genbank_to_features(rec, gcode) if f.kind in ("CDS", "tRNA", "rRNA")]
        t0 = time.time()
        try:
            ann, cached = cached_annotate(rec.id, str(rec.seq).upper(), p, use_cache)
        except Exception as exc:
            log(f"{rec.id}: FAILED ({str(exc)[:300]})")
            return [{"record": rec.id, "gene": t.name, "type": t.kind, "status": "FN"} for t in truth], None
        dt = ann.timings.get("total") or (time.time() - t0)
        r = compare(truth, ann.features, len(rec.seq), p.circular)
        r += compare_cr(genbank_to_features(rec, gcode), ann.features, len(rec.seq), p.circular)
        for x in r:
            x["record"] = rec.id
        n_tp = sum(1 for x in r if x["status"] == "TP")
        log(f"{rec.id}: {n_tp}/{len(truth)} genes found, {dt:.1f}s{' (cache)' if cached else ''}")
        return r, dt

    rows, times = [], []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for r, dt in pool.map(one, recs):
            rows += r
            if dt is not None:
                times.append(dt)
    df = pd.DataFrame(rows)
    return df, summarize(df, times)


def summarize(df: pd.DataFrame, times: list[float]) -> pd.DataFrame:
    out = []
    for kind, g in list(df.groupby("type")) + [("ALL", df[df.type != "CR"])]:
        tp, fn, fp = (g.status == "TP").sum(), (g.status == "FN").sum(), (g.status == "FP").sum()
        t = g[g.status == "TP"]
        worst = t[["d5", "d3"]].abs().max(axis=1) if len(t) else pd.Series(dtype=float)
        out.append({
            "type": kind, "reference": tp + fn, "TP": tp, "FN": fn, "FP": fp,
            "sensitivity": round(tp / max(1, tp + fn), 4), "precision": round(tp / max(1, tp + fp), 4),
            "exact_both_ends": round((worst == 0).mean(), 4) if len(t) else None,
            "<=3bp": round((worst <= 3).mean(), 4) if len(t) else None,
            "<=10bp": round((worst <= 10).mean(), 4) if len(t) else None,
            "mean_abs_delta": round(float(t[["d5", "d3"]].abs().values.mean()), 2) if len(t) else None,
        })
    s = pd.DataFrame(out)
    s.attrs["seconds_per_genome"] = round(statistics.mean(times), 2) if times else None
    return s
