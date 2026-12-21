"""Nucleotide diversity across mitogenomes: per-gene alignments (codon-aware for PCGs), variable and
parsimony-informative sites, nucleotide diversity (pi, Nei 1987), mean K2P distance, optional mean
dN/dS, and a sliding-window pi along the concatenated alignment (marker choice, hotspots).
"""
from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.Seq import Seq

from common.genes import feature_name

PCGS = ["COX1", "COX2", "ATP8", "ATP6", "COX3", "ND3", "ND5", "ND4", "ND4L", "ND6", "CYTB", "ND1", "ND2"]
RRNAS = ["rrnS", "rrnL"]
CODE = {b: i for i, b in enumerate("ACGT")}          # anything else (gap, N, IUPAC) = missing


def _gcode(rec, default=2) -> int:
    for f in rec.features:
        if f.type == "CDS" and "transl_table" in f.qualifiers:
            return int(f.qualifiers["transl_table"][0])
    return default


def extract(records, genes=PCGS + RRNAS) -> tuple[dict, dict]:
    """{gene: {record id: sequence}} (first copy of each gene) and {record id: genetic code}."""
    out, codes = {g: {} for g in genes}, {}
    for r in records:
        codes[r.id] = _gcode(r)
        for f in r.features:
            if f.type not in ("CDS", "rRNA"):
                continue
            g = feature_name(f)
            if g in out and r.id not in out[g]:
                s = str(f.extract(r.seq)).upper()
                if f.type == "CDS":               # partial CDS: the first codon starts at /codon_start
                    start = str(f.qualifiers.get("codon_start", ["1"])[0])
                    s = s[int(start) - 1 if start in ("2", "3") else 0:]
                out[g][r.id] = s
    return {g: v for g, v in out.items() if len(v) >= 2}, codes


def _run_aligner(fasta: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.fa"
        src.write_text(fasta)
        if shutil.which("mafft"):
            # --threadit 0: with threaded refinement MAFFT gives a different alignment on each run
            p = subprocess.run(["mafft", "--auto", "--quiet", "--thread", "2", "--threadit", "0", str(src)],
                               capture_output=True, text=True, timeout=1800)
            if p.returncode != 0 or not p.stdout.strip():
                raise RuntimeError(f"MAFFT failed: {p.stderr[-300:] or 'no alignment produced'}")
            return p.stdout
        out = Path(tmp) / "out.fa"
        subprocess.run(["muscle", "-align", str(src), "-output", str(out)], capture_output=True, timeout=3600)
        return out.read_text() if out.exists() else ""


def _parse_fasta(text: str) -> dict:
    seqs, cur = {}, None
    for line in text.splitlines():
        if line.startswith(">"):
            cur = line[1:].split()[0]
            seqs[cur] = []
        elif cur:
            seqs[cur].append(line.strip())
    return {k: "".join(v).upper() for k, v in seqs.items()}


def align_nt(seqs: dict) -> dict:
    keys = {f"s{i}": k for i, k in enumerate(seqs)}
    aln = _parse_fasta(_run_aligner("".join(f">{s}\n{seqs[k]}\n" for s, k in keys.items())))
    return {keys[s]: a for s, a in aln.items()}


def align_codons(seqs: dict, codes: dict) -> dict:
    """Protein alignment back-translated to codons (no frameshifts inside the alignment)."""
    cds = {}
    for k, s in seqs.items():
        s = s[: len(s) - len(s) % 3]
        prot = str(Seq(s).translate(table=codes.get(k, 2)))
        if prot.endswith("*"):                        # terminal stop off
            s, prot = s[:-3], prot[:-1]
        cds[k] = (s, prot.replace("*", "X"))
    keys = {f"s{i}": k for i, k in enumerate(cds)}
    paln = _parse_fasta(_run_aligner("".join(f">{s}\n{cds[k][1]}\n" for s, k in keys.items())))
    out = {}
    for s, pa in paln.items():
        nt, i, buf = cds[keys[s]][0], 0, []
        for aa in pa:
            if aa == "-":
                buf.append("---")
            else:
                buf.append(nt[3 * i: 3 * i + 3])
                i += 1
        out[keys[s]] = "".join(buf)
    return out


def _matrix(aln: dict) -> np.ndarray:
    """Alignment as int8 matrix, -1 = missing."""
    names = list(aln)
    m = np.full((len(names), max(len(a) for a in aln.values())), -1, dtype=np.int8)
    for i, n in enumerate(names):
        m[i, : len(aln[n])] = [CODE.get(c, -1) for c in aln[n]]
    return m


def _pairs_counts(m: np.ndarray):
    """Per pair and site: comparable (both bases) and different; plus transitions."""
    for i, j in combinations(range(m.shape[0]), 2):
        a, b = m[i], m[j]
        ok = (a >= 0) & (b >= 0)
        diff = ok & (a != b)
        ts = diff & ((a % 2) == (b % 2))          # A(0)<->G(2), C(1)<->T(3): same parity = transition
        yield ok, diff, ts


def gene_stats(aln: dict) -> dict:
    m = _matrix(aln)
    n, L = m.shape
    counts = np.stack([(m == b).sum(0) for b in range(4)])            # 4 x L
    present = (counts > 0).sum(0)
    variable = int((present >= 2).sum())
    informative = int(((counts >= 2).sum(0) >= 2).sum())
    pis, k2ps, n_ts, n_tv, n_sat = [], [], 0, 0, 0
    for ok, diff, ts in _pairs_counts(m):
        c = ok.sum()
        if not c:
            continue
        p, P = diff.sum() / c, ts.sum() / c
        pis.append(p)
        n_ts += int(ts.sum())
        n_tv += int(diff.sum() - ts.sum())
        d = k2p(P, p - P)
        if np.isfinite(d):
            k2ps.append(d)
        else:
            n_sat += 1
    return {"sequences": n, "aligned length": L, "variable sites": variable,
            "parsimony-informative": informative, "pi": float(np.mean(pis)) if pis else np.nan,
            "mean K2P": float(np.mean(k2ps)) if k2ps else np.nan,
            # pooled over all pairs; pairs past K2P's limit are left out of the mean and counted
            "Ts/Tv": n_ts / n_tv if n_tv else np.nan, "K2P undefined pairs": n_sat}


def k2p(P: float, Q: float) -> float:
    """Kimura (1980) two-parameter distance from the proportions of transitions P and
    transversions Q; NaN when the log argument is not positive (saturation)."""
    a, b = 1 - 2 * P - Q, 1 - 2 * Q
    return float(-0.5 * np.log(a * np.sqrt(b))) if a > 0 and b > 0 else np.nan


def saturation(aln: dict, positions: str = "all") -> pd.DataFrame:
    """Per pair of sequences: transitions and transversions (proportions of compared sites)
    against the K2P distance, the classic substitution-saturation plot. positions: 'all',
    '1+2' or '3' (codon positions; for a codon alignment, which starts at a first position)."""
    m = _matrix(aln)
    if positions in ("1+2", "3"):
        idx = np.arange(m.shape[1]) % 3
        m = m[:, idx == 2] if positions == "3" else m[:, idx != 2]
    names = list(aln)
    rows = []
    for (i, j), (ok, diff, ts) in zip(combinations(range(len(names)), 2), _pairs_counts(m)):
        c = ok.sum()
        if not c:
            continue
        P, p = ts.sum() / c, diff.sum() / c
        rows.append({"seq 1": names[i], "seq 2": names[j], "sites": int(c), "transitions": P,
                     "transversions": p - P, "p-distance": p, "K2P": k2p(P, p - P)})
    return pd.DataFrame(rows)


def window_pi(m: np.ndarray, window: int, step: int) -> pd.DataFrame:
    """Sliding-window pi (pairwise deletion) along an alignment matrix."""
    L = m.shape[1]
    ok_sum, diff_sum = np.zeros(L + 1), np.zeros(L + 1)
    npairs = 0
    tot_ok, tot_diff = np.zeros(L), np.zeros(L)
    for ok, diff, _ in _pairs_counts(m):
        tot_ok += ok
        tot_diff += diff
        npairs += 1
    ok_sum[1:], diff_sum[1:] = np.cumsum(tot_ok), np.cumsum(tot_diff)
    rows = []
    starts = list(range(0, max(1, L - window + 1), step))
    if starts[-1] + window < L:                  # last window: up to the end of the alignment
        starts.append(L - window)
    for s in starts:
        e = min(L, s + window)
        c = ok_sum[e] - ok_sum[s]
        rows.append({"midpoint": (s + e) / 2, "pi": (diff_sum[e] - diff_sum[s]) / c if c else np.nan})
    return pd.DataFrame(rows)


def analyse(records, window=300, step=25, with_dnds=False, progress=None) -> dict:
    seqs, codes = extract(records)
    ids = [r.id for r in records]
    alns, rows = {}, []
    genes = [g for g in PCGS + RRNAS if g in seqs]
    for k, g in enumerate(genes, 1):
        if progress:
            progress(k / (len(genes) + 1), f"Aligning {g} ({k}/{len(genes)})")
        alns[g] = align_codons(seqs[g], codes) if g in PCGS else align_nt(seqs[g])
        st = gene_stats(alns[g])
        st["gene"], st["type"] = g, "PCG" if g in PCGS else "rRNA"
        if with_dnds and g in PCGS:
            from app_protein import nei_gojobori_dnds
            dn, ds = [], []
            for a, b in combinations(seqs[g], 2):
                r = nei_gojobori_dnds(seqs[g][a], seqs[g][b], table_id=codes.get(a, 2))
                if r and np.isfinite(r["dN"]) and np.isfinite(r["dS"]):        # saturated pairs left out
                    dn.append(r["dN"])
                    ds.append(r["dS"])
            # ratio of the means: the mean of the ratios is ruled by the pairs with a tiny dS
            st["mean dN/dS"] = float(np.sum(dn) / np.sum(ds)) if np.sum(ds) > 0 else np.nan
        rows.append(st)
    # concatenation (all genomes; missing genes as gaps) and partitions
    concat, parts, pos = {i: [] for i in ids}, [], 1
    for g in genes:
        L = len(next(iter(alns[g].values())))
        for i in ids:
            concat[i].append(alns[g].get(i, "-" * L))
        parts.append((g, pos, pos + L - 1))
        pos += L
    concat = {i: "".join(v) for i, v in concat.items()}
    if progress:
        progress(1.0, "Sliding window")
    win = window_pi(_matrix(concat), window, step) if concat else pd.DataFrame()
    cols = ["gene", "type", "sequences", "aligned length", "variable sites", "parsimony-informative",
            "pi", "mean K2P", "Ts/Tv", "K2P undefined pairs"] + (["mean dN/dS"] if with_dnds else [])
    return {"table": pd.DataFrame(rows)[cols], "alignments": alns, "concat": concat, "partitions": parts,
            "window": win}


def codon_partitions(parts) -> list[tuple[str, str]]:
    """Partition ranges for phylogenetics: protein-coding genes (codon alignments, which start at a first
    codon position and keep whole codons) split into the three codon positions, rRNAs whole."""
    out = []
    for g, a, b in parts:
        if g in PCGS and (b - a + 1) % 3 == 0:
            out += [(f"{g}_pos{k + 1}", f"{a + k}-{b}\\3") for k in range(3)]
        else:
            out.append((g, f"{a}-{b}"))
    return out


def bundle(res: dict) -> bytes:
    """ZIP: per-gene alignments, concatenated alignment, partitions (RAxML/IQ-TREE and NEXUS), tables."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for g, a in res["alignments"].items():
            z.writestr(f"alignments/{g}.fasta", "".join(f">{k}\n{v}\n" for k, v in a.items()))
        z.writestr("concatenated.fasta", "".join(f">{k}\n{v}\n" for k, v in res["concat"].items()))
        parts = codon_partitions(res["partitions"])
        z.writestr("partitions.txt", "".join(f"DNA, {g} = {r}\n" for g, r in parts))
        z.writestr("partitions.nex", "#nexus\nbegin sets;\n" + "".join(
            f"  charset {g} = {r};\n" for g, r in parts) + "end;\n")
        z.writestr("diversity_per_gene.tsv", res["table"].to_csv(sep="\t", index=False))
        z.writestr("sliding_window_pi.tsv", res["window"].to_csv(sep="\t", index=False))
    return buf.getvalue()
