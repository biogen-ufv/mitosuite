"""Species delimitation (molecular OTUs) from mitochondrial sequences.

Runs the authors' programs on one alignment and puts their partitions side by side:
- ASAP (Puillandre, Brouillet & Achaz 2021, Mol Ecol Resour 21:609-620): hierarchical clustering of
  pairwise distances, partitions ranked by the ASAP-score (lower is better);
- ABGD (Puillandre, Lambert, Brouillet & Achaz 2012, Mol Ecol 21:1864-1877): barcode gap found
  recursively for a range of prior maximal intraspecific divergences P;
- mPTP (Kapli et al. 2017, Bioinformatics 33:1630-1638): Poisson tree processes on a maximum-
  likelihood tree (FastTree, Price et al. 2010), one coalescent rate per species, ML heuristic.
Plus K2P distances, the barcode gap (max intraspecific vs nearest-neighbour distance) and, for any
two sequences, whether each method places them in the same species.
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DIST = {"K2P (Kimura 2-parameter)": 0, "Jukes-Cantor": 1, "Tamura-Nei": 2, "p-distance": 3}
CODE = {b: i for i, b in enumerate("ACGT")}


def tools() -> dict:
    return {t: shutil.which(t) for t in ("asap", "abgd", "mptp", "FastTree", "fasttree", "mafft")}


# ------------------------------------------------------------------ input ---- #
def safe_ids(names: list[str]) -> dict[str, str]:
    """Programs rewrite names (SPART keeps only [A-Za-z0-9_]); run them on S0001... and map back."""
    return {f"S{i + 1:04d}": n for i, n in enumerate(names)}


def is_aligned(seqs: dict) -> bool:
    """An alignment: equal lengths AND gaps somewhere. Equal length alone is not enough (barcode
    fragments of the same size with an indel would be compared column by column, misaligned)."""
    return len({len(s) for s in seqs.values()}) == 1 and any("-" in s for s in seqs.values())


def align(seqs: dict) -> dict:
    if is_aligned(seqs):
        return {k: v.upper() for k, v in seqs.items()}
    from common.diversity import align_nt
    return align_nt(seqs)


def write_fasta(path, seqs: dict):
    Path(path).write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))


# ------------------------------------------------------------- distances ---- #
def _tn93(P1: float, P2: float, Q: float, f: np.ndarray) -> float:
    """Tamura & Nei (1993) distance; P1 = A<->G, P2 = C<->T transitions, Q = transversions, f = A, C, G, T
    frequencies. NaN when a log argument is not positive (saturation)."""
    gA, gC, gG, gT = f
    gR, gY = gA + gG, gC + gT
    if min(gA, gC, gG, gT) <= 0:
        return np.nan
    w1 = 1 - gR * P1 / (2 * gA * gG) - Q / (2 * gR)
    w2 = 1 - gY * P2 / (2 * gC * gT) - Q / (2 * gY)
    w3 = 1 - Q / (2 * gR * gY)
    if min(w1, w2, w3) <= 0:
        return np.nan
    return float(-2 * gA * gG / gR * np.log(w1) - 2 * gC * gT / gY * np.log(w2)
                 - 2 * (gR * gY - gA * gG * gY / gR - gC * gT * gR / gY) * np.log(w3))


def distance_matrix(aln: dict, model: int | str = 0) -> pd.DataFrame:
    """Pairwise distances with pairwise deletion of gaps/ambiguities, with the model also given to
    ASAP/ABGD (DIST codes: 0 K2P, 1 Jukes-Cantor, 2 Tamura-Nei, 3 p-distance; "K2P"/"p" accepted).
    Saturated pairs (log of a non-positive number) are NaN."""
    from common.diversity import k2p
    model = {"K2P": 0, "p": 3, "JC": 1, "TN": 2}.get(model, model)
    names = list(aln)
    L = max(len(v) for v in aln.values())
    m = np.full((len(names), L), -1, dtype=np.int8)
    for i, n in enumerate(names):
        m[i, :len(aln[n])] = [CODE.get(c, -1) for c in aln[n].upper()]
    freqs = np.array([(m == b).sum() for b in range(4)], dtype=float)
    freqs = freqs / freqs.sum() if freqs.sum() else np.full(4, 0.25)
    d = np.zeros((len(names), len(names)))
    for i, j in combinations(range(len(names)), 2):
        a, b = m[i], m[j]
        ok = (a >= 0) & (b >= 0)
        c = ok.sum()
        if not c:
            d[i, j] = d[j, i] = np.nan
            continue
        diff = ok & (a != b)
        ts = diff & ((a % 2) == (b % 2))
        P = ts.sum() / c
        p = diff.sum() / c
        if model == 3:
            v = p
        elif model == 1:
            v = float(-0.75 * np.log(1 - 4 * p / 3)) if p < 0.75 else np.nan
        elif model == 2:
            P1 = (ts & ((a == 0) | (a == 2))).sum() / c          # A<->G
            v = _tn93(P1, P - P1, p - P, freqs)
        else:
            v = k2p(P, p - P)
        d[i, j] = d[j, i] = v
    return pd.DataFrame(d, index=names, columns=names)


def k2p_matrix(aln: dict, model: str = "K2P") -> pd.DataFrame:
    """Pairwise K2P (or p) distances with pairwise deletion of gaps/ambiguities."""
    return distance_matrix(aln, model)


# ---------------------------------------------------------------- SPART ---- #
def parse_spart(path) -> dict:
    """{'names': [...], 'counts': [...], 'scores': [...], 'assign': {individual: [subset per spartition]}}"""
    txt = Path(path).read_text()
    out = {"names": [], "counts": [], "scores": [], "assign": {}}
    m = re.search(r"N_spartitions\s*=\s*\d+\s*:\s*([^;]+);", txt)
    if m:
        out["names"] = [x.strip() for x in m.group(1).split("/")]
    m = re.search(r"N_subsets\s*=\s*([^;]+);", txt)
    if m:
        out["counts"] = [int(x.split(":")[0]) for x in m.group(1).split("/")]
    m = re.search(r"\[Asap scores[^\]]*\]\s*\[([^\]]+)\]", txt)
    if m:
        out["scores"] = [float(x) for x in m.group(1).split("/")]
    m = re.search(r"Individual_assignment\s*=\s*(.+?);", txt, re.S)
    if m:
        for line in m.group(1).strip().splitlines():
            if ":" in line:
                ind, vals = line.split(":", 1)
                out["assign"][ind.strip()] = [int(v) for v in vals.replace(";", "").split("/")]
    return out


def _part(spart: dict, k: int, idmap: dict) -> dict:
    """{original name: group label} of spartition k."""
    return {idmap.get(i, i): f"G{v[k]}" for i, v in spart["assign"].items()}


# ------------------------------------------------------------------ ASAP ---- #
def run_asap(aln_path, outdir, dist: int = 0, idmap: dict | None = None) -> dict:
    os.makedirs(outdir, exist_ok=True)
    # fixed seed: the p-values come from permutations, and the ranks of close partitions would
    # otherwise change from one run to the next (the image's ASAP has its -x option repaired)
    p = subprocess.run(["asap", "-d", str(dist), "-x", "1", "-o", str(outdir) + "/", str(aln_path)],
                       capture_output=True, text=True, timeout=3600)
    sp = [f for f in glob.glob(os.path.join(outdir, "*.spart")) if not f.endswith(".xml")]
    if not sp:
        raise RuntimeError("ASAP produced no partition: " + (p.stderr or p.stdout)[-400:])
    s = parse_spart(sp[0])
    # lowest ASAP-score first; ASAP has no rule for ties, broken here toward fewer groups (an excess
    # of singletons is the usual over-splitting artifact of small samples)
    order = sorted(range(len(s["counts"])), key=lambda k: (s["scores"][k] if s["scores"] else k, s["counts"][k]))
    table = pd.DataFrame([{"rank": r + 1, "ASAP-score": s["scores"][k] if s["scores"] else np.nan,
                           "species (subsets)": s["counts"][k]} for r, k in enumerate(order)])
    tied = [s["counts"][k] for k in order[1:] if s["scores"] and s["scores"][k] == s["scores"][order[0]]]
    return {"best": _part(s, order[0], idmap or {}), "table": table, "tied": tied,
            "partitions": {f"ASAP rank {r + 1} ({s['counts'][k]} spp.)": _part(s, k, idmap or {})
                           for r, k in enumerate(order[:3])},
            "files": sp + glob.glob(os.path.join(outdir, "*.svg")), "log": p.stdout}


# ------------------------------------------------------------------ ABGD ---- #
def _abgd_clean_msg(text: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", txt).strip()


def run_abgd(aln_path, outdir, dist: int = 0, pmin=0.001, pmax=0.1, steps=10, slope=1.5,
             idmap: dict | None = None) -> dict:
    req_slope = float(slope)
    # ABGD fails with "Only one partition found... try to rerun with a lower X" on dense/shallow
    # alignments when the default X=1.5 is too strict; step X down automatically as ABGD suggests.
    slopes_to_try = [req_slope] + [x for x in (1.0, 0.8, 0.5, 0.3, 0.1) if x < req_slope - 1e-9]
    used_slope = req_slope
    p = None
    priors, init = [], []
    for x_val in slopes_to_try:
        shutil.rmtree(outdir, ignore_errors=True)
        os.makedirs(outdir, exist_ok=True)
        p = subprocess.run(["abgd", "-a", "-d", str(dist), "-p", str(pmin), "-P", str(pmax), "-n", str(steps),
                            "-X", f"{x_val:g}", "-o", str(outdir), str(aln_path)],
                           capture_output=True, text=True, timeout=3600)
        priors = [{"prior P": float(m.group(3)), "species (recursive)": int(m.group(1)),
                   "species (initial)": int(m.group(2))}
                  for m in re.finditer(r"Partition \d+ : (\d+) / (\d+) groups with / out recursion for P= ([\d.eE+-]+)",
                                       p.stdout)]
        init = [f for f in glob.glob(os.path.join(outdir, "*.spart")) if not f.endswith((".rec.spart", ".xml"))]
        if init and priors:
            used_slope = x_val
            break
        combined = (p.stderr or "") + "\n" + (p.stdout or "")
        if "only one partition found" not in combined.lower() and "lower x" not in combined.lower():
            break

    if not init or not priors:
        raw = _abgd_clean_msg((p.stderr or p.stdout) if p is not None else "")
        if "only one partition found" in raw.lower() or "lower x" in raw.lower():
            raise RuntimeError(
                f"ABGD found no barcode gap (only 1 group detected even after lowering relative gap width X "
                f"from {req_slope:g} down to {slopes_to_try[-1]:g}). Try lowering Pmin (currently {pmin:g}) "
                f"or adding sister/outgroup sequences in Methods & settings."
            )
        raise RuntimeError("ABGD produced no partition: " + raw[-300:])

    s = parse_spart(init[0])
    # the partition most priors agree on (initial partitions: the stable plateau used in practice)
    common = Counter(s["counts"]).most_common(1)[0][0]
    k = max(i for i, c in enumerate(s["counts"]) if c == common)
    chosen = (f"{common} species (initial partition shared by {s['counts'].count(common)} of "
              f"{len(s['counts'])} priors)")
    if used_slope < req_slope - 1e-9:
        chosen += f" — relative gap width X automatically lowered from {req_slope:g} to {used_slope:g}"
    return {"best": _part(s, k, idmap or {}), "table": pd.DataFrame(priors),
            "chosen": chosen, "slope_requested": req_slope, "slope_used": used_slope,
            "files": init + glob.glob(os.path.join(outdir, "*.rec.spart")) + glob.glob(os.path.join(outdir, "*.svg")),
            "log": p.stdout}


# ------------------------------------------------------------- PTP / mPTP ---- #
def build_tree(aln_path, outdir, outgroup: str | None = None) -> tuple[str, list[str], float]:
    """FastTree (GTR) -> rooted at the midpoint (or at an outgroup); minimum branch length from mPTP's
    own --minbr_auto. (mPTP alone roots at the longest branch, which splits a distant species into
    singletons.) Returns (rooted tree, files, minbr)."""
    from Bio import Phylo
    os.makedirs(outdir, exist_ok=True)
    ft = shutil.which("FastTree") or shutil.which("fasttree")
    tree = os.path.join(outdir, "fasttree.nwk")
    with open(tree, "w") as fh:
        subprocess.run([ft, "-nt", "-gtr", "-quiet", str(aln_path)], stdout=fh, stderr=subprocess.PIPE,
                       timeout=3600, check=True)
    t = Phylo.read(tree, "newick")
    if outgroup:
        t.root_with_outgroup(outgroup)
    else:
        t.root_at_midpoint()
    rooted = os.path.join(outdir, "rooted.nwk")
    Phylo.write(t, rooted, "newick")
    mb = subprocess.run(["mptp", "--minbr_auto", str(aln_path), "--tree_file", rooted, "--output_file",
                         os.path.join(outdir, "minbr")], capture_output=True, text=True, timeout=3600)
    m = re.search(r"should be set to ([\d.eE+-]+)", mb.stdout + mb.stderr)
    return rooted, [tree, rooted], (float(m.group(1)) if m else 0.0001)


def _species_blocks(txt: str, idmap: dict) -> dict:
    part, cur = {}, None
    for line in txt.splitlines():
        mm = re.match(r"Species (\d+):", line)
        if mm:
            cur = f"G{mm.group(1)}"
        elif cur and line.strip():
            part[idmap.get(line.strip(), line.strip())] = cur
    return part


def run_ptp(tree: str, minbr: float, outdir, single: bool = False, mcmc: int = 0,
            idmap: dict | None = None) -> dict:
    """mPTP (multi-rate, Kapli et al. 2017) or PTP (single rate, Zhang et al. 2013: --single) by ML;
    with mcmc > 0 steps, Bayesian support (2 independent runs from random starts, as recommended by
    the mPTP authors in place of bPTP): posterior of the number of species and, for each ML species,
    P(not split) = 1 - P(its root is a speciation node) and P(not merged) = P(its parent is one)."""
    idmap = idmap or {}
    os.makedirs(outdir, exist_ok=True)
    rate = "--single" if single else "--multi"
    out = os.path.join(outdir, "ml")
    p = subprocess.run(["mptp", "--ml", rate, "--tree_file", tree, "--minbr", f"{minbr:.10f}",
                        "--output_file", out], capture_output=True, text=True, timeout=3600)
    txt = Path(out + ".txt").read_text() if os.path.exists(out + ".txt") else ""
    if "Species 1" not in txt:
        raise RuntimeError("mPTP produced no delimitation: " + (p.stderr or p.stdout)[-400:])
    part = _species_blocks(txt, idmap)
    info = {k: v.strip() for k, v in re.findall(r"^(Null-model score|Best score[^:]*|LRT computed p-value|LRT)"
                                                 r":\s*(.+)$", txt, re.M)}
    info["minimum branch length"] = f"{minbr:g}"
    res = {"best": part, "info": info, "files": [out + ".txt"] + ([out + ".svg"] if os.path.exists(out + ".svg") else []),
           "log": txt}
    if mcmc:
        res.update(_ptp_mcmc(tree, minbr, outdir, rate, int(mcmc), part, idmap))
    return res


def _ptp_mcmc(tree, minbr, outdir, rate, steps, part, idmap) -> dict:
    from Bio import Phylo
    mc = os.path.join(outdir, "mcmc")
    p = subprocess.run(["mptp", "--mcmc", str(steps), rate, "--mcmc_sample", str(max(steps // 1000, 100)),
                        "--mcmc_burnin", str(steps // 10), "--mcmc_runs", "2", "--mcmc_startrandom",
                        "--tree_file", tree, "--minbr", f"{minbr:.10f}", "--output_file", mc],
                       capture_output=True, text=True, timeout=7200)
    comb = glob.glob(mc + ".*.combined.tree")
    if not comb:
        return {"mcmc_error": "MCMC failed: " + (p.stderr or p.stdout)[-300:]}
    # posterior of the number of species: mean over the runs' .stats files (percent of samples)
    post = {}
    stats = glob.glob(mc + ".*.stats")
    for f in stats:
        for line in Path(f).read_text().splitlines():
            mm = re.match(r"(\d+),([\d.]+)", line)
            if mm:
                post[int(mm.group(1))] = post.get(int(mm.group(1)), 0) + float(mm.group(2)) / 100 / len(stats)
    t = Phylo.read(comb[0], "newick")
    rev = {v: k for k, v in idmap.items()}
    rows = []
    for g in sorted(set(part.values()), key=lambda x: int(x[1:])):
        members = [rev.get(n, n) for n, v in part.items() if v == g]
        mrca = t.common_ancestor(members) if len(members) > 1 else next(t.find_clades(name=members[0]))
        path = t.get_path(mrca)
        parent = path[-2] if len(path) > 1 else (t.root if path else None)
        conf = lambda c: float(c.confidence) if c is not None and c.confidence is not None else np.nan
        rows.append({"species": g, "n": len(members),
                     "P(not split)": 1.0 if len(members) == 1 else 1 - conf(mrca),
                     "P(not merged)": conf(parent) if path else np.nan})
    avg = re.findall(r"ML average support based on run with seed \d+ : ([\d.]+)", p.stdout)
    return {"support": pd.DataFrame(rows),
            "posterior": pd.DataFrame(sorted(post.items()), columns=["species", "posterior"]),
            "mcmc_info": {"steps": steps, "runs": 2,
                          "ML average support": f"{np.mean([float(x) for x in avg]):.3f}" if avg else "–",
                          **dict(re.findall(r"^(Average standard deviation of support values among runs)"
                                            r":\s*(.+)$", p.stdout, re.M))},
            "mcmc_files": comb + stats + glob.glob(mc + ".*.combined.svg")}


# ------------------------------------------------- threshold clustering ---- #
def threshold_otus(dist: pd.DataFrame, thr: float) -> dict:
    """MOTUs by single linkage at a distance threshold (the jMOTU / objective-clustering idea:
    Jones, Ghoorah & Blaxter 2011; Meier et al. 2006): two sequences are in one MOTU when a chain of
    pairwise distances <= thr joins them."""
    names = list(dist.index)
    D = dist.to_numpy(dtype=float)
    out, g = {}, 0
    for i, n in enumerate(names):
        if n in out:
            continue
        g += 1
        stack = [i]
        while stack:
            x = stack.pop()
            if names[x] in out:
                continue
            out[names[x]] = f"T{g}"
            stack += [j for j in range(len(names)) if names[j] not in out and D[x, j] <= thr + 1e-12]
    return out


def threshold_curve(dist: pd.DataFrame, max_thr: float = 0.1, step: float = 0.001) -> pd.DataFrame:
    """Number of MOTUs for each threshold (a plateau marks a natural gap)."""
    thrs = np.round(np.arange(0, max_thr + step / 2, step), 6)
    return pd.DataFrame({"threshold": thrs,
                         "MOTUs": [len(set(threshold_otus(dist, t).values())) for t in thrs]})


# --------------------------------------------------------------- compare ---- #
def coassignment(parts: dict[str, dict]) -> pd.DataFrame:
    """Share of methods that put each pair of sequences in the same species."""
    names = sorted(set().union(*[set(p) for p in parts.values()])) if parts else []
    M = np.zeros((len(names), len(names)))
    for p in parts.values():
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                M[i, j] += a in p and b in p and p[a] == p[b]
    return pd.DataFrame(M / max(len(parts), 1), index=names, columns=names)


def majority_partition(parts: dict[str, dict]) -> dict:
    """Groups joined when most methods put the two sequences together (connected components)."""
    co = coassignment(parts)
    names, seen, out, g = list(co.index), set(), {}, 0
    for n in names:
        if n in seen:
            continue
        g += 1
        stack = [n]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            out[x] = f"C{g}"
            stack += [y for y in names if y not in seen and co.loc[x, y] > 0.5]
    return out


def barcode_gap(dist: pd.DataFrame, part: dict) -> pd.DataFrame:
    """Per sequence: largest distance to its own species and distance to the nearest other species
    (Meyer & Paulay 2005); gap > 0 when the nearest neighbour is farther than any conspecific."""
    rows = []
    for a in dist.index:
        same = [b for b in dist.index if b != a and part.get(b) == part.get(a)]
        other = [b for b in dist.index if part.get(b) != part.get(a)]
        mx = float(dist.loc[a, same].max()) if same else np.nan
        nn = dist.loc[a, other].astype(float).idxmin() if other else None
        mn = float(dist.loc[a, nn]) if nn else np.nan
        rows.append({"sequence": a, "species": part.get(a), "max intraspecific": mx,
                     "nearest neighbour": nn, "nearest-neighbour distance": mn,
                     "barcode gap": (mn - mx) if not (np.isnan(mn) or np.isnan(mx)) else np.nan})
    return pd.DataFrame(rows)


def _groups(part: dict) -> list[frozenset]:
    g = {}
    for n, v in part.items():
        g.setdefault(v, set()).add(n)
    return [frozenset(x) for x in g.values()]


def match_ratio(a: dict, b: dict) -> float:
    """Match ratio of two partitions (Ahrens et al. 2016, Syst Biol 65:478): 2 x groups identical in
    both / (groups in A + groups in B), over the sequences present in both."""
    common = set(a) & set(b)
    ga, gb = _groups({k: a[k] for k in common}), _groups({k: b[k] for k in common})
    return 2 * len(set(ga) & set(gb)) / (len(ga) + len(gb)) if ga and gb else np.nan


def match_matrix(parts: dict[str, dict]) -> pd.DataFrame:
    ks = list(parts)
    return pd.DataFrame([[match_ratio(parts[i], parts[j]) for j in ks] for i in ks], index=ks, columns=ks)


def to_spart(parts: dict[str, dict], project: str = "MitoSuite_delimitation", scores: dict | None = None) -> str:
    """All partitions in one SPART file (Miralles et al. 2022, Mol Ecol Resour 22:430), readable by
    SPART Explorer and LIMES. Names keep only [A-Za-z0-9_] as the format requires."""
    import datetime
    ks = list(parts)
    names = sorted(set().union(*[set(p) for p in parts.values()]))
    safe = {n: re.sub(r"[^A-Za-z0-9_]", "_", n) for n in names}
    num = {}
    for k in ks:                                   # subsets numbered 1..n in order of first appearance
        m = {}
        for n in names:
            if n in parts[k] and parts[k][n] not in m:
                m[parts[k][n]] = len(m) + 1
        num[k] = m
    pname = lambda k: re.sub(r"[^A-Za-z0-9_]", "_", k)
    lines = ["begin spart;", f"Project_name = {project};",
             f"Date = {datetime.datetime.now().replace(microsecond=0).isoformat()};",
             f"N_spartitions = {len(ks)} : " + " / ".join(pname(k) for k in ks) + ";",
             "N_individuals = " + " / ".join(str(len(parts[k])) for k in ks) + ";",
             "N_subsets = " + " / ".join(str(len(num[k])) for k in ks) + ";",
             "[Generated by MitoSuite Species Delimitation]"]
    if scores:
        lines.append("[Spartition scores: " + " / ".join(f"{k}={scores[k]}" for k in ks if k in scores) + "]")
    lines.append("Individual_assignment = ")
    rows = [f"{safe[n]} : " + " / ".join(str(num[k].get(parts[k].get(n), "?")) for k in ks) for n in names]
    lines += [r for r in rows[:-1]] + [rows[-1] + ";", "end;"]
    return "\n".join(lines) + "\n"


def match_labels(part: dict, labels: dict) -> float:
    """Share of a-priori species (labels) recovered exactly as one group (match ratio)."""
    lab = {}
    for n, l in labels.items():
        lab.setdefault(l, set()).add(n)
    grp = {}
    for n, g in part.items():
        grp.setdefault(g, set()).add(n)
    groups = [set(v) for v in grp.values()]
    return sum(any(s == g for g in groups) for s in lab.values()) / len(lab) if lab else np.nan


def run_all(seqs: dict, methods=("ASAP", "ABGD", "mPTP"), dist_model: int = 0, abgd_args: dict | None = None,
            outgroup: str | None = None, workdir: str | None = None, progress=None, mcmc: int = 0,
            threshold: float = 0.02) -> dict:
    """seqs: {name: sequence} (aligned or not). methods: ASAP, ABGD, mPTP, PTP, Threshold.
    Returns partitions, tables, distances and files."""
    work = workdir or tempfile.mkdtemp(prefix="delimit_")
    os.makedirs(work, exist_ok=True)
    if progress:
        progress(0.05, "Aligning (MAFFT)" if not is_aligned(seqs) else "Alignment given")
    aln = align(seqs)
    idmap = safe_ids(list(aln))
    rev = {v: k for k, v in idmap.items()}
    aln_path = os.path.join(work, "alignment.fasta")
    write_fasta(aln_path, {s: aln[n] for s, n in idmap.items()})
    res = {"alignment": aln, "parts": {}, "errors": {}, "work": work, "idmap": idmap}
    # the same distance as ASAP/ABGD, for the barcode gap and the threshold OTUs
    res["dist"] = distance_matrix(aln, dist_model)
    res["dist_model"] = next((k for k, v in DIST.items() if v == dist_model), "K2P (Kimura 2-parameter)")
    tree = None
    steps = list(methods)
    for i, m in enumerate(steps):
        if progress:
            progress(0.1 + 0.85 * i / max(len(steps), 1), f"Running {m}" + (" (MCMC)" if mcmc and "PTP" in m else ""))
        try:
            if m == "ASAP":
                res[m] = run_asap(aln_path, os.path.join(work, "asap"), dist_model, idmap)
            elif m == "ABGD":
                res[m] = run_abgd(aln_path, os.path.join(work, "abgd"), dist_model, idmap=idmap, **(abgd_args or {}))
            elif m in ("mPTP", "PTP"):
                if tree is None:
                    tree = build_tree(aln_path, os.path.join(work, "tree"), rev.get(outgroup) if outgroup else None)
                res[m] = run_ptp(tree[0], tree[2], os.path.join(work, m.lower()), single=m == "PTP", mcmc=mcmc,
                                 idmap=idmap)
                res[m]["files"] = tree[1] + res[m]["files"] + res[m].get("mcmc_files", [])
            elif m == "Threshold":
                res[m] = {"best": threshold_otus(res["dist"], threshold), "threshold": threshold,
                          "curve": threshold_curve(res["dist"], max(0.1, threshold * 2)), "files": []}
            res["parts"][m] = res[m]["best"]
        except Exception as e:                                   # one method failing does not stop the others
            res["errors"][m] = str(e)
    try:                                                         # the tree of the summary figure
        if tree is None:
            tree = build_tree(aln_path, os.path.join(work, "tree"), rev.get(outgroup) if outgroup else None)
        res["tree"] = tree[0]
        for m in ("mPTP", "PTP"):                                # MCMC tree: same topology, with support
            comb = glob.glob(os.path.join(work, m.lower(), "mcmc.*.combined.tree"))
            if comb:
                res["tree_support"] = comb[0]
                break
    except Exception as e:
        res["errors"]["tree"] = str(e)
    return res
