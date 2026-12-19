"""PCR-RFLP marker design from aligned mitochondrial sequences grouped by species (or any group).

Enzymes, recognition sites and cut positions come from REBASE through Biopython (Bio.Restriction):
both strands are searched, so non-palindromic and Type IIS enzymes (which cut outside the site) are
handled. Isoschizomers (same site and same cut) are collapsed into one prototype.

Pipeline
1. align (MAFFT) when the sequences are not already aligned;
2. recognition sites of every enzyme in every sequence, mapped to alignment columns; a site is a
   *diagnostic locus* when it is fixed (present in all sequences) in some groups and absent from all
   sequences of the others; groups with intra-group variation at the site are not used;
3. for each locus, primers in conserved flanks (gap-free in all sequences, at most N degenerate
   bases in the IUPAC consensus, Tm and GC in range) and an amplicon in the size range;
4. digestion of the amplicon of every sequence (linear, cut positions from REBASE) with one enzyme
   or two (double digest); a group's pattern must be the same in all its sequences; two patterns are
   told apart only when the gel can resolve them (fragment-size tolerance, minimum visible size);
5. presence/absence matrix of the diagnostic loci and a dendrogram of the groups.
"""
from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Restriction
from Bio import SeqIO
from Bio.Seq import Seq

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "[AG]", "Y": "[CT]", "S": "[CG]", "W": "[AT]",
         "K": "[GT]", "M": "[AC]", "B": "[CGT]", "D": "[AGT]", "H": "[ACT]", "V": "[ACG]", "N": "[ACGT]"}
BASES_OF = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT", "K": "GT",
            "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
CODE_OF = {frozenset(v): k for k, v in BASES_OF.items()}
GC_WEIGHT = {b: sum(x in "GC" for x in v) / len(v) for b, v in BASES_OF.items()}


# ---------------------------------------------------------------- sequences / groups
def group_name(header: str, mode: str = "genbank", delimiter: str = "_", field_index: int = 0) -> str:
    """Group (species) of a FASTA header.
    genbank: 'NC_012920.1 Homo sapiens mitochondrion' -> 'Homo sapiens' (genus + species);
    first:   first word;  field: the field_index-th field of the id split by `delimiter`."""
    h = header.lstrip(">").strip()
    parts = h.split()
    if not parts:
        return "Unknown"
    if mode == "genbank":
        words = parts[1:] if (len(parts) >= 3 and (re.search(r"\d", parts[0]) or "." in parts[0])) else parts
        return " ".join(words[:2]) if len(words) >= 2 else words[0]
    if mode == "field":
        f = parts[0].split(delimiter) if delimiter else [parts[0]]
        return f[field_index].strip() if 0 <= field_index < len(f) and f[field_index].strip() else parts[0]
    return parts[0]


def mafft_align(records) -> list:
    """MAFFT --auto alignment (direction adjusted; --threadit 0: same input, same alignment). Raises RuntimeError when MAFFT fails."""
    exe = shutil.which("mafft")
    if not exe:
        raise RuntimeError("MAFFT is not installed.")
    with tempfile.TemporaryDirectory() as tmp:
        inp = Path(tmp) / "in.fasta"
        with open(inp, "w") as fh:
            for i, r in enumerate(records):
                fh.write(f">s{i}\n{str(r.seq).replace('-', '')}\n")
        res = subprocess.run([exe, "--auto", "--adjustdirection", "--quiet", "--thread", "-1",
                              "--threadit", "0", str(inp)],
                             capture_output=True, text=True, timeout=3600)
        if res.returncode != 0:
            raise RuntimeError(f"MAFFT failed: {res.stderr[-500:]}")
    out = {r.id.replace("_R_", ""): str(r.seq).upper() for r in SeqIO.parse(_io(res.stdout), "fasta")}
    return [out[f"s{i}"] for i in range(len(records))]


def _io(text):
    import io
    return io.StringIO(text)


# ---------------------------------------------------------------- enzymes
@dataclass
class Enzyme:
    name: str
    site: str
    enzyme: object                       # Bio.Restriction type
    isoschizomers: list = field(default_factory=list)
    regex: re.Pattern = None             # matches the site on both strands (lookahead, overlapping)
    maybe: re.Pattern = None             # the same, accepting N / IUPAC codes that could be the site

    @property
    def size(self) -> int:
        return len(self.site)

    def label(self) -> str:
        return self.name + (f" (= {', '.join(self.isoschizomers[:4])}{'…' if len(self.isoschizomers) > 4 else ''})"
                            if self.isoschizomers else "")


# any character that could stand for one of the bases of an IUPAC code ("?" = N)
_COULD_BE = {b: "[" + "".join(c for c, v in BASES_OF.items() if set(v) & set(bases)) + "?]"
             for b, bases in BASES_OF.items()}


def _site_regex(site: str, classes: dict = IUPAC) -> re.Pattern:
    fwd = "".join(classes[b] for b in site)
    rc = str(Seq(site).reverse_complement())
    rev = "".join(classes[b] for b in rc)
    return re.compile(f"(?=({fwd}))" if rc == site else f"(?=({fwd}|{rev}))")


def enzyme_set(commercial_only: bool = True, min_site: int = 4, max_site: int = 8,
               exclude_degenerate_sites: bool = False) -> list[Enzyme]:
    """One prototype per (site, cut) from REBASE: the alphabetically first name; isoschizomers listed."""
    batch = Restriction.CommOnly if commercial_only else Restriction.AllEnzymes
    groups: dict[tuple, list] = {}
    for e in batch:
        site = str(e.site).upper()
        if e.is_unknown() or not (min_site <= len(site) <= max_site) or set(site) - set(IUPAC):
            continue
        if exclude_degenerate_sites and set(site) - set("ACGT"):
            continue
        groups.setdefault((site, e.fst5, e.fst3, getattr(e, "scd5", None), getattr(e, "scd3", None)), []).append(e)
    out = []
    for (site, *_), es in groups.items():
        es = sorted(es, key=lambda x: str(x))
        out.append(Enzyme(str(es[0]), site, es[0], [str(x) for x in es[1:]], _site_regex(site),
                          _site_regex(site, _COULD_BE)))
    return sorted(out, key=lambda x: x.name)


def undetermined_sites(enz: Enzyme, seq: str) -> list[int]:
    """Starts (0-based, gap-free sequence) where missing or ambiguous bases leave open whether the
    recognition site is there."""
    if not re.search(r"[^ACGT]", seq):
        return []
    sure = {m.start() for m in enz.regex.finditer(seq)}
    return [m.start() for m in enz.maybe.finditer(seq) if m.start() not in sure]


def cut_positions(enz: Enzyme | list, seq: str) -> list[int]:
    """Cut coordinates (0-based: a cut at k splits seq[:k] | seq[k:]) of a linear, gap-free sequence."""
    enzs = enz if isinstance(enz, (list, tuple)) else [enz]
    s = Seq(seq.replace("-", "").upper())
    L = len(s)
    cuts = set()
    for e in enzs:
        for p in e.enzyme.search(s, linear=True):      # 1-based first base after the cut
            k = p - 1
            if 0 < k < L:
                cuts.add(k)
    return sorted(cuts)


def fragments(enz, seq: str) -> list[int]:
    """Fragment sizes (largest first) of a linear sequence digested by one or more enzymes."""
    L = len(seq.replace("-", ""))
    edges = [0] + cut_positions(enz, seq) + [L]
    return sorted((b - a for a, b in zip(edges, edges[1:]) if b > a), reverse=True)


# ---------------------------------------------------------------- gel resolution
@dataclass
class Gel:
    min_visible: int = 50       # fragments shorter than this are not seen
    tol_bp: int = 10            # two fragments are resolved when they differ by more than
    tol_pct: float = 5.0        # max(tol_bp, tol_pct % of the larger)

    def visible(self, frags):
        return sorted((f for f in frags if f >= self.min_visible), reverse=True)

    def same(self, a, b) -> bool:
        va, vb = self.visible(a), self.visible(b)
        if len(va) != len(vb):
            return False
        return all(abs(x - y) <= max(self.tol_bp, self.tol_pct / 100.0 * max(x, y)) for x, y in zip(va, vb))


def pattern_classes(patterns: dict[str, list[int]], gel: Gel) -> list[list[str]]:
    """Groups whose patterns cannot be told apart on the gel (transitive closure of `gel.same`)."""
    names = list(patterns)
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in itertools.combinations(names, 2):
        if gel.same(patterns[a], patterns[b]):
            parent[find(a)] = find(b)
    cls: dict[str, list[str]] = {}
    for n in names:
        cls.setdefault(find(n), []).append(n)
    return sorted(cls.values(), key=lambda c: (-len(c), c[0]))


def fmt_pattern(frags) -> str:
    return " + ".join(f"{f}" for f in frags) + " bp" if frags else "—"


# ---------------------------------------------------------------- primers
def calc_gc(seq: str) -> float:
    s = seq.replace("-", "").upper()
    return round(100.0 * sum(GC_WEIGHT.get(b, 0.5) for b in s) / len(s), 1) if s else 0.0


def calc_tm(seq: str) -> float:
    """Wallace rule below 14 nt, otherwise the basic GC formula 64.9 + 41 (GC − 16.4) / N
    (degenerate bases count by their GC fraction)."""
    s = seq.replace("-", "").upper()
    if not s:
        return 0.0
    gc = sum(GC_WEIGHT.get(b, 0.5) for b in s)
    if len(s) < 14:
        return round(2 * (len(s) - gc) + 4 * gc, 1)
    return round(64.9 + 41 * (gc - 16.4) / len(s), 1)


@dataclass
class PrimerRules:
    min_len: int = 18
    max_len: int = 24
    max_degenerate: int = 2
    min_tm: float = 52.0
    max_tm: float = 65.0
    min_gc: float = 40.0
    max_gc: float = 60.0
    min_amp: int = 150
    max_amp: int = 800
    margin: int = 10            # bp between a primer and the diagnostic site


# ---------------------------------------------------------------- data set
@dataclass
class Dataset:
    ids: list[str]
    groups: list[str]          # group of each sequence
    aligned: list[str]         # upper-case aligned sequences
    length: int = 0
    group_names: list[str] = field(default_factory=list)
    members: dict = field(default_factory=dict)          # group -> sequence indices
    consensus: list[str] = field(default_factory=list)   # all-sequence IUPAC consensus (N where gaps)
    gapless: np.ndarray = None
    gap_prefix: np.ndarray = None
    deg_prefix: np.ndarray = None
    col_maps: list = field(default_factory=list)         # per sequence: ungapped index -> column

    @classmethod
    def build(cls, ids, groups, aligned):
        aligned = [a.upper().replace("U", "T") for a in aligned]
        L = len(aligned[0])
        if any(len(a) != L for a in aligned):
            raise ValueError("Sequences must be aligned (same length).")
        d = cls(list(ids), list(groups), aligned, L)
        d.group_names = list(dict.fromkeys(groups))
        d.members = {g: [i for i, x in enumerate(groups) if x == g] for g in d.group_names}
        arr = np.array([list(a) for a in aligned])
        d.gapless = ~np.any(arr == "-", axis=0)
        cons = []
        for c in range(L):
            col = set(arr[:, c])
            if "-" in col:
                cons.append("N")
                continue
            bases = set()
            for b in col:
                bases |= set(BASES_OF.get(b, "ACGT"))
            cons.append(CODE_OF.get(frozenset(bases), "N"))
        d.consensus = cons
        d.col_maps = [np.array([c for c, ch in enumerate(a) if ch != "-"], dtype=int) for a in aligned]
        d.gap_prefix = np.concatenate([[0], np.cumsum(~d.gapless)])
        d.deg_prefix = np.concatenate([[0], np.cumsum([b not in "ACGT" for b in cons])])
        return d

    def window_ok(self, a: int, b: int, max_degenerate: int) -> bool:
        """Columns [a, b) are gap-free in every sequence and have ≤ max_degenerate IUPAC codes."""
        return (self.gap_prefix[b] - self.gap_prefix[a] == 0
                and self.deg_prefix[b] - self.deg_prefix[a] <= max_degenerate)

    def ungapped(self, i: int, a: int = 0, b: int | None = None) -> str:
        return self.aligned[i][a:b].replace("-", "")


# ---------------------------------------------------------------- loci
@dataclass
class Locus:
    enzyme: Enzyme
    start: int                 # alignment column of the first base of the site
    end: int                   # alignment column after the last base
    presence: dict             # group -> 0/1

    @property
    def id(self) -> str:
        return f"{self.enzyme.name}@{self.start + 1}"


def site_loci(d: Dataset, enzymes: list[Enzyme]) -> tuple[list[Locus], int]:
    """Diagnostic recognition-site loci (fixed within groups, different between groups) and the
    number of polymorphic sites discarded because they vary inside a group. A sequence with N / IUPAC
    codes that could be the site, or that does not reach it (partial sequence), says nothing about it:
    the group is judged by its other members, and a site unknown in a whole group is not diagnostic."""
    loci, n_intra = [], 0
    G = len(d.group_names)
    ungapped = [a.replace("-", "") for a in d.aligned]
    for enz in enzymes:
        starts: dict[int, set] = {}            # column -> sequences with the site starting there
        ends: dict[int, int] = {}
        unsure: dict[int, set] = {}            # column -> sequences where the site cannot be read
        for i, s in enumerate(ungapped):
            cm = d.col_maps[i]
            for p in undetermined_sites(enz, s):
                unsure.setdefault(int(cm[p]), set()).add(i)
            for m in enz.regex.finditer(s):
                p = m.start()
                c0, c1 = int(cm[p]), int(cm[p + enz.size - 1]) + 1
                starts.setdefault(c0, set()).add(i)
                ends[c0] = max(ends.get(c0, 0), c1)
        for c0, seqs in starts.items():
            pres, ok = {}, True
            blind = unsure.get(c0, set()) | {i for i, cm in enumerate(d.col_maps)
                                             if i not in seqs and (not len(cm) or cm[0] > c0 or cm[-1] < ends[c0] - 1)}
            known = {g: [i for i in idx if i not in blind] for g, idx in d.members.items()}
            if not all(known.values()):
                continue
            for g, idx in known.items():
                k = sum(1 for i in idx if i in seqs)
                if k == len(idx):
                    pres[g] = 1
                elif k == 0:
                    pres[g] = 0
                else:
                    ok = False
                    break
            if not ok:
                n_intra += 1
                continue
            if 0 < sum(pres.values()) < G:
                loci.append(Locus(enz, c0, ends[c0], pres))
    loci.sort(key=lambda l: (l.start, l.enzyme.name))
    return loci, n_intra


def binary_matrix(d: Dataset, loci: list[Locus]) -> pd.DataFrame:
    return pd.DataFrame({l.id: [l.presence[g] for g in d.group_names] for l in loci},
                        index=d.group_names, dtype=int)


def diagnostic_snps(d: Dataset, loci: list[Locus]) -> pd.DataFrame:
    """Columns where at least two groups are fixed for different bases; enzymes whose diagnostic
    site covers the column."""
    rows = []
    by_col: dict[int, set] = {}
    for l in loci:
        for c in range(l.start, l.end):
            by_col.setdefault(c, set()).add(l.enzyme.name)
    arr = [np.array(list(a)) for a in d.aligned]
    for c in range(d.length):
        fixed, row = {}, {}
        for g, idx in d.members.items():
            bases = {arr[i][c] for i in idx}
            row[g] = "/".join(sorted(bases)) if len(bases) > 1 else next(iter(bases))
            if len(bases) == 1 and next(iter(bases)) in "ACGT":
                fixed[g] = next(iter(bases))
        if len(set(fixed.values())) < 2:
            continue
        enz = sorted(by_col.get(c, ()))
        rows.append({"Alignment position": c + 1, "Groups with a fixed base": len(fixed),
                     "Enzymes (diagnostic site here)": ", ".join(enz), **{f"[{g}]": row[g] for g in d.group_names}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- assays
def _primer_ok(seq: str, r: PrimerRules) -> tuple[bool, float, float, int]:
    deg = sum(1 for b in seq if b not in "ACGT")
    if deg > r.max_degenerate:
        return False, 0, 0, deg
    tm, gc = calc_tm(seq), calc_gc(seq)
    return (r.min_tm <= tm <= r.max_tm and r.min_gc <= gc <= r.max_gc), tm, gc, deg


def design_primers(d: Dataset, start: int, end: int, r: PrimerRules):
    """Forward primer ending ≥ margin before `start`, reverse primer starting ≥ margin after `end`,
    both in columns without gaps in any sequence; the closest valid pair whose amplicon (alignment
    columns) is within the size range. Returns dict or None."""
    cons = d.consensus
    fwd = None
    for f_end in range(start - r.margin, max(r.min_len, start - r.max_amp) - 1, -1):
        for ln in range(r.min_len, r.max_len + 1):
            f_start = f_end - ln
            if f_start < 0:
                break
            if not d.window_ok(f_start, f_end, r.max_degenerate):
                continue
            s = "".join(cons[f_start:f_end])
            ok, tm, gc, deg = _primer_ok(s, r)
            if ok:
                fwd = (f_start, f_end, s, tm, gc, deg)
                break
        if fwd:
            break
    if not fwd:
        return None
    for r_start in range(end + r.margin, min(d.length, fwd[0] + r.max_amp)):
        if r_start + r.min_len > d.length:
            break
        for ln in range(r.min_len, r.max_len + 1):
            r_end = r_start + ln
            if r_end > d.length or r_end - fwd[0] > r.max_amp:
                break
            if r_end - fwd[0] < r.min_amp or not d.window_ok(r_start, r_end, r.max_degenerate):
                continue
            s = str(Seq("".join(cons[r_start:r_end])).reverse_complement())
            ok, tm, gc, deg = _primer_ok(s, r)
            if ok:
                return {"fwd": fwd, "rev": (r_start, r_end, s, tm, gc, deg)}
    return None


def _frags_from_cuts(cuts, L) -> list[int]:
    edges = [0] + sorted(cuts) + [L]
    return sorted((y - x for x, y in zip(edges, edges[1:]) if y > x), reverse=True)


def group_patterns(d: Dataset, enzs, a: int, b: int, gel: Gel, _cache: dict | None = None):
    """{group: fragments} for the amplicon columns [a, b), or None when a group is not uniform or none of
    its sequences can be read (missing bases where a site could be)."""
    cache = {} if _cache is None else _cache
    pats = {}
    for g, idx in d.members.items():
        first = None
        for i in idx:
            amp = d.ungapped(i, a, b)
            if any(undetermined_sites(e, amp) for e in enzs):
                continue
            cuts = set()
            for e in enzs:
                key = (e.name, i, a, b)
                if key not in cache:
                    cache[key] = set(cut_positions(e, amp))
                cuts |= cache[key]
            fr = _frags_from_cuts(cuts, len(amp))
            if first is None:
                first = fr
            elif not gel.same(first, fr):
                return None
        if first is None:
            return None
        pats[g] = first
    return pats


def design_assays(d: Dataset, loci: list[Locus], rules: PrimerRules, gel: Gel, double_digest: bool = False,
                  require_all: bool = False, max_results: int = 300, progress=None) -> pd.DataFrame:
    """PCR-RFLP assays: one amplicon per diagnostic locus (identical amplicons merged), digested by
    each enzyme with a diagnostic site inside it. With `double_digest`, pairs of those enzymes are
    tried only in amplicons where no single enzyme separates every group, and kept only when the
    pair separates more groups than either enzyme alone. Best `max_results` assays: most groups
    resolved, single digests first, fewest degenerate primer bases, shortest amplicon."""
    G = len(d.group_names)
    amplicons: dict[tuple, dict] = {}
    for k, l in enumerate(loci):
        if progress and k % 25 == 0:
            progress(0.6 * k / max(1, len(loci)), f"Primers: locus {k + 1}/{len(loci)}")
        pr = design_primers(d, l.start, l.end, rules)
        if pr:
            amplicons.setdefault((pr["fwd"][0], pr["rev"][1]), {"primers": pr})
    rows = []
    for n_amp, ((a, b), amp) in enumerate(amplicons.items()):
        if progress and n_amp % 10 == 0:
            progress(0.6 + 0.4 * n_amp / max(1, len(amplicons)), f"Digests: amplicon {n_amp + 1}/{len(amplicons)}")
        pr = amp["primers"]
        enz_in = list({l.enzyme.name: l.enzyme for l in loci if a <= l.start and l.end <= b}.values())
        cache: dict = {}
        single = {}
        for e in enz_in:
            pats = group_patterns(d, [e], a, b, gel, cache)
            if pats is not None:
                single[e.name] = (len(pattern_classes(pats, gel)), pats)
        units = [((e,), single[e.name]) for e in enz_in if e.name in single]
        if double_digest and max((v[0] for v in single.values()), default=0) < G:
            for e1, e2 in itertools.combinations(enz_in, 2):
                pats = group_patterns(d, [e1, e2], a, b, gel, cache)
                if pats is None:
                    continue
                n = len(pattern_classes(pats, gel))
                if n > max(single.get(e1.name, (0,))[0], single.get(e2.name, (0,))[0]):
                    units.append(((e1, e2), (n, pats)))
        sizes = sorted({len(d.ungapped(i, a, b)) for i in range(len(d.ids))})
        for u, (n, pats) in units:
            if n < 2 or (require_all and n < G):
                continue
            classes = pattern_classes(pats, gel)
            row = {
                "Enzyme(s)": " + ".join(e.name for e in u),
                "Site(s)": " | ".join(e.enzyme.elucidate() for e in u),
                "Isoschizomers": "; ".join(", ".join(e.isoschizomers) for e in u if e.isoschizomers),
                "Groups resolved": f"{n}/{G}",
                "_n": n, "_ne": len(u), "_deg": pr["fwd"][5] + pr["rev"][5], "_len": sizes[-1],
                "Forward primer (5'→3')": pr["fwd"][2], "Fwd Tm (°C)": pr["fwd"][3], "Fwd GC (%)": pr["fwd"][4],
                "Fwd degenerate": pr["fwd"][5],
                "Reverse primer (5'→3')": pr["rev"][2], "Rev Tm (°C)": pr["rev"][3], "Rev GC (%)": pr["rev"][4],
                "Rev degenerate": pr["rev"][5],
                "Amplicon (alignment columns)": f"{a + 1}–{b}",
                "Amplicon size (bp)": f"{sizes[0]}" if len(sizes) == 1 else f"{sizes[0]}–{sizes[-1]}",
                "Undistinguished groups": "; ".join(" = ".join(c) for c in classes if len(c) > 1),
            }
            for g in d.group_names:
                row[f"Fragments [{g}]"] = fmt_pattern(pats[g])
            rows.append(row)
    if progress:
        progress(1.0, "Done")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["_n", "_ne", "_deg", "_len"], ascending=[False, True, True, True]).head(max_results)
    return df.drop(columns=["_n", "_ne", "_deg", "_len"]).reset_index(drop=True)


def parse_fragments(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", text.replace(" bp", ""))]


# ---------------------------------------------------------------- clustering
DISTANCES = {"jaccard": "Jaccard", "dice": "Dice", "hamming": "Simple mismatch (Hamming)",
             "euclidean": "Euclidean"}
METHODS = {"average": "UPGMA", "complete": "Complete linkage", "single": "Single linkage",
           "ward": "Ward (Euclidean only)"}


def cluster(binary: pd.DataFrame, metric: str = "jaccard", method: str = "average"):
    """SciPy linkage of the groups (rows). Ward needs Euclidean distances."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist, squareform
    if method == "ward" and metric != "euclidean":
        raise ValueError("Ward clustering needs Euclidean distances.")
    X = binary.values.astype(bool) if metric in ("jaccard", "dice") else binary.values.astype(float)
    dist = pdist(X, metric=metric)
    dist = np.nan_to_num(dist, nan=0.0)        # two all-zero rows: identical
    Z = linkage(dist, method=method)
    return Z, pd.DataFrame(squareform(dist), index=binary.index, columns=binary.index)


def to_newick(Z, labels) -> str:
    """Rooted ultrametric Newick tree from a linkage matrix (node height = half the merge
    distance, so the path between two leaves equals their clustering distance)."""
    from scipy.cluster.hierarchy import to_tree

    def lab(x):
        return re.sub(r"[\s:;,()\[\]']", "_", str(x))

    def rec(node, parent_h):
        h = node.dist / 2.0
        br = f":{max(0.0, parent_h - h):.6f}"
        if node.is_leaf():
            return lab(labels[node.id]) + br
        return f"({rec(node.get_left(), h)},{rec(node.get_right(), h)})" + br

    root = to_tree(Z, False)
    h = root.dist / 2.0
    if root.is_leaf():
        return lab(labels[root.id]) + ";"
    return f"({rec(root.get_left(), h)},{rec(root.get_right(), h)});"


def gbk_organism(record) -> str:
    """Organism name from the GenBank `source` feature's /organism qualifier,
    falling back to the header ORGANISM annotation. Underscores are replaced with spaces."""
    for f in getattr(record, "features", ()):
        if f.type == "source":
            vals = f.qualifiers.get("organism")
            if vals:
                val = vals[0] if isinstance(vals, (list, tuple)) else vals
                org = " ".join(str(val).replace("_", " ").split()).strip()
                if org and org not in (".", "-"):
                    return org
    org = " ".join(str(record.annotations.get("organism") or "").replace("_", " ").split()).strip()
    if org and org not in (".", "-"):
        return org
    return ""


def records_from_genbank(records, region: str):
    """(id, organism, sequence) of a gene/region of each GenBank record ('Whole sequence' = all)."""
    from common.genes import feature_name
    out = []
    for r in records:
        org = gbk_organism(r) or r.id.strip()
        if region == "Whole sequence":
            out.append((r.id, org, str(r.seq).upper()))
            continue
        for f in r.features:
            if f.type in ("CDS", "rRNA", "tRNA", "D-loop", "misc_feature", "gene") and feature_name(f) == region:
                out.append((r.id, org, str(f.extract(r.seq)).upper()))
                break
    return out


# ---------------------------------------------------------------- enzyme survey
def site_counts(d: Dataset, enz: Enzyme) -> list[int]:
    """Recognition sites (both strands, overlapping allowed) in each gap-free sequence."""
    return [sum(1 for _ in enz.regex.finditer(a.replace("-", ""))) for a in d.aligned]


def _range(v: list[int]) -> str:
    return str(v[0]) if min(v) == max(v) else f"{min(v)}–{max(v)}"


def enzyme_survey(d: Dataset, enzymes: list[Enzyme], loci: list[Locus] | None = None) -> pd.DataFrame:
    """Every enzyme against every sequence: number of recognition sites per group (a range when the
    sequences of a group differ), groups with at least one site in all their sequences, and the
    diagnostic sites (fixed within groups, different between groups)."""
    diag: dict[str, int] = {}
    for l in loci or []:
        diag[l.enzyme.name] = diag.get(l.enzyme.name, 0) + 1
    G = len(d.group_names)
    rows = []
    for e in enzymes:
        counts = site_counts(d, e)
        per_group = {g: [counts[i] for i in idx] for g, idx in d.members.items()}
        cut_all = sum(1 for v in per_group.values() if min(v) > 0)
        cut_any = sum(1 for v in per_group.values() if max(v) > 0)
        if max(counts) == 0:
            status = "No site"
        elif cut_all == G:
            status = "Sites in every group"
        else:
            status = "Sites in some groups"
        row = {"Enzyme": e.name, "Site": e.enzyme.elucidate(), "Site length": e.size,
               "Isoschizomers": ", ".join(e.isoschizomers), "Status": status,
               "Groups with sites": f"{cut_any}/{G}", "Total sites (all sequences)": int(sum(counts)),
               "Diagnostic sites": diag.get(e.name, 0),
               "Intra-group variation": "yes" if any(min(v) != max(v) for v in per_group.values()) else ""}
        for g in d.group_names:
            row[f"Sites [{g}]"] = _range(per_group[g])
        rows.append(row)
    df = pd.DataFrame(rows)
    order = {"Sites in some groups": 0, "Sites in every group": 1, "No site": 2}
    return (df.assign(_o=df["Status"].map(order))
              .sort_values(["_o", "Diagnostic sites", "Enzyme"], ascending=[True, False, True])
              .drop(columns="_o").reset_index(drop=True))


def digest_sequence(enz: Enzyme, seq: str, circular: bool = False) -> tuple[list[int], list[int]]:
    """(1-based positions of the first base after each cut, fragment sizes largest first) of a whole
    gap-free sequence; circular molecules give one fragment per cut (the last wraps the origin)."""
    s = seq.replace("-", "").upper()
    L = len(s)
    pos = sorted(set(enz.enzyme.search(Seq(s), linear=not circular)))
    if circular:
        if not pos:
            return [], [L]
        frags = [b - a for a, b in zip(pos, pos[1:])] + [L - pos[-1] + pos[0]]
        return pos, sorted(frags, reverse=True)
    cuts = [p - 1 for p in pos if 0 < p - 1 < L]
    edges = [0] + cuts + [L]
    return pos, sorted((b - a for a, b in zip(edges, edges[1:]) if b > a), reverse=True)


def analyse(seqs: list, groups: list, commercial: bool = True, site_min: int = 4, site_max: int = 8,
            no_degenerate_site: bool = False, rules: PrimerRules | None = None, gel: Gel | None = None,
            double: bool = True, require_all: bool = False, max_results: int = 300, progress=None) -> dict:
    """The whole marker search. seqs: [(id, description, sequence)] aligned or not; groups: one per sequence."""
    from Bio.Seq import Seq
    from Bio.SeqRecord import SeqRecord
    step = progress or (lambda p, t: None)
    rules, gel = rules or PrimerRules(), gel or Gel()
    step(0.0, "Aligning…")
    # an alignment = equal lengths AND gaps; same-size fragments with an indel need MAFFT
    if len({len(s[2]) for s in seqs}) == 1 and any("-" in s[2] for s in seqs):
        aligned, how = [s[2] for s in seqs], "input (already aligned)"
    else:
        aligned = mafft_align([SeqRecord(Seq(s[2].replace("-", "")), id=s[0]) for s in seqs])
        how = "MAFFT --auto"
    d = Dataset.build([s[0] for s in seqs], groups, aligned)
    step(0.1, "Restriction sites…")
    enz = enzyme_set(commercial, site_min, site_max, no_degenerate_site)
    loci, n_intra = site_loci(d, enz)
    assays = design_assays(d, loci, rules, gel, double, require_all, int(max_results),
                           progress=lambda p, t: step(0.15 + 0.8 * p, t))
    step(0.97, "Survey…")
    return dict(d=d, enz=enz, loci=loci, n_intra=n_intra, assays=assays, how=how, gel=gel,
                snps=diagnostic_snps(d, loci), survey=enzyme_survey(d, enz, loci))
