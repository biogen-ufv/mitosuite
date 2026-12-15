"""Human mtDNA haplogroup classification with HaploGrep 3 (Schönherr et al. 2023, NAR 51:W263) on
PhyloTree Build 17 (van Oven 2015), rCRS coordinates.

A haplogroup is assigned from the whole path of the tree (every mutation from the root to the node),
weighted by mutation stability (Kulczynski measure): expected mutations that are absent lower the
quality, so one shared variant is never enough. Installed by scripts/haplogrep/get_haplogrep3.sh.
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HAPLOGREP_DIR = Path(os.environ.get("HAPLOGREP_DIR", ROOT / "data" / "haplogrep3"))
TREE = "phylotree-rcrs@17.3"
RCRS_LEN = 16569
# quality bands commonly used with HaploGrep (Weissensteiner et al. 2016)
HIGH_QUALITY, MIN_QUALITY = 0.90, 0.80

_SUB = re.compile(r"^m\.(\d+)([ACGTN])>([ACGTRYKMSWBDHVN])$", re.I)
_DEL = re.compile(r"^m\.(\d+)(?:_(\d+))?del[ACGTN]*$", re.I)
_INS = re.compile(r"^m\.(\d+)(?:_(\d+))?ins([ACGTN]+)$", re.I)
_HSD = re.compile(r"^\d+(?:\.\d+[ACGTN]+|[ACGTRYKMSWBDHVN]|d)$", re.I)


def available() -> bool:
    name, ver = TREE.split("@")
    return ((HAPLOGREP_DIR / "haplogrep3.jar").is_file()
            and (HAPLOGREP_DIR / "trees" / name / ver / "tree.xml").is_file())


def to_haplogrep(mutation: str) -> list[str]:
    """MITOMAP / HGVS notation (rCRS) -> HaploGrep polymorphisms: m.3243A>G -> 3243G;
    m.8281_8289del -> 8281d ... 8289d; m.302_303insC -> 302.1C. Already-HaploGrep strings
    (263G, 315.1C, 523d) pass through. [] for anything else (it is reported, not guessed)."""
    m = str(mutation).strip()
    if _HSD.match(m):
        return [m.upper().replace("D", "d") if m[-1] in "dD" else m.upper()]
    if (x := _SUB.match(m)):
        alt = x.group(3).upper()
        return [] if alt == "N" else [f"{int(x.group(1))}{alt}"]
    if (x := _DEL.match(m)):
        a = int(x.group(1))
        b = int(x.group(2) or a)
        return [f"{p}d" for p in range(a, b + 1)] if 0 < a <= b <= RCRS_LEN else []
    if (x := _INS.match(m)):
        return [f"{int(x.group(1))}.1{x.group(3).upper()}"]
    return []


def parse_range(text: str) -> str:
    """'16024-16569; 1-576' -> HaploGrep range '16024-16569;1-576'. Raises ValueError."""
    parts = [p.strip() for p in re.split(r"[;,\s]+", text or "") if p.strip()]
    out = []
    for p in parts:
        a, sep, b = p.partition("-")
        if not sep or not a.isdigit() or not b.isdigit() or not 1 <= int(a) <= int(b) <= RCRS_LEN:
            raise ValueError(f"invalid range '{p}' (use start-end within 1-{RCRS_LEN})")
        out.append(f"{int(a)}-{int(b)}")
    if not out:
        raise ValueError("empty range")
    return ";".join(out)


def classify(samples: dict[str, list[str]], rng: str = f"1-{RCRS_LEN}", timeout: int = 600) -> list[dict]:
    """samples: id -> HaploGrep polymorphisms. One dict per sample: SampleID, Haplogroup, Quality,
    Not_Found_Polys, Found_Polys, Remaining_Polys (HaploGrep extended report)."""
    if not available():
        raise RuntimeError("HaploGrep 3 is not installed (scripts/haplogrep/get_haplogrep3.sh)")
    with tempfile.TemporaryDirectory(prefix="haplogrep_") as d:
        inp, out = Path(d) / "in.hsd", Path(d) / "out.txt"
        with open(inp, "w") as fh:
            fh.write("SampleId\tRange\tHaplogroup\tPolymorphisms\n")
            for sid, polys in samples.items():
                fh.write("\t".join([re.sub(r"\s+", "_", sid) or "sample", rng, "?", *polys]) + "\n")
        proc = subprocess.run(
            ["java", "-Xmx2G", "-jar", "haplogrep3.jar", "classify", "--tree", TREE,
             "--input", str(inp), "--output", str(out), "--extend-report"],
            cwd=HAPLOGREP_DIR, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError("HaploGrep failed: " + (proc.stderr or proc.stdout).strip()[-800:])
        with open(out, newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        r["Quality"] = float(r.get("Quality") or 0)
    return rows


def quality_label(q: float) -> str:
    if q >= HIGH_QUALITY:
        return "high"
    return "medium" if q >= MIN_QUALITY else "low: haplogroup not supported"


@lru_cache(maxsize=1)
def parents() -> dict[str, str]:
    """haplogroup -> parent in the human mtDNA phylogeny. The rCRS tree file nests the nodes from the
    reference (H2a2a1) outwards, so it is re-rooted here at mt-MRCA (L0 / L1'2'3'4'5'6 split)."""
    name, ver = TREE.split("@")
    root = ET.parse(HAPLOGREP_DIR / "trees" / name / ver / "tree.xml").getroot()
    adj: dict[str, set[str]] = {}

    def walk(node, up):
        for ch in node.findall("haplogroup"):
            hg = ch.get("name")
            adj.setdefault(hg, set())
            if up is not None:
                adj[hg].add(up)
                adj[up].add(hg)
            walk(ch, hg)
    walk(root, None)
    # mt-MRCA is the edge between L0 and L1'2'3'4'5'6 (no node of its own in the file)
    l0, l1 = "L0", "L1'2'3'4'5'6"
    if l0 not in adj or l1 not in adj.get(l0, ()):
        raise RuntimeError("unexpected PhyloTree file: L0 and L1'2'3'4'5'6 are not adjacent")
    adj[l0].discard(l1)
    adj[l1].discard(l0)
    out = {l0: "mt-MRCA", l1: "mt-MRCA"}
    stack, seen = [l0, l1], {l0, l1, "mt-MRCA"}
    while stack:
        u = stack.pop()
        for v in adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                out[v] = u
                stack.append(v)
    return out


def lineage(haplogroup: str) -> list[str]:
    """The haplogroup and its ancestors up to the root of the human mtDNA tree (mt-MRCA)."""
    par, out, seen = parents(), [haplogroup], {haplogroup}
    while out[-1] in par and par[out[-1]] not in seen:
        out.append(par[out[-1]])
        seen.add(out[-1])
    return out
