"""Rebuild the 'mutation' column of data/haplogroup_geo_phylotree.csv from PhyloTree Build 17 (rCRS tree of
HaploGrep 3), keeping its haplogroups and regional frequencies.

Each haplogroup gets the mutations of the branch that leads to it from its parent, ancestral>derived:
m.8701G>A (substitution), m.8281del / m.8281A>- style deletions as m.<pos>del, m.573_574insC (insertion).
States are computed by applying the tree's polymorphisms from the rCRS (H2a2a1) node outwards, so the
branches between the rCRS and the root, which the rCRS-rooted file lists one node off (on the node's
child), are assigned to the right node and in the right direction. The root branch L0 / L1'2'3'4'5'6 is
given to L0, as in the rCRS-rooted tree.

    python scripts/haplogrep/rebuild_geo_markers.py [data/haplogroup_geo_phylotree.csv]
"""
from __future__ import annotations

import csv
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Bio import SeqIO  # noqa: E402

from common import haplogroups as hg  # noqa: E402

_SUB = re.compile(r"^(\d+)([ACGT])!?$")
_DEL = re.compile(r"^(\d+)d!?$")
_INS = re.compile(r"^(\d+)\.(\d+|X)([ACGT]+)!?$")


def tree_states() -> dict[str, dict]:
    """haplogroup -> {key: allele} relative to the rCRS (keys: int position, or 'pos.ins' for insertions)."""
    name, ver = hg.TREE.split("@")
    root = ET.parse(hg.HAPLOGREP_DIR / "trees" / name / ver / "tree.xml").getroot()
    states: dict[str, dict] = {}

    def walk(node, parent_state):
        for ch in node.findall("haplogroup"):
            st = dict(parent_state)
            d = ch.find("details")
            for p in (d.findall("poly") if d is not None else []):
                t = (p.text or "").strip()
                if (m := _SUB.match(t)):
                    st[int(m.group(1))] = m.group(2)
                elif (m := _DEL.match(t)):
                    st[int(m.group(1))] = "-"
                elif (m := _INS.match(t)):
                    st[f"{m.group(1)}.ins"] = m.group(3)
            states[ch.get("name")] = st
            walk(ch, st)
    walk(root, {})
    return states


def branch_mutations(parent: dict, child: dict, rcrs: str) -> list[str]:
    def allele(st, k):
        if k in st:
            return st[k]
        return "" if isinstance(k, str) else rcrs[k - 1]
    out = []
    for k in sorted(set(parent) | set(child), key=lambda k: (int(str(k).split(".")[0]), isinstance(k, str))):
        a, b = allele(parent, k), allele(child, k)
        if a == b:
            continue
        if isinstance(k, str):
            pos = int(k.split(".")[0])
            out.append(f"m.{pos}_{pos + 1}ins{b}" if len(b) > len(a) else f"m.{pos}_{pos + 1}del{a}")
        elif b == "-":
            out.append(f"m.{k}del")
        elif a == "-":
            out.append(f"m.{k}-{b}")             # reversal of a deletion (rare)
        else:
            out.append(f"m.{k}{a}>{b}")
    return out


def main(path: Path):
    rcrs = str(next(SeqIO.parse(str(ROOT / "data" / "homo_sapiens-mitNC_012920.gb"), "genbank")).seq).upper()
    states = tree_states()
    par = hg.parents()
    rows = list(csv.DictReader(open(path, newline="")))
    fields = list(rows[0].keys())
    regions, macro, order = {}, {}, []
    for r in rows:
        h = r["haplogroup"]
        if h not in macro:
            order.append(h)
            macro[h] = r["macro_haplogroup"]
            regions[h] = {}
        regions[h].setdefault(r["region"], r["frequency"])
    missing = [h for h in order if h not in states]
    if missing:
        raise SystemExit(f"haplogroups not in the tree: {missing[:10]}")
    out = []
    for h in order:
        p = par.get(h)
        muts = branch_mutations(states[p] if p in states else states[h], states[h], rcrs) if p in states else []
        if h == "L0":                              # root branch, as in the rCRS-rooted tree
            muts = branch_mutations(states["L1'2'3'4'5'6"], states["L0"], rcrs)
        for m in muts or [""]:
            for reg, fq in regions[h].items():
                out.append({"haplogroup": h, "macro_haplogroup": macro[h], "mutation": m, "region": reg,
                            "frequency": fq})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"{len(order)} haplogroups, {len(out)} rows written to {path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "haplogroup_geo_phylotree.csv")
