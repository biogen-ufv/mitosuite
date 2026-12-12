"""Species delimitation (ASAP, ABGD, mPTP) on a known answer: COX1 of 6 species (5 birds and human),
4 simulated individuals each (~0.5% differences). Needs the image's asap/abgd/mptp/FastTree."""
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from Bio import SeqIO

from common import delimit as D

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, got, exp):
    ok = got == exp
    print(("OK  " if ok else "FAIL"), name, got, "" if ok else f"(expected {exp})")
    if not ok:
        fails.append(name)


# SPART parsing and helpers (no programs needed)
check("equal length without gaps is not an alignment", D.is_aligned({"a": "ACGT", "b": "ACGA"}), False)
check("gapped equal length is an alignment", D.is_aligned({"a": "AC-T", "b": "ACGA"}), True)
part = {"a": "G1", "b": "G1", "c": "G2"}
check("match ratio", D.match_labels(part, {"a": "x", "b": "x", "c": "y"}), 1.0)
check("match ratio, identical partitions", D.match_ratio(part, {"a": 9, "b": 9, "c": 8}), 1.0)
check("match ratio, 1 of 2+3 groups shared", round(D.match_ratio(part, {"a": 1, "b": 2, "c": 3}), 3), 0.4)
import pandas as pd
dd = pd.DataFrame([[0, .01, .05], [.01, 0, .04], [.05, .04, 0]], index=list("abc"), columns=list("abc"))
check("threshold 2%: a+b, c", sorted(map(sorted, D._groups(D.threshold_otus(dd, 0.02)))), [["a", "b"], ["c"]])
check("threshold 4% chains c to b", len(set(D.threshold_otus(dd, 0.04).values())), 1)
sp = D.to_spart({"m1": part, "m2": {"a": "x", "b": "y", "c": "y"}})
import tempfile as _t, os as _o
_f = _o.path.join(_t.mkdtemp(), "x.spart"); open(_f, "w").write(sp)
back = D.parse_spart(_f)
check("SPART round trip", (back["names"], back["counts"], back["assign"]), (["m1", "m2"], [2, 2],
      {"a": [1, 1], "b": [1, 2], "c": [2, 2]}))
check("majority partition", len(set(D.majority_partition({"m1": part, "m2": part, "m3": {"a": 1, "b": 2, "c": 3}}).values())), 2)

if not all(D.tools().get(t) for t in ("asap", "abgd", "mptp")):
    print("delimitation programs not installed: skipped")
else:
    seqs = {r.id: str(r.seq) for r in SeqIO.parse(os.path.join(HERE, "smoke/data/delimit_cox1.fasta"), "fasta")}
    labels = {k: k.rsplit("_", 1)[0] for k in seqs}
    res = D.run_all(seqs, ["ASAP", "ABGD", "mPTP", "PTP", "Threshold"], workdir=tempfile.mkdtemp(), mcmc=200000)
    check("no method failed", res["errors"], {})
    for m in ("ABGD", "mPTP", "PTP", "Threshold"):
        check(f"{m} recovers the 6 species", D.match_labels(res["parts"][m], labels), 1.0)
    asap6 = [k for k, p in res["ASAP"]["partitions"].items() if D.match_labels(p, labels) == 1.0]
    check("ASAP: the 6-species partition among the 3 best", bool(asap6), True)
    a, b = "Homo_sapiens_1", "Homo_sapiens_2"
    check("two humans: same species (ABGD, mPTP)", [res["parts"][m][a] == res["parts"][m][b] for m in ("ABGD", "mPTP")],
          [True, True])
    a, b = "Accipiter_nisus_1", "Picumnus_innominatus_1"
    check("hawk vs woodpecker: different (all)", [res["parts"][m][a] == res["parts"][m][b] for m in res["parts"]],
          [False] * len(res["parts"]))
    post = res["mPTP"]["posterior"]
    check("MCMC posterior sums to 1", round(post["posterior"].sum(), 2), 1.0)
    check("MCMC support for the 6 ML species", len(res["mPTP"]["support"]), 6)
    check("support values are probabilities", bool(res["mPTP"]["support"][["P(not split)", "P(not merged)"]]
                                                   .stack().between(0, 1).all()), True)
    from common import delimit_plots as P
    check("tree for the summary figure", bool(res.get("tree")), True)
    fig = P.summary_figure(res["tree"], res["parts"], res["idmap"], labels)
    check("summary figure: one bar column per method", len(fig.axes[2].patches) >= 6 * len(res["parts"]) - 1, True)
    order = P.leaf_order(res["tree"], res["idmap"])
    check("leaf order covers every sequence", sorted(order), sorted(seqs))
    svgs = P.program_svgs(res["work"], res["idmap"])
    check("program graphics of ASAP, ABGD and mPTP", {m for m, *_ in svgs} >= {"ASAP", "ABGD", "mPTP"}, True)
    check("no S0001-style IDs left in the graphics", any(re.search(r"\bS\d{4}\b", x) for *_, x in svgs), False)
    png = P.svg_to_png(svgs[0][2])
    check("SVG -> high-resolution PNG", png is not None and png[:4] == b"\x89PNG", True)
    gap = D.barcode_gap(res["dist"], labels)
    check("barcode gap for every sequence", int((gap["barcode gap"] > 0).sum()), len(gap))
print("\n", "ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")


def test_all_checks_pass():
    """pytest entry point: the checks above ran at import."""
    assert not fails, fails


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
