"""Known-answer tests for the Repeats & Mobile Elements tools."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd

from common import crmotifs
from common import repeats as R

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, got, exp):
    ok = got == exp
    print(("OK  " if ok else "FAIL"), name, got, "" if ok else f"(expected {exp})")
    if not ok:
        fails.append(name)


# SSRs: smallest unit, MISA thresholds, mononucleotides, motif class
check("SSR smallest unit", [(h["Unit"], h["Copies"]) for h in R.ssrs("GG" + "AT" * 6 + "GG", {2: 6})], [("AT", 6)])
check("SSR mono run", [(h["Unit"], h["Copies"]) for h in R.ssrs("G" + "C" * 11 + "A")], [("C", 11)])
check("SSR below threshold", R.ssrs("GG" + "TAAT" * 4 + "GG"), [])
check("SSR tetra", [(h["Unit"], h["Copies"]) for h in R.ssrs("GG" + "TAAT" * 5 + "GG")], [("TAAT", 5)])
check("motif class AC/GT", R.motif_class("CA"), "AC/GT")
check("motif class AT", R.motif_class("TA"), "AT")
# palindromes and hairpins: maximal, reported once
check("palindrome maximal", [(h["Start"], h["End"]) for h in R.palindromes("CCC" + "TTGAATTCAA" + "CCC", 6)], [(4, 13)])
check("hairpin", [(h["Stem (bp)"], h["Loop (nt)"], h["Start"], h["End"])
                  for h in R.hairpins("GG" + "ACGTTGCAAG" + "TTTTT" + R.revcomp("ACGTTGCAAG") + "AA", 8)],
      [(10, 5, 3, 27)])
check("no hairpin with loop < 3", R.hairpins("ACGTTGCAAG" + "T" + R.revcomp("ACGTTGCAAG"), 8, min_loop=3)
      and min(h["Loop (nt)"] for h in R.hairpins("ACGTTGCAAG" + "T" + R.revcomp("ACGTTGCAAG"), 8)) >= 3, True)
# dispersed repeats
random.seed(7)
rnd = lambda n: "".join(random.choice("ACGT") for _ in range(n))
X = "ACGGTCATTGCAGTCCATGAGTTACGGATCA"
s = rnd(100) + X + rnd(200) + X + rnd(100) + R.revcomp(X) + rnd(100)
d = R.dispersed_repeats(s, 25)
check("dispersed F found", any(x["Type"].startswith("F") and x["Length (bp)"] >= 31 for x in d), True)
check("dispersed P found", sum(x["Type"].startswith("P") for x in d), 2)
# control region across the origin joined (human NC_012920: 16024-16569 + 1-576)
from Bio import SeqIO
gb = open(os.path.join(HERE, "smoke/data/homo_sapiens-mitNC_012920.gb")).read()
rec = next(SeqIO.parse(os.path.join(HERE, "smoke/data/homo_sapiens-mitNC_012920.fasta"), "fasta"))
cr, off = crmotifs.main_cr({rec.id: str(rec.seq).upper()}, crmotifs.cr_ranges_from_gb(gb))
check("human CR across origin", (len(cr[rec.id]), off[rec.id]), (1122, 16023))
# TRF .dat: consensus and repeat no longer glued
from trf.app_trf import parse_dat_file
import tempfile
dat = ("Sequence: syn1 test\n\nParameters: 2 7 7 80 10 50 500\n\n"
       "301 373 9 8.1 9 100 0 146 23 21 21 32 1.98 ACGTTGCAT ACGTTGCATACGTTGCAT\n")
with tempfile.NamedTemporaryFile("w", suffix=".dat", delete=False) as f:
    f.write("Tandem Repeats Finder\n" + dat)
t = parse_dat_file(f.name)
check("TRF consensus", t["Consensus Pattern"].iloc[0], "ACGTTGCAT")
check("TRF repeat sequence", t["Repeat Sequence"].iloc[0], "ACGTTGCATACGTTGCAT")
check("TRF numeric period", int(t["Period Size"].iloc[0]), 9)
check("TRF class", t["Class"].iloc[0], "minisatellite (7-100 bp)")
# redundant hits resolved (RepBase / Dfam)
from app_dfam import resolve_overlaps
from app_repbase import best_hits
dh = pd.DataFrame([dict(User_Sequence="q", Ali_From=100, Ali_To=400, Score=200),
                   dict(User_Sequence="q", Ali_From=120, Ali_To=390, Score=150),
                   dict(User_Sequence="q", Ali_From=380, Ali_To=700, Score=90)])
check("Dfam non-redundant", list(resolve_overlaps(dh).Score), [200, 90])
bh = pd.DataFrame([dict(qseqid="q", qstart=10, qend=300, bitscore=300), dict(qseqid="q", qstart=290, qend=20, bitscore=250)])
check("RepBase best hit per region", list(best_hits(bh).bitscore), [300])
print("\n", "ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")


def test_all_checks_pass():
    """pytest entry point: the checks above ran at import."""
    assert not fails, fails


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
