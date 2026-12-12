"""Known-answer tests for the statistics hub (Composition & Evolution): genetic codes, ENc
(Wright 1990; Sun, Yang & Xia 2013), GC3s, fourfold sites (PR2), RSCU, BH q-values, protein
properties, Nei-Gojobori saturation, K2P and intergenic spacers / overlaps."""
import itertools
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from Bio import SeqIO
from Bio.Data import CodonTable

from common import codon_usage as cu
from common import diversity
from genetic_codes import GENETIC_CODES

HERE = os.path.dirname(os.path.abspath(__file__))
fails = []


def check(name, got, exp, tol=1e-6):
    ok = (abs(got - exp) <= tol) if isinstance(exp, (int, float)) and got is not None else got == exp
    print(("OK  " if ok else "FAIL"), name, got, "" if ok else f"(expected {exp})")
    if not ok:
        fails.append(name)


# genetic codes = NCBI (Biopython), except 27 (TGA is stop or Trp at NCBI)
for tid, d in GENETIC_CODES.items():
    ref = CodonTable.unambiguous_dna_by_id.get(tid)
    if ref and tid != 27:
        bad = [c for c in map("".join, itertools.product("TCAG", repeat=3))
               if ref.forward_table.get(c, "*") != d["table"][c]]
        check(f"genetic code {tid}", bad, [])

std, vmt = cu.table(1), cu.table(2)
# Wright: Phe TTT x4 -> F2 = 1 (9/1); Ile missing, F4 missing -> 3 + 5*4; 6-fold 3*6; Met, Trp 2 => 52
check("ENc Wright, Phe only", cu.enc_wright(["TTT"] * 4, std), 52.0)
# + Ala GCT x4 -> F4 = 1 (5/1); Ile from (F2+F4)/2 = 1 -> 1  => 9 + 1 + 5 + 18 + 2 = 35
check("ENc Wright, Phe+Ala (3-fold interpolated)", cu.enc_wright(["TTT"] * 4 + ["GCT"] * 4, std), 35.0)
# Wright: Phe TTT x3 + TTC x1 -> F = (4*0.625-1)/3 = 0.5 -> 18 + 3 + 20 + 18 + 2 = 61
check("ENc Wright, F=0.5", cu.enc_wright(["TTT"] * 3 + ["TTC"], std), 61.0)
one = {}
for c, a in sorted(std.items()):
    if a != "*":
        one.setdefault(a, c)
check("ENc Wright, one codon per aa = 20", cu.enc_wright(list(one.values()) * 50, std), 20.0)
uni = [c for c, a in std.items() if a != "*"] * 50
check("ENc Wright, uniform = 61", cu.enc_wright(uni, std), 61.0, 0.5)
# Sun (families split: 12 two-fold, 1 three-fold, 8 four-fold, 2 single): TTT x4 ->
# F(Phe) = (5/6)^2 + (1/6)^2, weight 6; 11 empty 2-fold families F = .5, weight 2
F2 = (6 * (25 / 36 + 1 / 36) + 22 * 0.5) / 28
check("ENc Sun, Phe only", cu.enc_sun(["TTT"] * 4, std), round(2 + 12 / F2 + 3 + 32, 2))
check("ENc Sun, uniform ~ 61", cu.enc_sun(uni, std), 61.0, 0.5)
check("ENc expected at GC3s 0.5", cu.enc_expected(0.5), 2 + 0.5 + 29 / 0.5)
# GC3s: Met/Trp single-codon in code 1 (excluded), two-codon in code 2 (included)
cods = ["ATG", "TTC", "TTA", "TGG"]
check("GC3s code 1", cu.gc3s(cods, std), 50.0)
check("GC3s code 2", cu.gc3s(cods, vmt), 75.0)
check("fourfold third positions", dict(cu.fourfold_third(["GCT", "GCA", "TTT", "CTG"], std)), {"T": 1, "A": 1, "G": 1})
check("codons: codon_start, stop and N dropped", cu.codons("AATGNNNTTTTAA", 2, std), ["ATG", "TTT"])

# RSCU: absent amino acid -> NaN (not 0)
from core.compute_rscu import compute_rscu
r = compute_rscu(pd.DataFrame([{"Species": "x", "Gene": "g", "Sequence": "TTTTTTTTC", "Codon_start": 1}]), std)
check("RSCU TTT", float(r[r.Codon == "TTT"].RSCU.iloc[0]), 4 / 3)
check("RSCU absent aa is NaN", bool(np.isnan(r[r.Codon == "GCT"].RSCU.iloc[0])), True)

# Benjamini-Hochberg
from app_basicstats import _bh
q = _bh([0.01, 0.04, 0.03, np.nan])
check("BH q-values", [round(float(x), 4) for x in q[:3]], [0.03, 0.04, 0.04])
check("BH keeps NaN", bool(np.isnan(q[3])), True)

# Protein properties: hydrophobic% and charged% were always 0
from app_protein import analyze_protein_properties, nei_gojobori_dnds
pp = analyze_protein_properties("AAAAAKKKKK")
check("hydrophobic %", pp["hydrophobic_pct"], 50.0)
check("charged %", pp["charged_pct"], 50.0)
# identical synonymous-only sequences -> dS small; fully different -> saturated (NaN, not pS)
a = "ATGGCTGCTGCTGCTGCTGCTGCTGCTGCTTAA"
b = "ATGGCCGCAGCGGCCGCAGCGGCCGCAGCGTAA"
res = nei_gojobori_dnds(a, b, table_id=2)
check("NG: saturated dS is NaN", bool(math.isnan(res["dS"])), True)
check("NG: ratio NaN when dS saturated", bool(math.isnan(res["dN/dS"])), True)

# K2P
check("K2P", diversity.k2p(0.1, 0.05), -0.5 * math.log(0.75 * math.sqrt(0.9)))
check("K2P saturated -> NaN", bool(np.isnan(diversity.k2p(0.5, 0.3))), True)
sat = diversity.saturation({"a": "ACGTACGTAC", "b": "GCGTACGTAA"}, "all")
check("saturation Ts/Tv", (round(sat.transitions[0], 2), round(sat.transversions[0], 2)), (0.1, 0.1))

# Spacers and overlaps
import app_spacer as sp
feats = [{"name": "big", "type": "gene", "start": 0, "end": 1000, "strand": 1},
         {"name": "nested", "type": "trna", "start": 100, "end": 200, "strand": 1},
         {"name": "next", "type": "gene", "start": 1100, "end": 1900, "strand": 1}]
gaps = sp.intergenic_spacers(feats, 2000, circular=True)
check("spacer after nested feature", [(g["after"]["name"], g["start"], g["end"]) for g in gaps],
      [("big", 1000, 1100), ("next", 1900, 0)])
check("linear: no spacer across origin", len(sp.intergenic_spacers(feats, 2000, circular=False)), 1)
r = next(SeqIO.parse(os.path.join(HERE, "smoke/data/NC_048470.1.gb"), "genbank"))
f, s = sp.extract_sequence_features(r)
check("NC_048470: gene features deduplicated", len(f), 39)
check("NC_048470: real overlaps only", len(sp.find_feature_overlaps(f, "x", "y")), 5)
r = next(SeqIO.parse(os.path.join(HERE, "smoke/data/homo_sapiens-mitNC_012920.gb"), "genbank"))
f, s = sp.extract_sequence_features(r)
ov = {(o["Feature_1"], o["Feature_2"]): o["Overlap_Size (bp)"] for o in sp.find_feature_overlaps(f, "x", "y")}
check("human ATP8/ATP6 overlap", ov.get(("ATP8", "ATP6")), 46)
check("human ND4L/ND4 overlap", ov.get(("ND4L", "ND4")), 7)

# ENc on real human genes is within its bounds
from app_basicstats import extract_features_from_records
df, *_ = extract_features_from_records([r], 2)
cds = df[df.Feature == "CDS"]
check("human CDS ENc within 20..62", bool(cds.ENc.between(20, 62).all() and cds["ENc (Sun 2013)"].between(20, 62).all()), True)
check("human COX1 codon_start stored", int(cds[cds.Gene == "COX1"].Codon_start.iloc[0]), 1)

print("\n", "ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")


def test_all_checks_pass():
    """pytest entry point: the checks above ran at import."""
    assert not fails, fails


if __name__ == "__main__":
    sys.exit(1 if fails else 0)
