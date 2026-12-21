"""Audit fixes: genetic code per record, chance baseline of smAUG, descriptive dN/dS, circular repeats,
delimitation distances, Fst permutation test, codon-position partitions."""
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

DATA = Path(__file__).parent / "smoke" / "data"


# ---------------------------------------------------------------- basic stats: /transl_table per record
def test_basic_stats_use_each_records_genetic_code():
    import app_basicstats as b
    recs = list(SeqIO.parse(DATA / "smith_NC_000857.1.gb", "genbank"))      # transl_table=5
    assert b.record_genetic_code(recs[0], 2) == 5
    df_2 = b.extract_features_from_records(recs, "2")[0]
    df_5 = b.extract_features_from_records(recs, "5")[0]
    cds2, cds5 = df_2[df_2.Feature == "CDS"], df_5[df_5.Feature == "CDS"]
    assert set(cds2.Code) == {5}                     # the page's code 2 does not override the file
    assert cds2.ENc.round(4).tolist() == cds5.ENc.round(4).tolist()


def test_rscu_uses_the_rows_code():
    from core.compute_rscu import compute_rscu
    from genetic_codes import GENETIC_CODES
    df = pd.DataFrame([{"Species": "x", "Gene": "ND1", "Sequence": "ATGAGAAGAAGATCT", "Codon_start": 1, "Code": 5}])
    r = compute_rscu(df, GENETIC_CODES[2]["table"])
    assert (r[(r.Codon == "AGA")]["RSCU"] > 0).all()     # Ser in code 5, a stop in code 2


# ---------------------------------------------------------------- smAUG chance baseline
def test_smaug_reports_chance_baseline_and_evalues():
    from smaug.models import AnalysisConfig
    from smaug.parsers import parse_genbank_text
    from smaug.pipeline import run_analysis
    g = parse_genbank_text((DATA / "homo_sapiens-mitNC_012920.gb").read_text())
    r = run_analysis(g, AnalysisConfig.from_preset("strict", genetic_code=2), baseline_replicates=1)
    base = r.summary["chance_baseline"]
    assert base["expected_orfs"] > 0 and r.warnings[0].startswith("Chance baseline")
    assert all(o.chance_evalue is not None for o in r.orfs)
    short = min(r.orfs, key=lambda o: o.aa_length)
    long_ = max(r.orfs, key=lambda o: o.aa_length)
    assert short.chance_evalue > long_.chance_evalue
    assert short.chance_evalue > 1                    # a 20-aa ORF is common by chance


def test_orf_evalue_falls_with_length():
    from smaug.chance import orf_evalue
    from smaug.models import AnalysisConfig
    cfg = AnalysisConfig.from_preset("strict", genetic_code=2)
    rnd = random.Random(1)
    seq = "".join(rnd.choice("ACGT") for _ in range(16000))
    assert orf_evalue(10, seq, cfg) > orf_evalue(50, seq, cfg) > orf_evalue(150, seq, cfg)


# ---------------------------------------------------------------- dN/dS labels
def test_dnds_labels_are_descriptive():
    import app_protein as ap
    src = Path(ap.__file__).read_text()
    assert "possible positive selection" not in src and "not a test" in src


# ---------------------------------------------------------------- repeats across the origin
def test_dispersed_repeat_across_origin():
    from common import repeats as rp
    rnd = random.Random(2)
    core = "".join(rnd.choice("ACGT") for _ in range(3000))
    rep = "".join(rnd.choice("ACGT") for _ in range(40))
    seq = rep[20:] + core[:1000] + rep + core[1000:] + rep[:20]
    lin = rp.dispersed_repeats(seq, 30)
    circ = rp.dispersed_repeats(seq, 30, circular=True)
    assert not lin
    assert len(circ) == 1 and circ[0]["Length (bp)"] == 40 and circ[0]["Wraps origin"]


def test_palindrome_across_origin_and_linear_unchanged():
    from common import repeats as rp
    rnd = random.Random(3)
    core = "".join(rnd.choice("ACGT") for _ in range(2000))
    pal = "GAATTCCGGAATTC"
    seq = pal[7:] + core + pal[:7]
    hits = [h for h in rp.palindromes(seq, 14, circular=True) if h["Wraps origin"]]
    # the random flanks may lengthen it by chance: it must at least span the planted one
    assert len(hits) == 1 and hits[0]["Start"] <= len(seq) - 6 and hits[0]["End"] >= 7
    assert rp.palindromes(core, 10) == [{k: v for k, v in h.items() if k != "Wraps origin"}
                                         for h in rp.palindromes(core, 10, circular=False)]


# ---------------------------------------------------------------- delimitation distances
def test_delimitation_distance_models():
    from common import delimit as D
    rnd = random.Random(4)
    a = "".join(rnd.choice("ACGT") for _ in range(600))
    b = list(a)
    for i in range(0, 600, 12):
        b[i] = {"A": "G", "G": "A", "C": "T", "T": "C"}[b[i]]           # 50 transitions
    for i in range(6, 600, 60):
        b[i] = {"A": "C", "C": "A", "G": "T", "T": "G"}[b[i]]           # 10 transversions
    aln = {"a": a, "b": "".join(b)}
    p = D.distance_matrix(aln, 3).loc["a", "b"]
    jc = D.distance_matrix(aln, 1).loc["a", "b"]
    k2 = D.distance_matrix(aln, 0).loc["a", "b"]
    tn = D.distance_matrix(aln, 2).loc["a", "b"]
    assert abs(p - 60 / 600) < 1e-9
    assert abs(jc - (-0.75 * math.log(1 - 4 / 3 * p))) < 1e-9
    assert p < jc <= k2 + 1e-3 and abs(tn - k2) < 0.01               # TN93 ~ K2P at near-equal frequencies


# ---------------------------------------------------------------- Fst permutation test
def test_fst_permutation_pvalues():
    from mitohaplo.analysis import _pairwise_fst_pvalues
    ids = [f"s{i}" for i in range(12)]
    pops = {s: ("A" if i < 6 else "B") for i, s in enumerate(ids)}
    D = np.ones((12, 12)) * 0.01
    D[:6, 6:] = D[6:, :6] = 0.05                                      # strong structure
    np.fill_diagonal(D, 0)
    p_struct = _pairwise_fst_pvalues(ids, pops, D, permutations=199).loc["A", "B"]
    rng = np.random.default_rng(0)
    R = rng.random((12, 12))
    R = (R + R.T) / 2
    np.fill_diagonal(R, 0)
    p_null = _pairwise_fst_pvalues(ids, pops, R, permutations=199).loc["A", "B"]
    assert p_struct < 0.05 and p_null > 0.05


# ---------------------------------------------------------------- codon-position partitions
def test_diversity_partitions_split_codon_positions():
    from common.diversity import codon_partitions
    parts = dict(codon_partitions([("COX1", 1, 9), ("rrnS", 10, 20)]))
    assert parts == {"COX1_pos1": "1-9\\3", "COX1_pos2": "2-9\\3", "COX1_pos3": "3-9\\3", "rrnS": "10-20"}
