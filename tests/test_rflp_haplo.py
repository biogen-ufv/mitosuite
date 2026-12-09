"""Known-answer tests for MitoRFLP (common/rflp.py) and MitoHaplo (mitohaplo/). Plain asserts:
python tests/test_rflp_haplo.py"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import rflp  # noqa: E402


def _enz(name):
    return next(e for e in rflp.enzyme_set(commercial_only=False) if e.name == name or name in e.isoschizomers)


# ---------------------------------------------------------------- RFLP
def test_rebase_cuts_both_strands():
    eco = _enz("EcoRI")                                     # G^AATTC
    assert rflp.cut_positions(eco, "AAGAATTCAA") == [3]
    assert rflp.fragments(eco, "AAGAATTCAA") == [7, 3]
    bsa = _enz("BsaI")                                      # GGTCTC(1/5): Type IIS, cuts outside the site
    fwd = "A" * 10 + "GGTCTC" + "A" * 20
    assert rflp.cut_positions(bsa, fwd) == [17]             # 1 nt after the site on the top strand
    rev = "A" * 20 + "GAGACC" + "A" * 10                    # the same site on the bottom strand
    assert rflp.cut_positions(bsa, rev) == [15]             # 5 nt before it on the top strand
    assert len(_enz("BglII").site) == 6 and _enz("BglII").site == "AGATCT"   # the old table had GATCT


def test_isoschizomers_collapsed():
    es = rflp.enzyme_set()
    keys = [(e.site, e.enzyme.fst5, e.enzyme.fst3) for e in es]
    assert len(keys) == len(set(keys))
    mbo = next(e for e in es if e.site == "GATC" and e.enzyme.fst5 == 0)
    assert mbo.isoschizomers                                # MboI / Sau3AI / DpnII family


def test_gel_resolution():
    gel = rflp.Gel(min_visible=50, tol_bp=10, tol_pct=5)
    assert gel.same([400, 200], [405, 195])                 # within 10 bp
    assert not gel.same([400, 200], [400, 160])
    assert gel.same([400, 200, 20], [400, 200])             # 20 bp is not visible
    assert not gel.same([600], [300, 300])
    cls = rflp.pattern_classes({"a": [500], "b": [505], "c": [250, 250]}, gel)
    assert sorted(map(sorted, cls)) == [["a", "b"], ["c"]]


def _toy(seed=1):
    """3 species × 2 sequences, 700 bp; species A and B carry an EcoRI site at 350 (C has GATTTC);
    species A also has a private HindIII site at 500; one sequence of C varies at a TaqI site."""
    rnd = random.Random(seed)
    base = list("".join(rnd.choice("ACGT") for _ in range(700)))
    for motif in ("GAATTC", "AAGCTT", "TCGA", "GGTCTC", "GAGACC"):     # no accidental sites
        s = "".join(base)
        while motif in s:
            i = s.index(motif)
            base[i] = "A" if base[i] != "A" else "C"
            s = "".join(base)
    def put(seq, i, m):
        seq = list(seq)
        seq[i:i + len(m)] = m
        return "".join(seq)
    a = put(put("".join(base), 350, "GAATTC"), 500, "AAGCTT")
    b = put("".join(base), 350, "GAATTC")
    c = put("".join(base), 350, "GATTTC")
    c2 = put(c, 600, "TCGA")
    ids = ["A1", "A2", "B1", "B2", "C1", "C2"]
    groups = ["A", "A", "B", "B", "C", "C"]
    return rflp.Dataset.build(ids, groups, [a, a, b, b, c, c2])


def test_diagnostic_loci_and_matrix():
    d = _toy()
    enz = [e for e in rflp.enzyme_set() if e.name in ("EcoRI", "HindIII", "TaqI")]
    assert len(enz) == 3
    loci, n_intra = rflp.site_loci(d, enz)
    ids = {l.id: l.presence for l in loci}
    assert ids["EcoRI@351"] == {"A": 1, "B": 1, "C": 0}
    assert ids["HindIII@501"] == {"A": 1, "B": 0, "C": 0}
    assert "TaqI@601" not in ids and n_intra >= 1          # varies inside C: not diagnostic
    m = rflp.binary_matrix(d, loci)
    assert list(m.index) == ["A", "B", "C"] and m.loc["C", "EcoRI@351"] == 0


def test_assays_on_toy_data():
    d = _toy()
    enz = [e for e in rflp.enzyme_set() if e.name in ("EcoRI", "HindIII")]
    loci, _ = rflp.site_loci(d, enz)
    rules = rflp.PrimerRules(min_tm=30, max_tm=90, min_gc=20, max_gc=80, min_amp=200, max_amp=650)
    a = rflp.design_assays(d, loci, rules, rflp.Gel(), double_digest=True)
    assert not a.empty
    best = a.iloc[0]
    assert best["Groups resolved"] == "3/3" and best["Enzyme(s)"] == "EcoRI + HindIII"
    # the reported fragments are what Biopython's own digest gives for the amplicon
    s, e = (int(x) for x in best["Amplicon (alignment columns)"].split("–"))
    from Bio.Restriction import RestrictionBatch
    from Bio.Seq import Seq
    rb = RestrictionBatch(["EcoRI", "HindIII"])
    for g, i in (("A", 0), ("B", 2), ("C", 4)):
        amp = Seq(d.ungapped(i, s - 1, e))
        cuts = sorted({c for v in rb.search(amp, linear=True).values() for c in v})
        edges = [1] + cuts + [len(amp) + 1]
        frags = sorted((y - x for x, y in zip(edges, edges[1:])), reverse=True)
        assert rflp.parse_fragments(best[f"Fragments [{g}]"]) == frags
    # primers lie in the conserved consensus
    assert d.window_ok(s - 1, s - 1 + len(best["Forward primer (5'→3')"]), rules.max_degenerate)


def test_enzyme_survey():
    d = _toy()
    enz = [e for e in rflp.enzyme_set() if {e.name, *e.isoschizomers} & {"EcoRI", "HindIII", "TaqI", "NotI"}]
    noti = next(e.name for e in enz if "NotI" in {e.name, *e.isoschizomers})
    loci, _ = rflp.site_loci(d, enz)
    sv = rflp.enzyme_survey(d, enz, loci).set_index("Enzyme")
    assert sv.loc["EcoRI", "Status"] == "Sites in some groups"
    assert (sv.loc["EcoRI", "Sites [A]"], sv.loc["EcoRI", "Sites [B]"], sv.loc["EcoRI", "Sites [C]"]) == ("1", "1", "0")
    assert sv.loc["EcoRI", "Groups with sites"] == "2/3" and sv.loc["EcoRI", "Diagnostic sites"] == 1
    assert sv.loc["HindIII", "Sites [A]"] == "1" and sv.loc["HindIII", "Sites [B]"] == "0"
    assert sv.loc["TaqI", "Sites [C]"] == "0–1" and sv.loc["TaqI", "Intra-group variation"] == "yes"
    assert sv.loc[noti, "Status"] == "No site" and sv.loc[noti, "Total sites (all sequences)"] == 0
    eco = _enz("EcoRI")
    seq = "A" * 100 + "GAATTC" + "A" * 200 + "GAATTC" + "A" * 94           # 406 bp, sites at 101 and 307
    pos, frags = rflp.digest_sequence(eco, seq, circular=False)
    assert pos == [102, 308] and frags == [206, 101, 99]
    pos, frags = rflp.digest_sequence(eco, seq, circular=True)
    assert pos == [102, 308] and frags == [206, 200]                       # one fragment per cut


def test_cluster_and_newick():
    import pandas as pd
    m = pd.DataFrame([[1, 1, 0, 0], [1, 1, 1, 0], [0, 0, 1, 1]], index=["A", "B", "C"], columns=list("wxyz"))
    Z, D = rflp.cluster(m, "jaccard", "average")
    assert abs(D.loc["A", "B"] - 1 / 3) < 1e-9 and abs(D.loc["A", "C"] - 1.0) < 1e-9
    nwk = rflp.to_newick(Z, list(m.index))
    assert nwk.endswith(";") and "A:0.166667" in nwk and "B:0.166667" in nwk
    try:
        rflp.cluster(m, "jaccard", "ward")
        raise AssertionError("ward with Jaccard must be refused")
    except ValueError:
        pass


def test_group_names():
    assert rflp.group_name(">NC_012920.1 Homo sapiens mitochondrion, complete genome") == "Homo sapiens"
    assert rflp.group_name("Homo sapiens") == "Homo sapiens"
    assert rflp.group_name(">S1_PopA_x", "field", "_", 1) == "PopA"


# ---------------------------------------------------------------- MitoHaplo
def _analysis(seqs, pops):
    from mitohaplo.analysis import analyze_mitochondrial_sequences
    aligned = {f"s{i}": s for i, s in enumerate(seqs)}
    return analyze_mitochondrial_sequences(aligned, {f"s{i}": p for i, p in enumerate(pops)})


def test_haplo_diversity_by_hand():
    a = _analysis(["AAAA", "AAAA", "AAAT", "AATT"], ["P", "P", "Q", "Q"])
    s = a.overall_stats
    assert s.n_haplotypes == 3 and s.segregating_sites == 2
    assert abs(s.haplotype_diversity - 4 / 3 * (1 - (0.25 + 0.0625 + 0.0625))) < 1e-9     # 0.8333
    assert abs(s.mean_pairwise_diff - 7 / 6) < 1e-9
    assert abs(s.nucleotide_diversity - 7 / 24) < 1e-9
    assert abs(s.watterson_theta_seq - 2 / (1 + 1 / 2 + 1 / 3)) < 1e-9
    # Fst (Hudson 1992): Hw = (0 + 1)/2, Hb = mean(1, 2, 1, 2) = 1.5 -> 1 - 0.5/1.5
    assert abs(a.pairwise_fst.loc["P", "Q"] - (1 - 0.5 / 1.5)) < 1e-4


def test_haplo_fst_undefined_for_single_sample():
    a = _analysis(["AAAA", "AAAT", "AATT"], ["P", "P", "Q"])
    assert math.isnan(a.pairwise_fst.loc["P", "Q"])


def test_haplo_networks():
    from mitohaplo.network import build_haplotype_network
    a = _analysis(["TAAAACGT", "ATAAACGT", "AATAACGT", "AATAACGA"], ["P", "P", "Q", "Q"])
    mjn = build_haplotype_network(a, "MJN")
    assert mjn.n_median_vectors == 1 and mjn.total_mutations == 4          # star around AAAA + 1 step
    tcs = build_haplotype_network(a, "TCS", tcs_fixed_limit=1)
    assert tcs.n_components == 3 and tcs.parsimony_limit == 1               # only the 1-step link
    free = build_haplotype_network(a, "TCS", tcs_no_limit=True)
    assert free.n_components == 1 and free.parsimony_limit is None
    mst = build_haplotype_network(a, "MST")
    assert mst.n_edges == 3


def test_haplo_genbank_feature_names():
    from mitohaplo.analysis import parse_sequences
    here = os.path.dirname(os.path.abspath(__file__))
    text = open(os.path.join(here, "smoke", "data", "aves5.gb")).read()
    loaded, _ = parse_sequences(text, "aves5.gb")
    names = {f.name for f in loaded[0].features}
    assert {"COX1", "CYTB", "ND5", "rrnL"} <= names


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for t in tests:
        try:
            t()
            print("PASS", t.__name__)
            ok += 1
        except Exception as exc:  # noqa: BLE001
            import traceback
            print("FAIL", t.__name__, repr(exc))
            traceback.print_exc()
    print(f"{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)
