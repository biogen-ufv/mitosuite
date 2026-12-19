"""Second control region of birds (rCR2): found from the genome's own gene order, not from the references' votes."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ringmap.features import Feature, reverse_complement, rotate
from ringmap.pipeline import control_region

KIND = {"CYTB": "CDS", "ND6": "CDS", "rrnS": "rRNA"}
BIRD = [("CYTB", 1100), ("trnT", 70), (None, 1400), ("trnP", 70), ("ND6", 520), ("trnE", 70), (None, 210),
        ("trnF", 70), ("rrnS", 980), ("trnV", 70)]
REFS_ONLY_SECOND = [["CYTB", "trnT", "trnP", "ND6", "trnE", "CR", "trnF", "rrnS", "trnV"]] * 3


def genome(parts):
    rnd = random.Random(1)
    feats, pos = [], 0
    for name, n in parts:
        if name:
            feats.append(Feature(KIND.get(name, "tRNA"), name, pos, n, 1))
        pos += n
    return "".join(rnd.choices("ACGT", k=pos)), feats


def regions(seq, feats, orders=None, gcode=2):
    return {f.name: f.length for f in control_region(seq, feats, True, 300, gcode, orders=orders)}


WANT = {"control region": 1400, "control region 2 (rCR2)": 210}


def test_rcr2_does_not_depend_on_the_references():
    seq, feats = genome(BIRD)
    for orders in (None, [["CYTB", "trnT", "trnP", "ND6", "trnE", "trnF"]] * 10, REFS_ONLY_SECOND,
                   [["CYTB", "trnT", "CR", "trnP", "ND6", "trnE", "trnF"]] * 3):
        assert regions(seq, feats, orders) == WANT


def test_rcr2_on_either_strand_and_any_origin():
    seq, feats = genome(BIRD)
    assert regions(*rotate(seq, feats, 1900)) == WANT            # origin inside the first region
    assert regions(*reverse_complement(*genome(BIRD))) == WANT


def test_missing_flanking_trna():
    seq, feats = genome(BIRD)
    assert "control region 2 (rCR2)" in regions(seq, [f for f in feats if f.name != "trnE"])


def test_other_gene_orders_unchanged():
    ancestral = [("CYTB", 1100), ("trnT", 70), ("trnP", 70), ("ND6", 520), ("trnE", 70), (None, 1200),
                 ("trnF", 70), ("rrnS", 980)]
    assert regions(*genome(ancestral)) == {"control region": 1200}
    mammal = [("ND6", 520), ("trnE", 70), ("CYTB", 1100), ("trnT", 70), (None, 600), ("trnP", 70), (None, 1100),
              ("trnF", 70), ("rrnS", 980)]
    assert regions(*genome(mammal)) == {"control region": 1100, "non-coding region": 600}
    short = [(n, 60 if n is None and k == 210 else k) for n, k in BIRD]          # 60 bp: too short to call
    assert regions(*genome(short)) == {"control region": 1400}


def test_uniformization_keeps_the_name():
    from app_uniformization import infer_canonical_name
    assert infer_canonical_name("control region 2 (rCR2)")[0] == "rCR2"
    assert infer_canonical_name("control region")[0] == "D-loop"
