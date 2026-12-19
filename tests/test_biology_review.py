"""Biological checks of the MitoSuite tools: variant calling on the rCRS, region labels, database
annotation, canonical gene names."""
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from Bio import SeqIO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app_snp  # noqa: E402

RCRS = ROOT / "data" / "homo_sapiens-mitNC_012920.gb"


@pytest.fixture(scope="module")
def rcrs():
    rec = next(SeqIO.parse(str(RCRS), "genbank"))
    return rec, str(rec.seq).upper()


def _sample(ref: str) -> str:
    s = list(ref)
    s[3242] = "G"            # m.3243A>G (MELAS)
    s[9999] = "N"            # missing base in the sample: not a variant
    del s[5999]              # m.6000 deletion
    return "".join(s)


def _calls(variants):
    return {(v["position"], v["ref"], v["alt"]) for v in variants}


@pytest.mark.skipif(not app_snp.is_minimap2_available(), reason="minimap2 not installed")
def test_minimap2_calls_on_rcrs_rotated_sample(rcrs):
    rec, ref = rcrs
    assert ref[3106] == "N"                                     # rCRS placeholder at 3107
    sample = _sample(ref)
    sample = sample[8000:] + sample[:8000]                      # starts elsewhere on the circle
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "ref.fa").write_text(f">rCRS\n{ref}\n")
        (d / "s.fa").write_text(f">s1\n{sample}\n")
        assert app_snp.run_minimap2_align(d / "ref.fa", d / "s.fa", d / "o.sam")
        calls = _calls(app_snp.parse_sam_for_variants(d / "o.sam", ref))
    assert (3243, "A", "G") in calls
    assert any(p == 6000 and r != "-" and a == "-" for p, r, a in calls)
    assert not any(p in (3107, 10000) for p, _, _ in calls)     # N on either side is missing data
    assert len(calls) == 2


def test_hard_clip_does_not_shift_and_secondary_skipped(tmp_path):
    ref = "ACGTACGTAC" * 10
    read = ref[20:40]
    read_mut = read[:5] + ("T" if read[5] != "T" else "A") + read[6:]
    sam = tmp_path / "x.sam"
    sam.write_text("@SQ\tSN:r\tLN:100\n"
                   f"q\t2048\tr\t21\t60\t5H20M\t*\t0\t0\t{read_mut}\t*\n"
                   f"q\t256\tr\t51\t60\t20M\t*\t0\t0\t{read_mut}\t*\n")
    calls = app_snp.parse_sam_for_variants(sam, ref)
    assert [(c["position"], c["alt"]) for c in calls] == [(26, read_mut[5])]


def test_minimap2_is_required(monkeypatch, tmp_path):
    """No fallback caller: without minimap2 the page stops; a failing run is reported, not replaced."""
    assert not hasattr(app_snp, "pairwise_extract_variants_aligner")
    src = (ROOT / "app_snp.py").read_text()
    assert "PairwiseAligner" not in src and "minimap2 is not installed" in src
    errs = []
    monkeypatch.setattr(app_snp.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("minimap2")))
    assert not app_snp.run_minimap2_align(tmp_path / "r.fa", tmp_path / "q.fa", tmp_path / "o.sam", errs)
    assert errs and "minimap2" in errs[0]


def test_unaligned_queries_detected(tmp_path):
    sam = tmp_path / "x.sam"
    sam.write_text("@SQ\tSN:r\tLN:100\nok\t0\tr\t1\t60\t4M\t*\t0\t0\tACGT\t*\n"
                   "sup\t2048\tr\t1\t60\t4M\t*\t0\t0\tACGT\t*\nnone\t4\t*\t0\t0\t*\t*\t0\t0\tACGT\t*\n")
    assert app_snp.sam_mapped_queries(sam) == {"ok", "sup"}


def test_region_labels_from_the_reference(rcrs):
    rec, _ = rcrs
    assert app_snp.classify_feature_with_name(rec, 3243, True).startswith("tRNA:")
    assert app_snp.classify_feature_with_name(rec, 16100, True) == "D-loop"
    assert app_snp.classify_feature_with_name(rec, 300, True) == "D-loop"     # D-loop across the origin
    other = rec[:16000]                                       # another reference: no rCRS hard-coding
    other.features = [f for f in rec.features if f.type == "CDS"]
    assert app_snp.classify_feature_with_name(other, 16010, False) == "intergenic"


def test_hgvs_strings():
    f = app_snp.format_mutation_string
    assert f(pd.Series({"position": 3243, "ref": "A", "alt": "G"})) == "m.3243A>G"
    assert f(pd.Series({"position": 302, "ref": "-", "alt": "C"})) == "m.302_303insC"
    assert f(pd.Series({"position": 8281, "ref": "CCCCCTCTA", "alt": "-"})) == "m.8281_8289delCCCCCTCTA"
    assert f(pd.Series({"position": 3271, "ref": "T", "alt": "-"})) == "m.3271delT"


def test_builtin_databases_annotate_melas():
    db = app_snp.load_annotation_db.__wrapped__("") if hasattr(app_snp.load_annotation_db, "__wrapped__") \
        else app_snp.load_annotation_db("")
    assert db["mutation"].is_unique and len(db) > 1000
    row = db[db["mutation"] == "m.3243A>G"]
    assert not row.empty and row.drop(columns="mutation").notna().any(axis=1).all()


def test_ringmap_rotation_keeps_frameshift():
    """A frameshift (nucleotides skipped by the CDS, e.g. bird/turtle ND3) moves with the genome when
    RingMap rotates it to the anchor gene or reverse-complements it."""
    import random

    from ringmap.features import Feature, feature_seq, reverse_complement, rotate, to_location
    random.seed(1)
    L = 1000
    seq = "".join(random.choice("ACGT") for _ in range(L))
    for strand in (1, -1):
        f = Feature("CDS", "ND3", 900, 200, strand, evidence={"skip": [(990, 1)]})   # across the origin
        before = feature_seq(seq, f)
        s2, (g,) = rotate(seq, [f], 950)
        assert feature_seq(s2, g) == before and g.evidence["skip"] == [(40, 1)]
        assert 40 not in {i for p in to_location(g, L).parts for i in range(int(p.start), int(p.end))}
        s3, (h,) = reverse_complement(s2, [g])
        assert feature_seq(s3, h) == before


@pytest.mark.parametrize("module", ["app_reorder", "app_uniformization"])
def test_genbank_rotation_keeps_joins(module):
    """Rotating a GenBank record keeps a frameshift join, and a gene cut by the new origin keeps its
    5'->3' order on both strands."""
    import importlib
    import random

    from Bio.Seq import Seq
    from Bio.SeqFeature import CompoundLocation, SeqFeature
    from Bio.SeqFeature import SimpleLocation as FL
    from Bio.SeqRecord import SeqRecord
    mod = importlib.import_module(module)
    rot = mod.rotate_gbk if module == "app_reorder" else mod.rotate_record
    random.seed(2)
    L = 1000
    seq = "".join(random.choice("ACGT") for _ in range(L))
    for strand in (1, -1):
        for cut in (500, 920, 50):
            parts = [FL(900, 950, strand), FL(951, 1000, strand), FL(0, 100, strand)]
            r = SeqRecord(Seq(seq), id="x", annotations={"molecule_type": "DNA", "topology": "circular"})
            r.features = [SeqFeature(FL(0, L, 1), type="source"),
                          SeqFeature(CompoundLocation(parts if strand == 1 else parts[::-1]), type="CDS")]
            before = str(r.features[1].extract(r.seq))
            r2 = rot(r, cut)
            cds = next(f for f in r2.features if f.type == "CDS")
            assert str(cds.extract(r2.seq)) == before, (strand, cut)


# ---------------------------------------------------------------- haplogroups (app_geo)
from common import haplogroups as hgc  # noqa: E402

needs_haplogrep = pytest.mark.skipif(not hgc.available(), reason="HaploGrep 3 not installed")


def test_mutation_notation_to_haplogrep():
    t = hgc.to_haplogrep
    assert t("m.3243A>G") == ["3243G"]
    assert t("m.8281_8284del") == ["8281d", "8282d", "8283d", "8284d"]
    assert t("m.310delT") == ["310d"]
    assert t("m.302_303insC") == ["302.1C"]
    assert t("315.1C") == ["315.1C"] and t("263g") == ["263G"] and t("523d") == ["523d"]
    assert t("m.3107N>A") == ["3107A"] and t("m.100A>N") == [] and t("m.NoneNone") == [] and t("foo") == []


def test_range_parsing():
    assert hgc.parse_range("16024-16569; 1-576") == "16024-16569;1-576"
    with pytest.raises(ValueError):
        hgc.parse_range("1-20000")


@needs_haplogrep
def test_lineage_rooted_at_mt_mrca():
    """The rCRS tree file is nested from H2a2a1 outwards; ancestors must follow the real phylogeny."""
    assert hgc.lineage("H1")[:6] == ["H1", "H", "HV", "R0", "R", "N"]
    assert hgc.lineage("H2a2a1")[-1] == "mt-MRCA" and "L3" in hgc.lineage("H2a2a1")
    assert hgc.lineage("L0a1")[-2:] == ["L0", "mt-MRCA"]
    assert "L0" not in hgc.lineage("L1b")


@needs_haplogrep
def test_one_common_variant_is_not_a_haplogroup():
    """m.4769A>G alone (present in nearly everyone outside H2a) gives a low-quality fit only; full
    profiles are classified with high quality."""
    import app_geo

    h1 = ["m.263A>G", "m.750A>G", "m.1438A>G", "m.3010G>A", "m.4769A>G", "m.8860A>G", "m.15326A>G"]
    j1c = ("73A>G 185G>A 228G>A 263A>G 295C>T 462C>T 482T>C 489T>C 750A>G 1438A>G 2706A>G 3010G>A "
           "4216T>C 4769A>G 7028C>T 8860A>G 10398A>G 11251A>G 11719G>A 12612A>G 13708G>A 14766C>T "
           "14798T>C 15326A>G 15452C>A 16069C>T 16126T>C").split()
    df = pd.DataFrame({"seq_id": ["only4769"] + ["h1"] * len(h1) + ["j"] * len(j1c),
                       "mutation": ["m.4769A>G"] + h1 + [f"m.{m}" for m in j1c]})
    samples, bad = app_geo.samples_from_table(df)
    assert not bad and set(samples) == {"only4769", "h1", "j"}
    res = {r["SampleID"]: r for r in hgc.classify(samples)}
    assert res["only4769"]["Quality"] < hgc.MIN_QUALITY
    assert "263G" in res["only4769"]["Not_Found_Polys"]
    assert res["h1"]["Haplogroup"] == "H1" and res["h1"]["Quality"] >= hgc.HIGH_QUALITY
    assert res["j"]["Haplogroup"].startswith("J1c") and res["j"]["Quality"] >= hgc.HIGH_QUALITY


@needs_haplogrep
def test_regional_table_uses_closest_ancestor():
    import app_geo

    geo = pd.DataFrame({"haplogroup": ["H", "H"], "region": ["West Europe", "Africa"], "frequency": [41.0, 17.0]})
    node, table = app_geo.regional(geo, "H1a")
    assert node == "H" and list(table["region"]) == ["West Europe", "Africa"]
    assert app_geo.regional(geo, "L0a1")[0] is None


@pytest.mark.parametrize("path", [RCRS, ROOT / "tests" / "smoke" / "data" / "NC_025580.1.gb"])
def test_uniformization_leu_ser_convention(path):
    """Uniformization names Leu/Ser by codon family in the MitoSuite convention (Leu1 = CUN, Leu2 = UUR,
    Ser1 = AGN, Ser2 = UCN), whatever the file's numbering (HGNC TRNL1 = UUR)."""
    import copy
    import io

    import app_uniformization as U

    recs = list(SeqIO.parse(str(path), "genbank"))
    out, _, _ = U.apply_substitutions(copy.deepcopy(recs), U.DEFAULT_GENE_MAP, anchor_trna_phe=False)
    res = next(SeqIO.parse(io.StringIO(out), "genbank"))
    names = [f.qualifiers.get("gene", f.qualifiers.get("product"))[0] for f in res.features if f.type == "tRNA"]
    ls = [n for n in names if n[5:8] in ("Leu", "Ser")]
    assert ls == ["tRNA-Leu2", "tRNA-Ser2", "tRNA-Ser1", "tRNA-Leu1"]      # genome order in vertebrates
    assert "inferred_anticodon" not in out


def test_uniformization_does_not_guess_leu_ser():
    import app_uniformization as U

    assert U.infer_canonical_name("tRNA-Leu", {})[1] is True                 # subtype unknown: ambiguous
    assert U.infer_canonical_name("TRNL1", {})[0] == "tRNA-Leu2"            # HGNC TRNL1 = UUR
    assert U.infer_canonical_name("trnL1", {})[0] == "tRNA-Leu1"            # MITOS trnL1 = CUN
    assert U.infer_canonical_name("tRNA-Leu", {"anticodon": ["(pos:1..3,aa:Leu,seq:tag)"]})[0] == "tRNA-Leu1"
    assert U.infer_canonical_name("tRNA-Ser", {"codon_recognized": ["UCN"]})[0] == "tRNA-Ser2"
    assert U.infer_canonical_name("RNR1", {})[0] == "rrnS"


def test_uniformization_reads_anticodon_in_name():
    """tRNA-Phe(gaa) is Phe: the old rule stripped punctuation and took the first letter (Pro), turning the
    WANCY block into Thr-Ala-Ala-Cys-Thr."""
    import app_uniformization as U

    ac = {"Phe": "gaa", "Trp": "tca", "Ala": "tgc", "Asn": "gtt", "Cys": "gca", "Tyr": "gta", "Gln": "ttg",
          "Asp": "gtc", "Arg": "tcg", "Glu": "ttc", "Gly": "tcc", "Thr": "tgt", "Pro": "tgg"}
    for aa, a in ac.items():
        for form in (f"tRNA-{aa}({a})", f"tRNA-{aa} ({a})", f"tRNA-{aa}-{a.upper()}"):
            assert U.infer_canonical_name(form, {})[0] == f"tRNA-{aa}", form


@pytest.mark.skipif(not __import__("shutil").which("aragorn"), reason="ARAGORN not installed")
def test_trna_identity_from_sequence_fixes_corrupted_names():
    """A file whose tRNAs were renamed by the first letter of the three-letter code (Trp -> Thr, Asn -> Ala)
    is detected and shown with the identity read from the sequence; a correct file gives no warning."""
    import copy
    import io

    import app_viewer
    from common.genes import apply_trna_identity, infer_leu_ser_anticodons, trna_identity_check

    rec = next(SeqIO.parse(str(ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb"), "genbank"))
    assert trna_identity_check(rec, 2) == []                          # correct file: nothing to say
    first = {"Phe": "Pro", "Gln": "Gly", "Trp": "Thr", "Asn": "Ala", "Tyr": "Thr", "Asp": "Ala", "Arg": "Ala",
             "Glu": "Gly"}
    bad = copy.deepcopy(rec)
    for f in bad.features:
        if f.type == "tRNA":
            aa = f.qualifiers["product"][0][5:8]
            f.qualifiers["product"] = [f"tRNA-{first.get(aa, aa)}"]
            f.qualifiers.pop("anticodon", None)
    wrong = trna_identity_check(bad, 2)
    assert {(w["name"], w["read"]) for w in wrong} >= {("trnP", "trnF"), ("trnT", "trnW"), ("trnA", "trnN"),
                                                          ("trnT", "trnY"), ("trnG", "trnQ")}
    for w in wrong:
        apply_trna_identity(w)
    infer_leu_ser_anticodons(bad, 2)
    buf = io.StringIO()
    SeqIO.write(bad, buf, "genbank")
    names = [f.name for f in app_viewer.shared_reading(buf.getvalue()).features if f.feature_type == "tRNA"]
    assert names[6:11] == ["trnW", "trnA", "trnN", "trnC", "trnY"]


def test_geo_table_markers_on_the_right_node():
    """Markers of the regional table are the branch of each haplogroup (PhyloTree 17), not of its child on
    the rCRS path (the rCRS-rooted tree file lists them one node off); indels are written, not 'None'."""
    import csv

    marks = {}
    for r in csv.DictReader(open(ROOT / "data" / "haplogroup_geo_phylotree.csv")):
        marks.setdefault(r["haplogroup"], set()).add(r["mutation"])
    assert {"m.8701G>A", "m.9540C>T", "m.10398G>A", "m.10873C>T", "m.15301A>G"} == marks["N"]
    assert marks["R"] == {"m.12705T>C", "m.16223T>C"} and marks["R0"] == {"m.73G>A", "m.11719A>G"}
    assert marks["H"] == {"m.2706G>A", "m.7028T>C"} and marks["H2"] == {"m.1438G>A"}
    assert marks["H2a"] == {"m.4769G>A"} and marks["H2a2a1"] == {"m.263G>A"}
    assert "None" not in (ROOT / "data" / "haplogroup_geo_phylotree.csv").read_text()
