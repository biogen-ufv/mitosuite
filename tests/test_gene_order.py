"""Known-answer tests for the Gene Order & Rearrangements tools (CREx, qGO, qMGR, Gene Order,
Reorienter). Run inside the app container:  python tests/test_gene_order.py
(no pytest needed; also collected by pytest if available)."""
import io
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from Bio import SeqIO  # noqa: E402
from Bio.SeqFeature import FeatureLocation, SeqFeature  # noqa: E402

import app_crexlike as cx  # noqa: E402
import app_mauve as am  # noqa: E402
import app_mito_order as mo  # noqa: E402
import app_qgo as qg  # noqa: E402
import app_qmgr as qm  # noqa: E402
import app_reorder as ro  # noqa: E402
from common import gene_order as go  # noqa: E402

DATA = os.path.join(ROOT, "tests", "smoke", "data")
HUMAN = os.path.join(DATA, "homo_sapiens-mitNC_012920.gb")

V = ["+COX1", "+COX2", "+ATP8", "+ATP6", "+COX3", "+ND3", "+ND4L", "+ND4", "+ND5", "-ND6",
     "+CYTB", "+rrnS", "+rrnL", "+ND1", "+ND2"]


def inv(g):
    return ("-" if g[0] == "+" else "+") + g[1:]


def invert(lst, i, j):
    return lst[:i] + [inv(g) for g in reversed(lst[i:j])] + lst[j:]


ROT = V[5:] + V[:5]
RC = [inv(g) for g in reversed(V)]
INV1 = invert(V, 3, 6)
TRANSP = V[:2] + V[5:8] + V[2:5] + V[8:]
T = [(g[1:], -1 if g[0] == "-" else 1) for g in V]


def crex(a, b):
    al, _, _ = cx.align_circular_genomes(a, b)
    _, total, events = cx.solve_crex_trajectory(a, al)
    return total, events


# ---------------------------------------------------------------- common/gene_order
def test_dcj():
    t = lambda x: cx._to_tuples(x)  # noqa: E731
    assert go.dcj_distance(t(V), t(ROT)) == 0
    assert go.dcj_distance(t(V), t(RC)) == 0
    assert go.dcj_distance(t(V), t(INV1)) == 1
    assert go.dcj_distance(t(V), t(TRANSP)) == 2          # a transposition = 2 DCJ operations
    assert go.dcj_distance(t(V), t(invert(invert(V, 2, 6), 8, 12))) == 2
    assert go.dcj_distance(t(INV1), t(V)) == go.dcj_distance(t(V), t(INV1))


def test_normalize():
    tr = cx._to_tuples
    n = go.normalize(tr(V), "COX1")
    assert go.normalize(tr(ROT), "COX1") == n and go.normalize(tr(RC), "COX1") == n
    assert go.normalize(tr(RC), None) == go.normalize(tr(ROT), None)


# ---------------------------------------------------------------- CREx
def test_crex_same_order_is_zero():
    assert crex(V, ROT)[0] == 0
    assert crex(V, RC)[0] == 0


def test_crex_single_events():
    assert crex(V, INV1) == (1, {"Inversion": 1, "Transposition": 0, "InvTransposition": 0, "Unresolved": 0})
    assert crex(V, TRANSP)[0] == 1
    m = cx.compute_crex_distance_matrix({"a": V, "b": ROT, "c": RC, "d": INV1})
    assert m.loc["a", "b"] == 0 and m.loc["a", "c"] == 0 and m.loc["a", "d"] == 1


# ---------------------------------------------------------------- qGO
def test_qgo_same_order_one_got():
    u = {"a": T, "b": T[5:] + T[:5], "c": go.flip(T)}
    metrics, _, _, _, dist, _ = qg.calculate_qgo_full(u)
    assert metrics["Unique GOTs (S)"] == 1
    assert qg.calculate_breakpoint_distance(T, go.flip(T)) == 0.0


def test_qgo_inversion_is_new_got():
    t_inv = cx._to_tuples(INV1)
    metrics, *_ = qg.calculate_qgo_full({"a": T, "b": t_inv})
    assert metrics["Unique GOTs (S)"] == 2
    assert 0 < qg.calculate_breakpoint_distance(T, t_inv) < 1


# ---------------------------------------------------------------- qMGR
# reference ("benchmark") and example orders of the original qMGR repository (zhanglab2019/qMGR)
QMGR_BENCH = "D-loop,F,12S,V,16S,L1,ND1,I,Q,M,ND2,W,A,N,C,Y,COX1,S1,D,COX2,K,ATP8,ATP6,COX3,G,ND3,R,ND4L,ND4,H,S2,L2,ND5,ND6,E,CYTB,T,P"


def _plus(order):
    return [(g, 1) for g in order.split(",")]


def test_qmgr_matches_original_definition():
    ref = _plus(QMGR_BENCH)
    # L2,T,P moved after the D-loop: 10 changed neighbour relations (worked out by hand)
    moved = _plus("D-loop,L2,T,P,F,12S,V,16S,L1,ND1,I,Q,M,ND2,W,A,N,C,Y,COX1,S1,D,COX2,K,ATP8,ATP6,"
                  "COX3,G,ND3,R,ND4L,ND4,H,S2,ND5,ND6,E,CYTB")
    assert sum(qm.qmgr_gene_scores(ref, moved).values()) == 10
    # duplicated M (M, M): 2, as qMGR.pl (copies compared under the same name)
    dup = [(g if not (g == "M" and i > 9) else "M_2", 1) for i, (g, _) in enumerate(_plus(
        "D-loop,F,12S,V,16S,L1,ND1,I,Q,M,M,ND2,W,A,N,C,Y,COX1,S1,D,COX2,K,ATP8,ATP6,COX3,G,ND3,R,ND4L,"
        "ND4,H,S2,L2,ND5,ND6,E,CYTB,T,P"))]
    assert sum(qm.qmgr_gene_scores(ref, dup).values()) == 2
    # a missing reference gene scores 2, plus its two former neighbours now differ (1 + 1)
    miss = [x for x in ref if x[0] != "W"]
    sc = qm.qmgr_gene_scores(ref, miss)
    assert sc["W"] == 2 and sum(sc.values()) == 4
    # same order, other start / other strand: 0
    assert sum(qm.qmgr_gene_scores(ref, ref[7:] + ref[:7]).values()) == 0
    assert sum(qm.qmgr_gene_scores(ref, go.flip(ref)).values()) == 0
    # inverted block without strand information is still detected (direction of neighbours)
    inv_block = ref[:20] + list(reversed(ref[20:24])) + ref[24:]
    assert sum(qm.qmgr_gene_scores(ref, inv_block).values()) > 0


def test_qmgr_tables():
    g = {"a": T, "b": T[5:] + T[:5], "c": go.flip(T), "d": cx._to_tuples(INV1)}
    df = qm.calculate_qmgr_full(g, "a", False).set_index("Genome")
    assert df.loc[["a", "b", "c"], "RS (rearrangement score)"].eq(0).all()
    assert df.loc["d", "RS (rearrangement score)"] > 0
    rf = qm.calculate_rf_per_gene(g, "a", False).set_index("Gene")
    assert rf["Rearrangement Frequency (RF)"].between(0, 1).all()
    assert qm.resolve_reference(g, qm.MOST_FREQUENT) in ("a", "b", "c")


def test_qmgr_gene_filters():
    gb = open(HUMAN, "rb").read()
    pcg = list(qm.parse_multi_gbk_advanced(gb, "PCGs Only").values())[0]
    assert len(pcg) == 13 and all(not g.startswith(("trn", "rrn")) for g, _ in pcg)
    assert len(list(qm.parse_multi_gbk_advanced(gb, "PCGs + rRNAs").values())[0]) == 15
    assert len(list(qm.parse_multi_gbk_advanced(gb, "tRNAs Only").values())[0]) == 22
    allg = list(qm.parse_multi_gbk_advanced(gb, "All").values())[0]
    assert len(allg) == 38 and len({g for g, _ in allg}) == 38


# ---------------------------------------------------------------- qGO (Shi et al. 2024)
QGO_REF = ("ND1,trnI,trnQ,trnM,ND2,trnW,trnA,trnN,trnC,trnY,COX1,trnS2,trnD,COX2,trnK,ATP8,ATP6,COX3,"
           "trnG,ND3,trnR,ND4L,ND4,trnH,trnS1,trnL1,ND5,ND6,trnE,CYTB,trnT,trnP,CR,trnF,rrnS,trnV,rrnL,trnL2")


def _qgo(order):
    return [(g, 1) for g in order.split(",")]


def _move(order, gene, after):
    lst = [g for g in order if g[0] != gene]
    i = next(k for k, g in enumerate(lst) if g[0] == after)
    return lst[:i + 1] + [next(g for g in order if g[0] == gene)] + lst[i + 1:]


def _qgo_score(a, b):
    return sum(qg.qgo_pair_gene_scores(qg.qgo_prepare(a), qg.qgo_prepare(b)).values())


def test_qgo_shi_scores():
    ref = _qgo(QGO_REF)
    assert _qgo_score(ref, ref[10:] + ref[:10]) == 0          # other start
    assert _qgo_score(ref, go.flip(ref)) == 0                 # other strand
    assert _qgo_score(ref, _move(ref, "trnW", "trnI")) == 1   # moved within region 1
    assert _qgo_score(ref, _move(ref, "trnW", "trnC")) == 2   # region 1 -> region 2 (adjacent)
    assert _qgo_score(ref, _move(ref, "trnW", "COX3")) == 3   # region 1 -> region 3
    one_inv = [(g, -s) if g == "COX3" else (g, s) for g, s in ref]
    assert _qgo_score(ref, one_inv) == 1                      # same place, other strand
    assert _qgo_score(ref, [g for g in ref if g[0] != "trnW"]) == 1   # missing gene


def test_qgo_shi_tables():
    ref = _qgo(QGO_REF)
    g = {"a": ref, "b": ref[5:] + ref[:5], "c": _move(ref, "trnW", "COX3")}
    dist, rs, rf, types = qg.calculate_qgo_shi(g)
    assert len(types) == 2
    assert dist.loc["a", "b"] == 0 and dist.loc["a", "c"] == 3 and dist.loc["c", "b"] == 3
    rs = rs.set_index("Genome")["RS (mean qGO score vs. other genomes)"]
    assert rs["a"] == 1.5 and rs["c"] == 3.0
    rf = rf.set_index("Gene")["RF (mean score over genome pairs)"]
    assert rf["trnW"] == 2.0 and rf["COX1"] == 0


# ---------------------------------------------------------------- Gene Order
def _with_feature(feat):
    rec = SeqIO.read(HUMAN, "genbank")
    rec.features.append(feat)
    buf = io.StringIO()
    SeqIO.write(rec, buf, "genbank")
    return buf.getvalue()


def test_gene_order_origin_labels():
    ol = SeqFeature(FeatureLocation(5720, 5750, -1), type="rep_origin",
                    qualifiers={"note": ["origin of L-strand replication"]})
    sd, _ = mo.extract_species_data(_with_feature(ol))
    assert "OL" in [f["name"] for f in sd[0]["features"]]


def test_gene_order_haplotypes_rotation_invariant():
    txt = open(HUMAN).read()
    rec = SeqIO.read(io.StringIO(txt), "genbank")
    rot = ro.rotate_gbk(rec, int(ro.find_feature_by_name(rec, "COX1").location.start))
    rot.annotations["organism"] = "Rotated copy"
    buf = io.StringIO()
    SeqIO.write([rec, rot], buf, "genbank")
    sd, _ = mo.extract_species_data(buf.getvalue(), min_spacer_len=10_000)  # no spacers
    deduped, _ = mo.deduplicate_species(sd)
    assert len(deduped) == 1


# ---------------------------------------------------------------- Reorienter
def test_reorder_find_exact_names():
    rec = SeqIO.read(HUMAN, "genbank")
    assert ro.find_feature_by_name(rec, "ND4").qualifiers["gene"][0] == "ND4"
    assert ro.find_feature_by_name(rec, "COI").qualifiers["gene"][0] == "COX1"
    assert ro.find_feature_by_name(rec, "trnL") is not None


def test_reorder_minus_strand_split():
    rec = SeqIO.read(HUMAN, "genbank")
    nd6 = next(f for f in rec.features if f.type == "CDS" and f.qualifiers.get("gene") == ["ND6"])
    seq_before = str(nd6.extract(rec.seq))
    mid = int(nd6.location.start) + 100          # split ND6 (minus strand) by the new origin
    new = ro.rotate_gbk(rec, mid)
    nd6b = next(f for f in new.features if f.type == "CDS" and f.qualifiers.get("gene") == ["ND6"])
    assert str(nd6b.extract(new.seq)) == seq_before


# ---------------------------------------------------------------- Mauve
def _backbone(rows):
    import pandas as pd
    cols = [f"seq{i}_{s}" for i in range(len(rows[0]) // 2) for s in ("leftend", "rightend")]
    return pd.DataFrame(rows, columns=cols)


def test_mauve_distances():
    # genome 1 = genome 0 read on the other strand; genome 2 = genome 0 with segment B inverted;
    # genome 3 = genome 0 with segment B moved after C
    df = _backbone([
        [1, 1000, -9001, -10000, 1, 1000, 1, 1000],          # A
        [1001, 4000, -6001, -9000, -1001, -4000, 3001, 6000],  # B
        [4001, 7000, -3001, -6000, 4001, 7000, 1001, 4000],    # C
        [7001, 10000, -1, -3000, 7001, 10000, 7001, 10000],    # D
    ])
    m = am.calculate_distance_matrices(df, 4)
    dcj, content = m[am.DIST_DCJ], m[am.DIST_CONTENT]
    assert dcj[0, 1] == 0 and content[0, 1] == 0
    assert dcj[0, 2] == 1 and dcj[0, 3] == 2


def test_mauve_newick():
    import numpy as np
    from Bio import Phylo
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    z = linkage(squareform(np.array([[0, 0, 1], [0, 0, 1], [1, 1, 0]], float)), "average")
    nw = am.scipy_to_newick(z, ["Homo sapiens", "B (x)", "C"])
    assert nw.count(";") == 1 and nw.endswith(";")
    tree = Phylo.read(io.StringIO(nw), "newick")
    assert abs(tree.distance("Homo sapiens", "C") - 1.0) < 1e-9
    z0 = linkage(squareform(np.zeros((3, 3))), "average")
    assert am.scipy_to_newick(z0, ["A", "B", "C"]).count(";") == 1


# ---------------------------------------------------------------- Leu/Ser tRNA subtypes
def _ls_names(path):
    from common.genes import feature_name, infer_leu_ser_anticodons
    out = []
    for rec in SeqIO.parse(path, "genbank"):
        infer_leu_ser_anticodons(rec)
        out.append({(f.type, int(f.location.start) + 1): feature_name(f) for f in rec.features
                    if f.type in ("tRNA", "gene") and feature_name(f).startswith(("trnL", "trnS"))})
    return out


def test_leu_ser_naming_conventions():
    from common.genes import canonical
    # HGNC / RefSeq vertebrate numbering is the reverse of the MitoSuite (MITOS) convention
    assert canonical("TRNL1") == "trnL2" and canonical("MT-TL2") == "trnL1"
    assert canonical("TRNS1") == "trnS2" and canonical("MTTS2") == "trnS1"
    assert canonical("trnL1") == "trnL1" and canonical("L2") == "trnL2"
    # human RefSeq: TRNL1 = Leu(UUR) etc.; the gene feature (no anticodon) agrees with the tRNA
    h = _ls_names(HUMAN)[0]
    assert h[("tRNA", 3230)] == h[("gene", 3230)] == "trnL2"
    assert h[("tRNA", 12266)] == h[("gene", 12266)] == "trnL1"
    assert h[("tRNA", 7446)] == "trnS2" and h[("tRNA", 12207)] == "trnS1"
    # /codon_recognized only
    c = _ls_names(os.path.join(DATA, "NC_025580.1.gb"))[0]
    assert c[("tRNA", 2715)] == "trnL2" and c[("tRNA", 11765)] == "trnL1" and c[("tRNA", 6936)] == "trnS2"


def test_leu_ser_inferred_from_sequence():
    import shutil
    if not shutil.which("aragorn"):
        print("  (skipped: aragorn not installed)")
        return
    p = _ls_names(os.path.join(DATA, "NC_024682.1.gb"))[0]       # product="tRNA-Leu" only
    assert p[("tRNA", 2697)] == "trnL2" and p[("tRNA", 11757)] == "trnL1" and p[("tRNA", 6920)] == "trnS2"
    # mixed dataset: every genome ends up with numbered Leu/Ser tRNAs only
    for genes in go.parse_gene_orders(open(os.path.join(DATA, "aves5.gb"), "rb").read()).values():
        names = {g for g, _ in genes}
        assert not names & {"trnL", "trnS", "trnL_2", "trnS_2"}, names
        assert {"trnL1", "trnL2", "trnS2"} <= names


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
