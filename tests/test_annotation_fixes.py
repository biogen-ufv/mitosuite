"""Feature table (.tbl), tRNA completeness, OriL and genes across the origin."""
import unittest

import pandas as pd
from Bio.Seq import Seq
from Bio.SeqFeature import AfterPosition, BeforePosition, CompoundLocation, SeqFeature, SimpleLocation as Loc
from Bio.SeqRecord import SeqRecord

import app_basicstats as bs
import app_reorder as ro
import app_tbl as tbl


def record(feats, length=4000):
    return SeqRecord(Seq("ACGTTGCA" * (length // 8)), id="x", name="x", features=feats,
                     annotations={"molecule_type": "DNA", "topology": "circular", "organism": "A b"})


def trna(loc, name):
    return SeqFeature(loc, type="tRNA", qualifiers={"product": [name]})


ACROSS = CompoundLocation([Loc(3960, 4000, 1), Loc(0, 30, 1)])
ACROSS_MINUS = CompoundLocation([Loc(0, 30, -1), Loc(3960, 4000, -1)])


class Tbl(unittest.TestCase):
    def test_intervals(self):
        r = record([trna(ACROSS, "tRNA-Met"), trna(ACROSS_MINUS, "tRNA-Phe"),
                    SeqFeature(Loc(BeforePosition(100), AfterPosition(400), 1), type="CDS"),
                    SeqFeature(Loc(BeforePosition(500), 800, -1), type="CDS"), trna(Loc(899, 970, -1), "tRNA-Pro")])
        lines = [x for x in tbl.gbk_to_tbl(r.format("genbank")).splitlines() if x[0].isdigit() or x[0] == "<"]
        self.assertEqual(lines, ["3961\t4000\ttRNA", "1\t30", "30\t1\ttRNA", "4000\t3961", "<101\t>400\tCDS",
                                 "800\t>501\tCDS", "970\t900\ttRNA"])

    def test_gff(self):
        g = "##sequence-region s 1 4000\ns\tx\ttRNA\t3961\t4030\t.\t{}\t.\tproduct=tRNA-Met"
        self.assertIn("3961\t4000\ttRNA\n1\t30\n", tbl.gff_to_tbl(g.format("+")))
        self.assertIn("30\t1\ttRNA\n4000\t3961\n", tbl.gff_to_tbl(g.format("-")))

    def test_trna_names(self):
        for text, want in [("tRNA-Asx", "Xxx"), ("tRNA-Leu", "Leu"), ("trnS2", "Ser"), ("trnA", "Ala"),
                           ("tRNA-Ser (GCU)", "Ser"), ("transfer RNA alanine", "Ala"), ("tRNALeu", "Leu"),
                           ("trnL2(uur)", "Leu"), ("conserved tRNA", "Xxx"), ("tRNA-Leu2", "Leu")]:
            self.assertEqual(tbl.format_trna_product({"product": [text]}), f"tRNA-{want}", text)


class Completeness(unittest.TestCase):
    def check(self, trnas):
        rows = [("CDS", g) for g in bs.CORE_GENES_DEFAULT] + [("tRNA", t) for t in trnas] + \
               [("rRNA", r) for r in ("rrnS", "rrnL")]
        df = pd.DataFrame([{"Accession": "x", "Species": "s", "Feature": f, "Gene": g} for f, g in rows])
        return bs.check_gene_completeness(df).iloc[0]

    def test_subtypes(self):
        full = bs.CORE_TRNAS_DEFAULT
        base = [t for t in full if t[:4] not in ("trnL", "trnS")]
        self.assertEqual(self.check(full)["tRNA Missing"], "None")
        self.assertEqual(self.check([t for t in full if t not in ("trnL1", "trnS2")])["tRNA Missing"], "trnL1, trnS2")
        self.assertEqual(self.check(base + ["trnL", "trnL", "trnS", "trnS"])["tRNA Missing"], "None")
        r = self.check(base + ["trnL", "trnS1", "trnS"])
        self.assertEqual(r["tRNA Missing"], "trnL1 or trnL2")
        self.assertIn("21/22", r["tRNA Found"])
        self.assertEqual(self.check(base + ["trnS1", "trnS2"])["tRNA Missing"], "trnL1, trnL2")


class Features(unittest.TestCase):
    def test_oril(self):
        f = lambda note: bs.identify_feature_type(SeqFeature(Loc(0, 30, 1), type="rep_origin", qualifiers={"note": [note]}))
        self.assertEqual(f("L-strand origin of replication"), "OTHER")
        self.assertEqual(f("control region"), "D-loop")

    def test_start_across_origin(self):
        for loc, want in [(ACROSS, 3960), (ACROSS_MINUS, 3960), (Loc(10, 90, 1), 10),
                          (CompoundLocation([Loc(5, 9, 1), Loc(20, 40, 1)]), 5),
                          (CompoundLocation([Loc(3000, 3100, 1), Loc(3900, 4000, 1), Loc(0, 30, 1)]), 3000)]:
            self.assertEqual(ro.feature_start(SeqFeature(loc, type="CDS"), 4000), want)
        r = record([trna(ACROSS, "tRNA-Met")])
        new = ro.rotate_gbk(r, ro.feature_start(r.features[0], 4000))
        self.assertEqual(str(new.features[0].location), "[0:70](+)")
        self.assertEqual(new.features[0].extract(new.seq), r.features[0].extract(r.seq))
        r = record([trna(ACROSS_MINUS, "tRNA-Phe")])
        new = ro.rotate_gbk(r, 3960)
        self.assertEqual(str(new.features[0].location), "[0:70](-)")
        self.assertEqual(new.features[0].extract(new.seq), r.features[0].extract(r.seq))


if __name__ == "__main__":
    unittest.main()
