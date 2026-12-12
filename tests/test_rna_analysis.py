"""Unit and integration tests for MitoSuite tRNA/rRNA consensus, LocARNA, and PDF supplements."""
from __future__ import annotations

import ast
import importlib.util
import io
import sys
import unittest
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import rna_analysis as ra  # noqa: E402

SAMPLE_CLOVERLEAF_SEQ = "GUUUAUGUAGCUUAAUUAAAGCAAAGCACUGAAAAUGCUUAGAUGGGUUUUAUUCCCAUAAACAAA"
SAMPLE_CLOVERLEAF_DB = "(((((((..((((.......)))).(((((.......))))).....(((((.......))))))))))))."[: len(SAMPLE_CLOVERLEAF_SEQ)]
# Ensure balanced test cloverleaf of exact length 70
CLOVER_SEQ = "GTTTAGGTAGCTTAATTAAAGCAAAGCACTGAAAATGCTTAGATGGGTTTTATTCCCATAAACAAAAAAA"[:70].replace("T", "U")
CLOVER_DB = "(((((((..((((......)))).(((((.......)))))....(((((.......))))))))))))."


class TestSyntaxAndWiring(unittest.TestCase):
    def test_all_modified_files_parse_cleanly(self):
        files = [
            ROOT / "common" / "rna_analysis.py",
            ROOT / "app_trna.py",
            ROOT / "app_rrna.py",
            ROOT / "common" / "bg.py",
            ROOT / "common" / "jobs.py",
            ROOT / "app_about.py",
            ROOT / "main.py",
        ]
        for path in files:
            src = path.read_text(encoding="utf-8")
            ast.parse(src, filename=str(path))

    def test_smoke_test_button_labels_and_registry_wiring(self):
        trna_src = (ROOT / "app_trna.py").read_text(encoding="utf-8")
        rrna_src = (ROOT / "app_rrna.py").read_text(encoding="utf-8")
        self.assertIn("Process & Generate 2D", trna_src)
        self.assertIn("Extract 12S and 16S", rrna_src)
        self.assertIn("Fold Secondary", rrna_src)
        self.assertIn("Evaluate Functional Integrity", rrna_src)
        self.assertIn("def evaluate_mtdna_rrna", rrna_src)
        self.assertIn("svg_for_download", rrna_src)

        bg_src = (ROOT / "common" / "bg.py").read_text(encoding="utf-8")
        jobs_src = (ROOT / "common" / "jobs.py").read_text(encoding="utf-8")
        about_src = (ROOT / "app_about.py").read_text(encoding="utf-8")
        self.assertIn('"trna":', bg_src)
        self.assertIn('"trna"', jobs_src)
        self.assertIn('"mlocarna":', about_src)
        self.assertIn('"RNAalifold":', about_src)


class TestParsersAndLocarnaUtilities(unittest.TestCase):
    def test_parse_clustal_aln_with_alifold_energy(self):
        aln = """CLUSTAL W --- LocARNA 1.9.2

S001  GGGC--AAAUCCC
S002  GAGC--AAAUUCC
S003  AGGC--AAAGCCU
alifold ((((..)))). (-12.50 = -8.20 + -4.30)
"""
        # Adjust alifold length to 13
        aln = aln.replace("((((..)))).", "((((.....))))")
        seqs, ss, mfe, covar = ra.parse_clustal_aln(aln)
        self.assertEqual(len(seqs), 3)
        self.assertEqual(seqs[0], ("S001", "GGGC--AAAUCCC"))
        self.assertEqual(ss, "((((.....))))")
        self.assertAlmostEqual(mfe, -12.50)
        self.assertAlmostEqual(covar, -4.30)

    def test_parse_stockholm(self):
        stk = """# STOCKHOLM 1.0
S001   GGGCAAAUCCC
S002   GAGCAAAUUCC
#=GC SS_cons <<<(...)>>>
//
"""
        seqs, ss = ra.parse_stockholm(stk)
        self.assertEqual(len(seqs), 2)
        self.assertEqual(ss, "<<<(...)>>>")
        self.assertEqual(ra.normalize_dot_bracket(ss), "((((...))))")

    def test_parse_locarna_matrix_variants(self):
        ids = ["S001", "S002", "S003"]
        full_labeled = """S001 100 80 40
S002 80 100 50
S003 40 50 100
"""
        mat = ra.parse_locarna_matrix(full_labeled, ids)
        self.assertIsNotNone(mat)
        self.assertEqual(mat[0][1], 80.0)
        dist = ra.score_matrix_to_distance(mat)
        self.assertAlmostEqual(dist[0][0], 0.0)
        self.assertAlmostEqual(dist[0][1], 0.2)
        self.assertAlmostEqual(dist[0][2], 0.6)

        lower_unlabeled = """100
75 100
30 60 100
"""
        mat2 = ra.parse_locarna_matrix(lower_unlabeled, ids)
        self.assertIsNotNone(mat2)
        self.assertEqual(mat2[0][2], 30.0)
        self.assertEqual(mat2[2][0], 30.0)

    def test_remap_newick_escapes_species_names(self):
        nwk = "((S001:0.12,S002:0.15):0.05,S003:0.20);"
        mapped = ra.remap_newick(
            nwk,
            {"S001": "Homo sapiens", "S002": "Pan troglodytes (NC_001643)", "S003": "Gallus_gallus"},
        )
        self.assertIn("'Homo sapiens':0.12", mapped)
        self.assertIn("'Pan troglodytes (NC_001643)':0.15", mapped)
        self.assertIn("Gallus_gallus:0.20", mapped)
        self.assertTrue(mapped.endswith(";"))


class TestConsensusCovariationAndSvg(unittest.TestCase):
    def test_consensus_pruning_and_covariation_classification(self):
        # 4 sequences with:
        # - pair (0, 9): GC, AU, GC, AU -> compensatory double mutation!
        # - pair (1, 8): GC, GU, GC, GU -> consistent single mutation!
        # - pair (2, 7): AU, AU, AU, AU -> conserved WC!
        # - column 4: 75% gaps -> pruned!
        aligned = [
            ("sp1", "GCA-AAAUGU"),
            ("sp2", "AGU-AAAUAU"),
            ("sp3", "GCA-AAAUGC"),
            ("sp4", "AGUAAAAUAU"),
        ]
        #Wait: ensure exact pairing positions:
        # idx: 0 1 2 3 4 5 6 7 8 9
        # sp1: G G A A - A A U C C  -> (0,9)=GC, (1,8)=GC, (2,7)=AU
        # sp2: A G A A - A A U U U  -> (0,9)=AU, (1,8)=GU, (2,7)=AU
        # sp3: G G A A - A A U C C  -> (0,9)=GC, (1,8)=GC, (2,7)=AU
        # sp4: A G A A C A A U U U  -> (0,9)=AU, (1,8)=GU, (2,7)=AU  (col 4 has 3/4 gaps -> pruned)
        aligned = [
            ("sp1", "GGAA-AAUCC"),
            ("sp2", "AGAA-AAUUU"),
            ("sp3", "GGAA-AAUCC"),
            ("sp4", "AGAACAAUUU"),
        ]
        ss = "(((....)))"
        cons = ra.compute_consensus_stats(aligned, ss, max_gap_frac=0.5, mfe=-14.2, covar_energy=-3.1)
        self.assertEqual(len(cons["consensus_seq"]), 9)  # column 4 pruned
        self.assertEqual(cons["consensus_db"], "(((...)))")
        self.assertEqual(cons["stats"]["compensatory_pairs"], 1)
        self.assertEqual(cons["stats"]["consistent_pairs"], 1)
        self.assertEqual(cons["stats"]["conserved_wc_pairs"], 1)

        svg = ra.render_consensus_svg(cons, title="trnF Consensus", rnaplot_bin=None)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("width", root.attrib)
        self.assertIn("viewBox", root.attrib)
        self.assertNotIn("%", root.attrib["width"])
        self.assertIn("Sequence conservation:", svg)
        self.assertIn("Base-pair covariation:", svg)
        self.assertIn("trnF Consensus", svg)

    def test_rnaplot_svg_coordinate_extraction(self):
        fake_rnaplot_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="300" height="300">'
            '<g id="outline"><polyline id="outline" points="10,20 30,20 50,40 30,60"/></g>'
            '<g id="seq"><text x="10" y="20">G</text><text x="30" y="20">C</text>'
            '<text x="50" y="40">A</text><text x="30" y="60">U</text></g>'
            "</svg>"
        )
        coords = ra.extract_coords_from_rnaplot_svg(fake_rnaplot_svg, 4)
        self.assertEqual(coords, [(10.0, 20.0), (30.0, 20.0), (50.0, 40.0), (30.0, 60.0)])

    def test_radial_layout_for_cloverleaf_trna(self):
        coords = ra.compute_radial_layout(CLOVER_SEQ, CLOVER_DB)
        self.assertEqual(len(coords), len(CLOVER_SEQ))
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        self.assertGreater(max(xs) - min(xs), 40.0)
        self.assertGreater(max(ys) - min(ys), 40.0)
        svg = ra.render_simple_structure_svg(CLOVER_SEQ, CLOVER_DB, title="trnF")
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))


class TestSupplementPlatesAndZip(unittest.TestCase):
    def _mock_folded_trnas(self, species_names: list[str], genes_per_sp: int = 22) -> list[dict]:
        svg = ra.render_simple_structure_svg(CLOVER_SEQ, CLOVER_DB, title="trnF")
        genes = ra.CANONICAL_TRNA_ORDER[:genes_per_sp]
        out = []
        for sp in species_names:
            for idx, g in enumerate(genes):
                out.append({
                    "species": sp,
                    "gene": g,
                    "anticodon": "GAA",
                    "start": 1 + idx * 75,
                    "end": 70 + idx * 75,
                    "strand": "+",
                    "sequence": CLOVER_SEQ,
                    "mfe": -19.5,
                    "svg": svg,
                })
        return out

    def test_trna_per_species_one_page_per_species(self):
        items = self._mock_folded_trnas(["Gallus gallus", "Anas platyrhynchos", "Struthio camelus"], 22)
        pages = ra.build_trna_supplement_pages(
            items, layout_mode="per_species", cols=4, rows=6,
            include_consensus_plate=False, include_dendrogram=False,
        )
        # Exactly 1 page per species (22 <= 4*6=24)
        self.assertEqual(len(pages), 3)
        self.assertEqual([p["italic_species"] for p in pages], ["Gallus gallus", "Anas platyrhynchos", "Struthio camelus"])
        self.assertTrue(all(len(p["panels"]) == 22 for p in pages))

        html_doc = ra.build_supplement_html(pages, paper_size="A4", orientation="portrait")
        self.assertEqual(html_doc.count("<section class='suppl-page'>"), 3)
        self.assertIn("Page 1 of 3", html_doc)
        self.assertIn("Page 3 of 3", html_doc)
        self.assertIn("<i>Gallus gallus</i>", html_doc)
        self.assertIn("@page", html_doc)

    def test_trna_single_page_and_combined_bundle(self):
        items = self._mock_folded_trnas(["Homo sapiens"], 22)
        cons_svg = ra.render_simple_structure_svg(CLOVER_SEQ, CLOVER_DB, title="trnF consensus")
        fake_cons = [{
            "gene": "trnF",
            "title": "trnF Consensus",
            "consensus_svg": cons_svg,
            "dendrogram_svg": cons_svg,
            "engine": "LocARNA",
            "labels": ["Homo sapiens", "Pan troglodytes"],
            "matrix_kind": "LocARNA pairwise alignment score",
            "consensus": {"stats": {"n_seqs": 2, "consensus_length": 70, "mean_conservation_pct": 94.0, "consensus_mfe": -21.0}},
            "newick": "('Homo sapiens':0.05,'Pan troglodytes':0.05);",
            "clustal_aln": "CLUSTAL W\n",
            "stockholm_stk": "# STOCKHOLM 1.0\n//\n",
        }]
        pages = ra.build_trna_supplement_pages(
            items, layout_mode="single_page", cols=4, rows=6,
            consensus_items=fake_cons, locarna_results=fake_cons,
            include_consensus_plate=True, include_dendrogram=True,
        )
        # 1 consensus plate + 1 dendrogram page + 1 individual tRNA plate = 3 pages
        self.assertEqual(len(pages), 3)
        self.assertEqual(pages[0]["figure_label"], "Supplementary Figure S1")
        self.assertEqual(pages[2]["figure_label"], "Supplementary Figure S3")

        zbytes = ra.export_svgs_zip(items, fake_cons, fake_cons)
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            names = zf.namelist()
            self.assertTrue(any(n.startswith("individual/") and n.endswith(".svg") for n in names))
            self.assertTrue(any(n.startswith("consensus/") and n.endswith(".svg") for n in names))
            self.assertTrue(any(n.startswith("locarna/") and n.endswith(".nwk") for n in names))
            self.assertTrue(any(n.startswith("locarna/") and n.endswith(".aln") for n in names))

    def test_rrna_supplement_modes(self):
        svg = ra.render_simple_structure_svg(CLOVER_SEQ, CLOVER_DB, title="12S")
        rrnas = [
            {"organism": "Sp A", "standard_name": "12S rRNA", "sequence": "A" * 950, "gc_percent": 44.2, "mfe": -240.0, "start": 1, "end": 950, "strand": "+", "svg_content": svg},
            {"organism": "Sp A", "standard_name": "16S rRNA", "sequence": "A" * 1550, "gc_percent": 43.1, "mfe": -410.0, "start": 1000, "end": 2550, "strand": "+", "svg_content": svg},
            {"organism": "Sp B", "standard_name": "12S rRNA", "sequence": "A" * 945, "gc_percent": 44.8, "mfe": -235.0, "start": 1, "end": 945, "strand": "+", "svg_content": svg},
        ]
        pages_sp = ra.build_rrna_supplement_pages(rrnas, layout_mode="per_species")
        self.assertEqual(len(pages_sp), 2)
        self.assertEqual(len(pages_sp[0]["panels"]), 2)  # Sp A: 12S + 16S on 1 page
        pages_1p = ra.build_rrna_supplement_pages(rrnas, layout_mode="single_page")
        self.assertEqual(len(pages_1p), 1)
        pages_full = ra.build_rrna_supplement_pages(rrnas, layout_mode="one_per_page")
        self.assertEqual(len(pages_full), 3)

    @unittest.skipUnless(
        all(importlib.util.find_spec(m) is not None for m in ("matplotlib", "scipy", "numpy")),
        "matplotlib/scipy/numpy not installed in host python (tested in Docker)",
    )
    def test_dendrogram_rendering_with_scipy_matplotlib(self):
        labels = ["Homo sapiens", "Pan troglodytes", "Gorilla gorilla", "Pongo abelii"]
        scores = [
            [100.0, 92.0, 88.0, 74.0],
            [92.0, 100.0, 87.0, 73.0],
            [88.0, 87.0, 100.0, 75.0],
            [74.0, 73.0, 75.0, 100.0],
        ]
        dend = ra.render_locarna_dendrogram(labels, score_matrix=scores, show_heatmap=True)
        self.assertIn("<svg", dend["svg"])
        self.assertTrue(dend["png"].startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn("Homo sapiens", dend["newick"])
        self.assertEqual(len(dend["leaf_order"]), 4)


if __name__ == "__main__":
    unittest.main()
