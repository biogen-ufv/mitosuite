"""Known peptides, gene names, individuals, exons, origin and repeated entries."""
import io
import random
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from BCBio import GFF
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation, SeqFeature, SimpleLocation as Loc
from Bio.SeqRecord import SeqRecord

import app_extract
import app_mitomap
import app_protein as ap
import gff_module
from common import diversity
from common.gene_order import record_gene_order
from smaug.models import AnalysisConfig
from smaug.orf_finder import KNOWN_MDPS, find_hidden_orfs
from smaug.parsers import parse_genbank_text
from smithhunter.alignment import MappedRead
from smithhunter.clustering import FilterParams, cluster_mapped_reads

ROOT = Path(__file__).resolve().parents[1]
GB = ROOT / "data" / "homo_sapiens-mitNC_012920.gb"


class Up:
    def __init__(self, name, text):
        self.name, self.text = name, text

    def getvalue(self):
        return self.text.encode()


class Smaug(unittest.TestCase):
    def test_library_is_human_mtdna(self):
        s = str(SeqIO.read(GB, "genbank").seq).replace("N", "")
        prot = "|".join(str(Seq(x[f:len(x) - (len(x) - f) % 3]).translate(table=1))
                        for x in (s, str(Seq(s).reverse_complement())) for f in range(3))
        for name, seq in KNOWN_MDPS.items():
            self.assertIn(seq, prot, name)
            self.assertEqual(len(seq), int(re.search(r"\((\d+)aa", name).group(1)), name)

    def test_found_with_the_vertebrate_code(self):
        parsed = parse_genbank_text(GB.read_text())
        genome = parsed[0] if isinstance(parsed, (list, tuple)) else parsed
        orfs = find_hidden_orfs(genome, AnalysisConfig(genetic_code=2))
        full = {o.known_mdp_match: o for o in orfs if o.known_mdp_identity == 100.0}
        self.assertEqual(set(full) | {"Humanin-cyto (21aa, MT-RNR2)"}, set(KNOWN_MDPS))
        self.assertEqual((full["MOTS-c (16aa, MT-RNR1)"].genetic_code, full["SHMOOSE (58aa, MT-TS2/ND5)"].genetic_code), (1, 2))
        keys = [(o.start, o.end, o.strand, o.aa_sequence) for o in orfs]
        self.assertEqual(len(keys), len(set(keys)))


def cds(seq, **q):
    return SeqFeature(Loc(0, len(seq), 1), type="CDS", qualifiers={k: [v] for k, v in q.items()})


class Protein(unittest.TestCase):
    def test_names(self):
        for texts, want in [(("N/A", "cytochrome c oxidase subunit I"), "COX1"), (("N/A", "NADH dehydrogenase subunit 4L"), "NAD4L"),
                            (("KEG90_p01", "ATP synthase F0 subunit 6"), "ATP6"), (("N/A", "cytochrome b"), "CYTB"),
                            (("ND2", "x"), "NAD2"), (("orf123", "hypothetical protein"), "orf123")]:
            self.assertEqual(ap.standard_gene_name(*texts), want)

    def test_individuals(self):
        base = "ATGGCAGGATTAACCGTACTAGGAGGACTACTA" * 4
        recs = []
        for i in range(4):
            s = base[:30 + 6 * i] + "G" + base[31 + 6 * i:]
            recs.append(SeqRecord(Seq(s), id=f"AB{i}.1", name=f"AB{i}", features=[cds(s, product="cytochrome b", transl_table="2")],
                                  annotations={"molecule_type": "DNA", "organism": "Homo sapiens" if i < 3 else "Pan paniscus"}))
        rows = ap.extract_cds_data([Up("a.gb", "".join(r.format("genbank") for r in recs))], codon_table=5)
        df = pd.DataFrame(rows)
        self.assertEqual(set(df["Genetic Code"]), {2})
        self.assertEqual(df["Species / Organism"].nunique(), 4)
        self.assertIn("Pan paniscus", set(df["Species / Organism"]))
        self.assertEqual(len(ap.compute_batch_dnds(df)), 6)

    def test_ratio_of_means(self):
        d = pd.DataFrame({"dN": [.01, .02, np.nan], "dS": [.001, .2, np.nan], "dN/dS": [10, .1, np.nan]})
        self.assertAlmostEqual(ap.mean_ratio(d), .03 / .201)


class Windows(unittest.TestCase):
    def test_end_covered(self):
        m = np.zeros((2, 1010), dtype=np.int8)
        m[1, 1005] = 1
        w = diversity.window_pi(m, 300, 25)
        self.assertGreater(w["pi"].iloc[-1], 0)
        self.assertEqual(w["midpoint"].iloc[-1], 860)
        self.assertEqual(len(diversity.window_pi(m[:, :1000], 300, 25)), 29)


class Mitomap(unittest.TestCase):
    def test_one_row_per_variant(self):
        for path in app_mitomap.ANNOTATION_FILES.values():
            df = app_mitomap.load_annotation_file(path)
            self.assertTrue(df["mutation"].is_unique and len(df) > 50, path)


class Extract(unittest.TestCase):
    def test_alternative_start(self):
        seq = "ATTGCATGAGGAACCTA" + "A"
        r = SeqRecord(Seq(seq), id="a", name="a", features=[cds(seq, gene="ND2")],
                      annotations={"molecule_type": "DNA", "organism": "x y"})
        out = app_extract.extract_features([Up("a.gb", r.format("genbank"))], ["CDS"], "Organism_Gene", 2)
        self.assertEqual(out["CDS_aminoacids"][0].splitlines()[1], "MAWGT")


class Order(unittest.TestCase):
    def order(self, feats, topology="circular"):
        r = SeqRecord(Seq("A" * 1000), id="x", features=feats, annotations={"topology": topology})
        return record_gene_order(r)

    def test_control_region(self):
        cr = lambda *p: SeqFeature(CompoundLocation([Loc(a, b, 1) for a, b in p]) if len(p) > 1 else Loc(*p[0], 1), type="D-loop")
        g = SeqFeature(Loc(300, 400, 1), type="CDS", qualifiers={"gene": ["COX1"]})
        self.assertEqual(self.order([cr((0, 50)), g, cr((900, 1000))]), [("CR", 1), ("COX1", 1)])
        self.assertEqual(self.order([cr((0, 50)), g, cr((900, 1000))], "linear"), [("CR", 1), ("COX1", 1), ("CR_2", 1)])
        self.assertEqual(self.order([cr((900, 1000), (0, 50)), g, cr((500, 600))]), [("CR", 1), ("COX1", 1), ("CR_2", 1)])


class Smith(unittest.TestCase):
    def test_origin(self):
        L, ref = 1000, "".join(random.Random(1).choices("ACGU", k=1000))
        rd = lambda s, strand="+": MappedRead("m", s, s + 22, strand, (ref + ref)[s:s + 22], "", "a")
        for strand in "+-":
            reads = [(rd(998, strand), 40), (rd(0, strand), 50), (rd(500, strand), 30)]
            p = FilterParams(min_replicates=1, min_reads_per_rep=1)
            self.assertEqual(len(cluster_mapped_reads(reads, ["a"], p)), 3)
            c = cluster_mapped_reads(reads, ["a"], p, {"m": L})
            self.assertEqual([x.total_reads for x in c], [90, 30])
            self.assertEqual((c[0].start, c[0].end, c[1].start), (998, 1022, 500))
            self.assertEqual(c[0].peak_5p, 1000 if strand == "+" else 1021)
            same = [(rd(100, strand), 9), (rd(500, strand), 30)]
            self.assertEqual(cluster_mapped_reads(same, ["a"], p, {"m": L}), cluster_mapped_reads(same, ["a"], p))


HEAD = "##gff-version 3\n##sequence-region s 1 600\n"


def gff(*rows):
    rnd = random.Random(2)
    seq = "".join(rnd.choices(["GCA", "CTA", "GGA", "ACC"], k=200))
    text = HEAD + "".join("s\tx\t" + "\t".join(str(v) for v in r) + "\n" for r in rows) + f"##FASTA\n>s\n{seq}\n"
    rec = next(GFF.parse(io.StringIO(text)))
    rec.annotations.update(molecule_type="DNA")
    gff_module.sanitize_and_format_features(rec, "x")
    buf = io.StringIO()
    SeqIO.write([rec], buf, "genbank")
    return SeqIO.read(io.StringIO(buf.getvalue()), "genbank")


class Gff(unittest.TestCase):
    def got(self, *rows):
        return [(f.type, str(f.location)) for f in gff(*rows).features[1:]]

    def test_exons(self):
        ex = lambda s, parent: [("CDS", 1, 90, ".", s, 0, f"ID=c1;Name=COX1{parent}"), ("CDS", 201, 300, ".", s, 0, f"ID=c1;Name=COX1{parent}")]
        gene = lambda s: ("gene", 1, 300, ".", s, ".", "ID=g1;Name=COX1")
        mrna = ("mRNA", 1, 300, ".", "+", ".", "ID=m1;Parent=g1")
        plus, minus = "join{[0:90](+), [200:300](+)}", "join{[200:300](-), [0:90](-)}"
        self.assertEqual(self.got(gene("+"), mrna, *ex("+", ";Parent=m1")), [("gene", "[0:300](+)"), ("CDS", plus)])
        self.assertEqual(self.got(gene("-"), *ex("-", ";Parent=g1")), [("gene", "[0:300](-)"), ("CDS", minus)])
        self.assertEqual(self.got(gene("-"), *ex("-", "")), [("gene", "[0:300](-)"), ("CDS", minus)])
        self.assertEqual(self.got(*ex("+", "")), [("gene", "[0:300](+)"), ("CDS", plus)])

    def test_simple(self):
        self.assertEqual(self.got(("gene", 1, 90, ".", "+", ".", "ID=a;Name=ND2"), ("CDS", 1, 90, ".", "+", 0, "ID=b;Parent=a"),
                                  ("gene", 101, 170, ".", "-", ".", "ID=t;Name=trnF"), ("tRNA", 101, 170, ".", "-", ".", "ID=u;Parent=t"),
                                  ("gene", 580, 630, ".", "+", ".", "ID=w;Name=trnM")),
                         [("gene", "[0:90](+)"), ("CDS", "[0:90](+)"), ("tRNA", "[100:170](-)"),
                          ("tRNA", "join{[579:600](+), [0:30](+)}")])

    def test_phase(self):
        f = gff(("CDS", 1, 91, ".", "+", 1, "ID=b;Name=ND2")).features[-1]
        self.assertEqual((f.qualifiers["codon_start"], len(f.qualifiers["translation"][0])), (["2"], 30))


if __name__ == "__main__":
    unittest.main()
