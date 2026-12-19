"""codon_start, missing data and circular genomes: diversity, MitoHaplo and MitoRFLP."""
import random
import shutil
import unittest

from Bio.Seq import Seq
from Bio.SeqFeature import SeqFeature, SimpleLocation as Loc
from Bio.SeqRecord import SeqRecord

from common import diversity, rflp
from mitohaplo import analysis as mh


class CodonStart(unittest.TestCase):
    def test_partial_cds(self):
        cds = "ATGGCTGGATTAACC" * 6
        recs = []
        for name, seq, cs in (("a", cds, "1"), ("b", cds[1:], "3"), ("c", cds[2:], "2")):
            f = SeqFeature(Loc(0, len(seq), 1), type="CDS", qualifiers={"gene": ["COX1"], "codon_start": [cs]})
            recs.append(SeqRecord(Seq(seq), id=name, features=[f]))
        got = diversity.extract(recs)[0]["COX1"]
        self.assertEqual(got, {"a": cds, "b": cds[3:], "c": cds[3:]})


class Haplotypes(unittest.TestCase):
    def test_missing_is_not_a_difference(self):
        same = [list("ACGT" * 50) for _ in range(10)]
        for i, s in enumerate(same):
            s[i * 3] = "N"
        st, _, _ = mh.compute_diversity_stats(["".join(s) for s in same])
        self.assertEqual((st.n_haplotypes, st.haplotype_diversity, st.segregating_sites), (1, 0.0, 0))

    def test_groups(self):
        labels, seqs, ambiguous = mh.group_haplotypes(["AAAA", "AAAT", "AAAT", "AAAN", "NAAA", "GANN"])
        self.assertEqual(labels[1], labels[2])
        self.assertEqual(labels[3], labels[1])              # fits both: the most frequent
        self.assertEqual(labels[4], labels[0])
        self.assertEqual((len(set(labels)), ambiguous), (3, 1))
        self.assertEqual(seqs[labels[5]], "GANN")

    def test_whole_analysis(self):
        aln = {"a": "ACGTACGTAC", "b": "ACGTACGTAN", "c": "TCGTACGTAC", "d": "TCGTNCGTAC", "e": "TCGTACGTAC"}
        pop = dict(zip(aln, "XXYYY"))
        r = mh.analyze_mitochondrial_sequences(aln, pop, gap_policy="missing_threshold", max_missing_fraction=0.5)
        self.assertEqual([h.count for h in r.haplotypes], [3, 2])
        self.assertEqual(list(r.population_stats["Haplotypes (h)"]), [1, 1])
        self.assertEqual(r.pairwise_fst.loc["X", "Y"], 1.0)
        self.assertEqual(int(r.haplotype_distance_matrix.iloc[0, 1]), 1)

    def test_tajima_complete_sites(self):
        rnd = random.Random(4)
        seqs = ["".join(c) for c in zip(*[rnd.choices("AG", [p, 1 - p], k=12) for p in [.2, .5, .9] * 15])]
        full, _, _ = mh.compute_diversity_stats(seqs)
        extra = [s + ("N" if i == 0 else "AG"[i % 2]) for i, s in enumerate(seqs)]
        self.assertAlmostEqual(mh.compute_diversity_stats(extra)[0].tajimas_d, full.tajimas_d)


class Circular(unittest.TestCase):
    @unittest.skipUnless(shutil.which("mafft"), "MAFFT")
    def test_mafft_rotates(self):
        rnd = random.Random(1)
        ref = "".join(rnd.choices("ACGT", k=4000))
        mut = ref[:700] + ("A" if ref[700] != "A" else "C") + ref[701:]
        rot = mut[1510:] + mut[:1510]
        text = f">a\n{ref}\n>b\n{rot}\n>c\n{Seq(rot).reverse_complement()}\n"
        loaded, _ = mh.parse_sequences(text)
        aln, how, warns = mh.align_sequences(loaded, "mafft", circular_rotate=True)
        self.assertIn("MAFFT", how)
        self.assertEqual({k: v for k, v in aln.items()}, {"a": ref, "b": mut, "c": mut})
        self.assertTrue(any("2 mitogenome(s) rotated" in w for w in warns), warns)


class Rflp(unittest.TestCase):
    def loci(self, seqs, groups):
        d = rflp.Dataset.build([f"s{i}" for i in range(len(seqs))], groups, seqs)
        enz = [e for e in rflp.enzyme_set() if e.site == "GAATTC"]
        return rflp.site_loci(d, enz)[0], d, enz

    def test_site(self):
        left, right = "ACGTCA" * 10, "TGCATG" * 10
        yes, no = left + "GAATTC" + right, left + "GACTTC" + right
        hidden, half = left + "NNNNNN" + right, left + "GANTTC" + right
        not_site = left + "GACTNC" + right                   # the C already rules the site out
        short = "-" * 64 + yes[64:]
        n = lambda s, g: len(self.loci(s, g)[0])
        self.assertEqual(n([yes, no], ["A", "B"]), 1)
        self.assertEqual(n([yes, not_site], ["A", "B"]), 1)
        for x in (hidden, half, short):
            self.assertEqual(n([yes, x], ["A", "B"]), 0)      # group B was never read there
            self.assertEqual(n([yes, x, no], ["A", "A", "B"]), 1)
        _, d, enz = self.loci([yes, hidden, no], ["A", "A", "B"])
        gel = rflp.Gel()
        self.assertEqual(rflp.group_patterns(d, enz, 0, d.length, gel), {"A": [65, 61], "B": [126]})
        _, d, enz = self.loci([yes, hidden], ["A", "B"])
        self.assertIsNone(rflp.group_patterns(d, enz, 0, d.length, gel))


if __name__ == "__main__":
    unittest.main()
