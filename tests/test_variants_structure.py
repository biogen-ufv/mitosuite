"""Indels at the 3' position, the rCRS placeholder, DNA folding, both strands and the rRNA check."""
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from Bio import SeqIO

import app_geo
import app_repeats
import app_rrna
import app_snp
from common import haplogroups as hg
from common.variants import normalize

ROOT = Path(__file__).resolve().parents[1]
RCRS = str(next(SeqIO.parse(str(ROOT / "data" / "homo_sapiens-mitNC_012920.gb"), "genbank")).seq).upper()


def call(sample, cigar=None, pos=1, ref=RCRS):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        if cigar:
            (d / "o.sam").write_text(f"s\t0\tr\t{pos}\t60\t{cigar}\t*\t0\t0\t{sample}\t*\n")
        else:
            (d / "r.fa").write_text(f">r\n{ref}\n")
            (d / "s.fa").write_text(f">s\n{sample}\n")
            assert app_snp.run_minimap2_align(d / "r.fa", d / "s.fa", d / "o.sam")
        df = pd.DataFrame(app_snp.parse_sam_for_variants(d / "o.sam", ref))
    return sorted(df.apply(app_snp.format_mutation_string, axis=1)) if len(df) else []


class Names(unittest.TestCase):
    def test_one_spelling(self):
        for a, b in [("m.247GA>G", "m.249delA"), ("m.248delA", "m.249delA"), ("m.249del", "m.249delA"),
                     ("m.302_303insC", "m.309_310insC"), ("m.310_311insC", "m.315_316insC"),
                     ("m.8271_8279del", "m.8281_8289delCCCCCTCTA"), ("m.8281_8289del", "m.8281_8289delCCCCCTCTA"),
                     ("m.5899dup", "m.5899_5900insC"), ("m.3243A>G", "m.3243A>G"),
                     ("m.8993TG>CA", "m.8993TG>CA"), ("m.1438A>.", "m.1438A>."), ("m.248delC", "m.248delC"),
                     ("m.584_4442ins", "m.584_4442ins"), ("263G", "263G"), ("315.1C", "315.1C")]:
            self.assertEqual(normalize(a, RCRS), b, a)

    def test_same_sequence(self):
        """The new spelling describes exactly the same molecule."""
        rnd = random.Random(3)
        ref = "".join(rnd.choices("AC", k=400))
        for _ in range(400):
            p, n = rnd.randrange(5, 380), rnd.randrange(1, 5)
            if rnd.random() < .5:
                old, new = f"m.{p}_{p + n - 1}del", ref[:p - 1] + ref[p - 1 + n:]
            else:
                ins = "".join(rnd.choices("AC", k=n))
                old, new = f"m.{p}_{p + 1}ins{ins}", ref[:p] + ins + ref[p:]
            x = normalize(old, ref)
            span, _, bases = x[2:].partition("ins")
            if bases:
                q = int(span.split("_")[0])
                got = ref[:q] + bases + ref[q:]
            else:
                a, _, b = x[2:].partition("del")[0].partition("_")
                got = ref[:int(a) - 1] + ref[int(b or a):]
            self.assertEqual(got, new)
            self.assertEqual(normalize(x, ref), x)


class Calls(unittest.TestCase):
    @unittest.skipUnless(shutil.which("minimap2"), "minimap2")
    def test_placeholder_and_known_indels(self):
        real = RCRS.replace("N", "")
        self.assertEqual(call(real), [])
        s = real[:8280 - 1] + real[8289 - 1:]                         # 9-bp deletion (haplogroup B)
        self.assertEqual(call(s), ["m.8281_8289delCCCCCTCTA"])
        s = RCRS[:248] + RCRS[249:315] + "C" + RCRS[315:522] + RCRS[524:]
        s = s.replace("N", "")
        got = call(s)
        self.assertEqual(sorted(got), ["m.249delA", "m.315_316insC", "m.523_524delAC"])
        polys, bad = app_geo.samples_from_table(pd.DataFrame({"mutation": got}))
        self.assertEqual((sorted(polys["sample"]), bad), (["249d", "315.1C", "523d", "524d"], []))

    def test_shift_stops_at_a_difference(self):
        ref = "GATTAAAAAAGTC"
        self.assertEqual(call("GATTAAAAAGTC", "4M1D8M", ref=ref), ["m.10delA"])
        self.assertEqual(call("GATTAACAAGTC", "4M1D8M", ref=ref), ["m.7delA", "m.8A>C"])
        self.assertEqual(call("GATTAAAAAAAGTC", "4M1I9M", ref=ref), ["m.10_11insA"])

    def test_databases(self):
        f = getattr(app_snp.load_annotation_db, "__wrapped__", app_snp.load_annotation_db)
        db = f("")
        self.assertTrue(db["mutation"].is_unique and db["mutation"].str.match(r"m\.\d").all())
        self.assertIn("m.249delA", set(db["mutation"]))
        self.assertNotIn("m.247GA>G", set(db["mutation"]))


class Structure(unittest.TestCase):
    @unittest.skipUnless(shutil.which("RNAfold"), "RNAfold")
    def test_dna_energies(self):
        seq = "GGGCTATTAGCGCGTTTTCGCGCTAATAGCCC"
        rec = next(SeqIO.parse(__import__("io").StringIO(f">a\n{seq}\n"), "fasta"))
        got, _ = app_repeats.run_rnafold_dna([rec], shutil.which("RNAfold"))
        out = subprocess.run(["RNAfold", "--noPS"], input=seq, text=True, capture_output=True).stdout
        rna = float(out.split("(")[-1].strip(" )\n"))
        self.assertGreater(got[0]["MFE (kcal/mol)"], rna + 3)          # DNA pairs are weaker than RNA pairs

    @unittest.skipUnless(shutil.which("cmsearch") and app_rrna.find_ncrna_cm_dir(), "Infernal models")
    def test_rrna(self):
        s12, s16 = RCRS[647:1601], RCRS[1670:3229]
        ev = lambda s, n="12S rRNA": app_rrna.evaluate_mtdna_rrna(s, -200.0, n)
        self.assertIn("🟢", ev(s12)["status"])
        self.assertIn("🟢", ev(s16, "16S rRNA")["status"])
        shuffled = "".join(random.Random(1).sample(s12, len(s12)))
        for bad in (shuffled, s16[:950], str(SeqIO.SeqRecord(__import__("Bio.Seq").Seq.Seq(s12)).seq.reverse_complement())):
            r = ev(bad)
            self.assertEqual((r["score"], r["status"][0]), (0, "🔴"))
        half = ev(s12[:477])
        self.assertTrue("🟡" in half["status"] and 45 < half["score"] < 60 and "last" in half["flags"], half)
        self.assertIn("🟡", ev(s12[:300] + s12[600:])["status"])
        self.assertIn("3' end", ev(s12 + shuffled[:200])["flags"])


if __name__ == "__main__":
    unittest.main()
