"""Nuclear genomes from NCBI / links (cache, gzip, symlinks) and UTRs derived from exons + CDS."""
from __future__ import annotations

import gzip
import http.server
import os
import tempfile
import threading
import unittest
from pathlib import Path

from smithhunter.io_utils import read_fasta, reverse_complement
from smithhunter.utr_extractor import extract_utrs_from_gff3

# chr1: 300 nt, deterministic
CHR = ("ACGTTGCA" * 40)[:300]


def _gff(rows):
    return "##gff-version 3\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows)


class DerivedUTR(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "g.fa").write_text(f">chr1 test\n{CHR}\n")

    def _run(self, rows, kind="3utr", min_len=5):
        (self.tmp / "a.gff").write_text(_gff(rows))
        st = extract_utrs_from_gff3(self.tmp / "g.fa", self.tmp / "a.gff", self.tmp / "o.fa", kind, min_len)
        return st, read_fasta(self.tmp / "o.fa")

    def test_plus_strand_spliced(self):
        # exons 11-50, 71-120, 151-200; CDS 31-50, 71-130? CDS ends inside exon 2 at 100
        rows = [("chr1", "RefSeq", "mRNA", 11, 200, ".", "+", ".", "ID=rna-NM_1.1;Parent=gene-A;gene=A"),
                ("chr1", "RefSeq", "exon", 11, 50, ".", "+", ".", "Parent=rna-NM_1.1;gene=A"),
                ("chr1", "RefSeq", "exon", 71, 120, ".", "+", ".", "Parent=rna-NM_1.1;gene=A"),
                ("chr1", "RefSeq", "exon", 151, 200, ".", "+", ".", "Parent=rna-NM_1.1;gene=A"),
                ("chr1", "RefSeq", "CDS", 31, 50, ".", "+", "0", "Parent=rna-NM_1.1;gene=A"),
                ("chr1", "RefSeq", "CDS", 71, 100, ".", "+", "1", "Parent=rna-NM_1.1;gene=A")]
        st, recs = self._run(rows)
        self.assertEqual(st.extracted_count, 1)
        self.assertEqual(recs[0][1], CHR[100:120] + CHR[150:200])
        self.assertTrue(recs[0][0].startswith("NM_1.1"))
        st, recs = self._run(rows, "5utr")
        self.assertEqual(recs[0][1], CHR[10:30])

    def test_minus_strand_and_longest_isoform(self):
        rows = [("chr1", "R", "mRNA", 101, 260, ".", "-", ".", "ID=rna-NM_2.1;gene=B"),
                ("chr1", "R", "exon", 101, 180, ".", "-", ".", "Parent=rna-NM_2.1"),
                ("chr1", "R", "exon", 201, 260, ".", "-", ".", "Parent=rna-NM_2.1"),
                ("chr1", "R", "CDS", 141, 180, ".", "-", "0", "Parent=rna-NM_2.1"),
                ("chr1", "R", "CDS", 201, 230, ".", "-", "0", "Parent=rna-NM_2.1"),
                ("chr1", "R", "mRNA", 121, 230, ".", "-", ".", "ID=rna-NM_3.1;gene=B"),
                ("chr1", "R", "exon", 121, 230, ".", "-", ".", "Parent=rna-NM_3.1"),
                ("chr1", "R", "CDS", 141, 230, ".", "-", "0", "Parent=rna-NM_3.1")]
        st, recs = self._run(rows)
        self.assertEqual(len(recs), 1)                    # one per gene: the longest 3'UTR (NM_2.1: 101-140)
        self.assertEqual(recs[0][1], reverse_complement(CHR[100:140]))
        self.assertIn("gene=B", recs[0][0])

    def test_explicit_utr_features_win(self):
        rows = [("chr1", "E", "three_prime_UTR", 251, 290, ".", "+", ".", "Parent=transcript:T1"),
                ("chr1", "E", "exon", 11, 50, ".", "+", ".", "Parent=transcript:T2"),
                ("chr1", "E", "CDS", 11, 30, ".", "+", "0", "Parent=transcript:T2")]
        st, recs = self._run(rows)
        self.assertEqual([r[1] for r in recs], [CHR[250:290]])


class Organelles(unittest.TestCase):
    def test_ids_without_and_index(self):
        from smithhunter import genomes, pipeline
        tmp = Path(tempfile.mkdtemp())
        fa = tmp / "g.fa"
        fa.write_text(f">NC_000001.11 Homo sapiens chromosome 1\n{CHR}\n"
                      f">NC_012920.1 Homo sapiens mitochondrion, complete genome\n{CHR[:50]}\n"
                      f">MT dna:chromosome chromosome:GRCh38:MT:1:16569:1 REF\n{CHR[:40]}\n"
                      f">chrM\n{CHR[:30]}\n>MT123456.1 some GenBank contig\n{CHR[:20]}\n"
                      f">NC_000932.1 Arabidopsis thaliana chloroplast, complete genome\n{CHR[:10]}\n")
        ids = genomes.organelle_ids(fa)
        self.assertEqual(ids, {"NC_012920.1", "MT", "chrM", "NC_000932.1"})
        self.assertEqual(genomes.organelle_ids(fa), ids)                 # remembered
        out = genomes.without(fa, ids, tmp / "n.fa")
        self.assertEqual([h for h, _ in read_fasta(out)],
                         ["NC_000001.11 Homo sapiens chromosome 1", "MT123456.1 some GenBank contig"])
        old = pipeline.INDEX_DIR
        pipeline.INDEX_DIR = tmp / "idx"
        try:
            log = []
            prefix = pipeline.nuclear_index(fa, 1, log.append)
            self.assertTrue(any("left out" in m for m in log))
            self.assertTrue(list(prefix.parent.glob("nuc*.bt2")))
            self.assertFalse((prefix.parent / "nuclear_only.fa").exists())
        finally:
            pipeline.INDEX_DIR = old

    def test_utrs_skip_organelles(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "g.fa").write_text(f">chr1\n{CHR}\n>chrM\n{CHR}\n")
        rows = [(c, "R", t, a, b, ".", "+", ".", f"Parent=rna-{c}")
                for c in ("chr1", "chrM") for t, a, b in (("exon", 1, 100), ("CDS", 1, 50))]
        (tmp / "a.gff").write_text(_gff(rows))
        st = extract_utrs_from_gff3(tmp / "g.fa", tmp / "a.gff", tmp / "o.fa", "3utr", 5, exclude={"chrM"})
        self.assertEqual(st.extracted_count, 1)


class Fetch(unittest.TestCase):
    """genomes.fetch from a local HTTP server: gzip, plain, cache, bad file, links."""

    @classmethod
    def setUpClass(cls):
        from smithhunter import netsafe
        cls._allow = netsafe.ALLOW_PRIVATE
        netsafe.ALLOW_PRIVATE = True            # the test server is on 127.0.0.1
        cls.www = Path(tempfile.mkdtemp())
        (cls.www / "g.fa.gz").write_bytes(gzip.compress(f">chr1\n{CHR}\n".encode()))
        (cls.www / "g.fa").write_text(f">chrX\n{CHR}\n")
        (cls.www / "bad.html").write_text("<html>not found</html>")
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=str(cls.www), **k)
        http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        from smithhunter import netsafe
        netsafe.ALLOW_PRIVATE = cls._allow
        cls.srv.shutdown()

    def setUp(self):
        from smithhunter import genomes
        self.g = genomes
        self.old = genomes.GENOMES_DIR
        genomes.GENOMES_DIR = Path(tempfile.mkdtemp()) / "genomes"
        self.log = []

    def tearDown(self):
        self.g.GENOMES_DIR = self.old

    def test_gzip_cache_and_link(self):
        fna, gff = self.g.fetch(f"{self.base}/g.fa.gz", self.log.append)
        self.assertEqual(fna.read_text(), f">chr1\n{CHR}\n")
        self.assertIsNone(gff)
        n = len(self.log)
        self.g.fetch(f"{self.base}/g.fa.gz", self.log.append)
        self.assertIn("found in the cache", self.log[n])
        job = Path(tempfile.mkdtemp())
        self.g.link(fna, job / "inputs" / "nuclear.fasta")
        self.assertTrue((job / "inputs" / "nuclear.fasta").is_symlink())
        (job / "inputs" / "nuclear.fasta").unlink()      # the job's cleanup removes the link only
        self.assertTrue(fna.exists())

    def test_plain_and_not_fasta(self):
        fna, _ = self.g.fetch(f"{self.base}/g.fa", self.log.append)
        self.assertTrue(fna.read_text().startswith(">chrX"))
        with self.assertRaises(RuntimeError):
            self.g.fetch(f"{self.base}/bad.html", self.log.append)

    def test_cleanup_keeps_linked_and_recent(self):
        import time as _t
        from smithhunter import pipeline
        g = self.g
        old_idx, old_data = pipeline.INDEX_DIR, g.DATA_DIR
        root = g.GENOMES_DIR.parent
        pipeline.INDEX_DIR, g.DATA_DIR = root / "indexes", root
        try:
            for name in ("old", "linked", "recent"):
                (g.GENOMES_DIR / name).mkdir(parents=True)
                (g.GENOMES_DIR / name / "genomic.fna").write_text(">a\nA\n")
                (g.GENOMES_DIR / name / "used").write_text("x")
            (pipeline.INDEX_DIR / "abc").mkdir(parents=True)
            past = _t.time() - 40 * 86400
            for p in (g.GENOMES_DIR / "old" / "used", g.GENOMES_DIR / "linked" / "used", pipeline.INDEX_DIR / "abc"):
                os.utime(p, (past, past))
            g.link(g.GENOMES_DIR / "linked" / "genomic.fna", root / "jobs" / "j1" / "inputs" / "nuclear.fasta")
            self.assertEqual(g.cleanup(30), 2)
            self.assertEqual(sorted(p.name for p in g.GENOMES_DIR.iterdir()), ["linked", "recent"])
            self.assertFalse((pipeline.INDEX_DIR / "abc").exists())
        finally:
            pipeline.INDEX_DIR, g.DATA_DIR = old_idx, old_data

    def test_check_source(self):
        self.assertEqual(self.g.check_source("GCF_000001405.40"), "")
        self.assertEqual(self.g.check_source("gca_000001405"), "")
        self.assertEqual(self.g.check_source("https://x.org/g.fa.gz"), "")
        self.assertNotEqual(self.g.check_source("hg38"), "")
        self.assertNotEqual(self.g.check_source("SRR123456"), "")


if __name__ == "__main__":
    unittest.main()
