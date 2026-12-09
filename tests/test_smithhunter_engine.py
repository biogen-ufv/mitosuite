"""Unit tests for the SmithHunterPy v1.0.0 bioinformatics core."""
from __future__ import annotations

import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from smithhunter.alignment import MappedRead, cigar_ref_length, parse_bowtie2_summary
from smithhunter.clustering import (
    FilterParams,
    cluster_mapped_reads,
    compute_strand_coverage,
    export_presumptive_fasta,
    parse_cd_hit_clstr,
)
from smithhunter.io_utils import (
    dna_to_rna,
    extract_circular_subseq,
    load_run_state,
    read_fasta,
    reverse_complement,
    sample_id_from_path,
    sanitize_filename,
    save_run_state,
    write_fasta,
)
from smithhunter.preprocessing import inspect_fastq_lengths, trim_and_filter_reads
from smithhunter.quantification import (
    benjamini_hochberg,
    clean_target_id,
    clean_target_ids_for_go,
    compute_differential_expression,
    compute_rpm,
)
from smithhunter.targets import (
    filter_candidate_smithrnas,
    parse_miranda_output,
    parse_rnahybrid_compact,
    parse_rnafold_output,
    predict_targets_rnahybrid,
)


class TestIOUtils(unittest.TestCase):
    def test_reverse_complement_and_rna(self):
        self.assertEqual(reverse_complement("ATGCGT"), "ACGCAT")
        self.assertEqual(dna_to_rna("atgcgt"), "AUGCGU")

    def test_sanitize_filename_prevents_traversal(self):
        self.assertEqual(sanitize_filename("../../etc/passwd"), "passwd")
        self.assertEqual(sanitize_filename("NC_012920.1.fasta"), "NC_012920.1.fasta")
        self.assertEqual(sanitize_filename("   "), "file")

    def test_sample_id_from_path(self):
        self.assertEqual(sample_id_from_path(Path("/tmp/SRR3662624.fastq.gz")), "SRR3662624")
        self.assertEqual(sample_id_from_path(Path("/tmp/SRR3662624.mito.bam")), "SRR3662624")
        self.assertEqual(sample_id_from_path(Path("/tmp/rep1.trimmed.fastq.gz")), "rep1")

    def test_extract_circular_subseq_wraparound_and_strand(self):
        # Genoma circular de 10 pb: AAAAACCCCC
        genome = "AAAAACCCCC"
        # Wrap-around na origem [-2, 3) -> últimos 2 ('CC') + primeiros 3 ('AAA') = 'CCAAA'
        self.assertEqual(extract_circular_subseq(genome, -2, 3, strand="+"), "CCAAA")
        # Fita reversa de 'CCAAA' -> 'TTTGG'
        self.assertEqual(extract_circular_subseq(genome, -2, 3, strand="-"), "TTTGG")

    def test_run_state_persistence(self):
        with tempfile.TemporaryDirectory() as td:
            w = Path(td)
            save_run_state(w, {"module_a_done": True, "mito_length": 16569})
            loaded = load_run_state(w)
            self.assertTrue(loaded["module_a_done"])
            self.assertEqual(loaded["mito_length"], 16569)


class TestPreprocessing(unittest.TestCase):
    def test_adapter_warning_and_python_trimming(self):
        adapter = "TGGAATTCTCGGGTGCCAAGG"
        srna_seq = "ACGTACGTACGTACGTACGTAA"  # 22 nt
        raw_read = srna_seq + adapter  # 43 nt
        raw_qual = "I" * len(raw_read)

        with tempfile.TemporaryDirectory() as td:
            fq_in = Path(td) / "sample1.fastq.gz"
            with gzip.open(fq_in, "wt", encoding="utf-8") as fh:
                for i in range(50):
                    fh.write(f"@read_{i}\n{raw_read}\n+\n{raw_qual}\n")

            qc_raw = inspect_fastq_lengths(fq_in)
            self.assertEqual(qc_raw.median_len, 43.0)
            self.assertTrue(qc_raw.adapter_warning)

            stats = trim_and_filter_reads(
                in_fastq=fq_in,
                out_dir=Path(td) / "trimmed",
                adapter_3p=adapter,
                min_len=18,
                max_len=30,
                min_qual=20,
                tool="python",
            )
            self.assertEqual(stats.reads_in, 50)
            self.assertEqual(stats.reads_out, 50)
            self.assertEqual(stats.median_len_after, 22.0)


class TestAlignmentHelpers(unittest.TestCase):
    def test_mapped_read_5p_3p_orientation(self):
        r_plus = MappedRead("mtDNA", 100, 122, "+", "A" * 22, "r1", "s1")
        self.assertEqual(r_plus.pos_5p, 100)
        self.assertEqual(r_plus.pos_3p, 121)

        r_minus = MappedRead("mtDNA", 100, 122, "-", "T" * 22, "r2", "s1")
        self.assertEqual(r_minus.pos_5p, 121)
        self.assertEqual(r_minus.pos_3p, 100)

    def test_cigar_ref_length(self):
        self.assertEqual(cigar_ref_length("22M"), 22)
        self.assertEqual(cigar_ref_length("2S18M2I4M1D3S"), 23)

    def test_parse_bowtie2_summary(self):
        stderr = (
            "1000 reads; of these:\n"
            "  1000 (100.00%) were unpaired; of these:\n"
            "    750 (75.00%) aligned 0 times\n"
            "    250 (25.00%) aligned exactly 1 time\n"
        )
        self.assertEqual(parse_bowtie2_summary(stderr), (1000, 250))


class TestClusteringAndFilters(unittest.TestCase):
    def test_smithhunter_strand_boundary_and_replicate_filters(self):
        reads: list[MappedRead] = []
        # Cluster 1 (+): smithRNA verdadeiro com borda 5' conservada em 100, presente em 2 réplicas
        for rep in ("rep1", "rep2"):
            for i in range(15):
                reads.append(MappedRead("mtDNA", 100, 122, "+", "ACGTACGTACGTACGTACGTAA", f"p_{rep}_{i}", rep))

        # Cluster 2 (-): smithRNA verdadeiro na fita reversa (sobreposto em coordenadas, mas fita oposta!)
        # 5' biológico fica em end-1 = 121
        for rep in ("rep1", "rep2"):
            for i in range(12):
                reads.append(MappedRead("mtDNA", 100, 122, "-", "TTACGTACGTACGTACGTACGT", f"m_{rep}_{i}", rep))

        # Cluster 3 (+): degradação aleatória em 500..540 (posições 5' espalhadas -> deve falhar conservação 5')
        for i in range(30):
            start = 500 + (i % 15)
            reads.append(MappedRead("mtDNA", start, start + 22, "+", "G" * 22, f"deg_{i}", "rep1" if i < 15 else "rep2"))

        params = FilterParams(
            min_total_reads=20,
            min_reads_per_rep=5,
            min_replicates=2,
            min_5p_conservation=0.70,
            min_3p_conservation=0.40,
            boundary_tol=1,
            min_len=18,
            max_len=30,
        )
        clusters = cluster_mapped_reads(reads, sample_names=["rep1", "rep2"], params=params)
        passing = [c for c in clusters if c.pass_filter]
        failing = [c for c in clusters if not c.pass_filter]
        self.assertEqual(len(passing), 2)
        self.assertEqual({c.strand for c in passing}, {"+", "-"})
        self.assertGreaterEqual(len(failing), 1)
        self.assertTrue(any("cons5p" in c.filter_reasons for c in failing))

        # Verifica cobertura fita-específica e exportação FASTA
        cov = compute_strand_coverage(reads, {"mtDNA": 1000}, bin_size=50)
        self.assertGreater(max(cov["mtDNA"]["plus"]), 0)
        self.assertGreater(max(cov["mtDNA"]["minus"]), 0)

        with tempfile.TemporaryDirectory() as td:
            fa_out = export_presumptive_fasta(clusters, Path(td) / "presumptive.fasta")
            recs = read_fasta(fa_out)
            self.assertEqual(len(recs), 2)

    def test_parse_cd_hit_clstr(self):
        clstr_text = (
            ">Cluster 0\n"
            "0\t22nt, >readA... *\n"
            "1\t21nt, >readB... at +/95.24%\n"
            ">Cluster 1\n"
            "0\t23nt, >readC... *\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.clstr"
            p.write_text(clstr_text, encoding="utf-8")
            parsed = parse_cd_hit_clstr(p)
            self.assertEqual(parsed, {"readA": ["readA", "readB"], "readC": ["readC"]})


class TestTargetsAndRNAfold(unittest.TestCase):
    def test_parse_rnafold_output(self):
        sample_out = (
            ">smith_0001\n"
            "GGGAAACCCUUUGGGAAACCC\n"
            "((((((....))))))..... ( -8.40)\n"
            ">smith_0002\n"
            "GCGCGCAAAAGCGCGC\n"
            "((((((....)))))) (-16.20)\n"
        )
        parsed = parse_rnafold_output(sample_out)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0], "smith_0001")
        self.assertAlmostEqual(parsed[0][3], -8.4)
        self.assertAlmostEqual(parsed[1][3], -16.2)

    def test_parse_rnahybrid_with_colons_in_original_header(self):
        t_map = {"T000001": ("JO101212.1", "JO101212.1 TSA: Ruditapes philippinarum mRNA")}
        q_map = {"Q000001": ("smith_0001", "smith_0001")}
        compact = "T000001:500:Q000001:22:-24.7:0.0012:142:AAA:UUU:CCC:GGG\n"
        rows = parse_rnahybrid_compact(compact, t_map, q_map)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["cluster_id"], "smith_0001")
        self.assertEqual(rows[0]["target_id"], "JO101212.1")
        self.assertIn("TSA: Ruditapes", rows[0]["target_description"])
        self.assertAlmostEqual(rows[0]["energy"], -24.7)
        self.assertAlmostEqual(rows[0]["pvalue"], 0.0012)

    def test_parse_miranda_output(self):
        t_map = {"T000001": ("NM_000518.5", "NM_000518.5 Homo sapiens HBB")}
        q_map = {"Q000001": ("smith_0001", "smith_0001")}
        txt = ">Q000001\tT000001\t165.00\t-23.50\t2 20\t120 142\t19\t84.21%\t89.47%\n"
        rows = parse_miranda_output(txt, t_map, q_map)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["target_id"], "NM_000518.5")
        self.assertAlmostEqual(rows[0]["energy"], -23.5)

    def test_no_fake_fallback_when_rnahybrid_missing(self):
        with tempfile.TemporaryDirectory() as td:
            q = write_fasta([("smith_0001", "ACGTACGTACGTACGTACGTAA")], Path(td) / "q.fa")
            t = write_fasta([("NM_000518.5", "A" * 100)], Path(td) / "t.fa")
            with patch("smithhunter.targets.has_tool", return_value=False):
                with self.assertRaises(RuntimeError):
                    predict_targets_rnahybrid(q, t, Path(td) / "out")

    def test_filter_candidate_smithrnas(self):
        with tempfile.TemporaryDirectory() as td:
            fa = write_fasta([("smith_0001", "A" * 22), ("smith_0002", "C" * 22)], Path(td) / "pres.fa")
            preds = [
                {"cluster_id": "smith_0001", "target_id": "NM_1", "energy": -25.0, "pvalue": 0.01},
                {"cluster_id": "smith_0002", "target_id": "NM_2", "energy": -12.0, "pvalue": 0.20},
            ]
            out_fa, kept, n_cands = filter_candidate_smithrnas(fa, preds, Path(td) / "cand.fa", max_mfe=-20.0, max_pvalue=0.05)
            self.assertEqual(n_cands, 1)
            self.assertEqual(len(kept), 1)
            self.assertEqual(read_fasta(out_fa)[0][0], "smith_0001")


class TestQuantificationAndGO(unittest.TestCase):
    def test_rpm_and_differential_expression(self):
        counts = {
            "smith_1": {"c1": 100, "c2": 110, "t1": 400, "t2": 420},
            "smith_2": {"c1": 200, "c2": 190, "t1": 200, "t2": 210},
        }
        lib_sizes = {"c1": 1_000_000, "c2": 1_000_000, "t1": 1_000_000, "t2": 1_000_000}
        rpm = compute_rpm(counts, ["c1", "c2", "t1", "t2"], lib_sizes)
        self.assertAlmostEqual(rpm["smith_1"]["c1"], 100.0)
        self.assertAlmostEqual(rpm["smith_1"]["t1"], 400.0)

        diff = compute_differential_expression(rpm, group1=["c1", "c2"], group2=["t1", "t2"])
        by_id = {r["cluster_id"]: r for r in diff}
        self.assertGreater(by_id["smith_1"]["log2FC"], 1.9)
        self.assertIsNotNone(by_id["smith_1"]["pvalue"])
        self.assertIsNotNone(by_id["smith_1"]["padj"])

    def test_benjamini_hochberg(self):
        adj = benjamini_hochberg([0.001, 0.04, 0.5, None])
        self.assertAlmostEqual(adj[0], 0.003)
        self.assertAlmostEqual(adj[1], 0.06)
        self.assertAlmostEqual(adj[2], 0.5)
        self.assertIsNone(adj[3])

    def test_clean_target_ids_for_go(self):
        self.assertEqual(clean_target_id("ref|NM_000518.5| Homo sapiens HBB"), "NM_000518")
        self.assertEqual(clean_target_id("ENSMUST00000123456.4 gene=Hbb-b1"), "Hbb-b1")
        self.assertEqual(clean_target_id("ENSG00000244734.4 transcript"), "ENSG00000244734")
        cleaned = clean_target_ids_for_go(["ref|NM_000518.5| desc", "NM_000518.5 dup", "ENSG00000244734.4"])
        self.assertEqual(cleaned, ["NM_000518", "ENSG00000244734"])


class TestDownstreamAndReport(unittest.TestCase):
    def test_mirbase_seed_similarity(self):
        from smithhunter.downstream import compare_with_mirbase

        with tempfile.TemporaryDirectory() as td:
            smith_fa = write_fasta([("smith_1", "UGAGGUAGUAGGUUGUAUAGUU")], Path(td) / "s.fa")
            mir_fa = write_fasta(
                [
                    ("hsa-let-7a-5p MIMAT0000062", "UGAGGUAGUAGGUUGUAUAGUU"),
                    ("hsa-miR-999-5p", "CCCCCCCCCCCCCCCCCCCCCC"),
                ],
                Path(td) / "mir.fa",
            )
            hits = compare_with_mirbase(smith_fa, mir_fa, max_seed_mismatches=1)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["mirna_id"], "hsa-let-7a-5p")
            self.assertEqual(hits[0]["seed_mismatches"], 0)

    def test_cross_species_circular_conservation(self):
        from smithhunter.downstream import compare_cross_species_mtdna

        smith_seq = "ACGTACGTACGTACGTACGTAA"  # 22 nt
        with tempfile.TemporaryDirectory() as td:
            smith_fa = write_fasta([("smith_1", smith_seq)], Path(td) / "s.fa")
            # Espécie 1: match exato cruzando a origem circular!
            sp1_genome = smith_seq[10:] + ("T" * 100) + smith_seq[:10]
            # Espécie 2: match na fita reversa com 1 mismatch
            rev_s = list(reverse_complement(smith_seq))
            rev_s[5] = "A" if rev_s[5] != "A" else "G"
            sp2_genome = ("C" * 50) + "".join(rev_s) + ("G" * 50)

            p1 = write_fasta([("sp1", sp1_genome)], Path(td) / "species_A.fasta")
            p2 = write_fasta([("sp2", sp2_genome)], Path(td) / "species_B.fasta")

            rows, mat = compare_cross_species_mtdna(smith_fa, [p1, p2], max_mismatches=2)
            self.assertEqual(len(rows), 2)
            self.assertEqual(mat["smith_1"]["species_A"], 100.0)
            self.assertGreater(mat["smith_1"]["species_B"], 90.0)
            self.assertTrue(all(r["conserved"] for r in rows))

    def test_nuclear_rnaseq_inverse_correlation(self):
        from smithhunter.downstream import integrate_nuclear_rnaseq

        preds = [
            {"cluster_id": "smith_1", "target_id": "NM_001.1", "target_description": "NM_001.1 GeneA", "energy": -26.0},
            {"cluster_id": "smith_2", "target_id": "NM_002.1", "target_description": "NM_002.1 GeneB", "energy": -22.0},
            {"cluster_id": "smith_3", "target_id": "NM_003.1", "target_description": "NM_003.1 GeneC", "energy": -21.0},
        ]
        smith_diff = [
            {"cluster_id": "smith_1", "log2FC": 2.5},
            {"cluster_id": "smith_2", "log2FC": -2.0},
            {"cluster_id": "smith_3", "log2FC": 1.8},
        ]
        rnaseq = [
            {"gene": "NM_001", "log2FoldChange": -1.9, "padj": 0.001},
            {"gene": "NM_002", "log2FoldChange": 1.6, "padj": 0.01},
            {"gene": "NM_003", "log2FoldChange": 1.2, "padj": 0.04},
        ]
        merged, stats = integrate_nuclear_rnaseq(preds, smith_diff, rnaseq, "gene", "log2FoldChange", "padj")
        self.assertEqual(stats["n_pairs"], 3)
        self.assertEqual(stats["n_anticorrelated"], 2)

    def test_rnaseq_matches_utr_ids_with_coordinates(self):
        from smithhunter.downstream import integrate_nuclear_rnaseq
        preds = [{"cluster_id": "s1", "target_id": "TRINITY_DN1_c0_g1_i1__100_400", "energy": -25.0}]
        merged, stats = integrate_nuclear_rnaseq(preds, [{"cluster_id": "s1", "log2FC": 2.0}],
                                                 [{"gene": "TRINITY_DN1_c0_g1_i1", "lfc": -1.5}], "gene", "lfc")
        self.assertEqual((stats["n_pairs"], stats["n_anticorrelated"]), (1, 1))

    def test_reproducibility_report_generation(self):
        import json
        from smithhunter.reporting import write_report

        with tempfile.TemporaryDirectory() as td:
            w = Path(td)
            (w / "results").mkdir()
            (w / "summary.json").write_text(json.dumps({
                "mito_id": "NC_012920.1", "mito_length": 16569, "samples": ["rep1", "rep2"],
                "stages": {"discovery": {"params": {"min_total_reads": 20}, "n_clusters": 5, "n_smithrnas": 2}}}))
            md_p, html_p = write_report(w)
            self.assertIn("Materials and Methods", md_p.read_text(encoding="utf-8"))
            html = html_p.read_text(encoding="utf-8")
            self.assertIn("16569", html)
            self.assertIn("2 of 5 clusters", html)


class TestMitoSuiteFixes(unittest.TestCase):
    """Fixes made when SmithHunterPy entered MitoSuite."""

    def _r(self, start, end, strand="+", sample="s1", seq=None):
        return MappedRead("mt", start, end, strand, seq or "A" * (end - start), "", sample)

    def test_collapsed_equals_expanded(self):
        from smithhunter.clustering import collapse_reads
        reads = [self._r(100, 122)] * 30 + [self._r(101, 122)] * 5 + [self._r(300, 320, "-")] * 12
        a = cluster_mapped_reads(reads, ["s1"], FilterParams(min_replicates=1, min_reads_per_rep=1))
        b = cluster_mapped_reads(collapse_reads(reads), ["s1"], FilterParams(min_replicates=1, min_reads_per_rep=1))
        self.assertEqual([c.to_row() for c in a], [c.to_row() for c in b])
        self.assertEqual(sorted(c.total_reads for c in a), [12, 35])

    def test_fold_circular(self):
        from smithhunter.alignment import fold_circular
        r = fold_circular(self._r(16600, 16622), {"mt": 16569})
        self.assertEqual((r.start, r.end), (31, 53))
        r = fold_circular(self._r(16560, 16582), {"mt": 16569})      # across the origin: kept
        self.assertEqual((r.start, r.end), (16560, 16582))

    def test_circular_overlap_and_feature_parts(self):
        from smithhunter.annotation import MitoFeature, best_feature, circular_overlap
        self.assertEqual(circular_overlap(16560, 16582, 0, 100, 16569), 13)
        dloop = [MitoFeature("mt", "D-loop", "CR", 16024, 16569, "+"), MitoFeature("mt", "D-loop", "CR", 0, 576, "+"),
                 MitoFeature("mt", "tRNA", "trnF", 576, 647, "+")]
        f, ov = best_feature(600, 620, "+", dloop, 16569)
        self.assertEqual((f.name, ov), ("trnF", 20))                 # not swallowed by a whole-genome D-loop

    def test_genbank_origin_spanning_feature(self):
        from smithhunter.annotation import parse_genbank_features
        gb = """LOCUS       TEST                     200 bp    DNA     circular MIT 01-JAN-2000
FEATURES             Location/Qualifiers
     source          1..200
     D-loop          join(181..200,1..20)
                     /note="control region"
     misc_feature    50..60
                     /note="something else"
     tRNA            100..150
                     /product="tRNA-Phe"
ORIGIN
        1 """ + "acgtacgtac" * 20 + "\n//\n"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.gb"
            p.write_text(gb)
            feats = parse_genbank_features(p)
        spans = sorted((f.feature_type, f.start, f.end) for f in feats)
        self.assertEqual(spans, [("D-loop", 0, 20), ("D-loop", 180, 200), ("tRNA", 99, 150)])

    def test_consensus_needs_the_same_site(self):
        from smithhunter.targets import compute_target_consensus
        rh = [{"cluster_id": "s1", "target_id": "g1", "position": 100, "energy": -25.0},
              {"cluster_id": "s1", "target_id": "g2", "position": 100, "energy": -22.0}]
        mi = [{"cluster_id": "s1", "target_id": "g1", "position": 110, "energy": -21.0},
              {"cluster_id": "s1", "target_id": "g2", "position": 900, "energy": -20.0}]
        out = compute_target_consensus({"RNAhybrid": rh, "miRanda": mi})
        self.assertEqual([(r["target_id"], r["n_tools"]) for r in out], [("g1", 2)])

    def test_rnacalibrate_failed_fits_are_dropped(self):
        from smithhunter.targets import parse_rnacalibrate
        out = parse_rnacalibrate("a 8 -0.554096 0.843762\nb -1 0.000000 0.000000\nc 4 -nan -nan\n")
        self.assertEqual(out, {"a": (-0.554096, 0.843762)})

    def test_counts_use_the_clustering_rule(self):
        from smithhunter.quantification import count_collapsed_for_clusters
        meta = [{"cluster_id": "c1", "chrom": "mt", "strand": "+", "start": 100, "end": 122}]
        reads = [(self._r(100, 122), 10), (self._r(120, 142), 7)]     # 2 nt of 22 inside: not counted
        self.assertEqual(count_collapsed_for_clusters(reads, meta, ["s1"])["c1"]["s1"], 10)


if __name__ == "__main__":
    unittest.main()


class TestAnnotationAndUTRs(unittest.TestCase):
    def test_parse_genbank_and_annotate_clusters_and_export_igv(self):
        from smithhunter.annotation import (
            annotate_clusters_with_features,
            export_clusters_bed,
            export_clusters_gff3,
            parse_genbank_features,
        )

        gb_sample = """LOCUS       MT_TEST                16000 bp    DNA     circular INV 01-JAN-2025
VERSION     MT_TEST.1
FEATURES             Location/Qualifiers
     tRNA            101..170
                     /product="tRNA-Met"
     CDS             complement(501..1500)
                     /gene="COX1"
     rRNA            2001..3200
                     /product="16S ribosomal RNA"
ORIGIN
//
"""
        with tempfile.TemporaryDirectory() as td:
            gb_p = Path(td) / "mito.gb"
            gb_p.write_text(gb_sample, encoding="utf-8")
            feats = parse_genbank_features(gb_p)
            self.assertEqual(len(feats), 3)
            self.assertEqual(feats[0].feature_type, "tRNA")
            self.assertEqual(feats[1].strand, "-")
            self.assertEqual(feats[1].name, "COX1")

            clusters = [
                {"cluster_id": "smith_1", "chrom": "MT_TEST.1", "start": 110, "end": 132, "strand": "+", "total_reads": 50, "rep_seq": "A" * 22},
                {"cluster_id": "smith_2", "chrom": "MT_TEST.1", "start": 600, "end": 622, "strand": "+", "total_reads": 30, "rep_seq": "C" * 22},
                {"cluster_id": "smith_3", "chrom": "MT_TEST.1", "start": 9000, "end": 9022, "strand": "+", "total_reads": 25, "rep_seq": "G" * 22},
            ]
            ann = annotate_clusters_with_features(clusters, feats)
            self.assertEqual(ann[0]["mito_feature_type"], "tRNA")
            self.assertEqual(ann[0]["mito_orientation"], "sense")
            self.assertEqual(ann[1]["mito_gene"], "COX1")
            self.assertEqual(ann[1]["mito_orientation"], "antisense")
            self.assertEqual(ann[2]["mito_feature_type"], "Intergenic")

            bed_p = export_clusters_bed(ann, Path(td) / "out.bed")
            gff_p = export_clusters_gff3(ann, Path(td) / "out.gff3")
            self.assertIn("smith_1\t50\t+", bed_p.read_text(encoding="utf-8"))
            self.assertIn("mito_gene=COX1", gff_p.read_text(encoding="utf-8"))

    def test_extract_3utr_from_mrna_orf(self):
        from smithhunter.utr_extractor import extract_utrs_from_mrna_fasta

        five_utr = "C" * 40
        orf = "ATG" + ("GCT" * 60) + "TAA"  # 186 nt
        three_utr = "ATGCGTAATT" * 6  # 60 nt
        with tempfile.TemporaryDirectory() as td:
            in_fa = write_fasta([("NM_TEST.1 mRNA", five_utr + orf + three_utr)], Path(td) / "mrna.fa")
            stats3 = extract_utrs_from_mrna_fasta(in_fa, Path(td) / "utr3.fa", utr_type="3utr", min_orf_len=150, min_utr_len=30)
            self.assertEqual(stats3.extracted_count, 1)
            self.assertEqual(read_fasta(stats3.out_fasta)[0][1], three_utr)

            stats5 = extract_utrs_from_mrna_fasta(in_fa, Path(td) / "utr5.fa", utr_type="5utr", min_orf_len=150, min_utr_len=30)
            self.assertEqual(stats5.extracted_count, 1)
            self.assertEqual(read_fasta(stats5.out_fasta)[0][1], five_utr)

    def test_extract_utrs_from_bed(self):
        from smithhunter.utr_extractor import extract_utrs_from_bed

        with tempfile.TemporaryDirectory() as td:
            tr_fa = write_fasta([("TRINITY_1", "A" * 100 + "G" * 50)], Path(td) / "tr.fa")
            bed_p = Path(td) / "utr.bed"
            bed_p.write_text("TRINITY_1\t100\t150\n", encoding="utf-8")
            st = extract_utrs_from_bed(tr_fa, bed_p, Path(td) / "out.fa", min_utr_len=20)
            self.assertEqual(st.extracted_count, 1)
            self.assertEqual(read_fasta(st.out_fasta)[0][1], "G" * 50)


class TestPitaConsensusAndDuplex(unittest.TestCase):
    def test_parse_pita_and_consensus(self):
        from smithhunter.targets import compute_target_consensus, parse_pita_output

        t_map = {"T000001": ("NM_1", "NM_1 GeneA"), "T000002": ("NM_2", "NM_2 GeneB")}
        q_map = {"Q000001": ("smith_1", "smith_1")}
        pita_txt = (
            "UTR\tmicroRNA\tStart\tEnd\tSeed\tdGduplex\tdGopen\tddG\n"
            "T000001\tQ000001\t120\t142\t8:0:0\t-22.4\t-8.1\t-14.3\n"
            "T000002\tQ000001\t200\t222\t7:0:0\t-16.0\t-12.0\t-4.0\n"
        )
        pita_rows = parse_pita_output(pita_txt, t_map, q_map, max_ddg=-10.0)
        self.assertEqual(len(pita_rows), 1)
        self.assertEqual(pita_rows[0]["target_id"], "NM_1")
        self.assertAlmostEqual(pita_rows[0]["ddg"], -14.3)

        rnh_rows = [
            {"cluster_id": "smith_1", "target_id": "NM_1", "target_description": "NM_1 GeneA", "energy": -25.0, "pvalue": 0.002, "position": 120},
            {"cluster_id": "smith_1", "target_id": "NM_3", "target_description": "NM_3 GeneC", "energy": -21.0, "pvalue": 0.03, "position": 80},
        ]
        cons = compute_target_consensus({"RNAhybrid": rnh_rows, "PITA": pita_rows}, min_tools=2)
        self.assertEqual(len(cons), 1)
        self.assertEqual(cons[0]["target_id"], "NM_1")
        self.assertEqual(cons[0]["tool"], "PITA+RNAhybrid")

    def test_seed_duplex_alignment(self):
        from smithhunter.targets import build_seed_duplex_alignment

        # smithRNA 5'->3': U [G C A U G C A] UUUU... -> reverso complementar perfeito no alvo
        smith = "UGCAUGCAUUUUAAAACCCGGG"
        target_site = reverse_complement(smith.replace("U", "T")).replace("T", "U")
        target_seq = ("A" * 20) + target_site + ("C" * 20)
        aln = build_seed_duplex_alignment(smith, target_seq, position_1based=21)
        self.assertEqual(aln["seed_matches"], 7)
        self.assertEqual(aln["total_matches"], len(smith))


class TestAdvancedAnalyses(unittest.TestCase):
    def test_stem_loop_primer_and_probe_design(self):
        from smithhunter.advanced import STEM_LOOP_BACKBONE, UNIVERSAL_REVERSE_PRIMER, design_stem_loop_primers

        smith = "UGAGGUAGUAGGUUGUAUAGUU"  # 22 nt
        rows = design_stem_loop_primers([("smith_0001", smith)], target_tm=60.0)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertTrue(r["stem_loop_rt_primer"].startswith(STEM_LOOP_BACKBONE))
        self.assertEqual(len(r["stem_loop_rt_primer"]), len(STEM_LOOP_BACKBONE) + 6)
        self.assertEqual(r["universal_reverse_primer"], UNIVERSAL_REVERSE_PRIMER)
        self.assertEqual(r["northern_ish_probe"], reverse_complement(smith.replace("U", "T")))
        self.assertGreaterEqual(r["forward_tm_C"], 50.0)

    def test_isomirs_nta_and_rna_editing_detection(self):
        from smithhunter.advanced import analyze_isomirs_and_editing

        # Reference mtDNA: canon smithRNA at [100, 122) on '+' strand
        canon_dna = "ACGTACGTACGTACGTACGTAA"  # pos 5 (1-based) is 'A'
        mito_seq = ("T" * 100) + canon_dna + ("C" * 100)

        reads = []
        # 14 canonical reads
        for i in range(14):
            reads.append(MappedRead("MT", 100, 122, "+", canon_dna, f"c_{i}", "s1"))
        # 4 reads with A-to-I (A>G) edit at position 5 (inside seed 2-8!)
        edited_dna = canon_dna[:4] + "G" + canon_dna[5:]
        for i in range(4):
            reads.append(MappedRead("MT", 100, 122, "+", edited_dna, f"e_{i}", "s1"))
        # 2 reads with 5' seed shift (+1 nt) and 3' non-templated U ('T') addition
        nta_dna = canon_dna[1:] + "T"  # ends with T whereas mito_seq[122] is 'C'
        for i in range(2):
            reads.append(MappedRead("MT", 101, 123, "+", nta_dna, f"n_{i}", "s1"))

        cluster_rows = [
            {
                "cluster_id": "smith_1",
                "chrom": "MT",
                "start": 100,
                "end": 123,
                "strand": "+",
                "peak_5p": 100,
                "peak_3p": 121,
                "rep_seq": canon_dna,
            }
        ]
        iso_rows, edit_rows = analyze_isomirs_and_editing(reads, cluster_rows, {"MT": mito_seq}, min_edit_freq=0.05, min_alt_reads=3)
        self.assertEqual(len(iso_rows), 1)
        self.assertAlmostEqual(iso_rows[0]["seed_shift_5p_pct"], 10.0)
        self.assertAlmostEqual(iso_rows[0]["nta_3p_U_pct"], 10.0)

        self.assertEqual(len(edit_rows), 1)
        self.assertEqual(edit_rows[0]["pos_in_smithrna"], 5)
        self.assertTrue(edit_rows[0]["in_seed_2_8"])
        self.assertEqual(edit_rows[0]["edit_class"], "A>G mismatch (possible A-to-I editing)")

    def test_trf_subtype_classification(self):
        from smithhunter.advanced import classify_trf_subtypes
        from smithhunter.annotation import MitoFeature

        feats = [
            MitoFeature("MT", "tRNA", "tRNA-Met", 100, 170, "+"),
            MitoFeature("MT", "rRNA", "16S", 500, 2000, "-"),
        ]
        clusters = [
            {"cluster_id": "s1", "chrom": "MT", "start": 101, "end": 123, "strand": "+"},  # 5'-tRF
            {"cluster_id": "s2", "chrom": "MT", "start": 148, "end": 169, "strand": "+"},  # 3'-tRF
            {"cluster_id": "s3", "chrom": "MT", "start": 125, "end": 145, "strand": "+"},  # i-tRF
            {"cluster_id": "s4", "chrom": "MT", "start": 101, "end": 133, "strand": "+"},  # 5'-tRF-half (32 nt)
            {"cluster_id": "s5", "chrom": "MT", "start": 1975, "end": 1998, "strand": "-"},  # 5'-rRF on '-' strand
        ]
        res = classify_trf_subtypes(clusters, feats)
        self.assertEqual([r["sncrna_subtype"] for r in res], ["5'-tRF", "3'-tRF", "i-tRF", "5'-tRF-half", "5'-rRF"])

    def test_retrograde_mitocarta_fisher_enrichment(self):
        from smithhunter.advanced import test_retrograde_enrichment

        # 5 OXPHOS/MitoCarta genes out of 10 targets against 20,000 genome background -> huge enrichment!
        targets = ["NDUFA1", "COX4I1", "ATP5F1A", "TFAM", "SDHA", "GENE1", "GENE2", "GENE3", "GENE4", "GENE5"]
        res = test_retrograde_enrichment(targets, default_background_size=20000)
        self.assertEqual(res["n_retrograde_hits"], 5)
        self.assertGreater(res["odds_ratio"], 50.0)
        self.assertLess(res["fisher_pvalue"], 1e-5)
        self.assertTrue(res["significant_005"])

    def test_network_centrality_and_convergent_targets(self):
        from smithhunter.advanced import analyze_network_topology

        preds = [
            {"cluster_id": "smith_1", "target_id": "T_SHARED", "energy": -26.0},
            {"cluster_id": "smith_2", "target_id": "T_SHARED", "energy": -24.0},
            {"cluster_id": "smith_3", "target_id": "T_SHARED", "energy": -21.0},
            {"cluster_id": "smith_1", "target_id": "T_ONLY1", "energy": -22.0},
            {"cluster_id": "smith_2", "target_id": "T_ONLY2", "energy": -20.0},
        ]
        hubs, conv = analyze_network_topology(preds, min_convergent_regulators=2)
        self.assertEqual(len(hubs), 3)
        self.assertEqual(len(conv), 1)
        self.assertEqual(conv[0]["target_id"], "T_SHARED")
        self.assertEqual(conv[0]["n_regulators"], 3)
        self.assertGreater(conv[0]["betweenness"], 0.0)

    def test_cross_species_synteny_enrichment(self):
        from smithhunter.advanced import enrich_conservation_with_synteny_and_structure

        gb_sp = """LOCUS       SP1                16000 bp    DNA     circular INV 01-JAN-2025
VERSION     SP1.1
FEATURES             Location/Qualifiers
     tRNA            101..170
                     /product="tRNA-Met"
ORIGIN
//
"""
        with tempfile.TemporaryDirectory() as td:
            gb_p = Path(td) / "sp1.gb"
            gb_p.write_text(gb_sp, encoding="utf-8")
            cons = [{"cluster_id": "smith_1", "species": "sp1", "identity_pct": 95.5, "mismatches": 1, "strand": "+", "position_1based": 110, "conserved": True}]
            ref_rows = [{"cluster_id": "smith_1", "rep_len": 22, "mito_feature_type": "tRNA", "mito_gene": "tRNA-Met"}]
            out = enrich_conservation_with_synteny_and_structure(
                cons, ref_rows, {}, {"sp1": gb_p}, Path(td), run_rnafold=False
            )
            self.assertEqual(out[0]["ortholog_feature_type"], "tRNA")
            self.assertTrue(out[0]["syntenic_conserved"])

    def test_pydeseq2_fallback_cleanly_when_unavailable(self):
        from smithhunter.quantification import compute_pydeseq2_differential

        counts = {"s1": {"g1a": 100, "g1b": 120, "g2a": 500, "g2b": 520}}
        rpm = {"s1": {"g1a": 100.0, "g1b": 120.0, "g2a": 500.0, "g2b": 520.0}}
        rows, msg = compute_pydeseq2_differential(counts, rpm, ["g1a", "g1b"], ["g2a", "g2b"])
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["log2FC"], 1.5)
        self.assertTrue(len(msg) > 0)
