"""Tests for multi-GBK upload, comparative hidden ORF analysis, and graphical exports in SMAUG."""
from __future__ import annotations

import ast
import json
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AVES5_GB = ROOT / "tests" / "smoke" / "data" / "aves5.gb"
HUMAN_GB = ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb"


def test_multigbk_parsing_bom_and_headers():
    from smaug.parsers import load_genomes_from_text

    raw = AVES5_GB.read_text(encoding="utf-8")
    recs = load_genomes_from_text("\ufeff" + (" " * 600) + "\n" + raw, filename="aves5.gbk.gz")
    assert len(recs) == 5
    assert all(r.length > 15000 and len(r.features) >= 35 for r in recs)


def test_canonical_host_gene_normalization_across_conventions():
    from smaug.comparative import canonical_host_gene_name

    assert canonical_host_gene_name("RNR1", "rRNA") == "rrnS (12S)"
    assert canonical_host_gene_name("12S rRNA", "rRNA") == "rrnS (12S)"
    assert canonical_host_gene_name("rrnS", "rRNA") == "rrnS (12S)"
    assert canonical_host_gene_name("RNR2", "rRNA") == "rrnL (16S)"
    assert canonical_host_gene_name("16S rRNA", "rRNA") == "rrnL (16S)"
    assert canonical_host_gene_name("COI", "CDS") == "COX1"
    assert canonical_host_gene_name("CO1", "CDS") == "COX1"
    assert canonical_host_gene_name("COB", "CDS") == "CYTB"
    assert canonical_host_gene_name("NAD4L", "CDS") == "ND4L"
    assert canonical_host_gene_name("CR", "D-loop") == "D-loop"
    assert canonical_host_gene_name(None) == "Intergenic"


def test_comparative_analysis_on_aves5_and_human_mixed_conventions():
    from smaug.comparative import (
        export_comparative_all_orfs_tsv,
        export_comparative_clusters_tsv,
        export_comparative_conserved_fasta,
        export_comparative_json,
        export_comparative_multigbk,
        export_comparative_summary_tsv,
        run_comparative_analysis,
    )
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genomes_from_text

    aves_recs = load_genomes_from_text(AVES5_GB.read_text(encoding="utf-8"), filename="aves5.gb")
    human_rec = load_genomes_from_text(HUMAN_GB.read_text(encoding="utf-8"), filename="human.gb")[0]
    cohort = aves_recs + [human_rec]

    progress_log = []
    comp = run_comparative_analysis(
        cohort,
        AnalysisConfig.from_preset("mdp"),
        identity_threshold=70.0,
        use_record_genetic_code=True,
        on_progress=lambda d, t, m: progress_log.append((d, t, m)),
    )

    assert len(comp.sample_order) == 6
    assert len(comp.sample_metrics) == 6
    assert comp.summary["total_samples"] == 6
    assert comp.summary["total_orfs_across_samples"] > 5000
    assert comp.summary["conserved_clusters"] > 50
    assert comp.summary["total_known_mdp_matches"] >= 1  # Humanin/SHLPs in human rCRS
    assert progress_log and progress_log[-1][0] == progress_log[-1][1]

    # Mixed RNR1/RNR2 (human) and 12S/16S rRNA (birds) must normalize onto the same host-gene columns
    assert "rrnS (12S)" in comp.host_gene_order
    assert "rrnL (16S)" in comp.host_gene_order
    assert "RNR1" not in comp.host_gene_order and "12S rRNA" not in comp.host_gene_order
    assert all(comp.host_gene_matrix[sid].get("rrnL (16S)", 0) > 0 for sid in comp.sample_order)

    # Pairwise Jaccard matrix is symmetric with 1.0 on diagonal
    for s1 in comp.sample_order:
        assert comp.jaccard_matrix[s1][s1] == 1.0
        for s2 in comp.sample_order:
            assert comp.jaccard_matrix[s1][s2] == comp.jaccard_matrix[s2][s1]
            assert 0.0 <= comp.jaccard_matrix[s1][s2] <= 1.0
            assert comp.shared_cluster_matrix[s1][s2] == comp.shared_cluster_matrix[s2][s1]

    # Exports work cleanly and multi-GBK roundtrips back to 6 records
    sum_tsv = export_comparative_summary_tsv(comp)
    assert len(sum_tsv.splitlines()) == 7  # header + 6 samples

    cl_tsv = export_comparative_clusters_tsv(comp)
    assert cl_tsv.startswith("cluster_id\tconservation_tier\t")

    all_tsv = export_comparative_all_orfs_tsv(comp)
    assert len(all_tsv.splitlines()) == comp.summary["total_orfs_across_samples"] + 1

    faa = export_comparative_conserved_fasta(comp, min_samples=2)
    assert faa.startswith(">CLUST_")

    mgbk = export_comparative_multigbk(comp)
    reparsed = load_genomes_from_text(mgbk, filename="out.gbk")
    assert len(reparsed) == 6

    parsed_json = json.loads(export_comparative_json(comp))
    assert parsed_json["summary"]["total_samples"] == 6

    # Background job pickle roundtrip
    blob = pickle.dumps(comp, protocol=pickle.HIGHEST_PROTOCOL)
    restored = pickle.loads(blob)
    assert restored.summary == comp.summary


def test_duplicate_sample_ids_are_disambiguated():
    from smaug.comparative import run_comparative_analysis
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genomes_from_text

    human = load_genomes_from_text(HUMAN_GB.read_text(encoding="utf-8"), filename="human.gb")[0]
    comp = run_comparative_analysis([human, human], AnalysisConfig.from_preset("strict"), identity_threshold=80.0)
    assert len(set(comp.sample_order)) == 2
    # Identical genomes must have 100% pairwise Jaccard and all clusters as core
    s1, s2 = comp.sample_order
    assert comp.jaccard_matrix[s1][s2] == 1.0
    assert comp.summary["core_clusters"] == comp.summary["total_clusters"]
    assert comp.summary["unique_clusters"] == 0


def test_comparative_svg_visualizations_and_html_report():
    from smaug.comparative import run_comparative_analysis
    from smaug.comparative_viz import (
        render_comparative_html_report,
        render_comparative_overview_svg,
        render_comparative_synteny_svg,
    )
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genomes_from_text

    aves_recs = load_genomes_from_text(AVES5_GB.read_text(encoding="utf-8"), filename="aves5.gb")
    comp = run_comparative_analysis(aves_recs, AnalysisConfig.from_preset("standard"), identity_threshold=70.0)

    ov_svg = render_comparative_overview_svg(comp)
    syn_svg = render_comparative_synteny_svg(comp)

    # Both SVGs must be strictly well-formed XML
    ov_root = ET.fromstring(ov_svg)
    syn_root = ET.fromstring(syn_svg)
    assert ov_root.tag.endswith("svg")
    assert syn_root.tag.endswith("svg")
    assert "SMAUG Comparative Mitochondrial Hidden ORF Overview" in ov_svg
    assert "Comparative Mitogenome Synteny" in syn_svg

    html_rep = render_comparative_html_report(comp, overview_svg=ov_svg, synteny_svg=syn_svg)
    assert "<!DOCTYPE html>" in html_rep
    assert "smaug-comp-overview-svg" in html_rep
    assert "smaug-comp-synteny-svg" in html_rep
    assert "const CLUSTERS =" in html_rep


def test_run_comparative_job_entrypoint():
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genomes_from_text
    from smaug.pipeline import run_comparative_job

    aves_recs = load_genomes_from_text(AVES5_GB.read_text(encoding="utf-8"), filename="aves5.gb")[:3]
    steps = []
    out = run_comparative_job(
        aves_recs,
        AnalysisConfig.from_preset("strict"),
        identity_threshold=70.0,
        progress=lambda f, t="": steps.append(f),
    )
    assert out["comparative_result"].summary["total_samples"] == 3
    assert out["overview_svg"].startswith("<svg")
    assert out["synteny_svg"].startswith("<svg")
    assert steps and steps == sorted(steps)


def test_app_smaug_compiles_cleanly():
    src = (ROOT / "app_smaug.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert {
        "main",
        "_render_results",
        "_render_comparative_results",
        "_build_context_stacked_fig",
        "_build_density_strand_fig",
        "_build_host_heatmap_fig",
        "_build_conserved_matrix_fig",
        "_build_jaccard_heatmap_fig",
        "_build_length_violin_fig",
        "_build_biophysical_scatter_fig",
        "_build_start_codon_fig",
    } <= fn_names


def test_app_smaug_multigbk_end_to_end_via_streamlit_apptest():
    """Simulate uploading a multi-GBK (aves5.gb) and running comparative analysis in Streamlit."""
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        return  # streamlit not installed in bare Python environment

    gb_bytes = AVES5_GB.read_bytes()
    harness = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from unittest.mock import patch\n"
        "import app_smaug\n"
        "class _Up:\n"
        "    name = 'aves5.gb'\n"
        f"    def getvalue(self): return {gb_bytes!r}\n"
        "with patch('common.workspace.uploader', return_value=[_Up()]):\n"
        "    app_smaug.main()\n"
    )
    at = AppTest.from_string(harness, default_timeout=60)
    at.run()
    assert not at.exception, f"Upload render error: {at.exception}"

    run_buttons = [b for b in at.button if "Run SMAUG Comparative" in b.label]
    assert run_buttons, "Run SMAUG Comparative Analysis button not rendered"
    run_buttons[0].click().run()
    assert not at.exception, f"Comparative run error: {at.exception}"
    assert len(at.metric) >= 6
    assert len(at.tabs) == 6


def test_scientific_names_cleaned_and_truncated_locus_never_shown():
    """GenBank source /organism is preferred, underscores are removed, 16-char LOCUS prefixes
    are never appended or collided, and comparative SVGs render full italic species names."""
    from smaug.comparative import run_comparative_analysis
    from smaug.comparative_viz import (
        render_comparative_html_report,
        render_comparative_overview_svg,
        render_comparative_synteny_svg,
    )
    from smaug.models import AnalysisConfig
    from smaug.parsers import format_genome_header_label, load_genomes_from_text
    from smaug.pipeline import run_analysis
    from smaug.report import render_html_report
    from smaug.visualizer import render_circular_svg, render_host_genes_svg

    seq_a = ("ATGAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTAA" * 6)
    seq_b = ("ATGAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTAG" * 6)
    seq_c = ("ATGAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTGA" * 6)

    def _mk_gbk(locus: str, header_org: str, source_org: str, seq: str, acc: str = "") -> str:
        acc_line = f"ACCESSION   {acc or locus}\n"
        return (
            f"LOCUS       {locus:<16} {len(seq):>6} bp    DNA     circular INV 01-JAN-2025\n"
            f"DEFINITION  {source_org} mitochondrion.\n"
            f"{acc_line}"
            f"SOURCE      mitochondrion {header_org}\n"
            f"  ORGANISM  {header_org}\n"
            f"FEATURES             Location/Qualifiers\n"
            f"     source          1..{len(seq)}\n"
            f'                     /organism="{source_org}"\n'
            f"     rRNA            1..{len(seq)}\n"
            f'                     /product="16S ribosomal RNA"\n'
            f"ORIGIN\n"
            f"        1 {seq.lower()}\n"
            f"//\n"
        )

    # Include two sister species sharing the exact same 16-char truncated LOCUS prefix
    mgbk = (
        _mk_gbk("Antilophia_galea", "Wrong_header_sp", "Antilophia_galeata", seq_a)
        + _mk_gbk("Heterocercus_aur", "Heterocercus_aurantiivertex", "Heterocercus_aurantiivertex", seq_b)
        + _mk_gbk("Lepidothrix_coer", "Lepidothrix_coeruleocapilla", "Lepidothrix_coeruleocapilla", seq_c)
        + _mk_gbk("Lepidothrix_coer", "Lepidothrix_coerulea", "Lepidothrix_coerulea", seq_a)
    )
    recs = load_genomes_from_text(mgbk, filename="pipridae.gbk")
    assert [r.organism for r in recs] == [
        "Antilophia galeata",
        "Heterocercus aurantiivertex",
        "Lepidothrix coeruleocapilla",
        "Lepidothrix coerulea",
    ]
    assert format_genome_header_label(recs[0]) == "Antilophia galeata"
    assert format_genome_header_label(recs[1]) == "Heterocercus aurantiivertex"

    # Single-genome maps and report must not append truncated LOCUS
    single_res = run_analysis(recs[0], AnalysisConfig.from_preset("mdp"))
    circ_svg = render_circular_svg(single_res)
    host_svg = render_host_genes_svg(single_res)
    html_rep = render_html_report(single_res, circular_svg=circ_svg, host_svg=host_svg)
    assert "Antilophia galeata" in circ_svg and "(Antilophia_galea)" not in circ_svg
    assert "Antilophia galeata" in host_svg and "(Antilophia_galea)" not in host_svg
    assert "Antilophia galeata" in html_rep and "(Antilophia_galea)" not in html_rep
    assert "Antilophia_galeata_circular_map.svg" in html_rep and "Antilophia_galea_circular_map.svg" not in html_rep

    # Comparative analysis: unique clean labels, no underscores, no truncated LOCUS, full names in SVGs
    comp = run_comparative_analysis(recs, AnalysisConfig.from_preset("mdp"))
    assert set(comp.sample_labels.values()) == {
        "Antilophia galeata",
        "Heterocercus aurantiivertex",
        "Lepidothrix coeruleocapilla",
        "Lepidothrix coerulea",
    }
    assert set(comp.sample_order) == {
        "Antilophia_galeata",
        "Heterocercus_aurantiivertex",
        "Lepidothrix_coeruleocapilla",
        "Lepidothrix_coerulea",
    }

    ov_svg = render_comparative_overview_svg(comp)
    syn_svg = render_comparative_synteny_svg(comp)
    comp_html = render_comparative_html_report(comp, overview_svg=ov_svg, synteny_svg=syn_svg)
    ET.fromstring(ov_svg)
    ET.fromstring(syn_svg)
    for label in ("Antilophia galeata", "Heterocercus aurantiivertex", "Lepidothrix coeruleocapilla"):
        assert label in ov_svg and label in syn_svg and label in comp_html
    assert 'font-style="italic"' in ov_svg and 'font-style="italic"' in syn_svg
    assert "Antilophia_galea" not in ov_svg and "Heterocercus_aur" not in ov_svg
    assert "Heterocercus_aurantiivert" not in ov_svg


def test_qblast_pam30_gapcosts_rid_parsing_and_throttle_protection():
    """Verify QBLAST sends valid GAPCOSTS for PAM30, never parses RTOE as RID, and aborts on huge RTOE."""
    from unittest.mock import patch

    from smaug import blast
    from smaug.models import BlastConfig, BlastHit, HiddenORF

    captured_params = []

    def _fake_post(_url, params, timeout=45.0):
        captured_params.append(dict(params))
        return "<!--QBlastInfoBegin\n    RID = J4TEST12345\n    RTOE = 12\nQBlastInfoEnd\n-->"

    cfg = BlastConfig(enabled=True, program="blastp", database="swissprot", auto_short_params=True)
    with patch.object(blast, "_http_post", side_effect=_fake_post):
        rid, rtoe = blast.submit_qblast_batch([("Q1", "MAPRGFSCLLLLTSEIDLPVKRRA")], cfg)
    assert rid == "J4TEST12345" and rtoe == 12.0
    assert captured_params[-1]["MATRIX_NAME"] == "PAM30"
    assert captured_params[-1]["GAPCOSTS"] == "9 1"
    assert captured_params[-1]["WORD_SIZE"] == "2"
    assert captured_params[-1]["COMPOSITION_BASED_STATISTICS"] == "0"

    # Long peptide batch must NOT set PAM30/GAPCOSTS
    with patch.object(blast, "_http_post", side_effect=_fake_post):
        blast.submit_qblast_batch([("Q2", "M" + "A" * 60)], cfg)
    assert "MATRIX_NAME" not in captured_params[-1]
    assert "GAPCOSTS" not in captured_params[-1]

    # Empty RID followed by RTOE must NEVER parse "RTOE" as RID; must surface NCBI's actual error
    err_body = (
        '<ul id="msgR"><li class="error"><p class="error">Message ID#36 Error: '
        "Cannot validate the Blast options: Gap existence and extension values of 11 and 1 not supported for PAM30"
        "</p></li></ul>\n<!--QBlastInfoBegin\nRID =\nRTOE =\nQBlastInfoEnd\n-->"
    )
    try:
        blast._parse_qblast_put_response(err_body)
        raise AssertionError("Expected RuntimeError for empty RID")
    except RuntimeError as exc:
        assert "Message ID#36" in str(exc)
        assert "RTOE" not in str(exc)

    # Huge RTOE (NCBI IP throttling penalty queue) must raise BlastThrottledError without polling
    with patch.object(blast, "_http_get", side_effect=AssertionError("should not poll when throttled")):
        try:
            blast.poll_and_fetch_qblast("J4VDETFK016", cfg, initial_wait=22216.0)
            raise AssertionError("Expected BlastThrottledError")
        except blast.BlastThrottledError as exc:
            assert "22216" in str(exc)

    # run_remote_blast splits short/long ORFs, deduplicates sequences, handles shared orf_ids, and avoids CLI flag text
    def _mk_orf(oid: str, seq: str, score: float) -> HiddenORF:
        return HiddenORF(
            orf_id=oid, start=1, end=len(seq) * 3, strand=1, frame=1,
            nt_length=len(seq) * 3, aa_length=len(seq), start_codon="ATG", stop_codon="TAA",
            nt_sequence="ATG" * len(seq), aa_sequence=seq, mdp_score=score,
        )

    short_a = _mk_orf("SMAUG_ORF_0001", "MAPRGFSCLLLLTSEIDLPVKRRA", 90.0)
    short_dup = _mk_orf("SMAUG_ORF_0001", "MAPRGFSCLLLLTSEIDLPVKRRA", 85.0)
    long_b = _mk_orf("SMAUG_ORF_0001", "M" + "K" * 50, 80.0)
    skipped_c = _mk_orf("SMAUG_ORF_0002", "M" + "L" * 20, 10.0)

    submitted_batches = []

    def _fake_submit(pairs, _cfg):
        submitted_batches.append(list(pairs))
        return f"RID_{len(submitted_batches)}", 10.0

    def _fake_poll(rid, _cfg, **_kw):
        idx = int(rid.split("_")[1]) - 1
        return {
            qid: [BlastHit(accession=f"P{idx:05d}", title="Test peptide [Homo sapiens]", evalue=1e-5, identity_pct=95.0)]
            for qid, _ in submitted_batches[idx]
        }

    cfg2 = BlastConfig(enabled=True, max_queries=3, cache_dir=None)
    with patch.object(blast, "submit_qblast_batch", side_effect=_fake_submit), \
            patch.object(blast, "poll_and_fetch_qblast", side_effect=_fake_poll):
        warns = blast.run_remote_blast([short_a, short_dup, long_b, skipped_c], cfg2)

    # Deduplicated: 1 short batch (1 unique seq) + 1 long batch (1 unique seq) = 2 batches, both hits applied
    assert len(submitted_batches) == 2
    assert len(submitted_batches[0]) == 1 and len(submitted_batches[1]) == 1
    assert short_a.blast_status == "hit" and short_dup.blast_status == "hit" and long_b.blast_status == "hit"
    assert skipped_c.blast_status == "skipped"
    assert warns and "--blast-max-queries" not in warns[0]


def test_comparative_blast_runs_once_for_cohort_and_propagates_to_members():
    """In comparative mode, remote BLAST runs at the cohort cluster level (not per genome) and propagates hits."""
    from unittest.mock import patch

    from smaug import blast
    from smaug.comparative import run_comparative_analysis
    from smaug.models import AnalysisConfig, BlastConfig, BlastHit
    from smaug.parsers import load_genomes_from_text

    aves_recs = load_genomes_from_text(AVES5_GB.read_text(encoding="utf-8"), filename="aves5.gb")[:3]
    cfg = AnalysisConfig.from_preset("strict")
    cfg.blast = BlastConfig(enabled=True, max_queries=4, batch_size=15, cache_dir=None)

    submit_calls = []

    def _fake_submit(pairs, _cfg):
        submit_calls.append(list(pairs))
        return f"COHORT_{len(submit_calls)}", 10.0

    def _fake_poll(rid, _cfg, **_kw):
        idx = int(rid.split("_")[1]) - 1
        return {
            qid: [BlastHit(accession=f"SP_{qid}", title="Conserved mt peptide [Aves]", evalue=1e-4, identity_pct=88.0)]
            for qid, _ in submit_calls[idx]
        }

    with patch.object(blast, "submit_qblast_batch", side_effect=_fake_submit), \
            patch.object(blast, "poll_and_fetch_qblast", side_effect=_fake_poll):
        comp = run_comparative_analysis(aves_recs, cfg, identity_threshold=70.0)

    # At most 2 batches total (short + long), NOT 3 genomes * batches; total queries <= max_queries
    assert 1 <= len(submit_calls) <= 2
    assert sum(len(b) for b in submit_calls) <= 4
    # Hits propagated across cluster members in multiple samples
    assert comp.summary["total_blast_hits"] >= 4
    assert sum(1 for w in comp.warnings if "Remote BLAST limited" in w) <= 1
    assert all("--blast-max-queries" not in w for w in comp.warnings)
