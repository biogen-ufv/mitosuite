"""smAUG: a BLAST annotation copied from a cluster representative says so; strand labels."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smaug.blast import _apply_blast_annotation
from smaug.models import BlastHit, HiddenORF


def _orf(oid="ORF_1"):
    return HiddenORF(orf_id=oid, start=10, end=60, strand=1, frame=1, nt_length=51, aa_length=16,
                     start_codon="ATG", stop_codon="TAA", nt_sequence="A" * 51, aa_sequence="M" * 16)


def _hit():
    return BlastHit(accession="P12345", title="humanin-like peptide [Homo sapiens]", organism="Homo sapiens",
                    evalue=1e-5, identity_pct=88.0, query_coverage_pct=95.0)


def test_a_searched_orf_is_not_marked_as_inferred():
    orf = _orf()
    _apply_blast_annotation(orf, [_hit()])
    assert orf.blast_inferred_from == ""
    assert "inferred" not in orf.annotation_product and "not searched" not in orf.annotation_note


def test_a_copied_annotation_names_its_source():
    orf = _orf()
    _apply_blast_annotation(orf, [_hit()], inferred_from="CLUST_001 (ORF_9 of Homo sapiens)")
    assert orf.blast_inferred_from == "CLUST_001 (ORF_9 of Homo sapiens)"
    assert "inferred" in orf.annotation_product
    assert "was not searched" in orf.annotation_note and "CLUST_001" in orf.annotation_note
    assert orf.to_dict()["blast_inferred_from"] == orf.blast_inferred_from


def test_a_copied_absence_of_hits_says_so_too():
    orf = _orf()
    _apply_blast_annotation(orf, [], inferred_from="CLUST_002 (ORF_3 of Gallus gallus)")
    assert orf.blast_status == "no_hit" and "was not searched" in orf.annotation_note


def test_members_of_a_cluster_inherit_the_representative_hit_marked_as_such(monkeypatch):
    import dataclasses

    from smaug import comparative as comp_mod
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome

    def fake_blast(orfs, cfg, *, on_progress=None, preserve_order=False):
        for o in orfs[: cfg.max_queries]:  # as the real one does, only the first few are searched
            _apply_blast_annotation(o, [_hit()])
        return []

    monkeypatch.setattr(comp_mod, "run_remote_blast", fake_blast)
    cfg = AnalysisConfig.from_preset("mdp", min_aa=40)
    cfg = dataclasses.replace(cfg, blast=dataclasses.replace(cfg.blast, enabled=True, max_queries=5))

    a = load_genome(ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb")
    b = load_genome(ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb")
    b.accession = b.record_id = "COPY"
    comp = comp_mod.run_comparative_analysis([a, b], cfg)

    with_hits = [o for res in comp.samples.values() for o in res.orfs if o.blast_hits]
    assert with_hits, "the stand-in BLAST produced no hits"
    searched = [o for o in with_hits if not o.blast_inferred_from]
    copied = [o for o in with_hits if o.blast_inferred_from]
    assert len(searched) <= cfg.blast.max_queries
    assert copied and all("CLUST_" in o.blast_inferred_from for o in copied)
    assert all("was not searched" in o.annotation_note for o in copied)

    from smaug.annotator import export_tabular
    tsv = export_tabular(list(comp.samples.values())[0])
    assert "blast_inferred_from" in tsv.splitlines()[0]


def test_figures_do_not_call_the_strands_heavy_and_light():
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis
    from smaug.report import render_html_report
    from smaug.visualizer import render_circular_svg, render_host_genes_svg

    result = run_analysis(load_genome(ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb"),
                          AnalysisConfig.from_preset("mdp"))
    texts = [render_circular_svg(result), render_host_genes_svg(result), render_html_report(result)]
    for text in texts:
        assert "H-strand" not in text and "L-strand" not in text
    assert "+ strand" in texts[1]
