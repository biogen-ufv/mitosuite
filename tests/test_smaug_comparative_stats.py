"""smAUG comparative: a gene that is not annotated has no data, and nested ORFs are declared."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "tests" / "smoke" / "data"


def _two_samples_one_missing_nd6():
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.comparative import run_comparative_analysis

    a = load_genome(DATA / "homo_sapiens-mitNC_012920.gb")
    b = load_genome(DATA / "homo_sapiens-mitNC_012920.gb")
    b.accession = b.record_id = "NOND6"
    b.organism = "Homo sapiens unannotated"
    b.features = [f for f in b.features if f.name != "ND6"]  # ND6 left unannotated
    return run_comparative_analysis([a, b], AnalysisConfig.from_preset("mdp"))


def test_a_gene_without_annotation_is_not_counted_as_zero():
    import app_smaug

    comp = _two_samples_one_missing_nd6()
    with_nd6 = next(m for m in comp.sample_metrics if "ND6" in m.host_gene_lengths)
    without = next(m for m in comp.sample_metrics if "ND6" not in m.host_gene_lengths)
    assert with_nd6.host_gene_counts.get("ND6", 0) > 0

    annotated = app_smaug._annotated_host_genes(comp)
    assert "ND6" in annotated[with_nd6.sample_id] and "ND6" not in annotated[without.sample_id]

    fig = app_smaug._build_host_heatmap_fig(comp, metric_mode="count", include_trna=False)
    genes = list(fig.data[0].x)
    row = list(fig.data[0].z)[list(fig.data[0].y).index(without.display_label)]
    assert row[genes.index("ND6")] is None  # a gap, not a zero
    assert "not annotated in that sample" in fig.layout.title.text

    bar = app_smaug._build_hotspot_bar_fig(comp, include_trna=False)
    label = next(y for y in bar.data[0].y if y.startswith("ND6"))
    assert label == "ND6 (1/2)"  # the mean is over the one sample that has the gene
    mean_nd6 = bar.data[0].x[list(bar.data[0].y).index(label)]
    assert mean_nd6 == with_nd6.host_gene_counts["ND6"]
    assert bar.data[0].error_x["array"][list(bar.data[0].y).index(label)] == 0.0


def test_nested_orfs_are_counted_and_declared():
    import app_smaug
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis

    result = run_analysis(load_genome(DATA / "homo_sapiens-mitNC_012920.gb"), AnalysisConfig.from_preset("mdp"))
    loci = result.summary["distinct_orf_loci"]
    assert 0 < loci < len(result.orfs)  # several starts share one stop codon

    comp = _two_samples_one_missing_nd6()
    m = comp.sample_metrics[0]
    assert m.distinct_orf_loci == loci and comp.summary["total_distinct_orf_loci"] == sum(
        x.distinct_orf_loci for x in comp.sample_metrics
    )
    for fig in (app_smaug._build_context_stacked_fig(comp), app_smaug._build_density_strand_fig(comp),
                app_smaug._build_hotspot_bar_fig(comp, include_trna=False)):
        assert "sharing a stop codon are counted separately" in fig.layout.title.text

    from smaug.comparative import export_comparative_summary_tsv
    head = export_comparative_summary_tsv(comp).splitlines()[0].split("\t")
    assert "distinct_orf_loci" in head
