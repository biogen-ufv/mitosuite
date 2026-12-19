"""smAUG: position of a hidden ORF inside its host gene."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smaug.context import _relative_coords_in_host
from smaug.models import GeneFeature

DATA = ROOT / "tests" / "smoke" / "data"


def _rel(orf, gene, strand=1, segments=(), n=1000):
    feat = GeneFeature("g", "CDS", gene[0], gene[1], strand, segments=list(segments))
    return _relative_coords_in_host(SimpleNamespace(start=orf[0], end=orf[1]), feat, n)


@pytest.mark.parametrize("orf, gene, strand, expected", [
    ((120, 140), (101, 200), 1, (20, 40)),     # inside
    ((120, 140), (101, 200), -1, (61, 81)),
    ((50, 120), (101, 200), 1, (1, 20)),       # begins before the 5' end
    ((180, 250), (101, 200), -1, (1, 21)),
    ((180, 250), (101, 200), 1, (80, 100)),    # leaves by the 3' end
    ((50, 120), (101, 200), -1, (81, 100)),
    ((50, 250), (101, 200), 1, (1, 100)),      # encloses the gene
    ((50, 250), (101, 200), -1, (1, 100)),
    ((980, 30), (951, 50), 1, (30, 80)),       # both cross the origin
    ((940, 10), (951, 50), 1, (1, 60)),
    ((300, 350), (101, 200), 1, (None, None)),
])
def test_position_from_the_five_prime_end(orf, gene, strand, expected):
    assert _rel(orf, gene, strand) == expected


def test_segments_are_counted_without_introns():
    segs = [(101, 200), (301, 400)]
    assert _rel((190, 310), (101, 400), 1, segs) == (90, 110)
    assert _rel((190, 310), (101, 400), -1, segs) == (91, 111)
    assert _rel((290, 310), (101, 400), 1, segs) == (101, 110)


@pytest.mark.parametrize("name", ["homo_sapiens-mitNC_012920.gb", "NC_024682.1.gb", "NC_048470.1.gb"])
def test_every_overlap_agrees_with_a_base_by_base_count(name):
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis

    genome = load_genome(DATA / name)
    n = genome.length

    def walk(s, e):
        return [(s - 1 + i) % n + 1 for i in range((e - s) % n + 1)]

    feats = {(f.name, f.start, f.end, f.strand): f for f in genome.features}
    checked = 0
    for orf in run_analysis(genome, AnalysisConfig.from_preset("mdp")).orfs:
        inside = set(walk(orf.start, orf.end))
        for h in orf.host_overlaps:
            f = feats[(h.gene_name, h.gene_start, h.gene_end, h.gene_strand)]
            bases = [p for s, e in (f.segments or [(f.start, f.end)]) for p in walk(s, e)]
            if f.strand == -1:
                bases.reverse()
            hit = [i for i, p in enumerate(bases, 1) if p in inside]
            assert (h.relative_start_in_gene, h.relative_end_in_gene) == (hit[0], hit[-1]), (orf.orf_id, h.gene_name)
            checked += 1
    assert checked > 500


def test_genes_with_the_same_name_have_their_own_panels():
    import re

    from smaug.models import AnalysisConfig, GenomeRecord
    from smaug.pipeline import run_analysis
    from smaug.visualizer import render_host_genes_svg

    import random
    rnd = random.Random(1)
    genome = GenomeRecord("x", "x", "", "".join(rnd.choice("ACGT") for _ in range(6000)), features=[
        GeneFeature("D-loop", "D-loop", 501, 1700, 1),
        GeneFeature("ND6", "CDS", 2001, 2600, -1),
        GeneFeature("D-loop", "D-loop", 3001, 4400, 1),
    ])
    result = run_analysis(genome, AnalysisConfig.from_preset("mdp"))
    svg = render_host_genes_svg(result, max_orfs_per_gene=10_000)
    panels = re.split(r"(?=Host Gene: |Intergenic Regions)", svg)[1:]
    assert len(panels) == 4
    for start, end, label in ((501, 1700, "D-loop (1 of 2 with this name)"), (3001, 4400, "D-loop (2 of 2 with this name)"),
                              (2001, 2600, "ND6  [")):
        panel = next(p for p in panels if f"{start:,}..{end:,} bp" in p[:200])
        assert label in panel[:200]
        expected = {o.orf_id for o in result.orfs if o.host_overlaps and o.host_overlaps[0].gene_start == start}
        assert expected and set(re.findall(r'data-orf-id="([^"]+)"', panel)) == expected


def test_both_control_regions_of_a_bird_are_in_the_default_map():
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis
    from smaug.visualizer import render_host_genes_svg

    svg = render_host_genes_svg(run_analysis(load_genome(DATA / "NC_048470.1.gb"), AnalysisConfig.from_preset("mdp")))
    assert "D-loop (1 of 2 with this name)" in svg and "D-loop (2 of 2 with this name)" in svg
    assert "24 of 39 host regions shown" in svg
