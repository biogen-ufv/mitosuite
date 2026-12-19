"""smAUG: reading frames across the origin, product names and comparative gene names."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smaug.comparative import canonical_host_gene_name
from smaug.models import GeneFeature
from smaug.orf_finder import frame_shift_in_host
from smaug.parsers import _normalize_feature_name


@pytest.mark.parametrize("product, expected", [
    ("cytochrome c oxidase subunit I", "COX1"),
    ("cytochrome c oxidase subunit II", "COX2"),
    ("cytochrome c oxidase subunit III", "COX3"),
    ("cytochrome oxidase subunit III", "COX3"),
    ("cytochrome c oxidase subunit 2", "COX2"),
    ("apocytochrome b", "CYTB"),
    ("NADH dehydrogenase subunit 4L", "ND4L"),
    ("NADH dehydrogenase subunit 4", "ND4"),
    ("NADH-ubiquinone oxidoreductase chain 5", "ND5"),
    ("ATPase subunit 8", "ATP8"),
    ("ATP synthase F0 subunit 6", "ATP6"),
    ("control region", "D-loop"),
    ("hypothetical protein", "hypothetical protein"),
])
def test_a_cds_without_gene_is_named_from_its_product(product, expected):
    assert _normalize_feature_name("CDS", {"product": product}, 1) == expected


@pytest.mark.parametrize("name, expected", [
    ("COXI", "COX1"), ("COXII", "COX2"), ("COXIII", "COX3"), ("CO2", "COX2"), ("MT-CO1", "COX1"),
    ("cyt b", "CYTB"), ("COB", "CYTB"), ("NADH4", "ND4"), ("nad4l", "ND4L"),
    ("ATP 6", "ATP6"), ("ATPase8", "ATP8"), ("rns", "rrnS (12S)"), ("rnl", "rrnL (16S)"),
    ("A+T rich region", "D-loop"), ("AT rich region", "D-loop"), ("putative control region", "D-loop"),
    ("control region 2", "D-loop 2"), ("rCR2", "D-loop 2"), ("CR2", "D-loop 2"),
    ("trnL1", "trnL1"),
])
def test_comparative_names_across_annotation_conventions(name, expected):
    assert canonical_host_gene_name(name) == expected


def test_the_same_genome_annotated_in_two_conventions_matches_itself():
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.comparative import run_comparative_analysis

    genome = load_genome(ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb")
    other = load_genome(ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb")
    other.accession = other.record_id = "OTHER"
    other.organism = "Homo sapiens clone"
    spelling = {"COX1": "COI", "COX2": "COXII", "COX3": "COXIII", "CYTB": "cyt b", "ATP6": "ATPase 6",
                "ATP8": "ATPase 8", "ND4L": "NADH4L", "12S rRNA": "rns", "16S rRNA": "rnl", "D-loop": "A+T rich region"}
    for f in other.features:
        f.name = spelling.get(f.name, f.name.replace("ND", "NADH") if f.name.startswith("ND") else f.name)

    comp = run_comparative_analysis([genome, other], AnalysisConfig.from_preset("mdp"))
    sids = comp.sample_order
    assert comp.jaccard_matrix[sids[0]][sids[1]] == 1.0
    assert "COI" not in comp.host_gene_order and "rns" not in comp.host_gene_order


def _shift(orf, cds, strand=1, codon_start=1, segments=(), n=1000):
    feat = GeneFeature("g", "CDS", cds[0], cds[1], strand, codon_start=codon_start, segments=list(segments))
    return frame_shift_in_host(orf[0], orf[1], strand, feat, n)


@pytest.mark.parametrize("n", [999, 1000, 1001])  # genome length a multiple of 3, or not
def test_frame_across_the_origin_does_not_depend_on_the_genome_length(n):
    # CDS 951..50 (100 bp) wraps the origin; an ORF starting at its 4th base is in frame
    assert _shift((954, 20), (951, 50), n=n) == 0
    assert _shift((955, 20), (951, 50), n=n) == 1
    assert _shift((956, 20), (951, 50), n=n) == 2
    assert _shift((10, 40), (951, 50), n=n) == ((10 - 951) % n) % 3
    # Same on the other strand, where the host is read from its own 5' end at 50
    assert _shift((920, 47), (951, 50), strand=-1, n=n) == 0
    assert _shift((920, 46), (951, 50), strand=-1, n=n) == 1


def test_frame_follows_codon_start_and_skips_introns():
    assert _shift((104, 140), (101, 200), codon_start=1) == 0
    assert _shift((104, 140), (101, 200), codon_start=2) == 2
    # Two segments: a base in the second starts counting where the first ended
    assert _shift((301, 340), (101, 400), segments=[(101, 200), (301, 400)]) == (100 % 3)


@pytest.mark.parametrize("name", ["NC_024682.1.gb", "NC_048470.1.gb", "homo_sapiens-mitNC_012920.gb"])
def test_frames_agree_with_the_bases_actually_read(name):
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis

    genome = load_genome(ROOT / "tests" / "smoke" / "data" / name)
    n = genome.length

    def walk(s, e):
        return [(s - 1 + i) % n + 1 for i in range((e - s) % n + 1)]

    feats = {(f.name, f.start, f.end, f.strand): f for f in genome.features}
    checked = 0
    for orf in run_analysis(genome, AnalysisConfig.from_preset("mdp")).orfs:
        for h in orf.host_overlaps:
            if h.frame_shift is None:
                continue
            f = feats[(h.gene_name, h.gene_start, h.gene_end, h.gene_strand)]
            bases = [p for s, e in (f.segments or [(f.start, f.end)]) for p in walk(s, e)]
            if f.strand == -1:
                bases.reverse()
            bases = bases[max(0, f.codon_start - 1):]
            orf_bases = walk(orf.start, orf.end)
            if orf.strand == -1:
                orf_bases.reverse()
            shared = next(p for p in orf_bases if p in set(bases))
            assert h.frame_shift == (bases.index(shared) - orf_bases.index(shared)) % 3, (orf.orf_id, h.gene_name)
            checked += 1
    assert checked > 200


def test_the_same_genome_rotated_gives_the_same_orfs():
    """A gene crossing the origin must be read like any other, whatever the genome length."""
    from smaug.models import AnalysisConfig
    from smaug.parsers import load_genome
    from smaug.pipeline import run_analysis

    def orfs_of(genome):
        return run_analysis(genome, AnalysisConfig.from_preset("mdp")).orfs

    genome = load_genome(ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb")
    n = genome.length
    assert n % 3 == 1  # the length is not a multiple of 3: the hard case
    plain = {(o.start, o.end, o.strand, o.aa_sequence) for o in orfs_of(genome)}

    rotated = load_genome(ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb")
    k = next(f for f in rotated.features if f.name == "COX1").start + 50
    rotated.sequence = rotated.sequence[k:] + rotated.sequence[:k]
    for f in rotated.features:
        f.start, f.end = (f.start - 1 - k) % n + 1, (f.end - 1 - k) % n + 1
        f.segments = [((a - 1 - k) % n + 1, (b - 1 - k) % n + 1) for a, b in f.segments]
    cox1 = next(f for f in rotated.features if f.name == "COX1")
    assert cox1.start > cox1.end  # COX1 now straddles the origin

    back = {((o.start - 1 + k) % n + 1, (o.end - 1 + k) % n + 1, o.strand, o.aa_sequence) for o in orfs_of(rotated)}
    assert back == plain
