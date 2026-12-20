"""Batch D: genes annotated twice, short spacers, a third control region, origin-crossing exports,
circular genomes scored across their origin, and a ceiling on the memory uploads may take."""
import ast
import io
import json
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
DATA = os.path.join(ROOT, "tests", "smoke", "data")

from ringmap.features import Feature                                   # noqa: E402
from ringmap.pipeline import control_region                            # noqa: E402
from smaug.comparative import (_order_host_genes, canonical_host_gene_name,   # noqa: E402
                               host_gene_copy_names, run_comparative_analysis)
from smaug.parsers import parse_genbank_records                        # noqa: E402


# ---------------------------------------------------------------- smAUG: a gene annotated twice

@pytest.fixture(scope="module")
def birds():
    with open(os.path.join(DATA, "aves5.gb"), encoding="utf-8") as fh:
        return parse_genbank_records(fh.read())


def test_the_two_control_regions_of_a_bird_are_two_genes(birds):
    for genome in birds:
        names = set(host_gene_copy_names(genome).values())
        assert "D-loop" in names and "D-loop [2]" in names, genome.record_id


def test_the_first_copy_keeps_the_plain_name(birds):
    """So a genome carrying the gene once still lines up with the first copy of one carrying two."""
    for genome in birds:
        copies = host_gene_copy_names(genome)
        for (cname, _s, _e), label in copies.items():
            assert label == cname or label.startswith(cname + " ["), label
        assert sum(1 for label in copies.values() if label == "COX1") == 1


def test_each_copy_is_counted_on_its_own(birds):
    comp = run_comparative_analysis(birds[:2])
    for sid in comp.sample_order:
        row = comp.host_gene_matrix[sid]
        assert row.get("D-loop", 0) > 0 and row.get("D-loop [2]", 0) > 0
        # the lengths follow the same keys: one control region, not the two added together
        lengths = {m.sample_id: m.host_gene_lengths for m in comp.sample_metrics}[sid]
        assert 0 < lengths["D-loop"] < 2000 and 0 < lengths["D-loop [2]"] < 2000


def test_copies_sit_next_to_the_gene_they_copy():
    genes = {"COX1", "D-loop", "D-loop [2]", "trnL", "trnL [2]", "Intergenic"}
    order = _order_host_genes(genes, {g: 1 for g in genes})
    assert order.index("D-loop [2]") == order.index("D-loop") + 1
    assert order[-1] == "Intergenic"
    assert order.index("COX1") < order.index("D-loop")


def test_a_gene_annotated_once_is_not_renamed(birds):
    assert canonical_host_gene_name("COX1", "CDS") == "COX1"
    assert all(" [" not in n for n in host_gene_copy_names(birds[0]).values()
               if n.startswith("COX"))


# ---------------------------------------------------------------- RingMap: spacers and CR3

KIND = {"CYTB": "CDS", "ND6": "CDS", "rrnS": "rRNA", "COX1": "CDS"}
BIRD = [("CYTB", 1100), ("trnT", 70), (None, 1400), ("trnP", 70), ("ND6", 520), ("trnE", 70),
        (None, 210), ("trnF", 70), ("rrnS", 980), (None, 70), ("COX1", 1500), ("trnV", 70), (None, 120)]


def genome(parts, seed=1):
    rnd = random.Random(seed)
    feats, pos = [], 0
    for name, n in parts:
        if name:
            feats.append(Feature(KIND.get(name, "tRNA"), name, pos, n, 1))
        pos += n
    return "".join(rnd.choices("ACGT", k=pos)), feats


def regions(seq, feats, **kw):
    return [(f.name, f.length) for f in control_region(seq, feats, True, 300, 2, **kw)]


def test_short_spacers_are_annotated_without_shrinking_the_control_region():
    seq, feats = genome(BIRD)
    assert regions(seq, feats, spacer_min=50) == [
        ("control region", 1400), ("control region 2 (rCR2)", 210),
        ("non-coding region", 120), ("non-coding region", 70)]


@pytest.mark.parametrize("spacer_min,kept", [(300, []), (100, [120]), (50, [120, 70]), (1, [120, 70])])
def test_the_spacer_size_is_its_own_setting(spacer_min, kept):
    seq, feats = genome(BIRD)
    out = regions(seq, feats, spacer_min=spacer_min)
    assert [n for name, n in out if name == "non-coding region"] == kept
    assert out[0] == ("control region", 1400)        # the control region never changes with it


def test_the_spacer_size_defaults_to_the_control_region_size():
    seq, feats = genome(BIRD)
    assert regions(seq, feats) == regions(seq, feats, spacer_min=300)


def test_no_third_control_region_from_the_references_alone():
    """A stretch resembling nothing of the first is a non-coding region: the references' votes can
    promote the one region in their CR slot, not a third and a fourth."""
    parts = [("CYTB", 1100), ("trnT", 70), (None, 1400), ("trnP", 70), ("ND6", 520), ("trnE", 70),
             (None, 800), ("trnF", 70), ("rrnS", 980), (None, 700), ("COX1", 1500), ("trnV", 70)]
    seq, feats = genome(parts)
    orders = [["CYTB", "trnT", "CR", "trnP", "ND6", "trnE", "CR", "trnF", "rrnS", "CR", "COX1", "trnV"]] * 4
    names = [name for name, _n in regions(seq, feats, orders=orders, spacer_min=50)]
    assert "control region 3" not in names
    assert names.count("non-coding region") >= 1
    assert sum(1 for n in names if n.startswith("control region")) <= 2


def test_a_truly_duplicated_control_region_is_still_called_one(tmp_path):
    """Skinks carry copies that align to the first; similarity, unlike a vote, still names them."""
    from ringmap.tools import find
    if not find("blastn"):
        pytest.skip("blastn is how one region is compared with another")
    seq, feats = genome([("CYTB", 1100), ("trnT", 70), (None, 1200), ("trnP", 70), ("ND6", 520),
                         ("trnE", 70), ("trnF", 70), ("rrnS", 980), (None, 1200), ("trnV", 70)])
    seq2 = seq[:4080] + seq[1170:2370] + seq[5280:]          # the second gap is a copy of the first
    out = regions(seq2, feats, spacer_min=50, wd=tmp_path)
    assert [name for name, _n in out] == ["control region", "control region 2"]
    assert [n for _name, n in out] == [1200, 1200]


# ---------------------------------------------------------------- MitoBase CSV: across the origin

def test_a_gene_across_the_origin_is_not_the_whole_genome():
    import app_tbl
    with open(os.path.join(DATA, "homo_sapiens-mitNC_012920.gb"), encoding="utf-8") as fh:
        rows = list(csv_rows(app_tbl.generate_wp_csv(fh.read())))
    feats = json.loads(rows[-1][-1])
    wrapped = [f for f in feats if f.get("wraps_origin")]
    assert len(wrapped) == 1 and wrapped[0]["type"] == "D-loop"
    assert (wrapped[0]["start"], wrapped[0]["end"]) == (16024, 576)
    assert not [f for f in feats if f["start"] == 1 and f["end"] > 16000]


def csv_rows(text):
    import csv
    return csv.reader(io.StringIO(text))


def test_feature_span_of_ordinary_and_wrapping_locations():
    import app_tbl
    from Bio.SeqFeature import SeqFeature, SimpleLocation, CompoundLocation

    plain = SeqFeature(SimpleLocation(99, 200, 1), type="CDS")
    assert app_tbl.feature_span(plain, 1000) == (100, 200, False)
    for strand in (1, -1):
        wrap = SeqFeature(CompoundLocation([SimpleLocation(900, 1000, strand),
                                            SimpleLocation(0, 50, strand)]), type="CDS")
        assert app_tbl.feature_span(wrap, 1000) == (901, 50, True)
    # an ordinary join (an intron) keeps its outer bounds
    exons = SeqFeature(CompoundLocation([SimpleLocation(99, 200, 1), SimpleLocation(300, 400, 1)]), type="CDS")
    assert app_tbl.feature_span(exons, 1000) == (100, 400, False)


# ---------------------------------------------------------------- MitoFilter across the origin

def test_mitofilter_compares_the_reference_with_itself_joined():
    src = open(os.path.join(ROOT, "app_mitofilter.py"), encoding="utf-8").read()
    ast.parse(src)
    assert "ref_for_align" in src and "(ref_seq + ref_seq)" in src
    assert src.count("aligner.score(ref_for_align") == 2        # both strands
    assert "min(100.0," in src                                 # a tandem repeat cannot pass 100%


def test_a_rotated_genome_scores_whole_against_the_joined_reference():
    pytest.importorskip("Bio.Align")
    from Bio.Align import PairwiseAligner
    rnd = random.Random(7)
    ref = "".join(rnd.choices("ACGT", k=3000))
    rotated = ref[1500:] + ref[:1500]
    al = PairwiseAligner()
    al.mode = "local"
    al.match_score, al.mismatch_score = 1, -1
    al.open_gap_score, al.extend_gap_score = -2, -0.5
    assert al.score(ref, rotated) / len(ref) < 0.6             # only the longer half matches
    assert al.score(ref + ref, rotated) / len(ref) > 0.99       # the whole genome does


# ---------------------------------------------------------------- uploads held in memory

def test_the_server_caps_the_uploads_it_holds_in_all():
    server = pytest.importorskip("webui.server")
    assert server.MAX_TOTAL_UPLOAD >= server.MAX_SESSION_UPLOAD
    src = open(os.path.join(ROOT, "webui", "server.py"), encoding="utf-8").read()
    assert "_total_upload_bytes() + len(data) > MAX_TOTAL_UPLOAD" in src
    assert "_reap_idle()" in src
