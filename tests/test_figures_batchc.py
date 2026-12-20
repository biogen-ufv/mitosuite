"""Figures: fonts, legends that fit, a common start, origin-crossing genes and neighbour gaps.

Everything checked here was wrong before: characters such as ≥, ★ and − came out as empty boxes
in the comparative PNGs, the context legend stopped at the sixth entry while the seventh colour
was still in the chart, legend labels ran into one another, every synteny track started wherever
its genome had been deposited, a gene crossing the origin was cut off at the right-hand edge of
the overview strip, the distance to the neighbouring gene was one base too large, the first genome
of a Mauve alignment was drawn at the bottom, the Circos diagram linked only genomes that happened
to sit next to each other, and the Dfam alignment viewer showed the whole run whatever hit was
selected.
"""
import os
import re
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_dfam as ad  # noqa: E402
import app_mauve as am  # noqa: E402
from smaug import comparative_viz as cv  # noqa: E402
from smaug import visualizer as vz  # noqa: E402
from smaug.comparative import run_comparative_analysis  # noqa: E402
from smaug.context import _find_nearest_neighbors  # noqa: E402
from smaug.models import GeneFeature, HiddenORF  # noqa: E402
from smaug.parsers import parse_genbank_records, parse_genbank_text  # noqa: E402
from smaug.pipeline import run_analysis  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke", "data")


def _orf(start, end, strand=1):
    return HiddenORF(orf_id="x", start=start, end=end, strand=strand, frame=1,
                     nt_length=(end - start) % 100000 + 1, aa_length=10, start_codon="ATG",
                     stop_codon="TAA", nt_sequence="", aa_sequence="")


@pytest.fixture(scope="module")
def two_birds():
    recs = parse_genbank_records(open(os.path.join(DATA, "aves5.gb")).read())[:2]
    return run_comparative_analysis(recs)


# ---------------------------------------------------------------- fonts
@pytest.mark.parametrize("render", ["overview", "synteny"])
def test_comparative_svgs_ask_for_a_font_the_server_has(two_birds, render):
    """cairosvg draws from the fonts installed on the server. The stack named no font that is
    there, so it fell back to one without ≥, ★ or −, and those came out as empty boxes."""
    svg = (cv.render_comparative_overview_svg(two_birds) if render == "overview"
           else cv.render_comparative_synteny_svg(two_birds))
    stack = re.search(r"font-family:([^;\"]+)", svg).group(1)
    assert stack.split(",")[0].strip("'\" ") == "DejaVu Sans"
    assert "Liberation Sans" in stack


def test_special_characters_are_still_used(two_birds):
    svg = cv.render_comparative_overview_svg(two_birds)
    assert "≥" in svg          # identity threshold in the header


# ---------------------------------------------------------------- legends
def test_legend_wraps_instead_of_running_off_the_edge():
    labels = [f"context number {i}" for i in range(9)]
    spots, rows = cv._legend_layout(labels, 10.0, 100.0, 400.0)
    assert rows > 1
    assert all(x >= 10.0 for x, _y in spots)
    assert len(set(y for _x, y in spots)) == rows


def test_legend_entries_never_overlap():
    labels = ["a", "a much longer label than the others", "b", "another long one here", "c"]
    spots, _rows = cv._legend_layout(labels, 0.0, 0.0, 300.0)
    by_row = {}
    for label, (x, y) in zip(labels, spots):
        by_row.setdefault(y, []).append((x, x + 16 + len(label) * 5.3))
    for row in by_row.values():
        row.sort()
        assert all(a[1] <= b[0] + 1e-6 for a, b in zip(row, row[1:]))


def test_every_context_present_is_in_the_legend(two_birds):
    svg = cv.render_comparative_overview_svg(two_birds)
    present = {
        ctx for ctx in cv._CONTEXT_ORDER
        for m in two_birds.sample_metrics if m.context_counts.get(ctx, 0) > 0
    }
    assert len(present) >= 7          # more than the six that used to fit
    for ctx in present:
        label = vz.CONTEXT_COLORS[ctx][1].replace("Hidden ORF ", "").replace("inside ", "")
        assert label in svg, f"{ctx} missing from the legend"


def test_every_linked_cluster_is_named(two_birds):
    svg = cv.render_comparative_synteny_svg(two_birds)
    linked = [c for c in two_birds.clusters if c.sample_count >= 2][:12]
    for clust in linked:
        assert clust.cluster_id in svg


# ---------------------------------------------------------------- a common start
def test_rotated_segments_split_at_the_new_start():
    # a 100 bp genome; a feature 95..15 crosses base 1 and is drawn as two pieces
    assert cv._rotated_segments(10, 30, 100, 0) == [(10.0, 31.0)]
    segs = cv._rotated_segments(95, 15, 100, 0)
    assert len(segs) == 2 and segs[0][1] == 100.0 and segs[1][0] == 0.0
    assert sum(b - a for a, b in segs) == pytest.approx(21.0)
    # the same feature with the track starting at base 91 no longer crosses the start
    assert cv._rotated_segments(95, 15, 100, 90) == [(5.0, 26.0)]


def test_anchor_gene_is_annotated_in_every_sample(two_birds):
    name, starts = cv.synteny_anchor(two_birds, two_birds.sample_order)
    assert name and set(starts) == set(two_birds.sample_order)
    for sid, pos in starts.items():
        feats = [f for f in two_birds.samples[sid].genome.features if f.name == name]
        assert len(feats) == 1 and feats[0].start == pos


def test_every_track_starts_at_the_same_gene(two_birds):
    name, _starts = cv.synteny_anchor(two_birds, two_birds.sample_order)
    svg = cv.render_comparative_synteny_svg(two_birds)
    assert f"every track starting at {name}" in svg
    xs = [float(m.group(1)) for m in
          re.finditer(r'<rect x="([\d.]+)"[^>]*>\s*<title>' + re.escape(name) + r' \(', svg)]
    assert len(xs) == len(two_birds.sample_order)
    assert max(xs) - min(xs) < 0.05        # the anchor sits at 0% in every track


def test_samples_left_out_are_declared(two_birds):
    svg = cv.render_comparative_synteny_svg(two_birds, max_samples=1)
    assert "Showing 1 of 2 samples" in svg


# ---------------------------------------------------------------- origin-crossing genes
def test_linear_segments_follow_a_gene_around_the_origin():
    feat = GeneFeature(name="ND6", feature_type="CDS", start=16500, end=120, strand=1)
    assert vz._linear_segments(feat, 16569) == [(16500, 16569), (1, 120)]


def test_linear_segments_draw_one_box_per_exon():
    feat = GeneFeature(name="ND3", feature_type="CDS", start=100, end=400, strand=1,
                       segments=[(100, 200), (202, 400)])
    assert vz._linear_segments(feat, 16569) == [(100, 200), (202, 400)]


def test_overview_strip_does_not_cut_a_gene_at_the_edge():
    genome = parse_genbank_text(open(os.path.join(DATA, "homo_sapiens-mitNC_012920.gb")).read())
    genome.features.append(GeneFeature(name="WRAPTEST", feature_type="CDS",
                                       start=16400, end=200, strand=1))
    svg = vz.render_host_genes_svg(run_analysis(genome))
    boxes = re.findall(r'<rect x="([\d.]+)" y="[\d.]+" width="([\d.]+)"[^>]*>\s*'
                       r'<title>WRAPTEST', svg)
    assert len(boxes) == 2                       # one at each end of the line
    xs = sorted(float(x) for x, _w in boxes)
    assert xs[0] < xs[1]


# ---------------------------------------------------------------- neighbour distance
@pytest.mark.parametrize("start,end,up_gap,dn_gap", [
    (101, 150, 0, 49),      # touching the gene that ends at 100
    (120, 160, 19, 39),
    (151, 199, 50, 0),      # touching the gene that starts at 200
])
def test_gap_to_the_neighbouring_gene_counts_the_bases_between(start, end, up_gap, dn_gap):
    feats = [GeneFeature(name="A", feature_type="CDS", start=1, end=100, strand=1),
             GeneFeature(name="B", feature_type="CDS", start=200, end=300, strand=1)]
    up_n, up_d, dn_n, dn_d = _find_nearest_neighbors(_orf(start, end), feats, 1000)
    assert (up_n, up_d) == ("A", up_gap)
    assert (dn_n, dn_d) == ("B", dn_gap)


def test_gap_is_measured_around_the_origin():
    feats = [GeneFeature(name="A", feature_type="CDS", start=900, end=950, strand=1),
             GeneFeature(name="B", feature_type="CDS", start=60, end=100, strand=1)]
    up_n, up_d, dn_n, dn_d = _find_nearest_neighbors(_orf(10, 40), feats, 1000)
    assert (up_n, up_d) == ("A", 59)      # 951..1000 then 1..9
    assert (dn_n, dn_d) == ("B", 19)      # 41..59


# ---------------------------------------------------------------- Mauve figures
def _backbone(rows):
    cols = [f"seq{i}_{s}" for i in range(len(rows[0]) // 2) for s in ("leftend", "rightend")]
    return pd.DataFrame(rows, columns=cols)


def test_first_genome_is_drawn_on_top():
    df = _backbone([[1, 1000, 1, 1000, 1, 1000], [1001, 2000, 1001, 2000, 1001, 2000]])
    fig = am.plot_mauve_layered_synteny(df, ["first", "second", "third"], 3)
    ticks = list(fig.layout.yaxis.tickvals)
    labels = list(fig.layout.yaxis.ticktext)
    assert fig.layout.yaxis.autorange != "reversed"
    assert labels[ticks.index(max(ticks))] == "first"     # highest y = top of the figure


def test_circos_links_every_pair_not_only_neighbours():
    df = _backbone([[1, 1000, 0, 0, 1, 1000]])     # genomes 0 and 2 share a segment, 1 shares none
    names = ["A", "B", "C"]
    all_pairs = am.plot_interactive_chord_circos(df, names, 3, all_pairs=True)
    neighbours = am.plot_interactive_chord_circos(df, names, 3, all_pairs=False)
    def chords(fig):
        return [t for t in fig.data if t.hovertext and "Backbone segment" in str(t.hovertext)]
    assert len(chords(all_pairs)) == 1
    assert len(chords(neighbours)) == 0            # A and C are not next to each other


def test_the_dendrogram_is_not_called_a_phylogeny():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source = open(os.path.join(root, "app_mauve.py")).read()
    assert "Phylogenetic Tree" not in source
    assert "not a phylogeny" in source


# ---------------------------------------------------------------- Dfam figures and viewer
NHMMER_OUT = """\
Query:       NC_012920.1  [L=16569]

Annotation for each hit  (and alignments):
>> LSU-rRNA_Cel  from Metazoa.
    score  bias    Evalue
 !  183.5   0.6   7.4e-53
  Alignment:
  LSU-rRNA_Cel 2248 ACGT 2251

>> tRNA-Gln-CAA_v  Variant tRNA-Gln
    score  bias    Evalue
 !   63.8   6.5   5.2e-15
  Alignment:
  tRNA-Gln-CAA_v 1 TTTT 4
"""


def test_alignment_shown_is_the_one_selected():
    section = ad.extract_alignment_section(NHMMER_OUT, "tRNA-Gln-CAA_v")
    assert section.startswith(">> tRNA-Gln-CAA_v")
    assert "LSU-rRNA_Cel" not in section
    assert "TTTT" in section


def test_alignment_missing_from_the_preview_is_reported_as_missing():
    assert ad.extract_alignment_section(NHMMER_OUT, "AluY") == ""
    assert ad.extract_alignment_section("", "AluY") == ""


def _hit(fam, a, b, hf, ht, strand="+", score=100.0, seq="chrM", length=16569):
    return {"Hit_ID": f"{fam} | {a}-{b}", "Dfam_Family": fam, "Dfam_Accession": "DF1",
            "User_Sequence": seq, "HMM_From": hf, "HMM_To": ht, "Ali_From": a, "Ali_To": b,
            "Env_From": a, "Env_To": b, "Sq_Len": length, "Strand": strand, "E_Value": 1e-9,
            "Score": score, "Bias": 0.0}


def test_pieces_of_one_element_are_joined():
    df = pd.DataFrame([
        _hit("MIR3", 5000, 5200, 1, 200, score=60.0),
        _hit("MIR3", 5230, 5400, 205, 380, score=40.0),      # 29 bp away, next part of the model
        _hit("AluY", 9000, 9300, 1, 300),
    ])
    out = ad.merge_fragment_hits(df)
    assert len(out) == 2
    mir = out[out["Dfam_Family"] == "MIR3"].iloc[0]
    assert (mir["Ali_From"], mir["Ali_To"]) == (5000, 5400)
    assert (mir["HMM_From"], mir["HMM_To"]) == (1, 380)
    assert mir["Score"] == 100.0 and mir["Merged_Fragments"] == 2


def test_two_copies_of_an_element_are_not_joined():
    df = pd.DataFrame([
        _hit("MIR3", 5000, 5200, 1, 200),
        _hit("MIR3", 5230, 5430, 1, 200),      # the same part of the model twice: two copies
    ])
    assert len(ad.merge_fragment_hits(df)) == 2


def test_distant_fragments_are_left_alone():
    df = pd.DataFrame([
        _hit("MIR3", 5000, 5200, 1, 200),
        _hit("MIR3", 7000, 7200, 205, 380),    # consecutive model parts but 1.8 kb apart
    ])
    assert len(ad.merge_fragment_hits(df)) == 2


def test_three_pieces_become_one():
    df = pd.DataFrame([
        _hit("MIR3", 5000, 5100, 1, 100, score=30.0),
        _hit("MIR3", 5110, 5200, 105, 195, score=30.0),
        _hit("MIR3", 5210, 5300, 200, 290, score=30.0),
    ])
    out = ad.merge_fragment_hits(df)
    assert len(out) == 1
    assert int(out.iloc[0]["Merged_Fragments"]) == 3
    assert (out.iloc[0]["Ali_From"], out.iloc[0]["Ali_To"]) == (5000, 5300)


def test_minus_strand_fragments_keep_their_direction():
    df = pd.DataFrame([
        _hit("MIR3", 5200, 5000, 1, 200, strand="-", score=60.0),
        _hit("MIR3", 5400, 5230, 205, 380, strand="-", score=40.0),
    ])
    out = ad.merge_fragment_hits(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["Ali_From"] > row["Ali_To"]        # still reported end-to-start, as nhmmer does
    assert (min(row["Ali_From"], row["Ali_To"]), max(row["Ali_From"], row["Ali_To"])) == (5000, 5400)
