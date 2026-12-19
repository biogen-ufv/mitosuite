"""Mauve and Dfam: input handling, undefined distances, circular elements and RNA gene families.

Everything checked here was wrong before: progressiveMauve aborted on a .gbff input, a pair of
genomes sharing no backbone was reported as 0 rearrangements apart, an empty backbone raised
pandas' EmptyDataError at the user, the dot plot read the wrong genome when two carried the same
name, a repeat crossing position 1 of a mitogenome was counted twice, the genome's own rRNA and
tRNA were listed as repeats, and a pasted sequence with position numbers failed with no reason.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app_dfam as ad  # noqa: E402
import app_mauve as am  # noqa: E402


# ---------------------------------------------------------------- Mauve: input names
GB = b"LOCUS       NC_000001              16569 bp    DNA     circular PRI\n//\n"
FA = b">seq\nACGTACGTAC\n"


def test_genbank_extension_is_normalised():
    """progressiveMauve picks its parser from the extension and dies on .gbff / .genbank."""
    names = am.mauve_input_names([("genome.gbff", GB), ("other.genbank", GB), ("x.fasta", FA)])
    assert names == ["genome.gb", "other.gb", "x.fasta"]


def test_extension_follows_content_not_name():
    assert am.mauve_input_names([("misnamed.fasta", GB)]) == ["misnamed.gb"]
    assert am.mauve_input_names([("misnamed.gb", FA)]) == ["misnamed.fasta"]


def test_normalised_names_stay_unique():
    names = am.mauve_input_names([("a.gb", GB), ("a.gbff", GB), ("a.genbank", GB)])
    assert len(set(names)) == 3 and all(n.endswith(".gb") for n in names)


# ---------------------------------------------------------------- Mauve: distances
def _backbone(rows):
    cols = [f"seq{i}_{s}" for i in range(len(rows[0]) // 2) for s in ("leftend", "rightend")]
    return pd.DataFrame(rows, columns=cols)


def test_no_shared_backbone_is_undefined_not_zero():
    df = _backbone([
        [1, 1000, 1, 1000, 0, 0],
        [1001, 2000, 0, 0, 1, 1000],
    ])
    dcj = am.calculate_distance_matrices(df, 3)[am.DIST_DCJ]
    assert dcj[0, 1] == 0                      # share a segment, same order
    assert np.isnan(dcj[1, 2]) and np.isnan(dcj[2, 1])   # share nothing: no distance at all


def test_pair_support_counts_segments_and_length():
    df = _backbone([
        [1, 1000, 1, 1000],
        [1001, 2000, 0, 0],
    ])
    segments, fraction = am.backbone_pair_support(df, 2)
    assert segments[0, 1] == 1
    # shared 1000 bp, genome lengths 2000 and 1000 -> mean 1500
    assert fraction[0, 1] == pytest.approx(1000 / 1500, abs=1e-3)


def test_known_rearrangements_still_measured():
    """The reference case of test_gene_order, unchanged by the NaN rule."""
    df = _backbone([
        [1, 1000, -9001, -10000, 1, 1000, 1, 1000],
        [1001, 4000, -6001, -9000, -1001, -4000, 3001, 6000],
        [4001, 7000, -3001, -6000, 4001, 7000, 1001, 4000],
        [7001, 10000, -1, -3000, 7001, 10000, 7001, 10000],
    ])
    dcj = am.calculate_distance_matrices(df, 4)[am.DIST_DCJ]
    assert dcj[0, 1] == 0 and dcj[0, 2] == 1 and dcj[0, 3] == 2


# ---------------------------------------------------------------- Mauve: reading the backbone
def test_empty_backbone_is_a_sentence_not_a_traceback(tmp_path):
    p = tmp_path / "empty.backbone"
    p.write_bytes(b"")
    df, err = am.read_backbone(str(p))
    assert df is None and "empty" in err.lower()


def test_header_only_backbone_is_reported(tmp_path):
    p = tmp_path / "head.backbone"
    p.write_text("seq0_leftend\tseq0_rightend\tseq1_leftend\tseq1_rightend\n")
    df, err = am.read_backbone(str(p))
    assert df is None and "no segment" in err


def test_good_backbone_reads(tmp_path):
    p = tmp_path / "ok.backbone"
    p.write_text("seq0_leftend\tseq0_rightend\tseq1_leftend\tseq1_rightend\n1\t100\t1\t100\n")
    df, err = am.read_backbone(str(p))
    assert err == "" and len(df) == 1 and int(df["seq0_rightend"].iloc[0]) == 100


# ---------------------------------------------------------------- Dfam: pasted sequences
def test_position_numbers_are_removed():
    pasted = "   1 gatcacaggt ctatcaccct attaaccact cacgggagct\n  61 ctccatgcat ttggtatttt\n"
    data, note, err = ad.prepare_fasta_bytes(pasted)
    assert err == ""
    assert b"1" not in data.split(b"\n", 1)[1]           # no digit left in the sequence
    text = data.decode()
    assert text.startswith(">User_Input_Sequence\n")
    assert "".join(text.split("\n")[1:]) == "gatcacaggtctatcaccctattaaccactcacgggagctctccatgcatttggtatttt"
    assert "digit" in note


def test_fasta_header_is_kept():
    data, note, err = ad.prepare_fasta_bytes(">my seq\nACGT\nACGT\n")
    assert err == "" and data.startswith(b">my seq\n") and b"ACGTACGT" in data.replace(b"\n", b"")


def test_non_nucleotide_characters_are_named():
    data, note, err = ad.prepare_fasta_bytes("ACGT@@@ACGT?")
    assert data == b"" and "'@'" in err and "not nucleotides" in err


def test_empty_and_header_only_inputs():
    assert ad.prepare_fasta_bytes("   ")[0] == b""
    assert "no sequence" in ad.prepare_fasta_bytes(">only a header")[2]


# ---------------------------------------------------------------- Dfam: RNA gene families
@pytest.mark.parametrize("name", [
    "LSU-rRNA_Cel", "SSU-rRNA_Hsa", "tRNA-Gln-CAA_v", "tRNA-Leu", "U6-snRNA", "5S", "16S_rRNA",
])
def test_rna_gene_families_recognised(name):
    assert ad.is_rna_gene_family(name)


@pytest.mark.parametrize("name", [
    "SINE_rCom", "AluY", "L1MA4", "MIR3", "hAT-Charlie", "ERVL-MaLR", "Tigger1",
    # tRNA-derived SINEs are repeats and are named after the tRNA they descend from
    "SINE2-1_CPB", "tRNA-Lys-SINE_Mm", "MIR-tRNA",
])
def test_interspersed_repeats_are_not_rna_genes(name):
    assert not ad.is_rna_gene_family(name)


# ---------------------------------------------------------------- Dfam: circular sequences
def _hit(fam, a, b, hmm_from, hmm_to, strand="+", score=100.0, seq="chrM", length=16569, acc="DF1"):
    return {
        "Hit_ID": f"{fam} ({acc}) | Pos: {a}-{b} [{strand}]", "Dfam_Family": fam,
        "Dfam_Accession": acc, "User_Sequence": seq, "HMM_From": hmm_from, "HMM_To": hmm_to,
        "Ali_From": a, "Ali_To": b, "Env_From": a, "Env_To": b, "Sq_Len": length,
        "Strand": strand, "E_Value": 1e-10, "Score": score, "Bias": 0.0,
    }


def test_element_across_the_origin_is_one_element():
    df = pd.DataFrame([
        _hit("MIR3", 16400, 16569, 1, 170, score=60.0),    # tail of the sequence, start of model
        _hit("MIR3", 1, 80, 171, 250, score=40.0),         # head of the sequence, rest of model
        _hit("AluY", 5000, 5300, 1, 300),                  # ordinary hit, untouched
    ])
    out = ad.merge_origin_hits(df)
    assert len(out) == 2
    wrapped = out[out["Wraps_Origin"]]
    assert len(wrapped) == 1
    row = wrapped.iloc[0]
    assert (row["Ali_From"], row["Ali_To"]) == (16400, 80)   # written start > end
    assert (row["HMM_From"], row["HMM_To"]) == (1, 250)      # the whole model, once
    assert row["Score"] == 100.0 and "crosses origin" in row["Hit_ID"]
    assert not out[out["Dfam_Family"] == "AluY"]["Wraps_Origin"].any()


def test_rotated_human_mitogenome_recovers_the_whole_element():
    """Measured with the installed Dfam: the human mitogenome rotated by 3,000 bp splits the
    LSU-rRNA_Cel hit in two, at the end of the sequence and at its beginning. Joined, it covers
    model positions 2249-2432 — the unrotated genome gives one hit over 2248-2432, 185 bp long."""
    df = pd.DataFrame([
        _hit("LSU-rRNA_Cel", 4, 98, 2333, 2432, "+", 94.7),
        _hit("LSU-rRNA_Cel", 16484, 16569, 2249, 2334, "+", 63.8),
        _hit("tRNA-Gln-CAA_v", 1400, 1329, 1, 72, "-", 63.8),
    ])
    out = ad.merge_origin_hits(df)
    wrapped = out[out["Wraps_Origin"]]
    assert len(out) == 2 and len(wrapped) == 1
    row = wrapped.iloc[0]
    assert (row["Ali_From"], row["Ali_To"]) == (16484, 98)
    assert (row["HMM_From"], row["HMM_To"]) == (2249, 2432)
    spans = ad.hit_spans(row, 16569)
    assert sum(b - a + 1 for a, b in spans) == 184       # one hit of 185 bp before the rotation


def test_two_copies_of_the_same_model_are_not_joined():
    """Both ends matching the same part of the model are two copies, not one crossing element."""
    df = pd.DataFrame([
        _hit("MIR3", 16400, 16569, 1, 170),
        _hit("MIR3", 1, 170, 1, 170),
    ])
    out = ad.merge_origin_hits(df)
    assert len(out) == 2 and not out["Wraps_Origin"].any()


def test_spans_of_a_wrapping_hit():
    row = _hit("MIR3", 16400, 80, 1, 250)
    row["Wraps_Origin"] = True
    assert ad.hit_spans(row, 16569) == [(16400, 16569), (1, 80)]
    row["Wraps_Origin"] = False
    assert ad.hit_spans(row, 16569) == [(80, 16400)]


def test_wrapping_hit_survives_the_non_redundant_filter():
    df = pd.DataFrame([_hit("MIR3", 16400, 80, 1, 250, score=90.0), _hit("AluY", 5000, 5300, 1, 300)])
    df["Wraps_Origin"] = [True, False]
    kept = ad.resolve_overlaps(df)
    assert set(kept["Dfam_Family"]) == {"MIR3", "AluY"}


def test_non_redundant_filter_unchanged_for_plain_hits():
    df = pd.DataFrame([
        _hit("A", 100, 400, 1, 300, score=200.0),
        _hit("B", 150, 380, 1, 230, score=90.0),       # inside A, same place: dropped
        _hit("C", 1000, 1200, 1, 200, score=90.0),
    ])
    kept = ad.resolve_overlaps(df)
    assert list(kept["Dfam_Family"]) == ["A", "C"]


def test_repeat_family_sitting_on_the_rrna_goes_with_it():
    """The four hits the installed Dfam gives for the human mitogenome (NC_012920). Three are the
    genome's own rRNA and tRNA; the fourth, a SINE, covers the very same 16S stretch with a lower
    score. Resolving overlaps before hiding RNA genes leaves no 'repeat' standing on the rRNA."""
    df = pd.DataFrame([
        _hit("LSU-rRNA_Cel", 2914, 3098, 2248, 2432, "+", 183.5),
        _hit("tRNA-Gln-CAA_v", 4400, 4329, 1, 72, "-", 63.8),
        _hit("SINE_rCom", 3103, 2911, 7402, 7595, "-", 50.7),
        _hit("LSU-rRNA_Dme", 2562, 2746, 2549, 2733, "+", 28.2),
    ])
    kept = ad.resolve_overlaps(ad.merge_origin_hits(df))
    assert list(kept["Dfam_Family"]) == ["LSU-rRNA_Dme", "LSU-rRNA_Cel", "tRNA-Gln-CAA_v"]
    assert kept[~kept["Dfam_Family"].map(ad.is_rna_gene_family)].empty


def test_map_draws_both_pieces_of_a_wrapping_element():
    import matplotlib
    matplotlib.use("Agg")
    df = pd.DataFrame([_hit("MIR3", 16400, 80, 1, 250)])
    df["Wraps_Origin"] = True
    fig = ad.plot_sequence_repeat_map(df, "chrM", 16569)
    rects = [p for p in fig.axes[0].patches if p.get_width() > 1]
    widths = sorted(round(p.get_width()) for p in rects)
    assert widths == [79, 169]        # 16400..16569 and 1..80, drawn as two pieces
