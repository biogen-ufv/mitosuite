"""Testes automatizados de ponta a ponta para o MitoHaplo."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
from Bio.Seq import Seq

from mitohaplo.network import (
    build_haplotype_network,
    compute_tcs_parsimony_limit,
    export_network_graphml,
)
from mitohaplo.analysis import (
    align_sequences,
    analyze_mitochondrial_sequences,
    build_polymorphic_sites_table,
    export_haplotypes_fasta,
    export_popart_nexus,
    generate_example_dataset,
    parse_populations_from_headers,
    parse_sequences,
)
from mitohaplo.viz import (
    build_population_colors,
    draw_matplotlib_network,
    draw_plotly_network,
    figure_to_bytes,
    plot_haplotype_composition,
    plot_mismatch_distribution,
    plot_snp_density_along_genome,
)


def test_partial_coi_all_algorithms_and_viz() -> None:
    fasta, _ = generate_example_dataset("partial_coi")
    loaded, _ = parse_sequences(fasta, "coi.fasta")
    assert len(loaded) == 36
    pops = parse_populations_from_headers(loaded, mode="separator", separator="|", field_index=1)
    aligned, method_used, _ = align_sequences(loaded, method="auto")
    # simulated without indels: equal lengths but no gaps -> aligned (MAFFT), sequences unchanged
    assert len({len(v) for v in aligned.values()}) == 1
    assert {k: v.replace("-", "") for k, v in aligned.items()} == {s.seq_id: s.sequence for s in loaded}
    gapped = [type(s)(**{**s.__dict__, "sequence": s.sequence[:-1] + "-"}) for s in loaded[:3]]
    assert "Pre-aligned" in align_sequences(gapped, method="auto")[1]

    analysis = analyze_mitochondrial_sequences(aligned, pops)
    assert analysis.overall_stats.n_sequences == 36
    assert analysis.overall_stats.n_haplotypes == 10
    assert analysis.overall_stats.analyzed_length == 658
    assert 0.8 < analysis.overall_stats.haplotype_diversity < 1.0
    assert analysis.overall_stats.nucleotide_diversity > 0.0
    assert analysis.overall_stats.tajimas_d is not None
    assert analysis.pairwise_fst.shape == (4, 4)

    pop_colors = build_population_colors(analysis.populations)

    for method in ["MST", "MSN", "TCS", "MJN"]:
        net = build_haplotype_network(analysis, method=method)
        assert net.n_haplotypes == 10
        assert net.n_edges >= 9 or method == "TCS"
        assert not net.edge_table.empty

        fig_mpl, pos = draw_matplotlib_network(
            net, analysis.populations, pop_colors, mutation_style="hatch"
        )
        png = figure_to_bytes(fig_mpl, "png", dpi=150)
        svg = figure_to_bytes(fig_mpl, "svg")
        pdf = figure_to_bytes(fig_mpl, "pdf")
        plt.close(fig_mpl)
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert b"<svg" in svg
        assert pdf[:4] == b"%PDF"

        fig_pl = draw_plotly_network(net, analysis.populations, pop_colors, pos=pos)
        assert len(fig_pl.data) >= 2

        gml = export_network_graphml(net)
        assert "<graphml" in gml

    # Gráficos diagnósticos
    assert len(plot_mismatch_distribution(analysis).data) == 1
    assert len(plot_haplotype_composition(analysis, pop_colors).data) == 4
    assert len(plot_snp_density_along_genome(analysis).data) == 1

    # Exportações
    nex = export_popart_nexus(analysis)
    assert "BEGIN DATA;" in nex and "BEGIN TRAITS;" in nex
    fa = export_haplotypes_fasta(analysis)
    assert ">H1 " in fa
    poly = build_polymorphic_sites_table(analysis)
    assert poly.shape[0] == 10


def test_complete_mitogenome_16kb() -> None:
    fasta, _ = generate_example_dataset("complete_mito")
    loaded, _ = parse_sequences(fasta, "mito.fasta")
    assert len(loaded) == 19
    assert all(s.raw_length == 16500 for s in loaded)

    pops = parse_populations_from_headers(loaded, mode="separator", separator="|", field_index=1)
    aligned, _, _ = align_sequences(loaded, method="auto")
    analysis = analyze_mitochondrial_sequences(aligned, pops)
    assert analysis.overall_stats.analyzed_length == 16500
    assert analysis.overall_stats.n_haplotypes == 8

    # Testa TCS em 16.5kb (deve dar limite bem maior que COI)
    lim_16k = compute_tcs_parsimony_limit(16500, 0.95)
    lim_coi = compute_tcs_parsimony_limit(658, 0.95)
    assert lim_16k > lim_coi * 3

    net_mjn = build_haplotype_network(analysis, method="MJN")
    assert net_mjn.n_components == 1
    assert net_mjn.n_edges >= 7


def test_mixed_complete_and_partial_alignment() -> None:
    fasta, _ = generate_example_dataset("mixed_partial_complete")
    loaded, _ = parse_sequences(fasta, "mixed.fasta")
    lengths = {s.raw_length for s in loaded}
    assert len(lengths) == 2  # 2400 pb e 950 pb

    pops = parse_populations_from_headers(loaded, mode="separator", separator="|", field_index=1)
    aligned, method_used, _ = align_sequences(loaded, method="star", adjust_orientation=True)
    assert "Reference-guided" in method_used
    assert len({len(v) for v in aligned.values()}) == 1

    # Complete deletion retém exatamente a região sobreposta (~950 pb) sem erros!
    analysis = analyze_mitochondrial_sequences(
        aligned, pops, gap_policy="complete_deletion", ignore_terminal_gaps=True
    )
    assert 900 <= analysis.overall_stats.analyzed_length <= 960
    assert analysis.overall_stats.n_haplotypes == 5


def test_mjn_infers_missing_median_vector() -> None:
    """
    Tríade clássica onde o ancestral central 'AAAA' não foi amostrado:
      H1 = TAAA, H2 = ATAA, H3 = AATA (cada par dista 2 mutações).
    MJN deve inferir o vetor mediano 'AAAA' reduzindo o comprimento total de 4 para 3!
    """
    fasta = (
        ">S1|P1\nTAAAACGTACGT\n"
        ">S2|P2\nATAAACGTACGT\n"
        ">S3|P3\nAATAACGTACGT\n"
    )
    loaded, _ = parse_sequences(fasta, "triad.fasta")
    pops = parse_populations_from_headers(loaded, mode="separator", separator="|", field_index=1)
    aligned, _, _ = align_sequences(loaded, method="auto")
    analysis = analyze_mitochondrial_sequences(aligned, pops)

    net = build_haplotype_network(analysis, method="MJN", epsilon=0)
    assert net.n_median_vectors == 1
    assert net.total_mutations == 3
    assert net.n_edges == 3


def test_reverse_complement_and_circular_rotation() -> None:
    """Verifica correção automática de complemento reverso e rotação circular."""
    base_fasta, _ = generate_example_dataset("complete_mito")
    loaded, _ = parse_sequences(base_fasta, "mito.fasta")
    ref = loaded[0].sequence[:3000]
    mut_rc = str(Seq(ref[:1000] + ("A" if ref[1000] != "A" else "G") + ref[1001:]).reverse_complement())
    rotated = ref[900:] + ref[:900]

    fasta_test = f">Ref|A\n{ref}\n>RevComp|B\n{mut_rc}\n>Rotated|C\n{rotated}\n"
    recs, _ = parse_sequences(fasta_test, "test_orient.fasta")
    aligned, _, warnings = align_sequences(
        recs, method="star", adjust_orientation=True, circular_rotate=True
    )
    assert any("reverse-complemented" in w for w in warnings)
    assert any("rotated" in w for w in warnings)

    pops = {"Ref": "A", "RevComp": "B", "Rotated": "C"}
    analysis = analyze_mitochondrial_sequences(aligned, pops, gap_policy="complete_deletion")
    # RevComp difere por ~1 mutação e Rotated deve ficar idêntico ou quase idêntico à Ref
    assert analysis.overall_stats.analyzed_length > 2900
    assert analysis.overall_stats.segregating_sites <= 5


if __name__ == "__main__":
    test_partial_coi_all_algorithms_and_viz()
    test_complete_mitogenome_16kb()
    test_mixed_complete_and_partial_alignment()
    test_mjn_infers_missing_median_vector()
    test_reverse_complement_and_circular_rotation()
    print("all MitoHaplo tests passed")
