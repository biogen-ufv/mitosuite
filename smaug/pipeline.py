"""High-level analysis pipeline orchestrating ORF discovery, host-gene localization, BLAST, and reporting."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from .annotator import write_all_annotations
from .blast import ProgressCallback, run_remote_blast
from .chance import BASELINE_REPLICATES, annotate_evalues, chance_baseline, chance_note
from .context import annotate_host_context, summarize_by_host_gene
from .models import AnalysisConfig, AnalysisResult, GenomeRecord
from .orf_finder import find_hidden_orfs
from .parsers import preferred_genome_stem
from .report import render_html_report
from .visualizer import render_circular_svg, render_host_genes_svg, svg_to_png_bytes


def build_summary(result: AnalysisResult) -> Dict[str, object]:
    """Compute structured summary statistics for an AnalysisResult."""
    orfs = result.orfs
    ctx_counts = Counter(o.genomic_context for o in orfs)
    host_counts = {k: len(v) for k, v in summarize_by_host_gene(orfs).items()}
    return {
        "genome_length_bp": result.genome.length,
        "gc_content_pct": result.genome.gc_content,
        "canonical_features": len(result.genome.features),
        "total_hidden_orfs": len(orfs),
        # ORFs sharing a stop codon are one locus read from different start codons
        "distinct_orf_loci": len({(o.strand, o.start if o.strand == -1 else o.end) for o in orfs}),
        "orfs_inside_or_overlapping_genes": sum(1 for o in orfs if o.primary_host_gene is not None),
        "orfs_intergenic": sum(1 for o in orfs if o.primary_host_gene is None),
        "known_mdp_matches": sum(1 for o in orfs if o.known_mdp_match),
        "blast_hits": sum(1 for o in orfs if o.blast_hits),
        "context_breakdown": dict(ctx_counts),
        "host_gene_breakdown": dict(sorted(host_counts.items(), key=lambda x: (-x[1], x[0]))),
    }


def run_analysis(
    genome: GenomeRecord,
    config: Optional[AnalysisConfig] = None,
    *,
    on_blast_progress: Optional[ProgressCallback] = None,
    baseline_replicates: int = BASELINE_REPLICATES,
) -> AnalysisResult:
    """Execute the full SMAUG analysis pipeline on a GenomeRecord.

    baseline_replicates: shuffled copies scanned for the chance baseline (0 = skip)."""
    cfg = config or AnalysisConfig.from_preset(genetic_code=genome.genetic_code or 2)
    warnings = []
    if not genome.features:
        warnings.append(
            "Input genome has no canonical gene annotations (e.g., plain FASTA without GFF3). "
            "All discovered ORFs will be classified as intergenic/unannotated. "
            "Provide a GenBank (.gb/.gbk) file or FASTA + GFF3 to map ORFs inside host genes."
        )

    orfs = find_hidden_orfs(genome, cfg)
    annotate_host_context(genome, orfs)
    # how many of these chance alone gives (see smaug/chance.py)
    annotate_evalues(genome, orfs, cfg)
    baseline = None
    if baseline_replicates and genome.sequence:
        baseline = chance_baseline(genome, cfg, replicates=baseline_replicates)
        warnings.insert(0, chance_note(len(orfs), sum(1 for o in orfs if o.aa_length >= 30), baseline))

    if cfg.blast.enabled and orfs:
        blast_warnings = run_remote_blast(orfs, cfg.blast, on_progress=on_blast_progress)
        warnings.extend(blast_warnings)

    # Sort final ORFs by genomic coordinate (preserving sequential IDs)
    result = AnalysisResult(
        genome=genome,
        config=cfg,
        orfs=orfs,
        warnings=warnings,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    )
    result.summary = build_summary(result)
    if baseline:
        result.summary["chance_baseline"] = baseline
    result.summary["orfs_evalue_below_1"] = sum(1 for o in orfs if (o.chance_evalue or 0) < 1)
    return result


def run_job(genome: GenomeRecord, config: AnalysisConfig, progress=None) -> Dict[str, object]:
    """Background entry point (common.bg, RQ worker): analysis, BLAST and both maps.

    `progress(fraction, text)` is fed from the BLAST progress callback.
    """
    step = progress or (lambda _f, _t="": None)
    step(0.02, "Scanning hidden ORFs")

    def _on_blast(done: int, total: int, msg: str) -> None:
        step(0.05 + 0.9 * (done / total if total else 0.0), f"NCBI BLAST ({done}/{total}): {msg}")

    result = run_analysis(genome, config, on_blast_progress=_on_blast)
    step(0.97, "Drawing maps")
    return {
        "result": result,
        "circ_svg": render_circular_svg(result),
        "host_svg": render_host_genes_svg(result),
    }


def run_comparative_job(
    genomes: List[GenomeRecord],
    config: AnalysisConfig,
    identity_threshold: float = 70.0,
    use_record_genetic_code: bool = True,
    progress=None,
) -> Dict[str, object]:
    """Background entry point (common.bg, RQ worker) for multi-sample comparative SMAUG analysis."""
    from .comparative import run_comparative_analysis
    from .comparative_viz import render_comparative_overview_svg, render_comparative_synteny_svg

    step = progress or (lambda _f, _t="": None)
    step(0.02, f"Starting comparative ORF scan across {len(genomes)} genomes")

    def _on_prog(done: int, total: int, msg: str) -> None:
        frac = 0.04 + (0.46 if config.blast.enabled else 0.88) * (done / total if total else 0.0)
        step(min(0.92, frac), msg)

    def _on_blast(done: int, total: int, msg: str) -> None:
        frac = 0.50 + 0.42 * (done / total if total else 0.0)
        step(min(0.92, frac), f"Cohort NCBI BLAST ({done}/{total}): {msg}")

    comp = run_comparative_analysis(
        genomes,
        config,
        identity_threshold=identity_threshold,
        use_record_genetic_code=use_record_genetic_code,
        on_progress=_on_prog,
        on_blast_progress=_on_blast if config.blast.enabled else None,
    )
    step(0.95, "Drawing comparative figures")
    return {
        "comparative_result": comp,
        "overview_svg": render_comparative_overview_svg(comp),
        "synteny_svg": render_comparative_synteny_svg(comp),
    }


def export_full_bundle(
    result: AnalysisResult,
    output_dir: str | Path,
    *,
    png_scale: float = 3.0,
) -> Dict[str, Path]:
    """Write all annotations, SVG maps, high-DPI PNG maps (when backend available), and HTML report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = preferred_genome_stem(result.genome).replace(" ", "_")

    paths = write_all_annotations(result, out)

    circ_svg = render_circular_svg(result)
    host_svg = render_host_genes_svg(result)

    circ_svg_path = out / f"{stem}_circular_map.svg"
    host_svg_path = out / f"{stem}_host_genes_map.svg"
    circ_svg_path.write_text(circ_svg, encoding="utf-8")
    host_svg_path.write_text(host_svg, encoding="utf-8")
    paths["circular_svg"] = circ_svg_path
    paths["host_genes_svg"] = host_svg_path

    # High-DPI PNGs if cairosvg / rsvg-convert / inkscape is available
    circ_png = svg_to_png_bytes(circ_svg, scale=png_scale)
    if circ_png:
        circ_png_path = out / f"{stem}_circular_map_300dpi.png"
        circ_png_path.write_bytes(circ_png)
        paths["circular_png"] = circ_png_path

    host_png = svg_to_png_bytes(host_svg, scale=png_scale)
    if host_png:
        host_png_path = out / f"{stem}_host_genes_map_300dpi.png"
        host_png_path.write_bytes(host_png)
        paths["host_genes_png"] = host_png_path

    report_html = render_html_report(result, circular_svg=circ_svg, host_svg=host_svg)
    report_path = out / f"{stem}_smaug_report.html"
    report_path.write_text(report_html, encoding="utf-8")
    paths["html_report"] = report_path

    return paths
