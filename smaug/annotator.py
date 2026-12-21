"""Annotation exporters for SMAUG: GenBank, GFF3, TSV, CSV, FASTA (AA/NT), and JSON."""

from __future__ import annotations

import csv
import io
import json
import re
import textwrap
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .models import AnalysisResult


def _gff_escape(val: str) -> str:
    return urllib.parse.quote(str(val), safe=" .,:_-()[]/+")


def _gb_format_location(start: int, end: int, strand: int, genome_len: int, wraps: bool = False) -> str:
    if wraps or start > end:
        inner = f"join({start}..{genome_len},1..{end})"
    else:
        inner = f"{start}..{end}"
    return f"complement({inner})" if strand == -1 else inner


def _gb_wrap_qualifier(key: str, value: str, *, quote: bool = True) -> List[str]:
    prefix = " " * 21
    val_clean = value.replace('"', "'")
    body = f'/{key}="{val_clean}"' if quote else f"/{key}={val_clean}"
    if len(body) <= 58:
        return [prefix + body]
    # Wrap cleanly at 58 characters (for translation, no spaces)
    if key == "translation":
        chunks = [body[i : i + 58] for i in range(0, len(body), 58)]
        return [prefix + c for c in chunks]
    wrapped = textwrap.wrap(body, width=58, break_long_words=True, break_on_hyphens=False)
    return [prefix + line for line in wrapped]


def export_genbank(result: AnalysisResult) -> str:
    """Export an annotated GenBank (.gbk) file containing canonical genes + SMAUG hidden ORFs."""
    genome = result.genome
    seq = genome.sequence.lower()
    seq_len = len(seq)
    today = datetime.now(timezone.utc).strftime("%d-%b-%Y").upper()
    locus_id = (genome.accession or genome.record_id or "SMAUG_MT")[:16].replace(" ", "_")
    topo = "circular" if genome.topology != "linear" else "linear"

    lines: List[str] = [
        f"LOCUS       {locus_id:<16} {seq_len:>11} bp    DNA     {topo:<8} INV {today}",
        f"DEFINITION  {genome.description or genome.name} [annotated by SMAUG].",
        f"ACCESSION   {genome.accession or locus_id}",
        f"VERSION     {genome.accession or locus_id}",
        f"SOURCE      mitochondrion {genome.organism or genome.name}",
        f"  ORGANISM  {genome.organism or genome.name}",
        "COMMENT     Annotated with SMAUG (Simple Mitochondrial ORF Finder) v1.0.0.",
        f"            Preset={result.config.preset}; GeneticCode={result.config.genetic_code}; "
        f"HiddenORFs={len(result.orfs)}.",
        "FEATURES             Location/Qualifiers",
        f"     source          1..{seq_len}",
        '                     /organelle="mitochondrion"',
        '                     /mol_type="genomic DNA"',
    ]
    if genome.organism:
        lines.extend(_gb_wrap_qualifier("organism", genome.organism))

    # Canonical features
    for feat in genome.features:
        loc = _gb_format_location(feat.start, feat.end, feat.strand, seq_len, wraps=feat.wraps_origin)
        ftype = feat.feature_type[:15]
        lines.append(f"     {ftype:<15} {loc}")
        if feat.name:
            lines.extend(_gb_wrap_qualifier("gene", feat.name))
        if feat.product:
            lines.extend(_gb_wrap_qualifier("product", feat.product))
        if feat.feature_type == "CDS":
            lines.extend(_gb_wrap_qualifier("transl_table", str(feat.transl_table or genome.genetic_code), quote=False))
            if feat.translation:
                lines.extend(_gb_wrap_qualifier("translation", feat.translation))

    # SMAUG Hidden ORFs
    for orf in result.orfs:
        loc = _gb_format_location(orf.start, orf.end, orf.strand, seq_len, wraps=orf.wraps_origin)
        lines.append(f"     CDS             {loc}")
        lines.extend(_gb_wrap_qualifier("gene", orf.orf_id))
        lines.extend(_gb_wrap_qualifier("locus_tag", orf.orf_id))
        lines.extend(_gb_wrap_qualifier("product", orf.annotation_product))
        lines.extend(_gb_wrap_qualifier("transl_table", str(orf.genetic_code), quote=False))
        lines.extend(_gb_wrap_qualifier("inference", "ab initio prediction:SMAUG:1.0.0"))
        note_parts = [
            f"SMAUG hidden mitochondrial ORF ({orf.genomic_context})",
            orf.host_summary,
            f"start_codon={orf.start_codon}; stop_codon={orf.stop_codon}; frame={orf.frame:+d}",
            f"MW={orf.molecular_weight_da:.1f}Da; pI={orf.isoelectric_point:.2f}; GRAVY={orf.gravy:.2f}",
            f"MDP_score={orf.mdp_score:.1f}",
        ]
        if orf.known_mdp_match:
            note_parts.append(f"known_MDP={orf.known_mdp_match} ({orf.known_mdp_identity:.1f}% id)")
        if orf.top_blast_hit:
            bh = orf.top_blast_hit
            note_parts.append(
                f"BLAST={bh.accession} {bh.title[:60]} (E={bh.evalue:.2e}, id={bh.identity_pct:.1f}%)"
            )
        lines.extend(_gb_wrap_qualifier("note", "; ".join(note_parts)))
        lines.extend(_gb_wrap_qualifier("translation", orf.aa_sequence))

    lines.append("ORIGIN")
    for idx in range(0, seq_len, 60):
        chunk = seq[idx : idx + 60]
        groups = " ".join(chunk[j : j + 10] for j in range(0, len(chunk), 10))
        lines.append(f"{idx + 1:>9} {groups}")
    lines.append("//")
    return "\n".join(lines) + "\n"


def export_gff3(result: AnalysisResult) -> str:
    """Export canonical features and SMAUG hidden ORFs as GFF3."""
    genome = result.genome
    seqid = (genome.accession or genome.record_id or "mtDNA").replace(" ", "_")
    lines: List[str] = [
        "##gff-version 3",
        f"##sequence-region {seqid} 1 {genome.length}",
        f"# Generated by SMAUG v1.0.0 | preset={result.config.preset} | genetic_code={result.config.genetic_code}",
    ]

    for idx, feat in enumerate(genome.features, start=1):
        strand_s = "+" if feat.strand == 1 else "-"
        # For circular wrap in GFF3, represent end as genome_len + end per GFF3 circular convention
        end_coord = feat.end if feat.start <= feat.end else genome.length + feat.end
        attrs = [
            f"ID=canonical_{idx}",
            f"Name={_gff_escape(feat.name)}",
            f"gene={_gff_escape(feat.name)}",
        ]
        if feat.product:
            attrs.append(f"product={_gff_escape(feat.product)}")
        if feat.wraps_origin:
            attrs.append("Is_circular=true")
        lines.append(
            "\t".join(
                [
                    seqid,
                    "Canonical",
                    feat.feature_type,
                    str(feat.start),
                    str(end_coord),
                    ".",
                    strand_s,
                    "0" if feat.feature_type == "CDS" else ".",
                    ";".join(attrs),
                ]
            )
        )

    for orf in result.orfs:
        end_coord = orf.end if not orf.wraps_origin and orf.start <= orf.end else genome.length + orf.end
        attrs = [
            f"ID={orf.orf_id}",
            f"Name={orf.orf_id}",
            f"product={_gff_escape(orf.annotation_product)}",
            f"aa_length={orf.aa_length}",
            f"start_codon={orf.start_codon}",
            f"stop_codon={orf.stop_codon}",
            f"frame={orf.frame:+d}",
            f"genomic_context={orf.genomic_context}",
            f"host_gene={_gff_escape(orf.primary_host_gene or 'Intergenic')}",
            f"host_type={_gff_escape(orf.primary_host_type or 'none')}",
            f"host_relation={_gff_escape(orf.primary_host_strand_relation or 'none')}",
            f"host_summary={_gff_escape(orf.host_summary)}",
            f"mdp_score={orf.mdp_score:.1f}",
            f"blast_status={orf.blast_status}",
            *([f"blast_inferred_from={_gff_escape(orf.blast_inferred_from)}"] if orf.blast_inferred_from else []),
        ]
        if orf.primary_frame_shift is not None:
            attrs.append(f"frame_shift=+{orf.primary_frame_shift}")
        if orf.known_mdp_match:
            attrs.append(f"known_mdp={_gff_escape(orf.known_mdp_match)}")
        if orf.top_blast_hit:
            bh = orf.top_blast_hit
            attrs.append(f"blast_accession={_gff_escape(bh.accession)}")
            attrs.append(f"blast_evalue={bh.evalue:.2e}")
            attrs.append(f"blast_identity={bh.identity_pct:.1f}")
            attrs.append(f"blast_title={_gff_escape(bh.title[:100])}")
        lines.append(
            "\t".join(
                [
                    seqid,
                    "SMAUG",
                    "hidden_ORF",
                    str(orf.start),
                    str(end_coord),
                    f"{orf.mdp_score:.1f}",
                    orf.strand_symbol,
                    "0",
                    ";".join(attrs),
                ]
            )
        )
    return "\n".join(lines) + "\n"


_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
_NUMBER_RE = re.compile(r"^[+-]?\d+(\.\d+)?([eE][+-]?\d+)?$")


def _spreadsheet_safe(value: object) -> object:
    """Neutralise text a spreadsheet would run as a formula (=, +, -, @): gene names, products and BLAST
    titles come from uploaded files or NCBI. Signed numbers such as frame "+1" are left as they are."""
    if isinstance(value, str) and value.startswith(_FORMULA_START) and not _NUMBER_RE.match(value):
        return "'" + value
    return value


def export_tabular(result: AnalysisResult, delimiter: str = "\t") -> str:
    """Export hidden ORFs summary table as TSV or CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delimiter, lineterminator="\n")
    writer.writerow(
        [
            "orf_id",
            "start",
            "end",
            "strand",
            "frame",
            "nt_length",
            "aa_length",
            "start_codon",
            "stop_codon",
            "wraps_origin",
            "genomic_context",
            "primary_host_gene",
            "primary_host_type",
            "host_strand_relation",
            "frame_shift",
            "host_summary",
            "all_overlapping_genes",
            "mdp_score",
            "chance_evalue",
            "known_mdp_match",
            "known_mdp_identity",
            "gc_content",
            "mw_da",
            "pI",
            "gravy",
            "net_charge_ph74",
            "blast_status",
            "blast_inferred_from",
            "blast_top_accession",
            "blast_top_title",
            "blast_organism",
            "blast_evalue",
            "blast_identity_pct",
            "blast_coverage_pct",
            "annotation_product",
            "aa_sequence",
            "nt_sequence",
        ]
    )
    for orf in result.orfs:
        bh = orf.top_blast_hit
        all_hosts = ",".join(
            f"{h.gene_name}({h.strand_relation},{h.orf_coverage_pct:.0f}%)"
            for h in orf.host_overlaps
        )
        writer.writerow(
            _spreadsheet_safe(v) for v in [
                orf.orf_id,
                orf.start,
                orf.end,
                orf.strand_symbol,
                f"{orf.frame:+d}",
                orf.nt_length,
                orf.aa_length,
                orf.start_codon,
                orf.stop_codon,
                orf.wraps_origin,
                orf.genomic_context,
                orf.primary_host_gene or "Intergenic",
                orf.primary_host_type or "",
                orf.primary_host_strand_relation or "",
                f"+{orf.primary_frame_shift}" if orf.primary_frame_shift is not None else "",
                orf.host_summary,
                all_hosts,
                orf.mdp_score,
                "" if orf.chance_evalue is None else orf.chance_evalue,
                orf.known_mdp_match or "",
                orf.known_mdp_identity if orf.known_mdp_match else "",
                orf.gc_content,
                orf.molecular_weight_da,
                orf.isoelectric_point,
                orf.gravy,
                orf.net_charge_ph74,
                orf.blast_status,
                orf.blast_inferred_from,
                bh.accession if bh else "",
                bh.title if bh else "",
                bh.organism if bh else "",
                f"{bh.evalue:.2e}" if bh else "",
                bh.identity_pct if bh else "",
                bh.query_coverage_pct if bh else "",
                orf.annotation_product,
                orf.aa_sequence,
                orf.nt_sequence,
            ]
        )
    return buf.getvalue()


def export_fasta(result: AnalysisResult, molecule: str = "aa") -> str:
    """Export hidden ORFs as FASTA (molecule='aa' for proteins or 'nt' for nucleotides)."""
    lines: List[str] = []
    for orf in result.orfs:
        seq = orf.aa_sequence if molecule == "aa" else orf.nt_sequence
        host = orf.primary_host_gene or "Intergenic"
        header = (
            f">{orf.orf_id} host={host} context={orf.genomic_context} "
            f"loc={orf.start}..{orf.end}({orf.strand_symbol}) frame={orf.frame:+d} "
            f"len={orf.aa_length}aa start={orf.start_codon} score={orf.mdp_score:.1f} "
            f"product={orf.annotation_product}"
        )
        lines.append(header)
        for i in range(0, len(seq), 70):
            lines.append(seq[i : i + 70])
    return "\n".join(lines) + ("\n" if lines else "")


def export_json(result: AnalysisResult) -> str:
    """Export complete AnalysisResult as pretty-printed JSON."""
    return json.dumps(result.to_dict(), indent=2, ensure_ascii=False)


def write_all_annotations(result: AnalysisResult, output_dir: str | Path) -> Dict[str, Path]:
    """Write all standard annotation files into output_dir and return a path map."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = (result.genome.accession or result.genome.record_id or "smaug").replace(" ", "_")

    paths = {
        "genbank": out / f"{stem}_smaug_annotated.gbk",
        "gff3": out / f"{stem}_smaug_annotations.gff3",
        "tsv": out / f"{stem}_smaug_orfs.tsv",
        "csv": out / f"{stem}_smaug_orfs.csv",
        "fasta_aa": out / f"{stem}_smaug_orfs.faa",
        "fasta_nt": out / f"{stem}_smaug_orfs.fna",
        "json": out / f"{stem}_smaug_results.json",
    }
    paths["genbank"].write_text(export_genbank(result), encoding="utf-8")
    paths["gff3"].write_text(export_gff3(result), encoding="utf-8")
    paths["tsv"].write_text(export_tabular(result, "\t"), encoding="utf-8")
    paths["csv"].write_text(export_tabular(result, ","), encoding="utf-8")
    paths["fasta_aa"].write_text(export_fasta(result, "aa"), encoding="utf-8")
    paths["fasta_nt"].write_text(export_fasta(result, "nt"), encoding="utf-8")
    paths["json"].write_text(export_json(result), encoding="utf-8")
    return paths
