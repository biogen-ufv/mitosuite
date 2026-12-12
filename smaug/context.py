"""Host-gene localization & genomic context classification for mitochondrial hidden ORFs."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .models import GeneFeature, GenomeRecord, HiddenORF, HostOverlap
from .orf_finder import score_orf_priority


def _expand_interval(start: int, end: int, genome_len: int) -> Set[int]:
    if start <= end:
        return set(range(start, end + 1))
    return set(range(start, genome_len + 1)) | set(range(1, end + 1))


def _feature_positions(feat: GeneFeature, genome_len: int) -> Set[int]:
    if feat.segments:
        pos: Set[int] = set()
        for s, e in feat.segments:
            pos |= _expand_interval(s, e, genome_len)
        return pos
    return _expand_interval(feat.start, feat.end, genome_len)


def _circular_forward_dist(a: int, b: int, genome_len: int) -> int:
    """Directed distance moving forward (clockwise) from 1-based pos a to b."""
    return (b - a) % genome_len


def _relative_coords_in_host(
    orf: HiddenORF,
    feat: GeneFeature,
    genome_len: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Compute 1-based start/end of ORF relative to the 5' start of host feature."""
    feat_len = feat.length(genome_len)
    if feat.strand == 1:
        # Host runs clockwise from feat.start -> feat.end
        d1 = _circular_forward_dist(feat.start, orf.start, genome_len) + 1
        d2 = _circular_forward_dist(feat.start, orf.end, genome_len) + 1
        lo, hi = min(d1, d2), max(d1, d2)
    else:
        # Host runs counter-clockwise from feat.end (5') -> feat.start (3')
        d1 = _circular_forward_dist(orf.end, feat.end, genome_len) + 1
        d2 = _circular_forward_dist(orf.start, feat.end, genome_len) + 1
        lo, hi = min(d1, d2), max(d1, d2)

    # Clamp when partial overlap extends slightly outside host
    lo_c = max(1, min(lo, feat_len))
    hi_c = max(1, min(hi, feat_len))
    if lo_c > hi_c:
        lo_c, hi_c = hi_c, lo_c
    return lo_c, hi_c


def _compute_frame_shift(orf: HiddenORF, feat: GeneFeature, genome_len: int) -> Optional[int]:
    """Return reading-frame shift (0, +1, +2) relative to a same-strand host CDS."""
    if feat.feature_type != "CDS" or orf.strand != feat.strand:
        return None
    offset = max(0, feat.codon_start - 1)
    if feat.strand == 1:
        host_mod = (feat.start - 1 + offset) % 3
        orf_mod = (orf.start - 1) % 3
    else:
        host_mod = (genome_len - feat.end + offset) % 3
        orf_mod = (genome_len - orf.end) % 3
    return (orf_mod - host_mod) % 3


def _find_nearest_neighbors(
    orf: HiddenORF,
    features: List[GeneFeature],
    genome_len: int,
) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[int]]:
    """Find nearest upstream (counter-clockwise) and downstream (clockwise) annotated features."""
    if not features:
        return None, None, None, None

    best_up_name: Optional[str] = None
    best_up_dist: Optional[int] = None
    best_dn_name: Optional[str] = None
    best_dn_dist: Optional[int] = None

    for feat in features:
        # Distance from feat.end clockwise to orf.start => feat is upstream of ORF
        up_d = _circular_forward_dist(feat.end, orf.start, genome_len)
        if up_d > 0 and (best_up_dist is None or up_d < best_up_dist):
            best_up_dist = up_d
            best_up_name = feat.name

        # Distance from orf.end clockwise to feat.start => feat is downstream of ORF
        dn_d = _circular_forward_dist(orf.end, feat.start, genome_len)
        if dn_d > 0 and (best_dn_dist is None or dn_d < best_dn_dist):
            best_dn_dist = dn_d
            best_dn_name = feat.name

    return best_up_name, best_up_dist, best_dn_name, best_dn_dist


def _build_host_summary(orf: HiddenORF) -> str:
    """Create a concise, crystal-clear description of which gene contains/overlaps the ORF."""
    if not orf.host_overlaps:
        if orf.nearest_upstream_gene and orf.nearest_downstream_gene:
            return (
                f"Intergenic (between {orf.nearest_upstream_gene} "
                f"[+{orf.upstream_distance_bp} bp] and {orf.nearest_downstream_gene} "
                f"[-{orf.downstream_distance_bp} bp])"
            )
        return "Intergenic / unannotated region"

    primary = orf.host_overlaps[0]
    if orf.genomic_context == "spanning_genes":
        names = " + ".join(h.gene_name for h in orf.host_overlaps[:3])
        if len(orf.host_overlaps) > 3:
            names += f" (+{len(orf.host_overlaps) - 3})"
        return f"Spanning {names} (primary: {primary.gene_name}, {primary.orf_coverage_pct:.0f}%)"

    parts = [f"Inside {primary.gene_name}" if primary.containment == "contained" else f"Overlapping {primary.gene_name}"]
    if primary.gene_type in ("rRNA", "tRNA", "D-loop"):
        if primary.gene_type.lower() not in primary.gene_name.lower():
            parts[0] += f" ({primary.gene_type})"

    detail_bits = [primary.strand_relation]
    if primary.frame_shift is not None and primary.frame_shift != 0:
        detail_bits.append(f"+{primary.frame_shift} alt-frame")
    elif primary.frame_shift == 0:
        detail_bits.append("in-frame")

    if primary.containment != "contained":
        detail_bits.append(f"{primary.orf_coverage_pct:.0f}% inside")
    elif primary.relative_start_in_gene and primary.relative_end_in_gene:
        detail_bits.append(f"gene nt {primary.relative_start_in_gene}..{primary.relative_end_in_gene}")

    return f"{parts[0]} [{', '.join(detail_bits)}]"


def _default_annotation_for_orf(orf: HiddenORF) -> Tuple[str, str]:
    """Generate an informative default annotation product and note prior to BLAST."""
    if orf.known_mdp_match:
        product = f"putative {orf.known_mdp_match.split(' (')[0]}-like mitochondrial peptide"
        note = (
            f"Matches curated MDP reference '{orf.known_mdp_match}' "
            f"({orf.known_mdp_identity:.1f}% identity); {orf.host_summary}."
        )
        return product, note

    if orf.primary_host_gene:
        if orf.genomic_context == "contained_in_rrna":
            product = f"putative {orf.primary_host_gene}-encoded mitochondrial micropeptide"
        elif orf.genomic_context == "contained_cds_alt_frame":
            product = f"putative alternative-frame peptide within {orf.primary_host_gene}"
        elif orf.genomic_context == "contained_cds_antisense":
            product = f"putative antisense peptide within {orf.primary_host_gene}"
        elif orf.genomic_context == "contained_in_dloop":
            product = "putative D-loop / control-region mitochondrial peptide"
        elif orf.genomic_context == "contained_in_trna":
            product = f"putative {orf.primary_host_gene}-nested peptide"
        elif orf.genomic_context == "spanning_genes":
            product = f"putative junction-spanning mitochondrial peptide ({orf.primary_host_gene})"
        else:
            product = f"putative {orf.primary_host_gene}-overlapping mitochondrial peptide"
    else:
        product = "hypothetical intergenic mitochondrial peptide"

    note = (
        f"{orf.host_summary}; length {orf.aa_length} aa ({orf.nt_length} nt), "
        f"start={orf.start_codon}, stop={orf.stop_codon}, frame={orf.frame:+d}, "
        f"MW={orf.molecular_weight_da:.1f} Da, pI={orf.isoelectric_point:.2f}."
    )
    return product, note


def annotate_host_context(genome: GenomeRecord, orfs: List[HiddenORF]) -> List[HiddenORF]:
    """Identify which canonical gene(s) contain or overlap each hidden ORF."""
    genome_len = genome.length
    feat_pos_cache: List[Tuple[GeneFeature, Set[int]]] = [
        (feat, _feature_positions(feat, genome_len)) for feat in genome.features
    ]

    # Priority order when an ORF overlaps multiple features equally (e.g., CDS vs tRNA vs misc)
    type_priority = {"rRNA": 0, "CDS": 1, "D-loop": 2, "tRNA": 3, "ncRNA": 4, "rep_origin": 5, "misc_feature": 6}

    for orf in orfs:
        orf_pos = _expand_interval(orf.start, orf.end, genome_len)
        orf_len = max(1, len(orf_pos))

        overlaps: List[HostOverlap] = []
        for feat, f_pos in feat_pos_cache:
            inter = len(orf_pos & f_pos)
            if inter == 0:
                continue
            f_len = max(1, len(f_pos))
            orf_cov = round((inter / orf_len) * 100.0, 1)
            gene_cov = round((inter / f_len) * 100.0, 1)
            strand_rel = "sense" if orf.strand == feat.strand else "antisense"
            frame_shift = _compute_frame_shift(orf, feat, genome_len)
            rel_start, rel_end = _relative_coords_in_host(orf, feat, genome_len)

            if inter == orf_len:
                containment = "contained"
            elif inter == f_len:
                containment = "enclosing"
            else:
                # Determine whether 5' or 3' end protrudes
                if orf.start in f_pos:
                    containment = "partial_3p" if orf.strand == 1 else "partial_5p"
                else:
                    containment = "partial_5p" if orf.strand == 1 else "partial_3p"

            overlaps.append(
                HostOverlap(
                    gene_name=feat.name,
                    gene_type=feat.feature_type,
                    gene_product=feat.product,
                    gene_start=feat.start,
                    gene_end=feat.end,
                    gene_strand=feat.strand,
                    overlap_bp=inter,
                    orf_coverage_pct=orf_cov,
                    gene_coverage_pct=gene_cov,
                    strand_relation=strand_rel,
                    frame_shift=frame_shift,
                    relative_start_in_gene=rel_start,
                    relative_end_in_gene=rel_end,
                    containment=containment,
                )
            )

        # Sort overlaps: highest bp overlap first, then preferred feature type
        overlaps.sort(key=lambda h: (-h.overlap_bp, type_priority.get(h.gene_type, 9), h.gene_name))
        orf.host_overlaps = overlaps

        up_name, up_dist, dn_name, dn_dist = _find_nearest_neighbors(orf, genome.features, genome_len)
        orf.nearest_upstream_gene = up_name
        orf.upstream_distance_bp = up_dist
        orf.nearest_downstream_gene = dn_name
        orf.downstream_distance_bp = dn_dist

        if not overlaps:
            orf.genomic_context = "intergenic"
            orf.primary_host_gene = None
            orf.primary_host_type = None
            orf.primary_host_strand_relation = None
            orf.primary_frame_shift = None
        else:
            primary = overlaps[0]
            orf.primary_host_gene = primary.gene_name
            orf.primary_host_type = primary.gene_type
            orf.primary_host_strand_relation = primary.strand_relation
            orf.primary_frame_shift = primary.frame_shift

            if primary.containment == "contained":
                if primary.gene_type == "rRNA":
                    orf.genomic_context = "contained_in_rrna"
                elif primary.gene_type == "tRNA":
                    orf.genomic_context = "contained_in_trna"
                elif primary.gene_type == "D-loop":
                    orf.genomic_context = "contained_in_dloop"
                elif primary.gene_type == "CDS":
                    if primary.strand_relation == "antisense":
                        orf.genomic_context = "contained_cds_antisense"
                    else:
                        orf.genomic_context = "contained_cds_alt_frame"
                else:
                    orf.genomic_context = "contained_in_other"
            elif len(overlaps) >= 2 and primary.orf_coverage_pct < 95.0:
                orf.genomic_context = "spanning_genes"
            else:
                orf.genomic_context = "partial_overlap"

        orf.host_summary = _build_host_summary(orf)
        orf.annotation_product, orf.annotation_note = _default_annotation_for_orf(orf)
        orf.mdp_score = score_orf_priority(orf)

    return orfs


def summarize_by_host_gene(orfs: List[HiddenORF]) -> Dict[str, List[HiddenORF]]:
    """Group hidden ORFs by their primary host gene (or 'Intergenic')."""
    grouped: Dict[str, List[HiddenORF]] = {}
    for orf in orfs:
        key = orf.primary_host_gene or "Intergenic"
        grouped.setdefault(key, []).append(orf)
    return grouped
