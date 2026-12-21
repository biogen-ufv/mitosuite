"""Core data models for SMAUG (Simple Mitochondrial ORF Finder)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# smAUG scans 6 frames of a mitochondrial genome: anything far larger is a wrong input (or abuse)
MAX_GENOME_BP = int(os.environ.get("SMAUG_MAX_GENOME_BP", 3_000_000))

PRESETS: Dict[str, Dict[str, Any]] = {
    # The default. It is the only preset that recovers every curated peptide of KNOWN_MDPS from
    # the human reference: the others are longer or take the longest ORF of each stop codon only.
    "mdp": {
        "label": "MDP / Micropeptides (≥10 aa) — default",
        "description": (
            "Recovers the curated mitochondrial-derived peptides (Humanin, MOTS-c, SHLPs, SHMOOSE) "
            "and cryptic micro-ORFs across rRNAs, CDS alternative frames, tRNAs and the D-loop. "
            "This is the preset to keep unless you are looking for something else."
        ),
        "min_aa": 10,
        "max_aa": 150,
        "use_alternative_starts": True,
        "exclude_inframe_cds_suborfs": True,
        "allow_nested_orfs": True,
        "min_overlap_exclude": 0.90,
    },
    "standard": {
        "label": "Standard Hidden ORFs (≥30 aa)",
        "description": (
            "Larger cryptic/alternative-frame ORFs (≥30 aa) inside or outside canonical "
            "mitochondrial genes. Misses most curated peptides, Humanin and MOTS-c included."
        ),
        "min_aa": 30,
        "max_aa": 1000,
        "use_alternative_starts": True,
        "exclude_inframe_cds_suborfs": True,
        "allow_nested_orfs": False,
        "min_overlap_exclude": 0.90,
    },
    "strict": {
        "label": "Strict ATG Hidden ORFs (≥20 aa)",
        "description": (
            "Canonical ATG start codon only, at least 20 amino acids, longest ORF of each stop "
            "codon. Misses MOTS-c, which starts at an alternative codon."
        ),
        "min_aa": 20,
        "max_aa": 1000,
        "use_alternative_starts": False,
        "exclude_inframe_cds_suborfs": True,
        "allow_nested_orfs": False,
        "min_overlap_exclude": 0.90,
    },
}

# The preset a run uses when none is chosen: the one that recovers the curated peptides.
DEFAULT_PRESET = "mdp"


@dataclass
class GeneFeature:
    """A canonical annotated feature in a mitochondrial genome."""

    name: str
    feature_type: str  # "CDS", "rRNA", "tRNA", "D-loop", "misc_feature", etc.
    start: int  # 1-based inclusive start coordinate
    end: int  # 1-based inclusive end coordinate (may be < start if circularly wrapped)
    strand: int  # +1 (forward) or -1 (reverse) strand of the deposited sequence
    product: str = ""
    gene_id: str = ""
    locus_tag: str = ""
    translation: str = ""
    codon_start: int = 1
    transl_table: Optional[int] = None
    segments: List[Tuple[int, int]] = field(default_factory=list)
    qualifiers: Dict[str, str] = field(default_factory=dict)

    @property
    def wraps_origin(self) -> bool:
        if len(self.segments) > 1:
            return any(s > e for s, e in self.segments) or (
                self.segments[0][0] > self.segments[-1][1]
            )
        return self.start > self.end

    def length(self, genome_length: int) -> int:
        if self.segments:
            total = 0
            for s, e in self.segments:
                if s <= e:
                    total += e - s + 1
                else:
                    total += (genome_length - s + 1) + e
            return total
        if self.start <= self.end:
            return self.end - self.start + 1
        return (genome_length - self.start + 1) + self.end

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GenomeRecord:
    """A circular (or linear) mitochondrial genome sequence with canonical features."""

    record_id: str
    name: str
    description: str
    sequence: str
    topology: str = "circular"
    organism: str = ""
    accession: str = ""
    genetic_code: int = 2
    features: List[GeneFeature] = field(default_factory=list)
    source_format: str = "unknown"

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def gc_content(self) -> float:
        if not self.sequence:
            return 0.0
        seq_u = self.sequence.upper()
        gc = seq_u.count("G") + seq_u.count("C")
        return round((gc / len(seq_u)) * 100.0, 2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "record_id": self.record_id,
            "name": self.name,
            "description": self.description,
            "length": self.length,
            "gc_content": self.gc_content,
            "topology": self.topology,
            "organism": self.organism,
            "accession": self.accession,
            "genetic_code": self.genetic_code,
            "source_format": self.source_format,
            "features": [f.to_dict() for f in self.features],
        }


@dataclass
class HostOverlap:
    """Exact overlap relationship between a hidden ORF and a canonical host gene."""

    gene_name: str
    gene_type: str  # CDS, rRNA, tRNA, D-loop, etc.
    gene_product: str
    gene_start: int
    gene_end: int
    gene_strand: int
    overlap_bp: int
    orf_coverage_pct: float  # % of the hidden ORF inside this host gene
    gene_coverage_pct: float  # % of the host gene covered by this ORF
    strand_relation: str  # "sense" (same strand) or "antisense" (opposite strand)
    frame_shift: Optional[int] = None  # 0, +1, +2 relative to host CDS if same-strand CDS
    relative_start_in_gene: Optional[int] = None  # 1-based offset from host 5' start
    relative_end_in_gene: Optional[int] = None
    containment: str = "partial"  # "contained", "partial_5p", "partial_3p", "enclosing"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BlastHit:
    """A single remote NCBI BLAST hit for a hidden ORF."""

    accession: str
    title: str
    organism: str = ""
    evalue: float = 10.0
    bit_score: float = 0.0
    identity_pct: float = 0.0
    positives_pct: float = 0.0
    query_coverage_pct: float = 0.0
    align_len: int = 0
    mismatches: int = 0
    gaps: int = 0
    query_start: int = 0
    query_end: int = 0
    subject_start: int = 0
    subject_end: int = 0
    query_seq: str = ""
    midline: str = ""
    subject_seq: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HiddenORF:
    """A candidate hidden/cryptic ORF discovered in a mitochondrial genome."""

    orf_id: str
    start: int  # 1-based inclusive genomic coordinate (5'-most on forward ref; if wraps, start > end)
    end: int  # 1-based inclusive genomic coordinate (3'-most on forward ref)
    strand: int  # +1 or -1
    frame: int  # +1, +2, +3, -1, -2, -3
    nt_length: int  # includes stop codon if present
    aa_length: int  # amino acid length excluding terminal stop
    start_codon: str
    stop_codon: str
    nt_sequence: str
    aa_sequence: str
    wraps_origin: bool = False
    genetic_code: int = 2

    # Biophysical properties
    gc_content: float = 0.0
    molecular_weight_da: float = 0.0
    isoelectric_point: float = 0.0
    gravy: float = 0.0
    net_charge_ph74: float = 0.0
    hydrophobic_pct: float = 0.0
    aromaticity_pct: float = 0.0

    # Host-gene localization
    genomic_context: str = "intergenic"
    # Possible values:
    #   "contained_in_rrna"
    #   "contained_in_trna"
    #   "contained_in_dloop"
    #   "contained_cds_alt_frame"
    #   "contained_cds_antisense"
    #   "contained_in_other"
    #   "partial_overlap"
    #   "spanning_genes"
    #   "intergenic"
    primary_host_gene: Optional[str] = None
    primary_host_type: Optional[str] = None
    primary_host_strand_relation: Optional[str] = None  # "sense" / "antisense"
    primary_frame_shift: Optional[int] = None  # +1, +2 for same-strand CDS alt-frame
    host_overlaps: List[HostOverlap] = field(default_factory=list)
    nearest_upstream_gene: Optional[str] = None
    upstream_distance_bp: Optional[int] = None
    nearest_downstream_gene: Optional[str] = None
    downstream_distance_bp: Optional[int] = None
    host_summary: str = ""

    # Known MDP signature match & composite priority score
    known_mdp_match: Optional[str] = None
    known_mdp_identity: float = 0.0
    mdp_score: float = 0.0
    # ORFs at least this long expected by chance in a random genome of the same length and composition
    chance_evalue: Optional[float] = None

    # BLAST annotation
    blast_status: str = "not_run"  # "not_run", "hit", "no_hit", "error", "skipped"
    # Cluster whose representative was searched, when the hits were not searched for this ORF itself
    blast_inferred_from: str = ""
    blast_hits: List[BlastHit] = field(default_factory=list)
    annotation_product: str = "hypothetical mitochondrial peptide"
    annotation_note: str = ""

    @property
    def top_blast_hit(self) -> Optional[BlastHit]:
        return self.blast_hits[0] if self.blast_hits else None

    @property
    def strand_symbol(self) -> str:
        return "+" if self.strand == 1 else "-"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "orf_id": self.orf_id,
            "start": self.start,
            "end": self.end,
            "strand": self.strand,
            "strand_symbol": self.strand_symbol,
            "frame": self.frame,
            "nt_length": self.nt_length,
            "aa_length": self.aa_length,
            "start_codon": self.start_codon,
            "stop_codon": self.stop_codon,
            "nt_sequence": self.nt_sequence,
            "aa_sequence": self.aa_sequence,
            "wraps_origin": self.wraps_origin,
            "genetic_code": self.genetic_code,
            "chance_evalue": self.chance_evalue,
            "gc_content": self.gc_content,
            "molecular_weight_da": self.molecular_weight_da,
            "isoelectric_point": self.isoelectric_point,
            "gravy": self.gravy,
            "net_charge_ph74": self.net_charge_ph74,
            "hydrophobic_pct": self.hydrophobic_pct,
            "aromaticity_pct": self.aromaticity_pct,
            "genomic_context": self.genomic_context,
            "primary_host_gene": self.primary_host_gene,
            "primary_host_type": self.primary_host_type,
            "primary_host_strand_relation": self.primary_host_strand_relation,
            "primary_frame_shift": self.primary_frame_shift,
            "host_overlaps": [h.to_dict() for h in self.host_overlaps],
            "nearest_upstream_gene": self.nearest_upstream_gene,
            "upstream_distance_bp": self.upstream_distance_bp,
            "nearest_downstream_gene": self.nearest_downstream_gene,
            "downstream_distance_bp": self.downstream_distance_bp,
            "host_summary": self.host_summary,
            "known_mdp_match": self.known_mdp_match,
            "known_mdp_identity": self.known_mdp_identity,
            "mdp_score": self.mdp_score,
            "blast_status": self.blast_status,
            "blast_inferred_from": self.blast_inferred_from,
            "blast_hits": [b.to_dict() for b in self.blast_hits],
            "annotation_product": self.annotation_product,
            "annotation_note": self.annotation_note,
        }


@dataclass
class BlastConfig:
    """Configuration for remote NCBI QBLAST execution."""

    enabled: bool = False
    program: str = "blastp"  # "blastp" or "blastx"
    database: str = "swissprot"  # "swissprot", "refseq_protein", "nr"
    evalue: float = 10.0  # Higher default is important for short peptides/MDPs
    max_hits: int = 5
    max_queries: int = 25  # Safety cap for remote NCBI batching
    batch_size: int = 15
    entrez_query: str = ""  # Optional NCBI filter, e.g. "txid7742[ORGN]"
    word_size: Optional[int] = None  # Auto-set to 2 for short peptides (<30 aa)
    matrix: str = "PAM30"  # Auto-adjusted to BLOSUM62 for longer ORFs if None/auto
    auto_short_params: bool = True
    poll_interval_sec: float = 60.0  # NCBI: poll a RID at most once a minute
    timeout_sec: float = 900.0
    cache_dir: Optional[str] = None
    # Contact address NCBI asks automated clients to send; set NCBI_EMAIL in the deployment's .env
    email: str = field(default_factory=lambda: os.environ.get("NCBI_EMAIL", ""))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Server paths and the operator's contact address do not belong in exported results
        d.pop("cache_dir", None)
        d.pop("email", None)
        return d


@dataclass
class AnalysisConfig:
    """Configuration for a complete SMAUG analysis run."""

    preset: str = DEFAULT_PRESET  # "mdp", "standard", "strict", "custom"
    genetic_code: int = 2  # NCBI Table 2 (Vertebrate Mitochondrial) by default
    min_aa: int = 10
    max_aa: int = 150
    use_alternative_starts: bool = True
    custom_start_codons: Optional[List[str]] = None
    exclude_inframe_cds_suborfs: bool = True
    allow_nested_orfs: bool = True
    min_overlap_exclude: float = 0.90  # Exclude ORFs >=90% identical to canonical CDS same-frame
    strands: Tuple[int, ...] = (1, -1)
    circular: bool = True
    blast: BlastConfig = field(default_factory=BlastConfig)

    def __post_init__(self) -> None:
        if self.min_aa < 1:
            raise ValueError("Minimum ORF length must be at least 1 aa.")
        if self.min_aa > self.max_aa:
            raise ValueError(f"Minimum ORF length ({self.min_aa} aa) exceeds the maximum ({self.max_aa} aa).")

    @classmethod
    def from_preset(
        cls,
        preset: str = DEFAULT_PRESET,
        genetic_code: int = 2,
        **overrides: Any,
    ) -> "AnalysisConfig":
        if preset not in PRESETS and preset != "custom":
            raise ValueError(f"Unknown preset '{preset}'. Valid: {list(PRESETS.keys()) + ['custom']}")
        base = dict(PRESETS.get(preset, PRESETS[DEFAULT_PRESET]))
        kwargs: Dict[str, Any] = {
            "preset": preset,
            "genetic_code": genetic_code,
            "min_aa": base["min_aa"],
            "max_aa": base["max_aa"],
            "use_alternative_starts": base["use_alternative_starts"],
            "exclude_inframe_cds_suborfs": base["exclude_inframe_cds_suborfs"],
            "allow_nested_orfs": base["allow_nested_orfs"],
            "min_overlap_exclude": base["min_overlap_exclude"],
        }
        kwargs.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["blast"] = self.blast.to_dict()
        return d


@dataclass
class AnalysisResult:
    """Complete structured output of a SMAUG analysis."""

    genome: GenomeRecord
    config: AnalysisConfig
    orfs: List[HiddenORF] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": "SMAUG - Simple Mitochondrial ORF Finder",
            "version": "1.0.0",
            "generated_at": self.generated_at,
            "genome": self.genome.to_dict(),
            "config": self.config.to_dict(),
            "summary": self.summary,
            "warnings": self.warnings,
            "orfs": [o.to_dict() for o in self.orfs],
        }


@dataclass
class ComparativeClusterMember:
    """Best representative ORF from a single sample belonging to a conserved ORF cluster."""

    sample_id: str
    sample_label: str
    orf_id: str
    start: int
    end: int
    rel_pos_pct: float
    strand: int
    frame: int
    aa_length: int
    start_codon: str
    stop_codon: str
    aa_sequence: str
    mdp_score: float
    identity_to_rep: float
    host_gene: str
    genomic_context: str
    known_mdp_match: Optional[str] = None
    blast_hit_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConservedORFCluster:
    """A cluster of homologous/syntenic hidden ORFs across one or more mitochondrial samples."""

    cluster_id: str
    conservation_tier: str  # "core" (100% samples), "shared" (>=2 samples), "unique" (1 sample)
    sample_count: int
    total_samples: int
    conservation_pct: float
    canonical_host_gene: str
    host_gene_type: str
    genomic_context: str
    strand_relation: str
    primary_frame_shift: Optional[int]
    representative_aa: str
    representative_sample_id: str
    mean_aa_length: float
    min_aa_length: int
    max_aa_length: int
    mean_mdp_score: float
    mean_identity_pct: float
    mean_gravy: float
    mean_pi: float
    known_mdp_match: Optional[str] = None
    members: Dict[str, ComparativeClusterMember] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "conservation_tier": self.conservation_tier,
            "sample_count": self.sample_count,
            "total_samples": self.total_samples,
            "conservation_pct": self.conservation_pct,
            "canonical_host_gene": self.canonical_host_gene,
            "host_gene_type": self.host_gene_type,
            "genomic_context": self.genomic_context,
            "strand_relation": self.strand_relation,
            "primary_frame_shift": self.primary_frame_shift,
            "representative_aa": self.representative_aa,
            "representative_sample_id": self.representative_sample_id,
            "mean_aa_length": self.mean_aa_length,
            "min_aa_length": self.min_aa_length,
            "max_aa_length": self.max_aa_length,
            "mean_mdp_score": self.mean_mdp_score,
            "mean_identity_pct": self.mean_identity_pct,
            "mean_gravy": self.mean_gravy,
            "mean_pi": self.mean_pi,
            "known_mdp_match": self.known_mdp_match,
            "members": {sid: m.to_dict() for sid, m in self.members.items()},
        }


@dataclass
class SampleComparativeMetrics:
    """Summary metrics for a single sample within a comparative multi-genome SMAUG run."""

    sample_id: str
    display_label: str
    accession: str
    organism: str
    genome_length: int
    gc_content: float
    genetic_code: int
    canonical_features: int
    total_orfs: int
    # ORFs that share a stop codon are the same locus read from different starts: counted once here
    distinct_orf_loci: int
    orf_density_per_kb: float
    inside_gene_orfs: int
    intergenic_orfs: int
    forward_orfs: int
    reverse_orfs: int
    known_mdp_matches: int
    blast_hits: int
    mean_aa_length: float
    median_aa_length: float
    max_aa_length: int
    mean_mdp_score: float
    mean_gravy: float
    mean_pi: float
    core_clusters: int
    shared_clusters: int
    unique_clusters: int
    context_counts: Dict[str, int] = field(default_factory=dict)
    host_gene_counts: Dict[str, int] = field(default_factory=dict)
    host_gene_density: Dict[str, float] = field(default_factory=dict)
    # Canonical host genes annotated in this sample, with their length in bp. A gene missing here
    # was not annotated: it has no data, which is not the same as having no hidden ORF.
    host_gene_lengths: Dict[str, int] = field(default_factory=dict)
    start_codon_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ComparativeAnalysisResult:
    """Complete structured output of a multi-sample comparative SMAUG analysis."""

    samples: Dict[str, AnalysisResult]
    sample_order: List[str]
    sample_labels: Dict[str, str]
    sample_metrics: List[SampleComparativeMetrics]
    clusters: List[ConservedORFCluster]
    orf_to_cluster: Dict[Tuple[str, str], str]
    host_gene_order: List[str]
    host_gene_matrix: Dict[str, Dict[str, int]]  # sample_id -> {canonical_host_gene: count}
    host_gene_density_matrix: Dict[str, Dict[str, float]]  # sample_id -> {canonical_host_gene: orfs/kb}
    host_gene_top_score_matrix: Dict[str, Dict[str, float]]  # sample_id -> {canonical_host_gene: max_mdp_score}
    jaccard_matrix: Dict[str, Dict[str, float]]  # sample_id -> {sample_id: jaccard 0..1}
    shared_cluster_matrix: Dict[str, Dict[str, int]]  # sample_id -> {sample_id: shared cluster count}
    identity_threshold: float
    config: AnalysisConfig
    summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    generated_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": "SMAUG - Comparative Multi-Sample Mitochondrial ORF Finder",
            "version": "1.0.0",
            "generated_at": self.generated_at,
            "identity_threshold": self.identity_threshold,
            "config": self.config.to_dict(),
            "summary": self.summary,
            "warnings": self.warnings,
            "sample_order": self.sample_order,
            "sample_labels": self.sample_labels,
            "sample_metrics": [m.to_dict() for m in self.sample_metrics],
            "host_gene_order": self.host_gene_order,
            "host_gene_matrix": self.host_gene_matrix,
            "host_gene_density_matrix": self.host_gene_density_matrix,
            "host_gene_top_score_matrix": self.host_gene_top_score_matrix,
            "jaccard_matrix": self.jaccard_matrix,
            "shared_cluster_matrix": self.shared_cluster_matrix,
            "clusters": [c.to_dict() for c in self.clusters],
        }
