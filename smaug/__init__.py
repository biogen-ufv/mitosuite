"""SMAUG — Simple Mitochondrial ORF Finder.

Zero-dependency core package for discovering hidden/cryptic open reading frames
(ORFs) and mitochondrial-derived peptides (MDPs) in circular mitochondrial
genomes, identifying exact host-gene localization, annotating via remote NCBI
BLAST, and generating publication-grade SVG/PNG maps and interactive HTML reports.
"""

from .comparative import run_comparative_analysis
from .models import (
    AnalysisConfig,
    AnalysisResult,
    BlastConfig,
    BlastHit,
    ComparativeAnalysisResult,
    ComparativeClusterMember,
    ConservedORFCluster,
    GeneFeature,
    GenomeRecord,
    HiddenORF,
    HostOverlap,
    PRESETS,
    SampleComparativeMetrics,
)
from .pipeline import run_analysis

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AnalysisConfig",
    "AnalysisResult",
    "BlastConfig",
    "BlastHit",
    "ComparativeAnalysisResult",
    "ComparativeClusterMember",
    "ConservedORFCluster",
    "GeneFeature",
    "GenomeRecord",
    "HiddenORF",
    "HostOverlap",
    "PRESETS",
    "SampleComparativeMetrics",
    "run_analysis",
    "run_comparative_analysis",
]
