"""How many hidden ORFs chance alone gives.

An open reading frame of 10-30 codons is common in any sequence: with the base composition of a
mitogenome, a random sequence holds hundreds to thousands of them. The length of an ORF is therefore
no evidence that it is translated, and the number of ORFs found in a genome means little without
the number expected by chance. Two yardsticks are given:

* ``chance_baseline``: the same scan on shuffled copies of the genome (same length, base composition
  and annotation), i.e. the number of ORFs a sequence without any coding signal would give;
* ``orf_evalue``: for each ORF, the number of ORFs at least that long expected by chance in a random
  genome of the same length and composition (both strands), like a BLAST E-value. Values well below
  1 mark ORFs longer than chance usually allows; most short ORFs have E >> 1.

Evidence of translation (ribosome profiling, mass spectrometry, conservation of the peptide beyond
that of the host gene) is still needed for any candidate.
"""
from __future__ import annotations

import copy
import math
import random
import statistics
from typing import Dict, Iterable, List, Set

from .genetic_codes import get_genetic_code, reverse_complement
from .models import AnalysisConfig, GenomeRecord, HiddenORF

BASELINE_REPLICATES = 3


def _base_freqs(seq: str) -> Dict[str, float]:
    s = seq.upper()
    n = sum(s.count(b) for b in "ACGT")
    return {b: (s.count(b) / n if n else 0.25) for b in "ACGT"}


def _codon_prob(codons: Iterable[str], f: Dict[str, float]) -> float:
    return sum(f.get(c[0], 0) * f.get(c[1], 0) * f.get(c[2], 0) for c in codons)


def _start_codons(config: AnalysisConfig) -> Set[str]:
    if config.custom_start_codons:
        return {c.upper().replace("U", "T") for c in config.custom_start_codons if len(c) == 3}
    return get_genetic_code(config.genetic_code).start_codons(include_alternative=config.use_alternative_starts)


def orf_evalue(aa_length: int, genome_seq: str, config: AnalysisConfig) -> float:
    """Expected number of ORFs of >= aa_length codons in a random sequence with the genome's length
    and base composition, over the strands scanned (independent bases; a start codon followed by
    aa_length - 1 sense codons)."""
    gc = get_genetic_code(config.genetic_code)
    starts, stops = _start_codons(config), gc.stop_codons()
    L = len(genome_seq)
    total = 0.0
    for strand in config.strands:
        f = _base_freqs(genome_seq if strand == 1 else reverse_complement(genome_seq))
        p_start, p_stop = _codon_prob(starts, f), _codon_prob(stops, f)
        total += L * p_start * (1.0 - p_stop) ** max(aa_length - 1, 0)
    return total


def annotate_evalues(genome: GenomeRecord, orfs: List[HiddenORF], config: AnalysisConfig) -> None:
    for o in orfs:
        o.chance_evalue = float(f"{orf_evalue(o.aa_length, genome.sequence, config):.3g}")


def chance_baseline(genome: GenomeRecord, config: AnalysisConfig, replicates: int = BASELINE_REPLICATES,
                    seed: int = 1) -> Dict[str, object]:
    """ORFs found by the same scan in shuffled copies of the genome (bases shuffled, annotation kept)."""
    from .context import annotate_host_context
    from .orf_finder import find_hidden_orfs

    counts: List[int] = []
    long_counts: List[int] = []
    for r in range(max(1, replicates)):
        bases = list(genome.sequence.upper())
        random.Random(seed + r).shuffle(bases)
        g = copy.copy(genome)
        g.sequence = "".join(bases)
        orfs = find_hidden_orfs(g, config)
        annotate_host_context(g, orfs)
        counts.append(len(orfs))
        long_counts.append(sum(1 for o in orfs if o.aa_length >= 30))
    mean = statistics.mean(counts)
    return {
        "replicates": len(counts),
        "shuffled_counts": counts,
        "expected_orfs": round(mean, 1),
        "expected_orfs_sd": round(statistics.stdev(counts), 1) if len(counts) > 1 else 0.0,
        "expected_orfs_30aa": round(statistics.mean(long_counts), 1),
    }


def chance_note(observed: int, observed_30: int, base: Dict[str, object]) -> str:
    exp = base["expected_orfs"]
    ratio = observed / exp if exp else math.nan
    return (
        f"Chance baseline: {observed} ORFs found; shuffled copies of this genome (same length, base "
        f"composition and annotation; {base['replicates']} replicates) give {exp} ± {base['expected_orfs_sd']} "
        f"({observed_30} vs {base['expected_orfs_30aa']} of ≥30 aa; observed/expected = {ratio:.2f}). "
        "ORF length alone is not evidence of translation: treat the ORFs as candidates, look at the "
        "per-ORF chance E-value (E well below 1 = longer than chance usually allows) and seek "
        "independent evidence (ribosome profiling, proteomics, conservation of the peptide beyond that "
        "of the host gene)."
    )
