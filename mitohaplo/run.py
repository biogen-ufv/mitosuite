"""Analysis + network in one call: cached by the page, or run on the background worker (common.bg)."""
from __future__ import annotations

from .analysis import analyze_mitochondrial_sequences
from .network import build_haplotype_network


def analyse_and_build(aligned_map: dict, pops: dict, aln_label: str, start: int, end: int, gap_policy: str,
                      max_missing: float, term: bool, warns: list, net: dict, key: str = "",
                      loaded: list | None = None, progress=None) -> dict:
    """net: build_haplotype_network keyword arguments (method, epsilon, tcs_probability, ...).
    `key` (the page's cache key) and `loaded` (the sequences read) travel with the result: the page finds the
    result again when it has the same inputs, and shows it without them (a job opened from My Jobs)."""
    step = progress or (lambda p, t: None)
    step(0.05, "Haplotypes and statistics…")
    analysis = analyze_mitochondrial_sequences(
        aligned_sequences=aligned_map, sample_to_population=pops, alignment_method_used=aln_label,
        start_pos=start, end_pos=end, gap_policy=gap_policy, max_missing_fraction=max_missing,
        ignore_terminal_gaps=term, initial_warnings=list(warns))
    step(0.3, f"{net.get('method', '')} network…")
    network = build_haplotype_network(analysis, **net)
    from rq import get_current_job
    job = get_current_job()
    return {"key": key, "analysis": analysis, "network": network, "loaded": loaded or [],
            "job": job.id if job else ""}
