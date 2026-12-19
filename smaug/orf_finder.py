"""Circular-aware 6-frame mitochondrial hidden ORF finder and biophysical analyzer."""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from .genetic_codes import get_genetic_code, reverse_complement
from .models import AnalysisConfig, GeneFeature, GenomeRecord, HiddenORF

# Average monoisotopic/residue amino acid molecular weights (Da)
_AA_WEIGHTS: Dict[str, float] = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "E": 147.13, "Q": 146.15, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
_WATER_MW = 18.015

# Kyte-Doolittle hydropathy scale
_KYTE_DOOLITTLE: Dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# pKa values for theoretical pI and net charge estimation (EMBOSS / Lehninger consensus)
_PKA_POS = {"K": 10.5, "R": 12.5, "H": 6.0}
_PKA_NEG = {"D": 3.9, "E": 4.1, "C": 8.3, "Y": 10.1}
_PKA_NTERM = 8.6
_PKA_CTERM = 3.6

_HYDROPHOBIC = set("AILMFWV")
_AROMATIC = set("FWY")

# Curated benchmark library of well-characterized Mitochondrial-Derived Peptides (MDPs)
# Used for fast offline motif/homology screening even when BLAST is disabled. Every sequence is encoded in the
# human reference (tests/test_batch5.py). Gau (COX1 antisense) is not here: the human protein was deduced from a
# nuclear copy of COX1 (Faure et al. 2011), the mitochondrial one has stop codons.
KNOWN_MDPS: Dict[str, str] = {
    "Humanin (24aa, MT-RNR2)": "MAPRGFSCLLLLTSEIDLPVKRRA",
    "Humanin-cyto (21aa, MT-RNR2)": "MAPRGFSCLLLLTSEIDLPVK",
    "MOTS-c (16aa, MT-RNR1)": "MRWQEMGYIFYPRKLR",
    "SHLP1 (24aa, MT-RNR2)": "MCHWAGGASNTGDARGDVFGKQAG",
    "SHLP2 (26aa, MT-RNR2)": "MGVKFFTLSTRFFPSVQRAVPLWTNS",
    "SHLP3 (38aa, MT-RNR2)": "MLGYNFSSFPCGTISIAPGFNFYRLYFIWVNGLAKVVW",
    "SHLP4 (26aa, MT-RNR2)": "MLEVMFLVNRRGKICRVPFTFFNLSL",
    "SHLP5 (24aa, MT-RNR2)": "MYCSEVGFCSEVAPTEIFNAGLVV",
    "SHLP6 (20aa, MT-RNR2)": "MLDQDIPMVQPLLKVRLFND",
    "SHMOOSE (58aa, MT-TS2/ND5)": "MPPCLTTWLSQLLKDNSYPLVLGPKNFGATPNKSNNHAHYYNHPNPDFPNSPHPYHPR",
}


def compute_biophysical_properties(aa_seq: str, nt_seq: str) -> Dict[str, float]:
    """Compute biophysical descriptors for a peptide sequence."""
    seq = aa_seq.upper()
    n = len(seq)
    if n == 0:
        return {
            "gc_content": 0.0,
            "molecular_weight_da": 0.0,
            "isoelectric_point": 7.0,
            "gravy": 0.0,
            "net_charge_ph74": 0.0,
            "hydrophobic_pct": 0.0,
            "aromaticity_pct": 0.0,
        }

    nt_u = nt_seq.upper()
    gc = ((nt_u.count("G") + nt_u.count("C")) / len(nt_u) * 100.0) if nt_u else 0.0

    mw = sum(_AA_WEIGHTS.get(aa, 110.0) for aa in seq) - (n - 1) * _WATER_MW
    gravy = sum(_KYTE_DOOLITTLE.get(aa, 0.0) for aa in seq) / n
    hydrophobic_pct = (sum(1 for aa in seq if aa in _HYDROPHOBIC) / n) * 100.0
    aromaticity_pct = (sum(1 for aa in seq if aa in _AROMATIC) / n) * 100.0

    def net_charge(ph: float) -> float:
        pos = 1.0 / (1.0 + 10.0 ** (ph - _PKA_NTERM))
        neg = 1.0 / (1.0 + 10.0 ** (_PKA_CTERM - ph))
        for aa, pka in _PKA_POS.items():
            cnt = seq.count(aa)
            if cnt:
                pos += cnt / (1.0 + 10.0 ** (ph - pka))
        for aa, pka in _PKA_NEG.items():
            cnt = seq.count(aa)
            if cnt:
                neg += cnt / (1.0 + 10.0 ** (pka - ph))
        return pos - neg

    # Bisection for pI in [0.0, 14.0]
    lo, hi = 0.0, 14.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if net_charge(mid) > 0:
            lo = mid
        else:
            hi = mid
    pi = 0.5 * (lo + hi)
    charge74 = net_charge(7.4)

    return {
        "gc_content": round(gc, 2),
        "molecular_weight_da": round(mw, 1),
        "isoelectric_point": round(pi, 2),
        "gravy": round(gravy, 3),
        "net_charge_ph74": round(charge74, 2),
        "hydrophobic_pct": round(hydrophobic_pct, 1),
        "aromaticity_pct": round(aromaticity_pct, 1),
    }


def _best_ungapped_identity(seq_a: str, seq_b: str) -> float:
    """Fast ungapped sliding-window sequence identity percentage between two peptides."""
    if not seq_a or not seq_b:
        return 0.0
    short, long_s = (seq_a, seq_b) if len(seq_a) <= len(seq_b) else (seq_b, seq_a)
    if len(short) < 8:
        return 0.0
    if len(short) / len(long_s) < 0.65:
        return 0.0
    best = 0
    span = len(long_s) - len(short) + 1
    for offset in range(span):
        matches = sum(1 for a, b in zip(short, long_s[offset : offset + len(short)]) if a == b)
        if matches > best:
            best = matches
    return round((best / len(long_s)) * 100.0, 1)


def screen_known_mdps(aa_seq: str) -> Tuple[Optional[str], float]:
    """Check whether an amino-acid sequence closely resembles a known curated MDP."""
    best_name: Optional[str] = None
    best_id = 0.0
    seq_u = aa_seq.upper()
    for mdp_name, ref_seq in KNOWN_MDPS.items():
        if seq_u == ref_seq:
            return mdp_name, 100.0
        ident = _best_ungapped_identity(seq_u, ref_seq)
        if ident >= 70.0 and ident > best_id:
            best_id = ident
            best_name = mdp_name
    return best_name, best_id


def _expand_positions(start: int, end: int, genome_len: int) -> Set[int]:
    """Return 1-based genomic coordinate set for an interval (supports circular wrap)."""
    if start <= end:
        return set(range(start, end + 1))
    return set(range(start, genome_len + 1)) | set(range(1, end + 1))


def _feature_positions(feat: GeneFeature, genome_len: int) -> Set[int]:
    if feat.segments:
        pos: Set[int] = set()
        for s, e in feat.segments:
            pos |= _expand_positions(s, e, genome_len)
        return pos
    return _expand_positions(feat.start, feat.end, genome_len)


def host_relative_coords(
    start: int,
    end: int,
    strand: int,
    feat: GeneFeature,
    genome_len: int,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """Where an interval sits inside a host feature, counted in the host's own bases.

    Returns (first, last, anchor): 1-based positions from the 5' end of the host of the first and
    last base of the interval that are inside it, and the genomic coordinate of that first base.
    Introns are not counted, and a feature or interval that crosses the origin is followed around
    it. (None, None, None) when they do not overlap.
    """
    span = (end - start) % genome_len + 1
    segments = list(feat.segments) or [(feat.start, feat.end)]
    if strand != 1:
        segments.reverse()

    lo: Optional[int] = None
    hi: Optional[int] = None
    anchor: Optional[int] = None
    before = 0  # host bases in the segments already read
    for s, e in segments:
        seg_len = (e - s) % genome_len + 1
        # Offset of the interval's first base (in the host's direction) from the segment's first base
        offset = (start - s) % genome_len if strand == 1 else (e - end) % genome_len
        if offset >= seg_len:
            offset -= genome_len  # the interval begins before this segment
        first, last = max(0, offset), min(seg_len, offset + span) - 1
        if first <= last:
            if lo is None:
                lo = before + first + 1
                anchor = ((s - 1 + first) % genome_len + 1) if strand == 1 else ((e - 1 - first) % genome_len + 1)
            hi = before + last + 1
        before += seg_len
    return lo, hi, anchor


def frame_shift_in_host(
    start: int,
    end: int,
    strand: int,
    feat: GeneFeature,
    genome_len: int,
) -> Optional[int]:
    """Reading-frame shift (0, 1, 2) of an interval against a host CDS read on the same strand.

    Both frames are counted in the host's own bases, so a gene spliced or crossing the origin is
    read correctly even when the genome length is not a multiple of 3.
    """
    if feat.strand != strand:
        return None
    first, _last, anchor = host_relative_coords(start, end, strand, feat, genome_len)
    if first is None or anchor is None:
        return None
    # Bases from the interval's own 5' end to the first base it shares with the host
    into_orf = (anchor - start) % genome_len if strand == 1 else (end - anchor) % genome_len
    host_phase = (first - 1 - max(0, feat.codon_start - 1)) % 3
    # Same convention as a +1/+2 alternative frame: how far into the host's codon the ORF begins
    return (host_phase - into_orf) % 3


def _is_canonical_cds_or_suborf(
    start: int,
    end: int,
    strand: int,
    nt_len: int,
    cds_features: List[Tuple[GeneFeature, Set[int]]],
    genome_len: int,
    exclude_inframe_suborfs: bool,
    min_overlap_exclude: float,
) -> bool:
    """Determine if a candidate ORF is simply a canonical CDS (or in-frame truncated sub-ORF)."""
    orf_pos = _expand_positions(start, end, genome_len)

    for cds, cds_pos in cds_features:
        if cds.strand != strand:
            continue
        in_frame = frame_shift_in_host(start, end, strand, cds, genome_len) == 0
        # Fast bounding check before full intersection if non-wrapping
        overlap = len(orf_pos & cds_pos)
        if overlap == 0:
            continue
        # Exact match or nearly identical to canonical CDS
        orf_cov = overlap / max(1, len(orf_pos))
        cds_cov = overlap / max(1, len(cds_pos))
        if orf_cov >= min_overlap_exclude and cds_cov >= min_overlap_exclude:
            return True

        # In-frame internal sub-ORF of canonical CDS (same strand & same reading frame)
        if exclude_inframe_suborfs and in_frame and orf_cov >= min_overlap_exclude:
            return True

        # Also handle canonical mitochondrial CDS with incomplete T/TA stop codon:
        # candidate ORF shares same start & frame and extends 1-20 bp past annotated 3' end
        if (
            in_frame
            and cds_cov >= min_overlap_exclude
            and abs(len(orf_pos) - len(cds_pos)) <= 30
        ):
            return True
    return False


def _scan_strand_orfs(
    seq: str,
    strand: int,
    genome_len: int,
    start_codons: Set[str],
    stop_codons: Set[str],
    min_aa: int,
    max_aa: int,
    allow_nested: bool,
    circular: bool,
) -> List[Tuple[int, int, int, int, str, str, str, bool]]:
    """Scan a single strand (forward or reverse-complement) in all 3 reading frames.

    Returns list of tuples:
      (genomic_start, genomic_end, strand, frame_label, start_codon, stop_codon, nt_seq, wraps_origin)
    """
    # Extend sequence for circular wrap-around
    max_nt = (max_aa + 1) * 3
    ext_len = min(genome_len, max_nt) if circular else 0
    work_seq = (seq + seq[:ext_len]) if ext_len > 0 else seq
    work_len = len(work_seq)

    found: List[Tuple[int, int, int, int, str, str, str, bool]] = []
    seen_coords: Set[Tuple[int, int, int]] = set()

    for frame_idx in range(3):
        # Collect all codon positions in this frame
        pending_starts: List[int] = []  # 0-based indices in work_seq

        pos = frame_idx
        while pos + 3 <= work_len:
            codon = work_seq[pos : pos + 3]

            # Only record starts whose 5' beginning falls within [0, genome_len)
            if pos < genome_len and codon in start_codons:
                if allow_nested or not pending_starts:
                    pending_starts.append(pos)

            if codon in stop_codons:
                if pending_starts:
                    stop_end = pos + 3  # exclusive end in work_seq
                    starts_to_emit = pending_starts if allow_nested else [pending_starts[0]]
                    for s_pos in starts_to_emit:
                        nt_len = stop_end - s_pos
                        aa_len = (nt_len // 3) - 1
                        if min_aa <= aa_len <= max_aa:
                            nt_seq = work_seq[s_pos:stop_end]
                            wraps = stop_end > genome_len
                            if strand == 1:
                                g_start = s_pos + 1
                                g_end = ((stop_end - 1) % genome_len) + 1
                                frame_label = (s_pos % 3) + 1
                            else:
                                # work_seq is reverse_complement(genome_seq) + wrap
                                # index i in revcomp corresponds to forward 1-based position (genome_len - (i % genome_len))
                                fwd_5p = genome_len - (s_pos % genome_len)
                                fwd_3p = genome_len - ((stop_end - 1) % genome_len)
                                # Convention: on reverse strand, genomic interval is [fwd_3p, fwd_5p]
                                # If it wraps across origin (fwd_3p > fwd_5p), start > end
                                g_start = fwd_3p
                                g_end = fwd_5p
                                frame_label = -((s_pos % 3) + 1)

                            key = (g_start, g_end, strand)
                            if key not in seen_coords:
                                seen_coords.add(key)
                                found.append(
                                    (
                                        g_start,
                                        g_end,
                                        strand,
                                        frame_label,
                                        work_seq[s_pos : s_pos + 3],
                                        codon,
                                        nt_seq,
                                        wraps,
                                    )
                                )
                    pending_starts = []
            pos += 3

    return found


def _scan_known_mdps(seqs: Dict[int, str], genome_len: int, config: AnalysisConfig, circular: bool) -> List[tuple]:
    """ORFs of the standard code (ATG start) that match a known peptide. Humanin, MOTS-c and most SHLPs are
    read by cytosolic ribosomes: in the vertebrate mitochondrial code AGR is a stop and ATA is Met, so a scan
    with that code misses or changes them. Best start of each stop codon only."""
    code = get_genetic_code(1)
    best: Dict[Tuple[int, int], Tuple[float, tuple]] = {}
    for strand, seq in seqs.items():
        for cand in _scan_strand_orfs(seq=seq, strand=strand, genome_len=genome_len, start_codons={"ATG"},
                                      stop_codons=code.stop_codons(), min_aa=config.min_aa, max_aa=config.max_aa,
                                      allow_nested=True, circular=circular):
            name, ident = screen_known_mdps(code.translate(cand[6][:-3], to_stop=False, cds_start_met=True))
            key = (strand, cand[1] if strand == 1 else cand[0])
            if name and (key not in best or ident > best[key][0]):
                best[key] = (ident, cand)
    return [cand for _, cand in best.values()]


def find_hidden_orfs(genome: GenomeRecord, config: AnalysisConfig) -> List[HiddenORF]:
    """Discover hidden mitochondrial ORFs across up to 6 reading frames."""
    gcode = get_genetic_code(config.genetic_code)
    if config.custom_start_codons:
        start_codons = {c.upper().replace("U", "T") for c in config.custom_start_codons if len(c) == 3}
    else:
        start_codons = gcode.start_codons(include_alternative=config.use_alternative_starts)
    stop_codons = gcode.stop_codons()

    seq = genome.sequence.upper()
    genome_len = len(seq)
    is_circular = config.circular and genome.topology != "linear"

    # Precompute canonical CDS positions for filtering
    cds_info: List[Tuple[GeneFeature, Set[int]]] = []
    for feat in genome.features:
        if feat.feature_type == "CDS":
            cds_info.append((feat, _feature_positions(feat, genome_len)))

    raw_candidates: List[Tuple[int, int, int, int, str, str, str, bool]] = []
    if 1 in config.strands:
        raw_candidates.extend(
            _scan_strand_orfs(
                seq=seq,
                strand=1,
                genome_len=genome_len,
                start_codons=start_codons,
                stop_codons=stop_codons,
                min_aa=config.min_aa,
                max_aa=config.max_aa,
                allow_nested=config.allow_nested_orfs,
                circular=is_circular,
            )
        )
    if -1 in config.strands:
        rc_seq = reverse_complement(seq)
        raw_candidates.extend(
            _scan_strand_orfs(
                seq=rc_seq,
                strand=-1,
                genome_len=genome_len,
                start_codons=start_codons,
                stop_codons=stop_codons,
                min_aa=config.min_aa,
                max_aa=config.max_aa,
                allow_nested=config.allow_nested_orfs,
                circular=is_circular,
            )
        )

    candidates = [(c, config.genetic_code) for c in raw_candidates]
    if config.genetic_code != 1 and not config.custom_start_codons:
        seqs = {s: seq if s == 1 else reverse_complement(seq) for s in config.strands}
        same = {(c[0], c[1], c[2]) for c in raw_candidates
                if gcode.translate(c[6][:-3], to_stop=False, cds_start_met=True)
                == get_genetic_code(1).translate(c[6][:-3], to_stop=False, cds_start_met=True)}
        candidates += [(c, 1) for c in _scan_known_mdps(seqs, genome_len, config, is_circular)
                       if (c[0], c[1], c[2]) not in same]

    # Filter out canonical CDS and in-frame CDS sub-ORFs
    orfs: List[HiddenORF] = []
    # Sort deterministically by genomic start, then strand, then longer first
    candidates.sort(key=lambda x: (x[0][0], -x[0][2], -len(x[0][6]), x[1]))

    for (g_start, g_end, strand, frame_label, start_codon, stop_codon, nt_seq, wraps), code_id in candidates:
        if _is_canonical_cds_or_suborf(
            start=g_start,
            end=g_end,
            strand=strand,
            nt_len=len(nt_seq),
            cds_features=cds_info,
            genome_len=genome_len,
            exclude_inframe_suborfs=config.exclude_inframe_cds_suborfs,
            min_overlap_exclude=config.min_overlap_exclude,
        ):
            continue

        aa_seq = get_genetic_code(code_id).translate(nt_seq[:-3], to_stop=False, cds_start_met=True)
        # Skip ORFs containing internal stops or excessive ambiguous residues
        if "*" in aa_seq or aa_seq.count("X") > max(1, len(aa_seq) // 5):
            continue

        biophys = compute_biophysical_properties(aa_seq, nt_seq)
        mdp_name, mdp_ident = screen_known_mdps(aa_seq)

        orf = HiddenORF(
            orf_id="",  # assigned after sorting/scoring
            start=g_start,
            end=g_end,
            strand=strand,
            frame=frame_label,
            nt_length=len(nt_seq),
            aa_length=len(aa_seq),
            start_codon=start_codon,
            stop_codon=stop_codon,
            nt_sequence=nt_seq,
            aa_sequence=aa_seq,
            wraps_origin=wraps,
            genetic_code=code_id,
            gc_content=biophys["gc_content"],
            molecular_weight_da=biophys["molecular_weight_da"],
            isoelectric_point=biophys["isoelectric_point"],
            gravy=biophys["gravy"],
            net_charge_ph74=biophys["net_charge_ph74"],
            hydrophobic_pct=biophys["hydrophobic_pct"],
            aromaticity_pct=biophys["aromaticity_pct"],
            known_mdp_match=mdp_name,
            known_mdp_identity=mdp_ident,
        )
        orfs.append(orf)

    # Assign clean sequential IDs ordered by genomic coordinate
    orfs.sort(key=lambda o: (o.start, -o.strand, -o.aa_length))
    width = max(3, len(str(len(orfs))))
    for idx, orf in enumerate(orfs, start=1):
        orf.orf_id = f"SMAUG_ORF_{idx:0{width}d}"

    return orfs


def score_orf_priority(orf: HiddenORF) -> float:
    """Compute a 0–100 heuristic priority score highlighting biologically promising hidden ORFs."""
    score = 0.0
    # 1. Known MDP benchmark hit (highest signal)
    if orf.known_mdp_match:
        score += 45.0 * (orf.known_mdp_identity / 100.0)

    # 2. Canonical ATG start codon bonus (vs alternative starts)
    score += 15.0 if orf.start_codon == "ATG" else 8.0

    # 3. Length sweet-spot for MDPs / cryptic ORFs (15-80 aa)
    if 15 <= orf.aa_length <= 80:
        score += 18.0
    elif orf.aa_length > 80:
        score += 15.0
    else:
        score += max(4.0, (orf.aa_length / 15.0) * 14.0)

    # 4. Genomic context weighting (rRNA & CDS alt-frame/antisense are classic MDP/hidden-ORF loci)
    ctx_bonus = {
        "contained_in_rrna": 15.0,
        "contained_cds_alt_frame": 12.0,
        "contained_cds_antisense": 12.0,
        "contained_in_dloop": 10.0,
        "spanning_genes": 9.0,
        "partial_overlap": 8.0,
        "contained_in_trna": 6.0,
        "intergenic": 6.0,
        "contained_in_other": 6.0,
    }
    score += ctx_bonus.get(orf.genomic_context, 5.0)

    # 5. BLAST homology evidence (if available)
    if orf.blast_hits:
        top = orf.blast_hits[0]
        if top.evalue <= 1e-5:
            score += 25.0
        elif top.evalue <= 1e-2:
            score += 18.0
        elif top.evalue <= 1.0:
            score += 10.0
        else:
            score += 5.0

    return round(min(100.0, score), 1)
