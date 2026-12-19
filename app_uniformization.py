import io
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import streamlit as st
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import CompoundLocation, FeatureLocation, SeqFeature
from Bio.SeqRecord import SeqRecord

from common.genes import (apply_trna_identity, infer_leu_ser_anticodons, record_genetic_code,
                          trna_identity_check)

# -----------------------------------------------------------------------------
# Constants & Reference Tables
# -----------------------------------------------------------------------------
STANDARD_NAMES: Set[str] = {
    # Proteins (13)
    "COX1",
    "COX2",
    "COX3",
    "CYTB",
    "ND1",
    "ND2",
    "ND3",
    "ND4",
    "ND4L",
    "ND5",
    "ND6",
    "ATP6",
    "ATP8",
    # rRNAs (2)
    "rrnS",
    "rrnL",
    # Non-coding / Control regions / Origins / Spacers
    "D-loop",
    "rCR2",
    "OL",
    "OH",
    "Spacer",
    # tRNAs (22)
    "tRNA-Ala",
    "tRNA-Cys",
    "tRNA-Asp",
    "tRNA-Glu",
    "tRNA-Phe",
    "tRNA-Gly",
    "tRNA-His",
    "tRNA-Ile",
    "tRNA-Lys",
    "tRNA-Leu1",
    "tRNA-Leu2",
    "tRNA-Met",
    "tRNA-Asn",
    "tRNA-Pro",
    "tRNA-Gln",
    "tRNA-Arg",
    "tRNA-Ser1",
    "tRNA-Ser2",
    "tRNA-Thr",
    "tRNA-Val",
    "tRNA-Trp",
    "tRNA-Tyr",
}

DEFAULT_GENE_MAP: Dict[str, str] = {
    # --- PROTEINS ---
    "COX1": "COX1",
    "COI": "COX1",
    "CO1": "COX1",
    "COX-1": "COX1",
    "COXI": "COX1",
    "COX-I": "COX1",
    "CYTOCHROME C OXIDASE SUBUNIT I": "COX1",
    "CYTOCHROME C OXIDASE SUBUNIT 1": "COX1",
    "CYTOCHROME OXIDASE SUBUNIT I": "COX1",
    "CYTOCHROME OXIDASE SUBUNIT 1": "COX1",
    "COX2": "COX2",
    "COX2_0": "COX2",
    "COX2_1": "COX2",
    "COII": "COX2",
    "CO2": "COX2",
    "COX-2": "COX2",
    "COXII": "COX2",
    "COX-II": "COX2",
    "CYTOCHROME C OXIDASE SUBUNIT II": "COX2",
    "CYTOCHROME C OXIDASE SUBUNIT 2": "COX2",
    "CYTOCHROME OXIDASE SUBUNIT II": "COX2",
    "CYTOCHROME OXIDASE SUBUNIT 2": "COX2",
    "COX3": "COX3",
    "COIII": "COX3",
    "CO3": "COX3",
    "COX-3": "COX3",
    "COXIII": "COX3",
    "COX-III": "COX3",
    "CYTOCHROME C OXIDASE SUBUNIT III": "COX3",
    "CYTOCHROME C OXIDASE SUBUNIT 3": "COX3",
    "CYTOCHROME OXIDASE SUBUNIT III": "COX3",
    "CYTOCHROME OXIDASE SUBUNIT 3": "COX3",
    "CYTB": "CYTB",
    "COB": "CYTB",
    "CYB": "CYTB",
    "CYTOCHROME B": "CYTB",
    "ATP6": "ATP6",
    "ATPA6": "ATP6",
    "ATPASE6": "ATP6",
    "ATPASE 6": "ATP6",
    "ATPASE SUBUNIT 6": "ATP6",
    "ATP SYNTHASE F0 SUBUNIT 6": "ATP6",
    "ATP SYNTHASE SUBUNIT 6": "ATP6",
    "ATP8": "ATP8",
    "ATPA8": "ATP8",
    "ATPASE8": "ATP8",
    "ATPASE 8": "ATP8",
    "ATPASE SUBUNIT 8": "ATP8",
    "ATP SYNTHASE F0 SUBUNIT 8": "ATP8",
    "ATP SYNTHASE SUBUNIT 8": "ATP8",
    "ND1": "ND1",
    "NAD1": "ND1",
    "NADH DEHYDROGENASE SUBUNIT 1": "ND1",
    "NADH DEHYDROGENASE SUBUNIT I": "ND1",
    "ND2": "ND2",
    "NAD2": "ND2",
    "NADH DEHYDROGENASE SUBUNIT 2": "ND2",
    "NADH DEHYDROGENASE SUBUNIT II": "ND2",
    "ND3": "ND3",
    "NAD3": "ND3",
    "NADH DEHYDROGENASE SUBUNIT 3": "ND3",
    "NADH DEHYDROGENASE SUBUNIT III": "ND3",
    "ND4": "ND4",
    "NAD4": "ND4",
    "NADH DEHYDROGENASE SUBUNIT 4": "ND4",
    "NADH DEHYDROGENASE SUBUNIT IV": "ND4",
    "ND4L": "ND4L",
    "NAD4L": "ND4L",
    "NADH DEHYDROGENASE SUBUNIT 4L": "ND4L",
    "NADH DEHYDROGENASE SUBUNIT IVL": "ND4L",
    "ND5": "ND5",
    "NAD5": "ND5",
    "NADH DEHYDROGENASE SUBUNIT 5": "ND5",
    "NADH DEHYDROGENASE SUBUNIT V": "ND5",
    "ND6": "ND6",
    "NAD6": "ND6",
    "NADH DEHYDROGENASE SUBUNIT 6": "ND6",
    "NADH DEHYDROGENASE SUBUNIT VI": "ND6",
    # --- rRNAs ---
    "12S": "rrnS",
    "12S RRNA": "rrnS",
    "12S RIBOSOMAL RNA": "rrnS",
    "RRN12": "rrnS",
    "RRNS": "rrnS",
    "S-RRNA": "rrnS",
    "SMALL SUBUNIT RIBOSOMAL RNA": "rrnS",
    "16S": "rrnL",
    "16S RRNA": "rrnL",
    "16S RIBOSOMAL RNA": "rrnL",
    "RRN16": "rrnL",
    "RRNL": "rrnL",
    "L-RRNA": "rrnL",
    "LARGE SUBUNIT RIBOSOMAL RNA": "rrnL",
    # --- CONTROL REGIONS / REPLICATION ORIGINS / SPACERS ---
    "D-LOOP": "D-loop",
    "D_LOOP": "D-loop",
    "DLOOP": "D-loop",
    "D-LOOP REGION": "D-loop",
    "CONTROL REGION": "D-loop",
    "CONTROL_REGION": "D-loop",
    "CR": "D-loop",
    "RCR2": "rCR2",
    "OL": "OL",
    "ORIGIN OF L-STRAND REPLICATION": "OL",
    "OH": "OH",
    "ORIGIN OF H-STRAND REPLICATION": "OH",
    "SPACER": "Spacer",
    "INTERGENIC REGION": "Spacer",
    "INTERGENIC SPACER": "Spacer",
    "INTERGENIC SPACER (MANUAL)": "Spacer",
    # --- rRNAs (HGNC symbols) ---
    "RNR1": "rrnS",
    "RNR2": "rrnL",
    "MT-RNR1": "rrnS",
    "MT-RNR2": "rrnL",
    # --- tRNAs (SHORT SYMBOLS) ---
    "TRNA": "tRNA-Ala",
    "TRNC": "tRNA-Cys",
    "TRND": "tRNA-Asp",
    "TRNE": "tRNA-Glu",
    "TRNF": "tRNA-Phe",
    "TRNF_0": "tRNA-Phe",
    "TRNF_1": "tRNA-Phe",
    "TRNG": "tRNA-Gly",
    "TRNH": "tRNA-His",
    "TRNI": "tRNA-Ile",
    "TRNK": "tRNA-Lys",
    "TRNM": "tRNA-Met",
    "TRNN": "tRNA-Asn",
    "TRNP": "tRNA-Pro",
    "TRNQ": "tRNA-Gln",
    "TRNR": "tRNA-Arg",
    "TRNT": "tRNA-Thr",
    "TRNV": "tRNA-Val",
    "TRNW": "tRNA-Trp",
    "TRNY": "tRNA-Tyr",
    # --- tRNAs (FULL PRODUCT NAMES) ---
    "TRANSFER RNA ALANINE": "tRNA-Ala",
    "TRANSFER RNA-ALA": "tRNA-Ala",
    "TRANSFER RNA CYSTEINE": "tRNA-Cys",
    "TRANSFER RNA-CYS": "tRNA-Cys",
    "TRANSFER RNA ASPARTIC ACID": "tRNA-Asp",
    "TRANSFER RNA ASPARTATE": "tRNA-Asp",
    "TRANSFER RNA-ASP": "tRNA-Asp",
    "TRANSFER RNA GLUTAMIC ACID": "tRNA-Glu",
    "TRANSFER RNA GLUTAMATE": "tRNA-Glu",
    "TRANSFER RNA-GLU": "tRNA-Glu",
    "TRANSFER RNA PHENYLALANINE": "tRNA-Phe",
    "TRANSFER RNA-PHE": "tRNA-Phe",
    "TRANSFER RNA GLYCINE": "tRNA-Gly",
    "TRANSFER RNA-GLY": "tRNA-Gly",
    "TRANSFER RNA HISTIDINE": "tRNA-His",
    "TRANSFER RNA-HIS": "tRNA-His",
    "TRANSFER RNA ISOLEUCINE": "tRNA-Ile",
    "TRANSFER RNA-ILE": "tRNA-Ile",
    "TRANSFER RNA LYSINE": "tRNA-Lys",
    "TRANSFER RNA-LYS": "tRNA-Lys",
    "TRANSFER RNA METHIONINE": "tRNA-Met",
    "TRANSFER RNA-MET": "tRNA-Met",
    "TRANSFER RNA ASPARAGINE": "tRNA-Asn",
    "TRANSFER RNA-ASN": "tRNA-Asn",
    "TRANSFER RNA PROLINE": "tRNA-Pro",
    "TRANSFER RNA-PRO": "tRNA-Pro",
    "TRANSFER RNA GLUTAMINE": "tRNA-Gln",
    "TRANSFER RNA-GLN": "tRNA-Gln",
    "TRANSFER RNA ARGININE": "tRNA-Arg",
    "TRANSFER RNA-ARG": "tRNA-Arg",
    "TRANSFER RNA THREONINE": "tRNA-Thr",
    "TRANSFER RNA-THR": "tRNA-Thr",
    "TRANSFER RNA VALINE": "tRNA-Val",
    "TRANSFER RNA-VAL": "tRNA-Val",
    "TRANSFER RNA TRYPTOPHAN": "tRNA-Trp",
    "TRANSFER RNA-TRP": "tRNA-Trp",
    "TRANSFER RNA TYROSINE": "tRNA-Tyr",
    "TRANSFER RNA-TYR": "tRNA-Tyr",
}

CDS_REGEX_PATTERNS: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:4l|ivl)\b|\bnad4l\b|\bnd4l\b)", re.IGNORECASE), "ND4L"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:1|i)\b|\bnad1\b|\bnd1\b)", re.IGNORECASE), "ND1"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:2|ii)\b|\bnad2\b|\bnd2\b)", re.IGNORECASE), "ND2"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:3|iii)\b|\bnad3\b|\bnd3\b)", re.IGNORECASE), "ND3"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:4|iv)\b|\bnad4\b|\bnd4\b)", re.IGNORECASE), "ND4"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:5|v)\b|\bnad5\b|\bnd5\b)", re.IGNORECASE), "ND5"),
    (re.compile(r"(?:nadh\s*dehydrogenase\s*(?:subunit\s*)?(?:6|vi)\b|\bnad6\b|\bnd6\b)", re.IGNORECASE), "ND6"),
    (re.compile(r"(?:cytochrome\s*(?:c\s*)?oxidase\s*(?:subunit\s*)?(?:iii|3)\b|\bcox3\b|\bco3\b|\bcoiii\b)", re.IGNORECASE), "COX3"),
    (re.compile(r"(?:cytochrome\s*(?:c\s*)?oxidase\s*(?:subunit\s*)?(?:ii|2)\b|\bcox2\b|\bco2\b|\bcoii\b)", re.IGNORECASE), "COX2"),
    (re.compile(r"(?:cytochrome\s*(?:c\s*)?oxidase\s*(?:subunit\s*)?(?:i|1)\b|\bcox1\b|\bco1\b|\bcoi\b)", re.IGNORECASE), "COX1"),
    (re.compile(r"(?:cytochrome\s*b\b|\bcytb\b|\bcob\b|\bcyb\b)", re.IGNORECASE), "CYTB"),
    (re.compile(r"(?:atp\s*(?:synthase|ase).*?(?:subunit\s*)?8\b|\batp8\b|\batpase\s*8\b)", re.IGNORECASE), "ATP8"),
    (re.compile(r"(?:atp\s*(?:synthase|ase).*?(?:subunit\s*)?6\b|\batp6\b|\batpase\s*6\b)", re.IGNORECASE), "ATP6"),
]

AMINO_ACIDS: Dict[str, str] = {
    "ALA": "tRNA-Ala",
    "A": "tRNA-Ala",
    "CYS": "tRNA-Cys",
    "C": "tRNA-Cys",
    "ASP": "tRNA-Asp",
    "D": "tRNA-Asp",
    "GLU": "tRNA-Glu",
    "E": "tRNA-Glu",
    "PHE": "tRNA-Phe",
    "F": "tRNA-Phe",
    "GLY": "tRNA-Gly",
    "G": "tRNA-Gly",
    "HIS": "tRNA-His",
    "H": "tRNA-His",
    "ILE": "tRNA-Ile",
    "I": "tRNA-Ile",
    "LYS": "tRNA-Lys",
    "K": "tRNA-Lys",
    "MET": "tRNA-Met",
    "M": "tRNA-Met",
    "ASN": "tRNA-Asn",
    "N": "tRNA-Asn",
    "PRO": "tRNA-Pro",
    "P": "tRNA-Pro",
    "GLN": "tRNA-Gln",
    "Q": "tRNA-Gln",
    "ARG": "tRNA-Arg",
    "R": "tRNA-Arg",
    "THR": "tRNA-Thr",
    "T": "tRNA-Thr",
    "VAL": "tRNA-Val",
    "V": "tRNA-Val",
    "TRP": "tRNA-Trp",
    "W": "tRNA-Trp",
    "TYR": "tRNA-Tyr",
    "Y": "tRNA-Tyr",
}


# -----------------------------------------------------------------------------
# Nomenclature Normalization & Inference Helpers
# -----------------------------------------------------------------------------
def format_feature_coords(feature: SeqFeature) -> str:
    """Returns a human-readable 1-based coordinate and strand string for a SeqFeature."""
    if feature.location is None:
        return "unknown coordinates"
    start = int(feature.location.start) + 1
    end = int(feature.location.end)
    strand = (
        "+"
        if feature.location.strand == 1
        else ("-" if feature.location.strand == -1 else ".")
    )
    return f"{start}..{end} ({strand})"


def get_feature_locus_key(feature: SeqFeature) -> Tuple[int, int, int]:
    """Returns a normalized (start, end, strand) tuple to identify unique genomic loci."""
    if feature.location is None:
        return (-1, -1, 0)
    return (
        int(feature.location.start),
        int(feature.location.end),
        int(feature.location.strand or 0),
    )


def strip_blast_and_accession_noise(raw_name: str) -> str:
    """Removes GenBank/RefSeq accessions, organelle tags, organism brackets, and split suffixes."""
    cleaned = raw_name.strip()

    # Strip leading GenBank/RefSeq/UniProt accessions (e.g., YP_097184.1, NP_123456.1, gi|...|ref|...|)
    cleaned = re.sub(
        # accessions have 5+ digits (YP_097184.1, AB123456.1): gene symbols (ND1, COX1, ND4L, TRNL1) stay
        r"^(?:gi\|\d+\|)?(?:(?:ref|gb|emb|dbj|sp|tr)\|)?(?:[A-Z]{1,3}_\d{5,}|[A-Z]{1,2}\d{5,8})(?:\.\d+)?\|?(?:\s+|$)",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Strip organism in brackets [Genus species] and organelle annotations (mitochondrion)
    cleaned = re.sub(r"\[.*?\]", "", cleaned)
    cleaned = re.sub(r"\(mitochondri\w+\)", "", cleaned, flags=re.IGNORECASE)

    # Strip trailing split fragment indices like _0, _1, _2 (while preserving L1/L2/S1/S2)
    cleaned = re.sub(r"_\d+$", "", cleaned)

    # Collapse extra whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def detect_trna_isoform_family(
    name: str, feature: Optional[SeqFeature] = None
) -> Optional[str]:
    """
    Determines whether a feature belongs to the Leucine ('Leu') or Serine ('Ser') tRNA family.
    Returns 'Leu', 'Ser', or None.
    """
    if feature is not None and feature.type not in ("tRNA", "gene", "ncRNA", "ncRNA_gene"):
        return None

    combined = strip_blast_and_accession_noise(name).upper()
    if feature is not None:
        for q in ("gene", "product", "note", "anticodon", "standard_name"):
            if q in feature.qualifiers and feature.qualifiers[q]:
                combined += " " + strip_blast_and_accession_noise(
                    str(feature.qualifiers[q][0])
                ).upper()

    is_trna_context = (
        (feature is not None and feature.type == "tRNA")
        or ("TRN" in combined)
        or ("TRANSFER RNA" in combined)
    )
    if not is_trna_context:
        return None

    if re.search(
        r"(?:\bTRNA?-?L(?:EU)?[12]?\b|\bTRNL[12]?\b|TRANSFER RNA[- ]LEUCINE|TRANSFER RNA[- ]LEU\b)",
        combined,
    ):
        return "Leu"

    if re.search(
        r"(?:\bTRNA?-?S(?:ER)?[12]?\b|\bTRNS[12]?\b|TRANSFER RNA[- ]SERINE|TRANSFER RNA[- ]SER\b)",
        combined,
    ):
        return "Ser"

    return None


def find_sibling_trna_annotations(
    record: SeqRecord,
    target_feature: SeqFeature,
    family: str,
) -> Tuple[List[str], Set[str]]:
    """
    Scans all other features in the same SeqRecord for tRNAs belonging to the same family ('Leu' or 'Ser').
    Returns:
      - sibling_descriptions: human-readable descriptions of how the other Leu/Ser tRNA(s) are annotated
      - resolved_isoforms: set of resolved standard names among siblings (e.g., {'tRNA-Leu2'})
    """
    target_locus = get_feature_locus_key(target_feature)
    loci_map: Dict[Tuple[int, int, int], Dict[str, Any]] = {}

    for feat in record.features:
        if feat.type == "source" or feat.location is None:
            continue

        locus = get_feature_locus_key(feat)
        # Skip features belonging to the exact same locus (e.g., paired 'gene' and 'tRNA' features)
        if locus == target_locus:
            continue

        sample_name = ""
        for q in ("gene", "product", "standard_name"):
            if q in feat.qualifiers and feat.qualifiers[q]:
                sample_name = feat.qualifiers[q][0].strip()
                break

        feat_family = detect_trna_isoform_family(sample_name, feat)
        if feat_family != family:
            continue

        if locus not in loci_map:
            loci_map[locus] = {
                "coords": format_feature_coords(feat),
                "genes": [],
                "products": [],
                "anticodons": [],
                "resolved": set(),
            }

        entry = loci_map[locus]
        for g in feat.qualifiers.get("gene", []):
            if g not in entry["genes"]:
                entry["genes"].append(g)
        for p in feat.qualifiers.get("product", []):
            if p not in entry["products"]:
                entry["products"].append(p)
        for ac in feat.qualifiers.get("anticodon", []):
            if ac not in entry["anticodons"]:
                entry["anticodons"].append(ac)

        inferred, is_amb = infer_canonical_name(sample_name, feat.qualifiers, DEFAULT_GENE_MAP)
        if inferred and not is_amb:
            entry["resolved"].add(inferred)

    sibling_descriptions: List[str] = []
    resolved_isoforms: Set[str] = set()

    for _, info in sorted(loci_map.items(), key=lambda item: item[0][0]):
        parts = []
        if info["genes"]:
            parts.append(f"gene=`{', '.join(info['genes'])}`")
        if info["products"]:
            parts.append(f"product=`{', '.join(info['products'])}`")
        if info["anticodons"]:
            parts.append(f"anticodon=`{', '.join(info['anticodons'])}`")
        parts.append(f"coords: `{info['coords']}`")
        sibling_descriptions.append(" | ".join(parts))
        resolved_isoforms.update(info["resolved"])

    return sibling_descriptions, resolved_isoforms


LEU_SER_STANDARD = {"trnL1": "tRNA-Leu1", "trnL2": "tRNA-Leu2", "trnS1": "tRNA-Ser1", "trnS2": "tRNA-Ser2"}


def leu_ser_name(name: str, qualifiers: Optional[Dict] = None) -> Optional[Tuple[str, bool]]:
    """(standard name, ambiguous) of a Leu/Ser tRNA, or None if the name is not Leu/Ser. Ambiguous
    (subtype unknown) gives ("tRNA-Leu" / "tRNA-Ser", True): it is never guessed from a number alone."""
    from types import SimpleNamespace

    from common.genes import feature_name

    q = {k: list(v) if isinstance(v, (list, tuple)) else [v] for k, v in (qualifiers or {}).items()}
    names = [name] + [v for k in ("gene", "product", "standard_name") for v in q.get(k, []) if v != name]
    q["gene"] = names
    q.pop("product", None)
    q.pop("standard_name", None)
    try:
        c = feature_name(SimpleNamespace(type="tRNA", qualifiers=q))
    except Exception:
        return None
    if c in LEU_SER_STANDARD:
        return LEU_SER_STANDARD[c], False
    if c in ("trnL", "trnS"):
        return ("tRNA-Leu" if c == "trnL" else "tRNA-Ser"), True
    return None


def trna_standard_name(name: str, qualifiers: Optional[Dict] = None) -> Optional[str]:
    """tRNA-Xxx of a non-Leu/Ser tRNA name, by the shared normalizer (amino acid of the name; an anticodon in
    parentheses is read as an anticodon). None when the name is not a recognizable tRNA."""
    from common.genes import canonical
    from ringmap.genes import AA3

    for text in [name] + [str(v) for k in ("gene", "product", "standard_name")
                          for v in (qualifiers or {}).get(k, []) if v != name]:
        c = canonical(strip_blast_and_accession_noise(text) or text, "trna")
        if c.startswith("trn") and len(c) == 4 and c[3] in AA3 and c[3] not in "LS":
            return f"tRNA-{AA3[c[3]]}"
    return None


def parse_trna_auto_suggestion(
    name: str, qualifiers: Optional[Dict] = None
) -> Tuple[Optional[str], bool]:
    """
    Infers standard tRNA-XXX format, distinguishing Leu1/Leu2 and Ser1/Ser2.
    Returns (suggested_name, is_ambiguous).
    """
    full_text = strip_blast_and_accession_noise(name).upper()
    if qualifiers:
        for k in ("gene", "product", "note", "anticodon", "standard_name"):
            if k in qualifiers and qualifiers[k]:
                cleaned_qual = strip_blast_and_accession_noise(str(qualifiers[k][0])).upper()
                full_text += " " + cleaned_qual

    # --- 1-2. LEUCINE / SERINE: MitoSuite convention (MITOS), by the codon family read ---
    #   tRNA-Leu1 = CUN, tRNA-Leu2 = UUR, tRNA-Ser1 = AGN/AGY, tRNA-Ser2 = UCN
    # decided by common.genes (anticodon, codon_recognized, notes, ARAGORN /inferred_anticodon, and the
    # HGNC names, which number them the other way round: TRNL1 = UUR, TRNS1 = UCN).
    ls = leu_ser_name(name, qualifiers)
    if ls:
        return ls

    # --- 3. OTHER tRNAs: common.genes (tRNA-Phe, tRNA-Phe(gaa), trnF-GAA, trnPhe, TRNF, MT-TF, Phe-tRNA) ---
    # (the former "strip punctuation and take the first letter" rule read tRNA-Phe(gaa) as Pro,
    # tRNA-Trp(tca) as Thr, tRNA-Asn(gtt) as Ala, tRNA-Gln(ttg) as Gly)
    other = trna_standard_name(name, qualifiers)
    if other:
        return other, False

    return None, False


def infer_canonical_name(
    raw_name: str,
    qualifiers: Optional[Dict] = None,
    custom_map: Optional[Dict[str, str]] = None,
) -> Tuple[Optional[str], bool]:
    """
    Resolves a raw gene or product string (including RefSeq BLAST headers) to a standard name.
    Returns (canonical_name, is_ambiguous).
    """
    active_map = custom_map if custom_map is not None else DEFAULT_GENE_MAP
    orig = raw_name.strip()
    orig_upper = orig.upper()

    # Check direct user/custom mapping first
    if orig in active_map:
        return active_map[orig], False
    if orig_upper in active_map:
        return active_map[orig_upper], False

    # Strip RefSeq accessions, organism brackets, and mitochondrial tags
    cleaned = strip_blast_and_accession_noise(orig)
    cleaned_upper = cleaned.upper()

    if cleaned in active_map:
        return active_map[cleaned], False
    if cleaned_upper in active_map:
        return active_map[cleaned_upper], False

    # Check tRNA patterns (using full qualifier context for Leu1/Leu2 & Ser1/Ser2)
    trna_suggestion, is_ambiguous = parse_trna_auto_suggestion(cleaned, qualifiers)
    if trna_suggestion:
        return trna_suggestion, is_ambiguous

    # Check canonical CDS regex patterns (handles full BLAST protein titles)
    for pattern, std_gene in CDS_REGEX_PATTERNS:
        if pattern.search(cleaned):
            return std_gene, False

    # Check rRNA descriptions
    if any(k in cleaned_upper for k in ("12S", "RRN12", "RRNS", "SMALL SUBUNIT RIBOSOMAL")):
        return "rrnS", False
    if any(k in cleaned_upper for k in ("16S", "RRN16", "RRNL", "LARGE SUBUNIT RIBOSOMAL")):
        return "rrnL", False

    # Check control regions / origins / spacers
    if re.search(r"\bRCR2\b", cleaned_upper):
        return "rCR2", False
    if any(k in cleaned_upper for k in ("D-LOOP", "D_LOOP", "CONTROL REGION")):
        return "D-loop", False
    if "ORIGIN OF L-STRAND" in cleaned_upper:
        return "OL", False
    if "ORIGIN OF H-STRAND" in cleaned_upper:
        return "OH", False
    if "INTERGENIC SPACER" in cleaned_upper or "INTERGENIC REGION" in cleaned_upper:
        return "Spacer", False

    if orig in STANDARD_NAMES:
        return orig, False

    return None, False


# -----------------------------------------------------------------------------
# GFF Parsing Helper
# -----------------------------------------------------------------------------
def parse_gff_to_seqrecords(gff_text: str) -> List[SeqRecord]:
    """Converts the contents of a GFF3 file into a list of Bio.SeqRecord objects."""
    lines = gff_text.splitlines()

    # Separate metadata/features from the FASTA section (if ##FASTA is present)
    fasta_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("##FASTA"):
            fasta_idx = idx
            break

    fasta_seqs = {}
    if fasta_idx is not None:
        fasta_text = "\n".join(lines[fasta_idx + 1 :])
        lines = lines[:fasta_idx]
        for rec in SeqIO.parse(io.StringIO(fasta_text), "fasta"):
            fasta_seqs[rec.id] = rec.seq

    records_dict: Dict[str, List[SeqFeature]] = {}
    seq_lengths: Dict[str, int] = {}
    is_circular_dict: Dict[str, bool] = {}

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 9:
            continue

        (
            seq_id,
            source,
            ftype,
            start_str,
            end_str,
            score,
            strand_str,
            phase,
            attr_str,
        ) = parts[:9]

        try:
            start = int(start_str) - 1  # Convert 1-based to 0-based
            end = int(end_str)
        except ValueError:
            continue

        # Parse GFF attributes (Column 9)
        attrs = {}
        for item in attr_str.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                attrs[k.strip()] = v.strip()

        # Store total genome length and circularity from 'region'
        if ftype == "region":
            seq_lengths[seq_id] = end
            if attrs.get("Is_circular", "").lower() == "true":
                is_circular_dict[seq_id] = True
            continue

        strand = 1 if strand_str == "+" else (-1 if strand_str == "-" else 0)

        # Map GFF feature types to GenBank feature types
        gb_ftype = ftype
        if ftype == "ncRNA_gene":
            gb_ftype = "gene"
        elif ftype == "exon" and "transcript" in attrs.get("Parent", ""):
            gb_ftype = "CDS"
        elif ftype == "origin_of_replication":
            gb_ftype = "rep_origin"
        elif ftype == "D_loop":
            gb_ftype = "D-loop"

        qualifiers: Dict[str, List[str]] = {}

        # Extract gene and product names
        gene_name = (
            attrs.get("Name")
            or attrs.get("gene_id")
            or attrs.get("gene")
            or attrs.get("ID")
        )
        product_name = attrs.get("product") or gene_name

        if gene_name:
            qualifiers["gene"] = [gene_name]
        if product_name:
            qualifiers["product"] = [product_name]

        for k, v in attrs.items():
            if k not in ("ID", "Parent", "Name", "gene_id", "gene", "product"):
                qualifiers[k] = [v]

        feature = SeqFeature(
            FeatureLocation(start, end, strand=strand),
            type=gb_ftype,
            qualifiers=qualifiers,
        )

        if seq_id not in records_dict:
            records_dict[seq_id] = []

        records_dict[seq_id].append(feature)

        if seq_id not in seq_lengths or end > seq_lengths[seq_id]:
            seq_lengths[seq_id] = end

    # Build final SeqRecord objects
    final_records = []
    for seq_id, features in records_dict.items():
        seq_len = seq_lengths.get(seq_id, 0)

        if seq_id in fasta_seqs:
            sequence = fasta_seqs[seq_id]
        else:
            # Fill with 'N's matching genome length if GFF has no embedded FASTA
            sequence = Seq("N" * seq_len)

        rec = SeqRecord(
            sequence,
            id=seq_id,
            name=seq_id[:16],
            description=f"Converted from GFF - {seq_id}",
        )
        rec.annotations["molecule_type"] = "DNA"
        rec.annotations["organism"] = seq_id.replace("_", " ")
        if is_circular_dict.get(seq_id, False):
            rec.annotations["topology"] = "circular"

        source_feat = SeqFeature(
            FeatureLocation(0, len(sequence)),
            type="source",
            qualifiers={
                "organism": [rec.annotations["organism"]],
                "mol_type": ["genomic DNA"],
                "organelle": ["mitochondrion"],
            },
        )
        rec.features = [source_feat] + features
        final_records.append(rec)

    return final_records


# -----------------------------------------------------------------------------
# Reorientation / Anchoring Functions
# -----------------------------------------------------------------------------
def shift_location(
    loc: FeatureLocation, cut_site: int, seq_len: int
) -> List[FeatureLocation]:
    """Shifts coordinates of a FeatureLocation after circular sequence rotation."""
    s = int(loc.start)
    e = int(loc.end)
    strand = loc.strand

    if s >= cut_site:
        return [FeatureLocation(s - cut_site, e - cut_site, strand=strand)]
    elif e <= cut_site:
        return [
            FeatureLocation(
                s - cut_site + seq_len, e - cut_site + seq_len, strand=strand
            )
        ]
    else:
        part1 = FeatureLocation(
            s - cut_site + seq_len, seq_len, strand=strand
        )
        part2 = FeatureLocation(0, e - cut_site, strand=strand)
        # biological (5'->3') order: on the + strand the piece at the end of the new sequence comes
        # first; on the - strand the gene starts at its highest coordinate, now at the beginning
        return [part2, part1] if strand == -1 else [part1, part2]


def rotate_record(record: SeqRecord, cut_site: int) -> SeqRecord:
    """Rotates the circular sequence and adjusts coordinates for all features."""
    seq_len = len(record.seq)
    if cut_site == 0 or seq_len == 0:
        return record

    record.seq = record.seq[cut_site:] + record.seq[:cut_site]

    new_features = []
    for feat in record.features:
        if feat.location is None:
            new_features.append(feat)
            continue

        if feat.type == "source":
            feat.location = FeatureLocation(0, seq_len)
            new_features.append(feat)
            continue

        if isinstance(feat.location, CompoundLocation):
            new_parts = []
            for part in feat.location.parts:
                new_parts.extend(shift_location(part, cut_site, seq_len))
            feat.location = CompoundLocation(new_parts)
        else:
            parts = shift_location(feat.location, cut_site, seq_len)
            if len(parts) == 1:
                feat.location = parts[0]
            else:
                feat.location = CompoundLocation(parts)

        new_features.append(feat)

    new_features.sort(
        key=lambda f: f.location.start if f.location is not None else 0
    )
    record.features = new_features
    return record


def reorient_to_trna_phe(record: SeqRecord) -> bool:
    """Locates tRNA-Phe and shifts the genome sequence start to its position."""
    trna_phe_feat = None

    for feat in record.features:
        gene = feat.qualifiers.get("gene", [""])[0]
        product = feat.qualifiers.get("product", [""])[0]
        if gene == "tRNA-Phe" or product == "tRNA-Phe":
            trna_phe_feat = feat
            break

    if not trna_phe_feat:
        for feat in record.features:
            gene = feat.qualifiers.get("gene", [""])[0].upper()
            product = feat.qualifiers.get("product", [""])[0].upper()
            if any(
                k in gene or k in product
                for k in ("TRNF", "TRN-PHE", "PHE", "TRNA-PHE")
            ):
                trna_phe_feat = feat
                break

    if trna_phe_feat and trna_phe_feat.location is not None:
        cut_site = int(trna_phe_feat.location.start)
        rotate_record(record, cut_site)
        return True

    return False


# -----------------------------------------------------------------------------
# Processing Functions
# -----------------------------------------------------------------------------
def sanitize_genbank_text(raw_text: str) -> str:
    """Removes incomplete coordinate markers ('<' and '>') from GenBank feature tables."""
    lines = raw_text.splitlines()
    sanitized_lines = []
    in_features = False

    for line in lines:
        if line.startswith("FEATURES"):
            in_features = True
            sanitized_lines.append(line)
            continue

        if line.startswith("ORIGIN"):
            in_features = False
            sanitized_lines.append(line)
            continue

        if in_features and not line.strip().startswith("/"):
            line = re.sub(r"([<>])(\d+)", r"\2", line)

        sanitized_lines.append(line)

    return "\n".join(sanitized_lines)


def sanitize_organism_name(record: SeqRecord) -> None:
    """Fills empty or dot-only organism names using record.id."""
    fallback_organism = record.id.replace("_", " ").strip()
    current_org = record.annotations.get("organism", "").strip()
    if not current_org or current_org == ".":
        record.annotations["organism"] = fallback_organism

    for feature in record.features:
        if feature.type == "source":
            if "organism" in feature.qualifiers:
                org_val = feature.qualifiers["organism"][0].strip()
                if not org_val or org_val == ".":
                    feature.qualifiers["organism"] = [fallback_organism]
            else:
                feature.qualifiers["organism"] = [fallback_organism]


def scan_unrecognized_features(
    records: List[SeqRecord], current_map: Dict[str, str], standard_set: Set[str]
) -> List[Dict[str, Any]]:
    """
    Scans records and returns a list of ambiguous or unrecognized feature items
    enriched with sequence context and sibling tRNA-Leu / tRNA-Ser details.
    """
    grouped_items: Dict[Tuple[int, Tuple[int, int, int], str], Dict[str, Any]] = {}

    for rec_idx, record in enumerate(records):
        org_name = record.annotations.get("organism", "").strip() or record.id.replace("_", " ")

        for feat_idx, feature in enumerate(record.features):
            if feature.type == "source":
                continue

            locus = get_feature_locus_key(feature)

            for qual in ("gene", "product", "standard_name"):
                if qual not in feature.qualifiers or not feature.qualifiers[qual]:
                    continue

                name = feature.qualifiers[qual][0].strip()
                if not name or name in standard_set:
                    continue

                inferred_name, is_ambiguous = infer_canonical_name(
                    name, feature.qualifiers, current_map
                )

                if inferred_name and not is_ambiguous:
                    continue

                group_key = (rec_idx, locus, name)
                if group_key not in grouped_items:
                    isoform_family = detect_trna_isoform_family(name, feature)
                    sibling_details: List[str] = []
                    suggested = inferred_name

                    if isoform_family in ("Leu", "Ser"):
                        sibling_details, resolved_siblings = find_sibling_trna_annotations(
                            record, feature, isoform_family
                        )
                        # Refine auto-suggestion if sibling isoform is unambiguously annotated
                        if isoform_family == "Leu":
                            if "tRNA-Leu1" in resolved_siblings and "tRNA-Leu2" not in resolved_siblings:
                                suggested = "tRNA-Leu2"
                            elif "tRNA-Leu2" in resolved_siblings and "tRNA-Leu1" not in resolved_siblings:
                                suggested = "tRNA-Leu1"
                        elif isoform_family == "Ser":
                            if "tRNA-Ser1" in resolved_siblings and "tRNA-Ser2" not in resolved_siblings:
                                suggested = "tRNA-Ser2"
                            elif "tRNA-Ser2" in resolved_siblings and "tRNA-Ser1" not in resolved_siblings:
                                suggested = "tRNA-Ser1"

                    grouped_items[group_key] = {
                        "rec_idx": rec_idx,
                        "record_id": record.id,
                        "organism": org_name,
                        "coords": format_feature_coords(feature),
                        "feature_type": feature.type,
                        "raw_name": name,
                        "suggested": suggested,
                        "isoform_family": isoform_family,
                        "sibling_details": sibling_details,
                        "targets": [],
                    }

                grouped_items[group_key]["targets"].append((feat_idx, qual))

    return list(grouped_items.values())


def apply_substitutions(
    records: List[SeqRecord],
    final_map: Dict[str, str],
    target_overrides: Optional[Dict[Tuple[int, int, str], str]] = None,
    anchor_trna_phe: bool = True,
) -> Tuple[str, int, int]:
    """Applies feature name standardization, per-locus overrides, metadata corrections, and tRNA-Phe anchoring."""
    modified_count = 0
    reoriented_count = 0
    cleaned_records = []
    overrides = target_overrides or {}

    for rec_idx, record in enumerate(records):
        sanitize_organism_name(record)
        valid_features = []

        for feat_idx, feature in enumerate(record.features):
            if (
                feature.location is None
                or feature.location.start is None
                or feature.location.end is None
            ):
                continue

            if feature.type == "source":
                valid_features.append(feature)
                continue

            # Snapshot original qualifiers so all qualifiers on the same feature share full context
            orig_qualifiers = {
                k: list(v) for k, v in feature.qualifiers.items()
            }
            feature.qualifiers.pop("inferred_anticodon", None)   # internal (ARAGORN), not an INSDC qualifier

            for qual in ("gene", "product", "standard_name"):
                if qual in feature.qualifiers and feature.qualifiers[qual]:
                    orig = feature.qualifiers[qual][0].strip()
                    clean_key = orig.upper()
                    override_key = (rec_idx, feat_idx, qual)

                    if override_key in overrides:
                        chosen = overrides[override_key]
                        new_val = orig if chosen == "__IGNORE__" else chosen
                    elif orig in final_map:
                        new_val = final_map[orig]
                    elif clean_key in final_map:
                        new_val = final_map[clean_key]
                    else:
                        inferred_val, ambiguous = infer_canonical_name(
                            orig, orig_qualifiers, final_map
                        )
                        new_val = inferred_val if inferred_val and not ambiguous else orig

                    if new_val != orig:
                        feature.qualifiers[qual] = [new_val]
                        modified_count += 1

            valid_features.append(feature)

        record.features = valid_features

        if anchor_trna_phe:
            if reorient_to_trna_phe(record):
                reoriented_count += 1

        cleaned_records.append(record)

    output_handle = io.StringIO()
    SeqIO.write(cleaned_records, output_handle, "genbank")
    return output_handle.getvalue(), modified_count, reoriented_count


# -----------------------------------------------------------------------------
# Streamlit Interface
# -----------------------------------------------------------------------------
def render_uniformization_page() -> None:
    """Main execution page for the Streamlit UI."""
    st.title("🧬 Interactive Mitochondrial Genome Standardizer")
    st.write(
        "Upload your **GenBank** or **GFF** file to standardize gene/product names (including RefSeq BLAST headers), sanitize metadata, anchor sequences to tRNA-Phe, and export as **.gbk**."
    )

    uploaded_file = st.file_uploader(
        "Choose a file (.gbk, .gb, .gff, .gff3)",
        type=["gbk", "gb", "gff", "gff3", "txt"],
    )

    if uploaded_file is not None:
        raw_content = uploaded_file.getvalue().decode("utf-8")
        file_ext = uploaded_file.name.split(".")[-1].lower()

        # Detect whether input file is GFF or GenBank
        if file_ext in ("gff", "gff3") or raw_content.lstrip().startswith("##gff"):
            st.info("📄 GFF file detected. Converting to GenBank structure...")
            records = parse_gff_to_seqrecords(raw_content)
        else:
            sanitized_content = sanitize_genbank_text(raw_content)
            input_handle = io.StringIO(sanitized_content)
            records = list(SeqIO.parse(input_handle, "genbank"))
        fix_trna = st.checkbox(
            "🧬 Correct tRNA identities from the anticodon (ARAGORN)", value=True,
            help="A tRNA whose name disagrees with the anticodon read in its own sequence (an amino acid or a "
                 "Leu/Ser subtype different from the name) is renamed, with a /note keeping the former name.")
        fixed_rows = []
        for rec in records:
            try:
                gcode = record_genetic_code(rec)
                if fix_trna:
                    for w in trna_identity_check(rec, gcode):
                        read = w["read"]
                        std = (LEU_SER_STANDARD.get(read) or
                               (f"tRNA-{'Leu' if read == 'trnL' else 'Ser'}" if read in ("trnL", "trnS") else None))
                        apply_trna_identity(w, std)
                        if std:
                            w["feature"].qualifiers["gene"] = [std]
                        fixed_rows.append({"record": rec.id, "position": w["position"], "strand": w["strand"],
                                           "in the file": w["name"], "from the sequence": read,
                                           "anticodon": w["anticodon"].upper()})
                infer_leu_ser_anticodons(rec, gcode)   # trnL1/L2, trnS1/S2 by anticodon
            except Exception:
                pass
        if fixed_rows:
            st.warning(f"{len(fixed_rows)} tRNA identity(ies) corrected from the anticodon read in the sequence:")
            st.dataframe(fixed_rows, hide_index=True, use_container_width=True)

        anchor_option = st.checkbox(
            "⚓ Anchor sequences to tRNA-Phe (reorient genome start to tRNA-Phe)",
            value=True,
            help="Rotates the circular mitochondrial genome so that tRNA-Phe is placed at the starting position (position 1).",
        )

        unrecognized_items = scan_unrecognized_features(
            records, DEFAULT_GENE_MAP, STANDARD_NAMES
        )

        st.subheader("🔍 Feature Analysis")
        target_overrides: Dict[Tuple[int, int, str], str] = {}

        # Generate output .gbk filename
        out_basename = uploaded_file.name.rsplit(".", 1)[0]
        out_filename = f"standardized_{out_basename}.gbk"

        if unrecognized_items:
            st.warning(
                f"Found **{len(unrecognized_items)}** ambiguous or non-standard feature occurrence(s)."
            )
            st.write("Confirm or adjust the suggested replacements below:")

            options_list = ["-- Ignore / Keep original --"] + sorted(
                list(STANDARD_NAMES)
            )

            with st.form("custom_names_form"):
                for idx, item in enumerate(unrecognized_items):
                    col1, col2 = st.columns([1.3, 1.7])
                    with col1:
                        st.code(item["raw_name"])
                        st.caption(
                            f"🧬 **Sequence:** `{item['record_id']}` ({item['organism']}) | 📍 `{item['coords']}` [{item['feature_type']}]"
                        )

                        if item["isoform_family"] in ("Leu", "Ser"):
                            fam = item["isoform_family"]
                            if item["sibling_details"]:
                                siblings_str = "; ".join(item["sibling_details"])
                                st.info(
                                    f"🔎 **Other `tRNA-{fam}` in this sequence:** {siblings_str}"
                                )
                            else:
                                st.warning(
                                    f"⚠️ **No other `tRNA-{fam}` is annotated in this sequence.**"
                                )

                        if item["suggested"]:
                            st.caption(f"💡 Auto-suggestion: `{item['suggested']}`")

                    with col2:
                        default_index = 0
                        if item["suggested"] and item["suggested"] in options_list:
                            default_index = options_list.index(item["suggested"])

                        selected_option = st.selectbox(
                            f"Replace '{item['raw_name']}' ({item['record_id']} @ {item['coords']}) with:",
                            options=options_list,
                            index=default_index,
                            key=f"select_ambiguous_{idx}",
                        )

                        chosen_val = (
                            "__IGNORE__"
                            if selected_option == "-- Ignore / Keep original --"
                            else selected_option
                        )
                        for feat_idx, qual in item["targets"]:
                            target_overrides[(item["rec_idx"], feat_idx, qual)] = chosen_val

                    if idx < len(unrecognized_items) - 1:
                        st.divider()

                submit_button = st.form_submit_button(
                    "✅ Confirm and Generate Standardized GBK File"
                )

            if submit_button:
                fixed_gbk, total_mods, reoriented_count = apply_substitutions(
                    records,
                    DEFAULT_GENE_MAP,
                    target_overrides=target_overrides,
                    anchor_trna_phe=anchor_option,
                )

                st.success(
                    f"File processed successfully! Applied **{total_mods}** replacement(s) and reoriented **{reoriented_count}** sequence(s) to tRNA-Phe."
                )
                st.download_button(
                    label="💾 Download Standardized File (.gbk)",
                    data=fixed_gbk,
                    file_name=out_filename,
                    mime="text/plain", on_click="ignore"
                )

        else:
            st.success(
                "🎉 All detected features are already standardized or covered by automated rules!"
            )

            if st.button("🚀 Process and Download GBK"):
                fixed_gbk, total_mods, reoriented_count = apply_substitutions(
                    records,
                    DEFAULT_GENE_MAP,
                    target_overrides=None,
                    anchor_trna_phe=anchor_option,
                )
                st.success(
                    f"File processed successfully! Applied **{total_mods}** replacement(s) and reoriented **{reoriented_count}** sequence(s) to tRNA-Phe."
                )
                st.download_button(
                    label="💾 Download Standardized File (.gbk)",
                    data=fixed_gbk,
                    file_name=out_filename,
                    mime="text/plain", on_click="ignore"
                )


if __name__ == "__main__":
    render_uniformization_page()
