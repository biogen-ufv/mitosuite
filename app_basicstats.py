import io
import re
import numpy as np
import pandas as pd
import itertools
from collections import Counter
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist
from scipy.stats import linregress

import streamlit as st

from common import workspace
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqFeature import SeqFeature, FeatureLocation
from Bio.Seq import UndefinedSequenceError

# Project core modules
from genetic_codes import GENETIC_CODES
from core.compute_rscu import compute_rscu

from common.genes import LEU_SER, canonical, feature_name, infer_leu_ser_anticodons
from ringmap.genes import ALL_GENES
from common.plots import show_plotly
from common import codon_usage as cu

# ==========================================
# CONSTANTS & CONFIGURATIONS
# ==========================================

COLOR_PALETTE = [
    "#0072B2", "#E69F00", "#56B4E9", "#009E73",
    "#F0E442", "#D55E00", "#CC79A7", "#999999",
    "#B2182B", "#2166AC", "#8DA0CB", "#66C2A5",
    "#FC8D62", "#E78AC3", "#A6D854", "#FFD92F"
]

AA_3LETTER = {
    "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
    "Q": "Gln", "E": "Glu", "G": "Gly", "H": "His", "I": "Ile",
    "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
    "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val"
}

# Core Metazoan Mitochondrial Gene Lists
CORE_GENES_DEFAULT = [
    "ATP6", "ATP8", "COX1", "COX2", "COX3", "CYTB",
    "ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6"
]

CORE_TRNAS_DEFAULT = [
    "trnA", "trnC", "trnD", "trnE", "trnF", "trnG", "trnH", "trnI",
    "trnK", "trnL1", "trnL2", "trnM", "trnN", "trnP", "trnQ", "trnR",
    "trnS1", "trnS2", "trnT", "trnV", "trnW", "trnY"
]

CORE_RRNAS_DEFAULT = ["rrnS (12S)", "rrnL (16S)"]

# CDS Standardization Mapping
GENE_NAME_MAP = {
    "CO1": "COX1", "COI": "COX1", "COXI": "COX1", "COX1": "COX1", "CYTOCHROME C OXIDASE SUBUNIT I": "COX1", "CYTOCHROME C OXIDASE SUBUNIT 1": "COX1",
    "CO2": "COX2", "COII": "COX2", "COXII": "COX2", "COX2": "COX2", "CYTOCHROME C OXIDASE SUBUNIT II": "COX2", "CYTOCHROME C OXIDASE SUBUNIT 2": "COX2",
    "CO3": "COX3", "COIII": "COX3", "COXIII": "COX3", "COX3": "COX3", "CYTOCHROME C OXIDASE SUBUNIT III": "COX3", "CYTOCHROME C OXIDASE SUBUNIT 3": "COX3",
    "CYTB": "CYTB", "COB": "CYTB", "CYTOCHROME B": "CYTB",
    "ND1": "ND1", "NAD1": "ND1", "NADH DEHYDROGENASE SUBUNIT 1": "ND1",
    "ND2": "ND2", "NAD2": "ND2", "NADH DEHYDROGENASE SUBUNIT 2": "ND2",
    "ND3": "ND3", "NAD3": "ND3", "NADH DEHYDROGENASE SUBUNIT 3": "ND3",
    "ND4": "ND4", "NAD4": "ND4", "NADH DEHYDROGENASE SUBUNIT 4": "ND4",
    "ND4L": "ND4L", "NAD4L": "ND4L", "NADH DEHYDROGENASE SUBUNIT 4L": "ND4L",
    "ND5": "ND5", "NAD5": "ND5", "NADH DEHYDROGENASE SUBUNIT 5": "ND5",
    "ND6": "ND6", "NAD6": "ND6", "NADH DEHYDROGENASE SUBUNIT 6": "ND6",
    "ATP6": "ATP6", "ATPASE6": "ATP6", "ATP SYNTHASE F0 SUBUNIT 6": "ATP6",
    "ATP8": "ATP8", "ATPASE8": "ATP8", "ATP SYNTHASE F0 SUBUNIT 8": "ATP8"
}


# ==========================================
# 0. CACHE & HELPER FUNCTIONS
# ==========================================

def get_clean_code_name(key):
    if isinstance(GENETIC_CODES.get(key), dict) and "name" in GENETIC_CODES[key]:
        raw = GENETIC_CODES[key]["name"]
    else:
        raw = str(key)

    cleaned = re.sub(r'^(?:trans(?:lation)?_?table_?\d+|table_?\d+|\d+)[\s\.\-_:]*', '', str(raw), flags=re.IGNORECASE).strip()

    parts = [p.strip() for p in re.split(r'\s*[\-\_\/:]\s*', cleaned) if p.strip()]
    if len(parts) > 1 and len(set(parts)) == 1:
        cleaned = parts[0]
    else:
        match = re.match(r'^(.+?)\s*[\-\_\/:]?\s*\1$', cleaned, flags=re.IGNORECASE)
        if match:
            cleaned = match.group(1).strip()

    return cleaned if cleaned else str(key)

# The feature cache belongs to the browser session. It used to be a single file on disk,
# loaded by every new session: one user's dataset appeared to the next user.
_CACHE_KEY = "_basicstats_cache"


def clear_cache():
    if st.session_state.pop(_CACHE_KEY, None) is not None:
        st.info("Previous cache successfully cleared.")


def save_cache(cache_dict):
    st.session_state[_CACHE_KEY] = cache_dict
    st.success("Cache saved successfully.")


def load_persistent_cache():
    data = st.session_state.get(_CACHE_KEY)
    if not data:
        return None, None, None, None
    return (
        data.get("all_features"),
        data.get("cds_features"),
        data.get("species_order_data"),
        data.get("max_len")
    )

def render_plotly_chart(fig, filename_prefix, key=None, use_container_width=True, fit_export_to_figure=False):
    """Renders Plotly chart configured for high-res PNG download via browser modebar + HTML download button."""
    config = {
        'toImageButtonOptions': {
            'format': 'png',
            'filename': filename_prefix,
            'height': (fig.layout.height or 900) if fit_export_to_figure else 900,
            'width': (fig.layout.width or 1400) if fit_export_to_figure else 1400,
            'scale': 4
        },
        'displayModeBar': True
    }
    show_plotly(fig, filename_prefix, key=key, use_container_width=use_container_width, config=config)
    
    html_bytes = fig.to_html(include_plotlyjs="cdn").encode("utf-8")
    st.download_button(
        "🌐 Download Interactive Chart (HTML)",
        data=html_bytes,
        file_name=f"{filename_prefix}.html",
        mime="text/html",
        key=f"{key}_html_btn" if key else None, on_click="ignore"
    )


# ==========================================
# 1. MODULE 1: EXTRACTION, PARSING & VERIFICATION
# ==========================================

def identify_feature_type(feature):
    raw_type = str(feature.type).strip()
    ftype_lower = raw_type.lower()

    gene_qual = str(feature.qualifiers.get("gene", [""])[0])
    prod_qual = str(feature.qualifiers.get("product", [""])[0])
    note_qual = str(feature.qualifiers.get("note", [""])[0])
    name_qual = str(feature.qualifiers.get("Name", [""])[0])
    id_qual = str(feature.qualifiers.get("ID", [""])[0])
    combined = f"{gene_qual} {prod_qual} {note_qual} {name_qual} {id_qual}".upper()

    if ftype_lower in ["d-loop", "d_loop", "control_region"]:
        return "D-loop"
    if ftype_lower == "rep_origin":            # OriL is not the control region
        return "D-loop" if feature_name(feature) == "CR" else "OTHER"

    if ftype_lower == "rrna" or any(k in combined for k in ["12S", "16S", "RRNS", "RRNL", "RIBOSOMAL RNA"]):
        if "RIBOSOMAL PROTEIN" not in combined:
            return "rRNA"

    if ftype_lower == "trna" or "TRANSFER RNA" in combined or "TRNA" in combined or re.search(r'\bTRN[A-Z0-9]+\b', combined):
        return "tRNA"

    if ftype_lower in ["cds", "mrna"]:
        if "TRANSFER RNA" in combined or "TRNA" in combined:
            return "tRNA"
        if any(k in combined for k in ["12S", "16S", "RRNS", "RRNL", "RIBOSOMAL RNA"]) and "RIBOSOMAL PROTEIN" not in combined:
            return "rRNA"
        return "CDS"

    if ftype_lower == "gene":
        cleaned_gene = re.sub(r'[^A-Za-z0-9]', '', gene_qual or name_qual).upper()
        for key in GENE_NAME_MAP.keys():
            k_clean = re.sub(r'[^A-Za-z0-9]', '', key)
            if cleaned_gene == k_clean:
                return "CDS"
        if any(k in combined for k in ["12S", "16S", "RRNS", "RRNL"]):
            return "rRNA"
        if "TRN" in combined or "TRNA" in combined:
            return "tRNA"

    return "OTHER"

def normalize_feature_name(gene_name, feature_type):
    """Basic Stats names on top of the shared normalizer (common.genes)."""
    if gene_name is None or (isinstance(gene_name, float) and pd.isna(gene_name)):
        return "UNKNOWN"
    c = canonical(gene_name, str(feature_type).lower())
    ftype = str(feature_type).upper()
    if c in ("rrnS", "rrnL"):
        return {"rrnS": "rrnS (12S)", "rrnL": "rrnL (16S)"}[c]
    if c in ("trnL", "trnS"):
        return c              # subtype not stated in the file and not inferable
    if c in ALL_GENES:
        return c
    if ftype == "CDS":
        return re.sub(r"[^A-Za-z0-9]", "", str(gene_name)).upper()
    return str(gene_name).strip()

def check_gene_completeness(df):
    if df is None or df.empty:
        return pd.DataFrame()

    results = []

    for (acc, sp), group in df.groupby(["Accession", "Species"]):
        cds_group = group[group["Feature"].str.upper() == "CDS"]
        cds_found = set(normalize_feature_name(g, "CDS") for g in cds_group["Gene"].dropna())
        cds_missing = [g for g in CORE_GENES_DEFAULT if g not in cds_found]
        cds_count_str = f"{len(CORE_GENES_DEFAULT) - len(cds_missing)}/{len(CORE_GENES_DEFAULT)}"
        cds_missing_str = ", ".join(cds_missing) if cds_missing else "None"

        trna_group = group[group["Feature"].str.upper() == "TRNA"]
        trna_found = set(normalize_feature_name(g, "TRNA") for g in trna_group["Gene"].dropna())
        trna_missing = [t for t in CORE_TRNAS_DEFAULT if t not in trna_found and t not in LEU_SER]
        # Leu and Ser have two tRNAs each. One whose subtype the file does not state ("trnL") stands for
        # one missing subtype only, never for both; one named subtype never stands for the other.
        for fam in ("trnL", "trnS"):
            absent = [t for t in (fam + "1", fam + "2") if t not in trna_found]
            names = trna_group["Gene"].dropna().map(lambda g: normalize_feature_name(g, "TRNA"))
            unnamed = int((names == fam).sum())
            if unnamed == 0:
                trna_missing += absent
            elif len(absent) > unnamed:
                trna_missing.append(f"{fam}1 or {fam}2")
        trna_missing.sort()
        trna_count_str = f"{len(CORE_TRNAS_DEFAULT) - len(trna_missing)}/{len(CORE_TRNAS_DEFAULT)}"
        trna_missing_str = ", ".join(trna_missing) if trna_missing else "None"

        rrna_group = group[group["Feature"].str.upper() == "RRNA"]
        rrna_found = set(normalize_feature_name(g, "RRNA") for g in rrna_group["Gene"].dropna())
        rrna_missing = [g for g in CORE_RRNAS_DEFAULT if g not in rrna_found]
        rrna_count_str = f"{len(CORE_RRNAS_DEFAULT) - len(rrna_missing)}/{len(CORE_RRNAS_DEFAULT)}"
        rrna_missing_str = ", ".join(rrna_missing) if rrna_missing else "None"

        total_missing = len(cds_missing) + len(trna_missing) + len(rrna_missing)
        status = "Complete ✅" if total_missing == 0 else f"Incomplete ⚠️ (-{total_missing})"

        results.append({
            "Species": sp,
            "Accession": acc,
            "CDS Found": f"{len(cds_group)} (Core: {cds_count_str})",
            "CDS Missing": cds_missing_str,
            "tRNA Found": f"{len(trna_group)} (Core: {trna_count_str})",
            "tRNA Missing": trna_missing_str,
            "rRNA Found": f"{len(rrna_group)} (Core: {rrna_count_str})",
            "rRNA Missing": rrna_missing_str,
            "Overall Status": status
        })

    return pd.DataFrame(results)

def record_genetic_code(rec, default: int = 2) -> int:
    """Genetic code of a record: the most frequent valid /transl_table of its CDS, else `default`."""
    seen = Counter()
    for f in rec.features:
        if f.type == "CDS":
            v = str(f.qualifiers.get("transl_table", [""])[0]).strip()
            if v.isdigit() and int(v) in GENETIC_CODES:
                seen[int(v)] += 1
    return seen.most_common(1)[0][0] if seen else default


def _code_table(row, fallback: dict) -> dict:
    """Codon table of a CDS row (its "Code" column), or `fallback`."""
    try:
        return GENETIC_CODES[int(row.get("Code"))]["table"]
    except (TypeError, ValueError, KeyError):
        return fallback


def _gc_pct(seq: str) -> float:
    """GC% over unambiguous bases (N and IUPAC codes do not count in the denominator)."""
    s = str(seq).upper()
    acgt = sum(s.count(b) for b in "ACGT")
    return round((s.count("G") + s.count("C")) / acgt * 100, 2) if acgt else np.nan


def _row_codons(row, drop_stops: bool = True) -> list:
    """In-frame codons of a CDS row (codon_start and the row's genetic code honoured)."""
    tbl = cu.table(row.get("Code", 2) if hasattr(row, "get") else 2)
    return cu.codons(row.get("Sequence", "") or "", row.get("Codon_start", 1) or 1, tbl, drop_stops)


def parse_gff_to_records(gff_text: str, external_fasta_seqs: dict = None):
    """Parses GFF3 text into standard BioPython SeqRecord objects."""
    if external_fasta_seqs is None:
        external_fasta_seqs = {}

    sequences = dict(external_fasta_seqs)

    if "##FASTA" in gff_text:
        parts = gff_text.split("##FASTA", 1)
        gff_lines = parts[0].splitlines()
        fasta_part = parts[1]
        for rec in SeqIO.parse(io.StringIO(fasta_part), "fasta"):
            sequences[rec.id] = rec.seq
    else:
        gff_lines = gff_text.splitlines()

    records_map = {}

    for line in gff_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 9:
            continue

        seqid, source, ftype, start_str, end_str, score, strand_str, phase, attrs_str = parts[:9]

        try:
            start = int(start_str) - 1
            end = int(end_str)
        except ValueError:
            continue

        strand = 1 if strand_str == "+" else (-1 if strand_str == "-" else 0)

        qualifiers = {}
        for attr in attrs_str.split(";"):
            attr = attr.strip()
            if not attr:
                continue
            if "=" in attr:
                k, v = attr.split("=", 1)
            elif " " in attr:
                k, v = attr.split(" ", 1)
            else:
                k, v = attr, ""
            v = v.strip('"')
            qualifiers.setdefault(k, []).append(v)

        if "gene" not in qualifiers:
            for key in ["Name", "ID", "gene_id", "product", "locus_tag"]:
                if key in qualifiers:
                    qualifiers["gene"] = qualifiers[key]
                    break

        loc = FeatureLocation(start, end, strand=strand)
        feature = SeqFeature(location=loc, type=ftype, qualifiers=qualifiers)

        if seqid not in records_map:
            seq = sequences.get(seqid, Seq(""))
            rec = SeqRecord(seq, id=seqid, name=seqid, description=f"{seqid}")
            rec.annotations["organism"] = seqid
            rec.annotations["accessions"] = [seqid]
            rec.features = []
            records_map[seqid] = rec

        records_map[seqid].features.append(feature)

    for seqid, rec in records_map.items():
        if not rec.seq and seqid in sequences:
            rec.seq = sequences[seqid]

    return list(records_map.values())

def parse_uploaded_files(uploaded_files):
    """Parses GenBank, GFF3, and FASTA files into a list of SeqRecord objects."""
    records = []
    fasta_seqs = {}

    # Pass 1: Parse FASTA files first
    for f in uploaded_files:
        name = f.name.lower()
        if name.endswith((".fasta", ".fa", ".fna")):
            content = f.getvalue().decode("utf-8", errors="replace")
            for rec in SeqIO.parse(io.StringIO(content), "fasta"):
                fasta_seqs[rec.id] = rec.seq

    # Pass 2: Parse GenBank or GFF files
    for f in uploaded_files:
        name = f.name.lower()
        if name.endswith((".fasta", ".fa", ".fna")):
            continue

        content = f.getvalue().decode("utf-8", errors="replace")

        if name.endswith((".gb", ".gbk", ".genbank")) or content.lstrip().startswith("LOCUS"):
            try:
                recs = list(SeqIO.parse(io.StringIO(content), "genbank"))
                records.extend(recs)
            except Exception as e:
                st.warning(f"Error parsing GenBank file {f.name}: {e}")

        elif name.endswith((".gff", ".gff3")) or "##gff-version" in content or "\t" in content:
            recs = parse_gff_to_records(content, fasta_seqs)
            records.extend(recs)

    return records

def extract_features_from_records(seq_records, selected_code_name: str):
    default_code = int(selected_code_name) if str(selected_code_name).isdigit() else 2
    records = []
    species_order_data = []
    lengths = []

    for rec in seq_records:
        infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say
        # the genetic code stated in the file (/transl_table) wins; the page's choice is the fallback
        code_id = record_genetic_code(rec, default_code)
        code_table = cu.table(code_id)
        organism = rec.annotations.get("organism")
        accession_list = rec.annotations.get("accessions")
        accession = accession_list[0] if accession_list else rec.id
        species = accession.replace("_", " ") if not organism or str(organism).strip() in ["", "."] else str(organism).replace("_", " ")

        taxonomy = rec.annotations.get("taxonomy", [])
        category_annotation = taxonomy[0] if isinstance(taxonomy, list) and len(taxonomy) > 0 else species

        try:
            seq_length = len(rec.seq) if rec.seq else 0
            rec_seq_str = str(rec.seq) if rec.seq else ""
        except (UndefinedSequenceError, AttributeError):
            seq_length = 0
            rec_seq_str = ""

        lengths.append(seq_length)

        features_list = []
        has_explicit_features = any(f.type.lower() in ["cds", "trna", "rrna"] for f in rec.features)

        for feature in rec.features:
            raw_type = feature.type.lower()
            if raw_type == "gene" and has_explicit_features:
                continue

            ftype = identify_feature_type(feature)
            if ftype not in ["CDS", "tRNA", "rRNA", "D-loop"]:
                continue

            gene_qual = feature.qualifiers.get("gene", [None])[0]
            prod_qual = feature.qualifiers.get("product", [None])[0]
            note_qual = feature.qualifiers.get("note", [None])[0]
            anticodon_qual = feature.qualifiers.get("anticodon", [None])[0]
            name_qual = feature.qualifiers.get("Name", [None])[0]
            id_qual = feature.qualifiers.get("ID", [None])[0]
            category_qual = feature.qualifiers.get("category", [None])[0] or feature.qualifiers.get("group", [None])[0]

            category = str(category_qual).strip() if category_qual else str(category_annotation).strip()

            raw_gene_name = gene_qual or prod_qual or note_qual or anticodon_qual or name_qual or id_qual or "Unknown"
            # shared normalizer first: it reads /anticodon, /codon_recognized and HGNC names, so
            # Leu/Ser tRNAs get the right subtype (trnL1/L2, trnS1/S2)
            std_name = feature_name(feature)
            normalized_gene = normalize_feature_name(
                std_name if (std_name in ALL_GENES or std_name in LEU_SER) else raw_gene_name, ftype
            )

            features_list.append({
                "name": str(normalized_gene) if normalized_gene else None,
                "start": int(feature.location.start),
                "end": int(feature.location.end),
                "strand": feature.location.strand,
                "type": ftype.lower()
            })

            strand = "+" if feature.location.strand == 1 else "-"
            start, end = int(feature.location.start), int(feature.location.end)

            seq_str = ""
            if rec.seq and len(rec.seq) > 0:
                try:
                    seq = feature.extract(rec.seq)
                    seq_str = str(seq).upper()
                except Exception:
                    seq_str = ""

            gc_pct = _gc_pct(seq_str) if seq_str else np.nan
            codon_start = 1
            enc_sun = None

            if ftype == "CDS" and seq_str:
                try:
                    codon_start = int(feature.qualifiers.get("codon_start", [1])[0])
                except ValueError:
                    codon_start = 1
                cods = cu.codons(seq_str, codon_start, code_table)
                gc3s = cu.gc3s(cods, code_table)
                enc = cu.enc_wright(cods, code_table)
                enc_sun = cu.enc_sun(cods, code_table)
                c_start_offset = codon_start - 1

                if len(seq_str) >= c_start_offset + 3:
                    start_codon = seq_str[c_start_offset : c_start_offset + 3]
                else:
                    start_codon = None

                seq_in_frame = seq_str[c_start_offset:]
                num_bases = len(seq_in_frame)
                if num_bases >= 3:
                    remainder = num_bases % 3
                    if remainder == 0:
                        stop_codon = seq_in_frame[-3:]
                    else:
                        stop_codon = f"{seq_in_frame[-remainder:]} (Partial)"
                else:
                    stop_codon = None
            else:
                gc3s = None
                enc = None
                start_codon = None
                stop_codon = None

            records.append({
                "Accession": accession,
                "Species": species,
                "Category": category,
                "Feature": ftype,
                "Gene": normalized_gene,
                "Strand": strand,
                "Start": start,
                "End": end,
                "Length": len(seq_str) if seq_str else (end - start),
                "GC%": gc_pct,
                "GC3s": gc3s,
                "ENc": enc,
                "ENc (Sun 2013)": enc_sun,
                "Codon_start": codon_start,
                "Code": code_id,
                "Start codon": start_codon,
                "Stop codon": stop_codon,
                "Sequence": seq_str
            })

        species_order_data.append({
            "name": species,
            "accession": accession,
            "category": category_annotation,
            "features": features_list,
            "sequence": rec_seq_str,
            "length": seq_length
        })

    df = pd.DataFrame(records)
    max_len = max(lengths) if lengths else 0
    min_len = min(lengths) if lengths else 0
    return df, species_order_data, max_len, min_len


# ==========================================
# 2. MODULE 2: RSCU ANALYSIS
# ==========================================

def get_or_compute_rscu(cds_features, selected_code_name):
    if cds_features is None or cds_features.empty:
        return None

    if "rscu_df" not in st.session_state or st.session_state["rscu_df"] is None:
        genetic_code_table = GENETIC_CODES[selected_code_name]["table"]
        rscu_df = compute_rscu(cds_features, genetic_code_table=genetic_code_table)
        if rscu_df is not None and not rscu_df.empty:
            if "Category" not in rscu_df.columns:
                if "Category" in cds_features.columns:
                    if "Accession" in rscu_df.columns and "Accession" in cds_features.columns:
                        cat_map = cds_features.groupby("Accession")["Category"].first().to_dict()
                        rscu_df["Category"] = rscu_df["Accession"].map(cat_map).fillna(rscu_df["Species"])
                    else:
                        cat_map = cds_features.groupby("Species")["Category"].first().to_dict()
                        rscu_df["Category"] = rscu_df["Species"].map(cat_map).fillna(rscu_df["Species"])
                else:
                    rscu_df["Category"] = rscu_df["Species"]
        st.session_state["rscu_df"] = rscu_df
        st.session_state["computed_code_name"] = selected_code_name

    return st.session_state["rscu_df"]


def plot_rscu_bar_from_table(df_agg):
    aas = sorted(df_agg["AminoAcid"].dropna().unique())

    aa_codons = {}
    for aa in aas:
        codons = sorted(df_agg[df_agg["AminoAcid"] == aa]["Codon"].unique())
        aa_codons[aa] = codons

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.72, 0.28], vertical_spacing=0.02)

    for i, aa in enumerate(aas):
        for j, codon in enumerate(aa_codons[aa]):
            sub = df_agg[(df_agg["AminoAcid"] == aa) & (df_agg["Codon"] == codon)]
            if sub.empty or pd.isna(sub["RSCU"].values[0]):
                continue
            value = float(sub["RSCU"].values[0])
            fig.add_trace(go.Bar(x=[i], y=[value],
                                 marker_color=COLOR_PALETTE[j % len(COLOR_PALETTE)],
                                 showlegend=False,
                                 hovertemplate=f"Codon: {codon}<br>RSCU: {value:.2f}<extra></extra>"),
                          row=1, col=1)

    block_height = 1.1
    padding = 1
    block_half = 0.45
    max_blocks = max(len(v) for v in aa_codons.values())

    for i, aa in enumerate(aas):
        fig.add_annotation(
            x=i, y=-0.25, text=AA_3LETTER.get(aa, aa), showarrow=False,
            font=dict(size=13), xref="x", yref="y2"
        )
        codons_with_data = [c for c in aa_codons[aa] if not df_agg[(df_agg['AminoAcid'] == aa) & (df_agg['Codon'] == c)].empty]
        for j, codon in enumerate(codons_with_data):
            y0 = -(padding + (j + 1) * block_height)
            y1 = -(padding + j * block_height)
            fig.add_shape(type="rect", x0=i - block_half, x1=i + block_half,
                          y0=y0, y1=y1, xref="x", yref="y2",
                          fillcolor=COLOR_PALETTE[j % len(COLOR_PALETTE)],
                          line=dict(width=0), opacity=1.0)
            fig.add_annotation(x=i, y=(y0 + y1)/2, text=codon,
                               showarrow=False, font=dict(color="white", size=12),
                               xref="x", yref="y2")

    fig.update_layout(
        title="📊 RSCU — Codon Usage Stacked by Amino Acid",
        template="simple_white",
        barmode="stack",
        height=880, width=950,
        margin=dict(l=80, r=40, t=80, b=160),
        showlegend=False,
    )
    fig.update_yaxes(row=2, visible=False,
                     range=[-(padding + (max_blocks + 1) * block_height), 0])
    return fig


# ==========================================
# 3. MODULE 3: STATISTICAL ANALYSIS & GENE-BASED RSCU / AA USAGE
# ==========================================

def compute_aa_usage_per_gene(cds_df, selected_code_name):
    """Calculates mean and std of amino acid usage percentage per gene (CDS)."""
    if cds_df is None or cds_df.empty:
        return pd.DataFrame()

    code_data = GENETIC_CODES.get(selected_code_name, {})
    table = code_data.get("table", {}) if isinstance(code_data, dict) else {}
    if not table:
        first_key = list(GENETIC_CODES.keys())[0]
        table = GENETIC_CODES[first_key]["table"]

    records = []
    for _, row in cds_df.iterrows():
        seq = str(row.get("Sequence", "")).upper()
        gene = str(row.get("Gene", "")).upper().strip()
        species = row.get("Species", "Unknown")

        if not seq or gene in ["NONE", "NAN", "UNKNOWN", ""]:
            continue

        row_table = _code_table(row, table)
        codons = cu.codons(seq, row.get("Codon_start", 1) or 1, cu.table(int(row.get("Code", 2) or 2)))
        if not codons:
            continue

        aa_counts = Counter()
        total_aa = 0
        for c in codons:
            aa = row_table.get(c)
            if aa and aa != "*":
                aa_counts[aa] += 1
                total_aa += 1

        if total_aa == 0:
            continue

        for aa, count in aa_counts.items():
            pct = (count / total_aa) * 100
            records.append({
                "Species": species,
                "Gene": gene,
                "AminoAcid": aa,
                "AA_3L": AA_3LETTER.get(aa, aa),
                "Usage_Pct": pct
            })

    if not records:
        return pd.DataFrame()

    df_usage = pd.DataFrame(records)

    stats_df = (
        df_usage.groupby(["Gene", "AminoAcid", "AA_3L"])["Usage_Pct"]
        .agg(Mean_Usage="mean", Std_Usage="std", N="count")
        .reset_index()
    )
    stats_df["Std_Usage"] = stats_df["Std_Usage"].fillna(0)
    return stats_df

# Amino acids grouped by side-chain property (used to order/label the AA usage heatmap)
AA_PROPERTY_GROUPS = [
    ("Aliphatic", ["A", "V", "L", "I", "M"]),
    ("Aromatic", ["F", "W", "Y"]),
    ("Special", ["G", "P", "C"]),
    ("Polar", ["S", "T", "N", "Q"]),
    ("Basic (+)", ["K", "R", "H"]),
    ("Acidic (−)", ["D", "E"]),
]


def plot_aa_usage_per_gene(stats_df, selected_genes=None, color_by="Mean"):
    """Heatmap gene x amino acid. Each cell shows mean ± SD of the amino acid usage (%)
    across species; colour encodes the mean (or the SD, with color_by="Std").
    Amino acids are grouped by side-chain property; genes follow the canonical order."""
    if stats_df is None or stats_df.empty:
        return None

    df = stats_df.copy()
    if selected_genes:
        df = df[df["Gene"].isin(selected_genes)]
    if df.empty:
        return None
    if "N" not in df.columns:
        df["N"] = np.nan

    # Gene order: canonical PCGs first, then anything else alphabetically
    genes_present = df["Gene"].unique().tolist()
    gene_order = [g for g in CORE_GENES_DEFAULT if g in genes_present] + \
                 sorted(g for g in genes_present if g not in CORE_GENES_DEFAULT)

    # AA order: by property group, then any unexpected symbol
    aa_present = set(df["AminoAcid"].unique())
    groups = [(name, [a for a in aas if a in aa_present]) for name, aas in AA_PROPERTY_GROUPS]
    groups = [(name, aas) for name, aas in groups if aas]
    known = {a for _, aas in groups for a in aas}
    others = sorted(aa_present - known)
    if others:
        groups.append(("Other", others))
    aa_order = [a for _, aas in groups for a in aas]

    def grid(col):
        return (df.pivot_table(index="Gene", columns="AminoAcid", values=col, aggfunc="first")
                  .reindex(index=gene_order, columns=aa_order))

    mean_m = grid("Mean_Usage").fillna(0.0)
    std_m = grid("Std_Usage").fillna(0.0)
    n_m = grid("N")

    z = std_m.values if color_by == "Std" else mean_m.values
    text = np.array([[f"{m:.1f}<br>±{sd:.1f}" for m, sd in zip(mr, sr)]
                     for mr, sr in zip(mean_m.values, std_m.values)], dtype=object)
    custom = np.dstack([
        mean_m.values, std_m.values,
        np.nan_to_num(n_m.values.astype(float), nan=0.0),
        np.array([[AA_3LETTER.get(a, a) for a in aa_order]] * len(gene_order), dtype=object),
    ])

    x_pos = list(range(len(aa_order)))
    colorbar_title = "SD (%)" if color_by == "Std" else "Mean usage (%)"
    fig = go.Figure(go.Heatmap(
        z=z, x=x_pos, y=gene_order,
        text=text, texttemplate="%{text}", textfont=dict(size=10),
        customdata=custom,
        hovertemplate=("Gene: %{y}<br>Amino acid: %{customdata[3]}<br>"
                       "Mean: %{customdata[0]:.2f}%<br>SD: %{customdata[1]:.2f}%<br>"
                       "N species: %{customdata[2]:.0f}<extra></extra>"),
        colorscale="YlGnBu",
        colorbar=dict(title=colorbar_title),
        xgap=1, ygap=1,
    ))

    # Property-group brackets above the heatmap
    shapes, annotations = [], []
    i = 0
    for name, aas in groups:
        i0, i1 = i, i + len(aas) - 1
        shapes.append(dict(type="line", xref="x", yref="paper", x0=i0 - 0.45, x1=i1 + 0.45,
                           y0=1.02, y1=1.02, line=dict(color="#333", width=2)))
        annotations.append(dict(x=(i0 + i1) / 2, y=1.03, xref="x", yref="paper", text=name,
                                showarrow=False, yanchor="bottom", font=dict(size=11, color="#333")))
        i = i1 + 1

    cell_w, cell_h = 52, 38
    width = max(950, 90 + 140 + cell_w * len(aa_order))
    height = max(350, 150 + cell_h * len(gene_order))
    fig.update_layout(
        title=dict(text="Amino Acid Usage per Gene (CDS): mean ± SD across species (%)", y=0.98),
        xaxis=dict(tickmode="array", tickvals=x_pos,
                   ticktext=[f"{AA_3LETTER.get(a, a)}<br>({a})" for a in aa_order],
                   showgrid=False, ticks="", side="bottom"),
        yaxis=dict(autorange="reversed", showgrid=False, ticks=""),
        shapes=shapes, annotations=annotations,
        width=width, height=height,
        margin=dict(l=90, r=40, t=100, b=60),
        template="simple_white",
    )
    return fig

def _synonymous(rscu_df: pd.DataFrame) -> pd.DataFrame:
    """Rows with a defined RSCU of amino acids with more than one codon (a single-codon amino
    acid always has RSCU = 1, and an absent amino acid has no RSCU)."""
    df = rscu_df.dropna(subset=["RSCU"])
    if "Degeneracy" in df.columns:
        df = df[df["Degeneracy"] > 1]
    return df.copy()


def classify_codon_usage(rscu_df: pd.DataFrame, group_col: str = "Species") -> pd.DataFrame:
    if rscu_df is None or rscu_df.empty:
        return pd.DataFrame()
    if group_col not in rscu_df.columns:
        group_col = "Species"
    def classify_row(x):
        if x < 0.6:
            return "Under"
        if x <= 1.6:
            return "Neutral"
        return "Over"
    df = _synonymous(rscu_df)
    df["Class"] = df["RSCU"].apply(classify_row)
    count_df = df.groupby([group_col, "Class"]).size().unstack(fill_value=0)
    prop_df = count_df.div(count_df.sum(axis=1), axis=0).reset_index()
    for col in ["Under", "Neutral", "Over"]:
        if col not in prop_df.columns:
            prop_df[col] = 0.0
    return prop_df[[group_col, "Under", "Neutral", "Over"]]

def plot_codon_usage_classification_horizontal(rscu_df: pd.DataFrame, group_col: str = "Species"):
    data = classify_codon_usage(rscu_df, group_col=group_col)
    if data.empty:
        raise ValueError("No RSCU data available for classification plot.")
    if group_col not in data.columns:
        group_col = "Species"
    melted = data.melt(id_vars=group_col, var_name="Category", value_name="Proportion")
    color_map = {"Under": "#2B6CB0", "Neutral": "#A0AEC0", "Over": "#DD6B20"}
    fig = px.bar(
        melted,
        y=group_col,
        x="Proportion",
        color="Category",
        orientation="h",
        color_discrete_map=color_map,
        title=f"Codon Usage Classification per {group_col}",
    )
    fig.update_layout(
        template="simple_white",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Lato, sans-serif", size=13),
        legend_title_text="Classification",
        xaxis_title="Proportion of Codons",
        yaxis_title=group_col,
        barmode="stack",
        width=950,
        height=500,
        margin=dict(l=160, r=40, t=80, b=40),
    )
    return fig

def get_gene_codon_classification_table(rscu_df):
    if rscu_df is None or rscu_df.empty or "Gene" not in rscu_df.columns:
        return None, None

    df = _synonymous(rscu_df)
    df["Gene"] = df["Gene"].astype(str).str.upper()

    gene_codon_avg = (
        df.groupby(["Gene", "AminoAcid", "Codon"])["RSCU"]
        .mean()
        .reset_index()
    )

    def classify(val):
        if val < 0.6:
            return "Under"
        elif val <= 1.6:
            return "Neutral"
        return "Over"

    gene_codon_avg["Class"] = gene_codon_avg["RSCU"].apply(classify)

    summary = (
        gene_codon_avg.groupby(["Gene", "Class"])
        .size()
        .unstack(fill_value=0)
    )

    for col in ["Under", "Neutral", "Over"]:
        if col not in summary.columns:
            summary[col] = 0

    summary["Total_Codons"] = summary.sum(axis=1)
    summary["% Under"] = (summary["Under"] / summary["Total_Codons"] * 100).round(2)
    summary["% Neutral"] = (summary["Neutral"] / summary["Total_Codons"] * 100).round(2)
    summary["% Over"] = (summary["Over"] / summary["Total_Codons"] * 100).round(2)

    return gene_codon_avg, summary.reset_index()

def plot_gene_codon_classification_bar(summary_df):
    melted = summary_df.melt(
        id_vars="Gene",
        value_vars=["Under", "Neutral", "Over"],
        var_name="Category",
        value_name="Count"
    )
    color_map = {"Under": "#3182CE", "Neutral": "#CBD5E0", "Over": "#DD6B20"}

    fig = px.bar(
        melted,
        y="Gene",
        x="Count",
        color="Category",
        orientation="h",
        color_discrete_map=color_map,
        title="Codon Usage Classification per Gene (Total Count)",
        text="Count"
    )
    fig.update_layout(
        template="simple_white",
        barmode="stack",
        height=max(400, 30 * len(summary_df["Gene"].unique())),
        xaxis_title="Number of Codon Types",
        yaxis_title="Gene",
        legend_title="RSCU Category"
    )
    return fig

def _bh(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q); NaN stays NaN."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        order = np.argsort(pv)
        ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        out = np.empty_like(pv)
        out[order] = np.minimum(ranked, 1.0)
        q[ok] = out
    return q


def compute_anova_kruskal_by_codon(rscu_df: pd.DataFrame, group_col: str = "Species") -> pd.DataFrame:
    if rscu_df is None or rscu_df.empty:
        raise ValueError("Empty RSCU DataFrame for statistical tests.")
    if group_col not in rscu_df.columns:
        group_col = "Species"
    results = []
    for codon, df_cod in _synonymous(rscu_df).groupby("Codon"):
        grouped = df_cod.groupby(group_col)["RSCU"].apply(list)
        groups = [vals for vals in grouped if len(vals) > 1]
        if len(groups) < 2:
            continue
        try:
            f_stat, p_anova = stats.f_oneway(*groups)
        except Exception:
            f_stat, p_anova = np.nan, np.nan
        try:
            h_stat, p_kw = stats.kruskal(*groups)
        except Exception:
            h_stat, p_kw = np.nan, np.nan
        results.append({
            "Codon": codon,
            "ANOVA_F": float(f_stat) if not np.isnan(f_stat) else np.nan,
            "ANOVA_p": float(p_anova) if not np.isnan(p_anova) else np.nan,
            "Kruskal_H": float(h_stat) if not np.isnan(h_stat) else np.nan,
            "Kruskal_p": float(p_kw) if not np.isnan(p_kw) else np.nan,
        })
    if not results:
        return pd.DataFrame(columns=["Codon", "ANOVA_F", "ANOVA_p", "ANOVA_q (BH)", "Kruskal_H", "Kruskal_p",
                                     "Kruskal_q (BH)", "Significant (q<0.05)"])
    df_res = pd.DataFrame(results)
    # one test per codon: Benjamini-Hochberg false discovery rate across codons
    df_res["ANOVA_q (BH)"] = _bh(df_res["ANOVA_p"])
    df_res["Kruskal_q (BH)"] = _bh(df_res["Kruskal_p"])
    df_res["Significant (q<0.05)"] = np.where((df_res["ANOVA_q (BH)"] < 0.05) | (df_res["Kruskal_q (BH)"] < 0.05),
                                              "✅", "❌")
    df_res = df_res[["Codon", "ANOVA_F", "ANOVA_p", "ANOVA_q (BH)", "Kruskal_H", "Kruskal_p", "Kruskal_q (BH)",
                     "Significant (q<0.05)"]]
    df_res = df_res.sort_values(by="Kruskal_p", na_position="last")
    return df_res

def species_pair_rscu_differences(rscu_df: pd.DataFrame, group_col: str = "Species") -> pd.DataFrame:
    if group_col not in rscu_df.columns:
        group_col = "Species"
    mean_rscu = rscu_df.groupby([group_col, "Codon"])["RSCU"].mean().unstack(fill_value=0)
    group_pairs = list(itertools.combinations(mean_rscu.index, 2))
    diffs = []
    col1_name = f"{group_col} 1"
    col2_name = f"{group_col} 2"
    for g1, g2 in group_pairs:
        diff = (mean_rscu.loc[g1] - mean_rscu.loc[g2]).abs()
        max_diff_codon = diff.idxmax()
        max_diff_value = diff.max()
        diffs.append({
            col1_name: g1,
            col2_name: g2,
            "Codon with max difference": max_diff_codon,
            "Max difference value": max_diff_value
        })
    return pd.DataFrame(diffs).sort_values("Max difference value", ascending=False)

def clustering_codons_heatmap(rscu_df: pd.DataFrame, group_col: str = "Species"):
    """Heatmap of mean RSCU (groups x codons) with codons ordered by Ward clustering.
    Below the codon labels, each run of adjacent codons coding the same amino acid is
    underlined by a bracket line with the one-letter code under it; the codon dendrogram
    is drawn (inverted) underneath. Width grows with the number of codons so every codon
    gets its own label."""
    if group_col not in rscu_df.columns:
        group_col = "Species"
    pivot = (
        rscu_df.groupby([group_col, "Codon"])["RSCU"]
              .mean()
              .reset_index()
              .pivot(index=group_col, columns="Codon", values="RSCU")
              .fillna(0)
    )
    data = pivot.values
    row_labels = [str(r) for r in pivot.index.tolist()]
    col_labels = pivot.columns.tolist()
    n_cols = len(col_labels)
    if n_cols < 2:
        raise ValueError("At least 2 codons are required for clustering.")

    col_linkage = linkage(pdist(data.T, metric='euclidean'), method='ward')
    col_dendro = dendrogram(col_linkage, no_plot=True, labels=col_labels)
    col_order = col_dendro['leaves']

    data_ordered = data[:, col_order]
    col_labels_ordered = [col_labels[i] for i in col_order]
    x_pos = list(range(n_cols))

    # Codon -> one-letter amino acid (most frequent assignment, in case of mixed codes)
    codon_aa = {}
    if "AminoAcid" in rscu_df.columns:
        codon_aa = (
            rscu_df.dropna(subset=["AminoAcid"])
                   .groupby("Codon")["AminoAcid"]
                   .agg(lambda v: v.astype(str).str.strip().str.upper().mode().iat[0])
                   .to_dict()
        )
    aa_ordered = [codon_aa.get(c, "?") for c in col_labels_ordered]
    aa_runs = []  # (aa, first_idx, last_idx) for runs of adjacent codons with the same AA
    for i, aa in enumerate(aa_ordered):
        if aa_runs and aa_runs[-1][0] == aa:
            aa_runs[-1][2] = i
        else:
            aa_runs.append([aa, i, i])

    # ---- Vertical layout in pixels (plot area, top to bottom) ----
    heat_h = max(300, 25 * len(row_labels))
    codon_lbl_h = 34      # rotated codon tick labels
    aa_line_gap = 6       # space between codon labels and AA bracket line
    aa_lbl_h = 20         # one-letter AA codes
    gap_dendro = 8
    dendro_h = 170
    plot_h = heat_h + codon_lbl_h + aa_line_gap + aa_lbl_h + gap_dendro + dendro_h

    def y_paper(px_from_top):
        return 1.0 - px_from_top / plot_h

    heat_domain = [y_paper(heat_h), 1.0]
    dendro_domain = [0.0, dendro_h / plot_h]
    y_aa_line = y_paper(heat_h + codon_lbl_h + aa_line_gap)
    y_aa_text = y_paper(heat_h + codon_lbl_h + aa_line_gap + 3)

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=data_ordered,
            x=x_pos,
            y=row_labels,
            customdata=np.array([[f"{c} ({a})" for c, a in zip(col_labels_ordered, aa_ordered)]] * len(row_labels),
                                dtype=object),
            hovertemplate=f"{group_col}: %{{y}}<br>Codon: %{{customdata}}<br>Mean RSCU: %{{z:.3f}}<extra></extra>",
            colorscale='RdYlBu_r',
            colorbar=dict(title='Mean RSCU', len=heat_h / plot_h,
                          y=(heat_domain[0] + heat_domain[1]) / 2, yanchor='middle'),
            hoverongaps=False,
            xaxis='x', yaxis='y',
        )
    )

    # Dendrogram (inverted): scipy places leaves at x = 5, 15, 25, ... -> columns 0, 1, 2, ...
    for xs, ys in zip(col_dendro['icoord'], col_dendro['dcoord']):
        fig.add_trace(
            go.Scatter(
                x=[(x - 5.0) / 10.0 for x in xs], y=ys,
                mode='lines', line=dict(color='#444', width=1),
                hoverinfo='skip', showlegend=False,
                xaxis='x2', yaxis='y2',
            )
        )

    # Amino-acid brackets + one-letter codes below the codon labels
    shapes, annotations = [], []
    for aa, i0, i1 in aa_runs:
        shapes.append(dict(
            type='line', xref='x', yref='paper',
            x0=i0 - 0.4, x1=i1 + 0.4, y0=y_aa_line, y1=y_aa_line,
            line=dict(color='#222', width=2),
        ))
        annotations.append(dict(
            x=(i0 + i1) / 2, y=y_aa_text, xref='x', yref='paper',
            text=f"<b>{aa}</b>", showarrow=False, yanchor='top',
            font=dict(size=11, family='monospace', color='#222'),
        ))

    px_per_codon = 18
    longest_row = max((len(r) for r in row_labels), default=10)
    left_margin = min(320, max(100, 7 * longest_row + 20))
    width = max(950, left_margin + 120 + px_per_codon * n_cols)
    margin = dict(l=left_margin, r=40, t=60, b=20)
    x_range = [-0.5, n_cols - 0.5]

    fig.update_layout(
        title=f'Clustered Heatmap of Codons across {group_col} (Euclidean Distance, Ward linkage)',
        xaxis=dict(
            domain=[0, 1], anchor='y', range=x_range,
            tickmode='array', tickvals=x_pos, ticktext=col_labels_ordered,
            tickangle=-90, tickfont=dict(size=10, family='monospace'),
            showgrid=False, ticks='',
        ),
        yaxis=dict(
            domain=heat_domain, anchor='x', autorange='reversed',
            tickmode='array', tickvals=row_labels,
            # species names in italics (other grouping variables, e.g. Gene, stay upright)
            ticktext=[f"<i>{r}</i>" for r in row_labels] if group_col == "Species" else row_labels,
        ),
        xaxis2=dict(
            domain=[0, 1], anchor='y2', matches='x', range=x_range,
            showticklabels=False, ticks='', showline=False, showgrid=False, zeroline=False,
        ),
        yaxis2=dict(domain=dendro_domain, anchor='x2', autorange='reversed',
                    title_text='Ward distance', showgrid=False, zeroline=False),
        shapes=shapes,
        annotations=annotations,
        height=plot_h + margin['t'] + margin['b'],
        width=width,
        margin=margin,
        template='simple_white',
    )
    return fig


# ==========================================
# 4. MODULE 4: NEUTRALITY & PR2 DEVIATION ANALYSIS
# ==========================================

def compute_gc_positions(df):
    df = df.copy()
    gc1_list, gc2_list, gc3_list, gc12_list = [], [], [], []
    a3_list, t3_list, g3_list, c3_list = [], [], [], []

    for _, row in df.iterrows():
        cods = _row_codons(row)
        if not cods:
            gc1_list.append(np.nan); gc2_list.append(np.nan); gc3_list.append(np.nan); gc12_list.append(np.nan)
            a3_list.append(np.nan); t3_list.append(np.nan); g3_list.append(np.nan); c3_list.append(np.nan)
            continue

        pos1 = [c[0] for c in cods]
        pos2 = [c[1] for c in cods]
        pos3 = [c[2] for c in cods]

        gc1 = (pos1.count("G") + pos1.count("C")) / len(pos1)
        gc2 = (pos2.count("G") + pos2.count("C")) / len(pos2)
        gc3 = (pos3.count("G") + pos3.count("C")) / len(pos3)
        gc12 = (gc1 + gc2) / 2

        gc1_list.append(gc1)
        gc2_list.append(gc2)
        gc3_list.append(gc3)
        gc12_list.append(gc12)

        # PR2 (Sueoka 1995): third positions of fourfold-degenerate codon families only, where
        # every base keeps the amino acid and the A/T and G/C balance reflects mutation alone
        ff = cu.fourfold_third(cods, cu.table(row.get("Code", 2)))
        n4 = sum(ff.values())
        for lst, b in ((a3_list, "A"), (t3_list, "T"), (g3_list, "G"), (c3_list, "C")):
            lst.append(ff[b] / n4 if n4 else np.nan)

    df_out = df.copy()
    df_out["GC1"] = gc1_list
    df_out["GC2"] = gc2_list
    df_out["GC3"] = gc3_list
    df_out["GC12"] = gc12_list
    df_out["A3"] = a3_list
    df_out["T3"] = t3_list
    df_out["G3"] = g3_list
    df_out["C3"] = c3_list

    return df_out

def compute_pr2_gene_deviation(cds_df):
    df_calc = compute_gc_positions(cds_df)
    df_calc = df_calc.dropna(subset=["A3", "T3", "G3", "C3"]).copy()
    df_calc["Gene"] = df_calc["Gene"].astype(str).str.upper()

    with np.errstate(divide="ignore", invalid="ignore"):
        df_calc["G3_GC"] = df_calc["G3"] / (df_calc["G3"] + df_calc["C3"])
        df_calc["A3_AT"] = df_calc["A3"] / (df_calc["A3"] + df_calc["T3"])
    df_calc = df_calc.replace([np.inf, -np.inf], np.nan).dropna(subset=["G3_GC", "A3_AT"])

    df_calc["Deviation_D"] = np.sqrt(
        (df_calc["G3_GC"] - 0.5) ** 2 + (df_calc["A3_AT"] - 0.5) ** 2
    )

    gene_summary = (
        df_calc.groupby("Gene")
        .agg(
            Mean_G3_GC=("G3_GC", "mean"),
            Mean_A3_AT=("A3_AT", "mean"),
            Mean_Deviation_D=("Deviation_D", "mean"),
            Std_Deviation_D=("Deviation_D", "std")
        )
        .reset_index()
        .sort_values(by="Mean_Deviation_D", ascending=False)
    )

    return df_calc, gene_summary

def plot_pr2_by_gene(df_calc, selected_genes=None):
    df_filtered = df_calc.copy()
    if selected_genes:
        df_filtered = df_filtered[df_filtered["Gene"].isin(selected_genes)]

    fig = px.scatter(
        df_filtered,
        x="G3_GC",
        y="A3_AT",
        color="Gene",
        hover_data=["Species", "Deviation_D"],
        opacity=0.8,
        title="PR2 Plot (A3/(A3+T3) vs G3/(G3+C3)) Grouped by Gene",
        template="simple_white"
    )

    fig.add_shape(type="line", x0=0.5, x1=0.5, y0=0, y1=1, line=dict(dash="dash", color="gray", width=1))
    fig.add_shape(type="line", x0=0, x1=1, y0=0.5, y1=0.5, line=dict(dash="dash", color="gray", width=1))

    fig.add_trace(go.Scatter(
        x=[0.5], y=[0.5], mode="markers+text",
        marker=dict(size=12, color="black", symbol="x"),
        text=["Center (0.5, 0.5)"],
        textposition="top right",
        name="Neutral Center"
    ))

    fig.update_layout(
        xaxis=dict(range=[0, 1], title="G3 / (G3 + C3)"),
        yaxis=dict(range=[0, 1], title="A3 / (A3 + T3)"),
        height=600
    )
    return fig

def plot_gene_deviation_ranking(gene_summary, selected_genes=None):
    df_filtered = gene_summary.copy()
    if selected_genes:
        df_filtered = df_filtered[df_filtered["Gene"].isin(selected_genes)]

    fig = px.bar(
        df_filtered,
        x="Mean_Deviation_D",
        y="Gene",
        orientation="h",
        color="Mean_Deviation_D",
        color_continuous_scale="Reds",
        title="Gene Bias Deviation Ranking (Euclidean Distance D from Center 0.5, 0.5)",
        labels={"Mean_Deviation_D": "Mean Distance (D)", "Gene": "Gene"},
        text_auto=".4f"
    )
    fig.update_layout(
        template="simple_white",
        yaxis=dict(autorange="reversed"),
        height=max(400, 30 * len(df_filtered))
    )
    return fig

def plot_neutrality_plot(df, group_col: str = "Species"):
    if group_col not in df.columns:
        group_col = "Species"
    df = compute_gc_positions(df).dropna(subset=["GC3", "GC12"])
    slope, intercept, r, p, _ = linregress(df["GC3"], df["GC12"])
    xs = np.linspace(0, 1, 200)
    ys = intercept + slope * xs

    fig = px.scatter(df, x="GC3", y="GC12", color=group_col, opacity=0.8,
                     title=f"Neutrality Plot (GC12 vs GC3) by {group_col}", template="simple_white")
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="black"), name="Regression"))
    fig.update_layout(width=950, height=600)

    caption = (
        "Interpretation (Sueoka 1988): the slope of GC12 on GC3 estimates the relative contribution "
        "of mutation pressure (slope = 1: neutral, mutation only; slope = 0: complete selective constraint)."
    )
    fig.add_annotation(
        x=0.5, y=-0.15, xref="paper", yref="paper", showarrow=False,
        text=caption, font=dict(size=11), align="center"
    )
    return fig, slope, p, r ** 2

def plot_neutrality_multi_panel(df, cols_per_row=3, group_col: str = "Species"):
    if group_col not in df.columns:
        group_col = "Species"
    df_calc = compute_gc_positions(df).dropna(subset=["GC3", "GC12"])
    group_list = sorted(df_calc[group_col].unique())
    n_sp = len(group_list)

    if n_sp == 0:
        return None

    rows = (n_sp + cols_per_row - 1) // cols_per_row

    fig = make_subplots(
        rows=rows,
        cols=cols_per_row,
        subplot_titles=[str(g) for g in group_list],
        vertical_spacing=0.12,
        horizontal_spacing=0.06
    )

    for idx, grp in enumerate(group_list):
        r = (idx // cols_per_row) + 1
        c = (idx % cols_per_row) + 1

        sub_df = df_calc[df_calc[group_col] == grp]

        fig.add_trace(
            go.Scatter(
                x=sub_df["GC3"],
                y=sub_df["GC12"],
                mode="markers",
                marker=dict(size=7),
                name=str(grp),
                text=sub_df["Gene"],
                hovertemplate="Gene: %{text}<br>GC3: %{x:.3f}<br>GC12: %{y:.3f}",
                showlegend=False
            ),
            row=r, col=c
        )

        if len(sub_df) >= 2:
            slope, intercept, r_val, p_val, _ = linregress(sub_df["GC3"], sub_df["GC12"])
            xs = np.linspace(sub_df["GC3"].min(), sub_df["GC3"].max(), 50)
            ys = intercept + slope * xs

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color="crimson", dash="dash", width=1.5),
                    name=f"Relation ({grp})",
                    hovertemplate=f"Slope={slope:.4f}, p={p_val:.4e}",
                    showlegend=False
                ),
                row=r, col=c
            )

            label_text = f"Slope = {slope:.4f}<br>p = {p_val:.4e}"
            fig.add_annotation(
                x=0.05, y=0.95,
                xref="x domain", yref="y domain",
                text=label_text,
                showarrow=False,
                font=dict(size=10, color="black"),
                align="left",
                bgcolor="rgba(255, 255, 255, 0.85)",
                bordercolor="gray",
                borderwidth=1,
                row=r, col=c
            )

        fig.update_xaxes(title_text="GC3", range=[0, 1], row=r, col=c)
        fig.update_yaxes(title_text="GC12", range=[0, 1], row=r, col=c)

    fig.update_layout(
        title_text=f"Multi-Panel Neutrality Plot by {group_col}",
        height=340 * rows,
        width=300 * cols_per_row,
        template="simple_white",
        margin=dict(l=50, r=40, t=80, b=40)
    )
    return fig

def plot_pr2_plot(df, group_col: str = "Species"):
    if group_col not in df.columns:
        group_col = "Species"
    df = compute_gc_positions(df).dropna(subset=["A3", "T3", "G3", "C3"]).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        df["A3_AT"] = df["A3"] / (df["A3"] + df["T3"])
        df["G3_GC"] = df["G3"] / (df["G3"] + df["C3"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["A3_AT", "G3_GC"])

    fig = px.scatter(df, x="G3_GC", y="A3_AT", color=group_col, opacity=0.8,
                     title=f"PR2 Plot (A3/(A3+T3) vs G3/(G3+C3)) by {group_col}", template="simple_white")
    fig.add_shape(type="line", x0=0.5, x1=0.5, y0=0, y1=1, line=dict(dash="dash"))
    fig.add_shape(type="line", x0=0, x1=1, y0=0.5, y1=0.5, line=dict(dash="dash"))
    fig.update_layout(width=950, height=600)

    caption = (
        "Interpretation: The PR2 plot examines strand-specific nucleotide bias "
        "with A3/(A3+T3) against G3/(G3+C3) at fourfold-degenerate third positions (Sueoka 1995). "
        "Under mutation alone, without strand bias, points sit at (0.5, 0.5); deviation reflects "
        "selection and/or strand-asymmetric mutation (in mtDNA, replication-associated skew)."
    )
    fig.add_annotation(
        x=0.5, y=-0.15, xref="paper", yref="paper", showarrow=False,
        text=caption, font=dict(size=11), align="center"
    )
    return fig

def plot_enc_gc3s(df, group_col: str = "Species"):
    if group_col not in df.columns:
        group_col = "Species"
    if "ENc" not in df.columns or "GC3s" not in df.columns:
        raise ValueError("ENc and GC3s columns missing; compute ENc/GC3s first during feature extraction.")
    df_sub = df.dropna(subset=["ENc", "GC3s"]).copy()
    if df_sub.empty:
        raise ValueError("No valid ENc/GC3s data available for plotting.")

    gc3 = np.linspace(0.01, 1, 200)
    enc_theoretical = cu.enc_expected(gc3)

    slope, intercept, r_val, p_val, _ = linregress(df_sub["GC3s"] / 100, df_sub["ENc"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df_sub["GC3s"]/100, y=df_sub["ENc"], mode="markers", marker=dict(size=8), name="Observed CDS"))
    fig.add_trace(go.Scatter(x=gc3, y=enc_theoretical, mode="lines", line=dict(color="black", width=2), name="Wright's theoretical curve"))

    xs = np.linspace(df_sub["GC3s"].min() / 100, df_sub["GC3s"].max() / 100, 50)
    ys = intercept + slope * xs
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="crimson", dash="dash", width=1.5), name="Regression"))

    fig.update_layout(title=f"ENc-GC3s Plot by {group_col}", xaxis_title="GC3s (proportion)", yaxis_title="ENc",
                      template="simple_white", width=950, height=600)

    caption = (
        "Interpretation: The ENc-GC3s plot compares observed codon usage bias "
        "(Effective Number of Codons, ENc) vs. GC content at synonymous third positions (GC3s). "
        "Genes on Wright's expected curve have codon bias explained by GC3s mutation pressure alone; "
        "genes well below it have more bias than mutation explains (selection or other factors)."
    )
    fig.add_annotation(
        x=0.5, y=-0.15, xref="paper", yref="paper", showarrow=False,
        text=caption, font=dict(size=11), align="center"
    )
    return fig, slope, p_val

def plot_enc_gc3s_multi_panel(df, cols_per_row=3, group_col: str = "Species"):
    if group_col not in df.columns:
        group_col = "Species"
    if "ENc" not in df.columns or "GC3s" not in df.columns:
        return None
    df_sub = df.dropna(subset=["ENc", "GC3s"]).copy()
    if df_sub.empty:
        return None

    group_list = sorted(df_sub[group_col].unique())
    n_sp = len(group_list)
    if n_sp == 0:
        return None

    rows = (n_sp + cols_per_row - 1) // cols_per_row

    fig = make_subplots(
        rows=rows,
        cols=cols_per_row,
        subplot_titles=[str(g) for g in group_list],
        vertical_spacing=0.12,
        horizontal_spacing=0.06
    )

    gc3_curve = np.linspace(0.01, 1.0, 200)
    enc_theoretical = 2 + gc3_curve + (29 / (gc3_curve ** 2 + (1 - gc3_curve) ** 2))

    for idx, grp in enumerate(group_list):
        r = (idx // cols_per_row) + 1
        c = (idx % cols_per_row) + 1

        sp_df = df_sub[df_sub[group_col] == grp]

        fig.add_trace(
            go.Scatter(
                x=gc3_curve,
                y=enc_theoretical,
                mode="lines",
                line=dict(color="black", width=1.5),
                name="Theoretical Curve",
                showlegend=False
            ),
            row=r, col=c
        )

        fig.add_trace(
            go.Scatter(
                x=sp_df["GC3s"] / 100,
                y=sp_df["ENc"],
                mode="markers",
                marker=dict(size=6, color="steelblue"),
                name=str(grp),
                text=sp_df["Gene"],
                hovertemplate="Gene: %{text}<br>GC3s: %{x:.3f}<br>ENc: %{y:.2f}",
                showlegend=False
            ),
            row=r, col=c
        )

        if len(sp_df) >= 2:
            slope, intercept, r_val, p_val, _ = linregress(sp_df["GC3s"] / 100, sp_df["ENc"])
            xs = np.linspace(sp_df["GC3s"].min() / 100, sp_df["GC3s"].max() / 100, 50)
            ys = intercept + slope * xs

            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color="crimson", dash="dash", width=1.5),
                    name="Regression",
                    showlegend=False
                ),
                row=r, col=c
            )

            label_text = f"Slope = {slope:.4f}<br>p = {p_val:.4e}"
            fig.add_annotation(
                x=0.05, y=0.95,
                xref="x domain", yref="y domain",
                text=label_text,
                showarrow=False,
                font=dict(size=10, color="black"),
                align="left",
                bgcolor="rgba(255, 255, 255, 0.85)",
                bordercolor="gray",
                borderwidth=1,
                row=r, col=c
            )

        fig.update_xaxes(title_text="GC3s", range=[0, 1], row=r, col=c)
        fig.update_yaxes(title_text="ENc", range=[15, 65], row=r, col=c)

    fig.update_layout(
        title_text=f"Multi-Panel ENc-GC3s Plot by {group_col}",
        height=340 * rows,
        width=300 * cols_per_row,
        template="simple_white",
        margin=dict(l=50, r=40, t=80, b=40)
    )
    return fig


def compute_enc_ratio(df: pd.DataFrame, group_col: str = "Species") -> pd.DataFrame:
    """ENc ratio = (ENc expected from GC3s - ENc observed) / ENc expected, per CDS. Values near 0:
    bias explained by mutation (GC3s); clearly positive (commonly > 0.1-0.15): more bias than
    mutation alone explains."""
    d = df.dropna(subset=["ENc", "GC3s"]).copy()
    if d.empty:
        return d
    d["ENc expected"] = cu.enc_expected(d["GC3s"] / 100).round(2)
    d["ENc ratio"] = ((d["ENc expected"] - d["ENc"]) / d["ENc expected"]).round(4)
    cols = [c for c in [group_col, "Species", "Accession", "Gene", "GC3s", "ENc", "ENc (Sun 2013)",
                        "ENc expected", "ENc ratio"] if c in d.columns]
    return d[list(dict.fromkeys(cols))]


def plot_enc_ratio(d: pd.DataFrame) -> go.Figure:
    edges = np.arange(np.floor(min(d["ENc ratio"].min(), -0.1) * 20) / 20,
                      np.ceil(max(d["ENc ratio"].max(), 0.3) * 20) / 20 + 0.05, 0.05)
    counts, _ = np.histogram(d["ENc ratio"], bins=edges)
    fig = go.Figure(go.Bar(x=[f"{a:.2f} – {b:.2f}" for a, b in zip(edges[:-1], edges[1:])],
                           y=100 * counts / max(counts.sum(), 1), marker_color="#1E3A8A",
                           hovertemplate="%{x}<br>%{y:.1f}% of genes<extra></extra>"))
    fig.update_layout(title="ENc ratio frequency distribution", xaxis_title="(ENc expected − ENc observed) / ENc expected",
                      yaxis_title="% of CDS", template="simple_white", height=420, width=950)
    return fig


# ==========================================
# 5. MODULE 5: NUCLEOTIDE SKEWS & COMPOSITION
# ==========================================

def compute_nucleotide_skews(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df_calc = df.copy()
    at_skews, gc_skews = [], []

    for seq in df_calc["Sequence"].fillna(""):
        seq = seq.upper()
        a_count, t_count = seq.count("A"), seq.count("T")
        g_count, c_count = seq.count("G"), seq.count("C")

        at_denom = a_count + t_count
        gc_denom = g_count + c_count

        at_skew = (a_count - t_count) / at_denom if at_denom > 0 else np.nan
        gc_skew = (g_count - c_count) / gc_denom if gc_denom > 0 else np.nan

        at_skews.append(round(at_skew, 4) if not np.isnan(at_skew) else np.nan)
        gc_skews.append(round(gc_skew, 4) if not np.isnan(gc_skew) else np.nan)

    df_calc["AT_skew"] = at_skews
    df_calc["GC_skew"] = gc_skews

    return df_calc

def compute_species_genome_summary(all_features: pd.DataFrame, species_order_data: list) -> pd.DataFrame:
    if not species_order_data:
        return pd.DataFrame()

    summary_rows = []

    cat_map = {}
    if all_features is not None and "Category" in all_features.columns:
        cat_map = all_features.groupby("Species")["Category"].first().to_dict()

    for sp in species_order_data:
        sp_name = sp.get("name", "Unknown")
        seq_str = sp.get("sequence", "").upper()
        gen_length = sp.get("length", len(seq_str))

        if len(seq_str) > 0:
            gc_count = seq_str.count("G") + seq_str.count("C")
            gc_pct = round((gc_count / len(seq_str)) * 100, 2)
        else:
            gc_pct = 0.0

        dloop_length = 0
        if all_features is not None and not all_features.empty:
            dloop_df = all_features[
                (all_features["Species"] == sp_name) &
                (all_features["Feature"] == "D-loop")
            ]
            if not dloop_df.empty:
                dloop_length = int(dloop_df["Length"].sum())

        summary_rows.append({
            "Species": sp_name,
            "Category": cat_map.get(sp_name, sp_name),
            "Genome Length (bp)": gen_length,
            "Genomic GC%": gc_pct,
            "D-loop Length (bp)": dloop_length if dloop_length > 0 else "N/A (0 bp)"
        })

    return pd.DataFrame(summary_rows)


# ==========================================
# 6. MAIN STREAMLIT APPLICATION
# ==========================================

def main():
    st.set_page_config(page_title="MitoSuite — Feature Extraction & Analysis", layout="wide")
    st.title("🧬 MitoSuite — Mitochondrial Analysis Suite")

    all_f, cds_f, sp_data, m_len = load_persistent_cache()
    if all_f is not None and "Category" not in all_f.columns:
        all_f["Category"] = all_f["Species"]
    if cds_f is not None and "Category" not in cds_f.columns:
        cds_f["Category"] = cds_f["Species"]

    if "all_features" not in st.session_state:
        st.session_state["all_features"] = all_f
    if "cds_features" not in st.session_state:
        st.session_state["cds_features"] = cds_f
    if "species_order_data" not in st.session_state:
        st.session_state["species_order_data"] = sp_data
    if "max_len" not in st.session_state:
        st.session_state["max_len"] = m_len

    st.sidebar.header("⚙️ MitoSuite Options")
    compare_by = st.sidebar.selectbox(
        "Compare / Group By",
        options=["Species", "Category"],
        index=0,
        help="Select whether to group and compare analyses by Species or by Category."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🧬 Feature Extraction",
        "📊 RSCU Analysis",
        "📈 Statistical & Gene Analysis",
        "⚖️ Neutrality & PR2 Analysis",
        "🧬 Composition & Skew Analysis"
    ])

    # ----------------------------------------------------
    # TAB 1: FEATURE EXTRACTION
    # ----------------------------------------------------
    with tab1:
        st.header("🧬 Feature Extraction")

        st.subheader("⚙️ Main Settings")

        selected_code_name = st.selectbox(
            "Genetic code (for records without /transl_table)",
            options=list(GENETIC_CODES.keys()),
            index=1 if len(GENETIC_CODES) > 1 else 0,
            format_func=get_clean_code_name,
            key="genetic_code_selector"
        )

        if st.session_state.get("computed_code_name") != selected_code_name:
            st.session_state["rscu_df"] = None

        st.info(f"**Genetic code:** each GenBank record uses the code stated in its CDS (/transl_table); "
                f"{get_clean_code_name(selected_code_name)} is used only for records that do not state one.")
        st.divider()

        uploaded_files = workspace.uploader(
            "Upload GenBank (.gbk, .gb), GFF (.gff, .gff3), or FASTA (.fasta, .fa) files",
            type=["gb", "gbk", "genbank", "gff", "gff3", "fasta", "fa", "fna"],
            accept_multiple_files=True
        )

        if st.button("Run Extraction"):
            if not uploaded_files:
                st.error("Please upload at least one GenBank or GFF file.")
            else:
                clear_cache()
                records = parse_uploaded_files(uploaded_files)

                if not records:
                    st.error("Could not parse any valid records from the uploaded file(s).")
                else:
                    all_features, species_order_data, max_len, min_len = extract_features_from_records(records, selected_code_name)

                    st.session_state["all_features"] = all_features
                    st.session_state["cds_features"] = all_features[all_features.Feature == "CDS"]
                    st.session_state["species_order_data"] = species_order_data
                    st.session_state["max_len"] = max_len
                    st.session_state["rscu_df"] = None

                    cache_dict = {
                        "all_features": all_features,
                        "cds_features": st.session_state["cds_features"],
                        "species_order_data": species_order_data,
                        "max_len": max_len
                    }
                    save_cache(cache_dict)

                    st.markdown(f"**Number of species:** {all_features['Species'].nunique()}")
                    st.markdown(f"**Number of categories:** {all_features['Category'].nunique()}")
                    st.markdown(f"**Number of sequences:** {all_features['Accession'].nunique()}")
                    st.markdown(f"**Max length:** {max_len} bp")
                    st.markdown(f"**Min length:** {min_len} bp")

                    st.subheader("📋 Extracted Features")
                    st.dataframe(all_features)

                    st.subheader("🔍 Core Gene Completeness Verification (CDSs, tRNAs, rRNAs)")
                    df_completeness = check_gene_completeness(all_features)
                    st.dataframe(df_completeness)

                    csv_bytes = df_completeness.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Download Gene Completeness Report (CSV)",
                        data=csv_bytes,
                        file_name="gene_completeness_report.csv",
                        mime="text/csv", on_click="ignore"
                    )

        elif st.session_state.get("all_features") is not None:
            st.info("Loaded previously cached feature data.")

            st.subheader("🏷️ Assign / Update Categories from Metadata CSV (Optional)")
            cat_file = st.file_uploader(
                "Upload Category Metadata CSV/TSV (columns: Accession or Species, and Category)",
                type=["csv", "tsv", "txt"],
                key="cat_metadata_tab1"
            )
            if cat_file is not None:
                try:
                    sep = "\t" if cat_file.name.endswith(".tsv") else ","
                    df_cat = pd.read_csv(cat_file, sep=sep)
                    df_cat.columns = [c.strip() for c in df_cat.columns]
                    cat_col = next((c for c in df_cat.columns if c.lower() in ["category", "group", "class", "family", "order", "clade"]), None)
                    key_col = next((c for c in df_cat.columns if c.lower() in ["accession", "acc", "species", "organism", "name"]), None)
                    if cat_col and key_col:
                        mapping = dict(zip(df_cat[key_col].astype(str).str.strip(), df_cat[cat_col].astype(str).str.strip()))
                        af = st.session_state["all_features"]
                        if key_col.lower() in ["accession", "acc"]:
                            af["Category"] = af["Accession"].map(mapping).fillna(af["Category"])
                        else:
                            af["Category"] = af["Species"].map(mapping).fillna(af["Category"])
                        st.session_state["all_features"] = af
                        st.session_state["cds_features"] = af[af.Feature == "CDS"]
                        if st.session_state.get("rscu_df") is not None:
                            r_df = st.session_state["rscu_df"]
                            if key_col.lower() in ["accession", "acc"]:
                                r_df["Category"] = r_df["Accession"].map(mapping).fillna(r_df["Category"])
                            else:
                                r_df["Category"] = r_df["Species"].map(mapping).fillna(r_df["Category"])
                            st.session_state["rscu_df"] = r_df
                        save_cache({
                            "all_features": af,
                            "cds_features": st.session_state["cds_features"],
                            "species_order_data": st.session_state["species_order_data"],
                            "max_len": st.session_state["max_len"]
                        })
                        st.success("Categories updated successfully from metadata file!")
                except Exception as e:
                    st.error(f"Error reading category metadata: {e}")

            st.subheader("📋 Extracted Features")
            st.dataframe(st.session_state["all_features"])

            st.subheader("🔍 Core Gene Completeness Verification (CDSs, tRNAs, rRNAs)")
            df_completeness = check_gene_completeness(st.session_state["all_features"])
            st.dataframe(df_completeness)

            csv_bytes = df_completeness.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Gene Completeness Report (CSV)",
                data=csv_bytes,
                file_name="gene_completeness_report.csv",
                mime="text/csv", on_click="ignore"
            )

    cds_features = st.session_state.get("cds_features")
    current_selected_code = st.session_state.get("genetic_code_selector", list(GENETIC_CODES.keys())[1])

    # ----------------------------------------------------
    # TAB 2: RSCU ANALYSIS
    # ----------------------------------------------------
    with tab2:
        st.header("📊 Relative Synonymous Codon Usage (RSCU)")
        if cds_features is None or cds_features.empty:
            st.warning("⚠️ Run Feature Extraction first in Tab 1.")
        else:
            rscu_df = get_or_compute_rscu(cds_features, current_selected_code)

            if rscu_df is not None and not rscu_df.empty:
                rscu_df["Codon"] = rscu_df["Codon"].str.upper().str.strip()
                rscu_df["AminoAcid"] = rscu_df["AminoAcid"].str.upper().str.strip()
                rscu_df["RSCU"] = pd.to_numeric(rscu_df["RSCU"], errors='coerce')

                rscu_agg = (
                    rscu_df.groupby(["AminoAcid", "Codon"])
                          .agg(RSCU=("RSCU", "mean"))
                          .reset_index()
                )

                rscu_agg["AA (3-Letter)"] = rscu_agg["AminoAcid"].map(AA_3LETTER).fillna(rscu_agg["AminoAcid"])

                count_col = None
                for col in ["Count", "count", "Frequency", "Codon_Count", "N"]:
                    if col in rscu_df.columns:
                        count_col = col
                        break

                if count_col:
                    counts = rscu_df.groupby(["AminoAcid", "Codon"])[count_col].sum().reset_index()
                    rscu_agg = rscu_agg.merge(counts, on=["AminoAcid", "Codon"], how="left")
                    total_codons = rscu_agg[count_col].sum()
                    if total_codons > 0:
                        rscu_agg["Codon Usage (%)"] = (rscu_agg[count_col] / total_codons * 100).round(2)
                    else:
                        rscu_agg["Codon Usage (%)"] = 0.0
                    rscu_agg = rscu_agg.drop(columns=[count_col])
                else:
                    codon_counts = Counter()
                    for seq in cds_features["Sequence"].dropna():
                        seq_str = str(seq).upper()
                        for i in range(0, len(seq_str) - 2, 3):
                            cod = seq_str[i:i+3]
                            if len(cod) == 3:
                                codon_counts[cod] += 1
                    total_codons = sum(codon_counts.values())
                    if total_codons > 0:
                        rscu_agg["Codon Usage (%)"] = rscu_agg["Codon"].apply(lambda c: round((codon_counts.get(c, 0) / total_codons) * 100, 2))
                    else:
                        rscu_agg["Codon Usage (%)"] = 0.0

                rscu_agg = rscu_agg[["AminoAcid", "AA (3-Letter)", "Codon", "Codon Usage (%)", "RSCU"]]

                st.caption(f"ℹ️ Analysis generated using genetic code: **{get_clean_code_name(current_selected_code)}**")

                st.subheader("📄 Mean RSCU Table by Amino Acid and Codon")
                st.dataframe(rscu_agg.style.format({"RSCU": "{:.3f}", "Codon Usage (%)": "{:.2f}%"}))

                st.subheader("📊 Codon Usage by Amino Acid (Mean RSCU)")
                fig = plot_rscu_bar_from_table(rscu_agg)
                render_plotly_chart(fig, "rscu_global_bar", key="rscu_global_bar_chart", use_container_width=False)

                st.subheader(f"🧬 Codon Usage by {compare_by} (RSCU)")
                group_selected = st.selectbox(f"Select {compare_by}", sorted(rscu_df[compare_by].dropna().unique()), key="rscu_group_select")
                rscu_df_group = rscu_df[rscu_df[compare_by] == group_selected]

                rscu_agg_group = (
                    rscu_df_group.groupby(["AminoAcid", "Codon"])
                                 .agg(RSCU=("RSCU", "mean"))
                                 .reset_index()
                )
                fig_group = plot_rscu_bar_from_table(rscu_agg_group)
                render_plotly_chart(fig_group, f"rscu_{str(group_selected).lower().replace(' ', '_')}", key="rscu_group_bar_chart", use_container_width=False)

                st.subheader("🔥 Global Codon Usage Heatmap (AA × Codon)")
                pivot_aa = (
                    rscu_df.groupby(["AminoAcid", "Codon"])["RSCU"]
                          .mean()
                          .reset_index()
                          .pivot(index="AminoAcid", columns="Codon", values="RSCU")
                          .fillna(0)
                )
                fig_aa = px.imshow(
                    pivot_aa,
                    color_continuous_scale=["yellow", "red"],
                    zmin=0, zmax=1,
                    aspect="auto",
                    height=500,
                )
                fig_aa.update_xaxes(tickangle=90, tickfont=dict(size=10))
                render_plotly_chart(fig_aa, "rscu_aa_heatmap", key="rscu_aa_heatmap_chart", use_container_width=False)

    # ----------------------------------------------------
    # TAB 3: STATISTICAL & GENE ANALYSIS
    # ----------------------------------------------------
    with tab3:
        st.header("📈 Statistical Analyses & Gene-based Codon Usage")
        if cds_features is None or cds_features.empty:
            st.warning("⚠️ Run Feature Extraction first in Tab 1.")
        else:
            rscu_df = get_or_compute_rscu(cds_features, current_selected_code)

            if rscu_df is None or rscu_df.empty:
                st.warning("⚠️ RSCU computation returned no data.")
            else:
                st.caption(f"ℹ️ Statistics generated using genetic code: **{get_clean_code_name(current_selected_code)}**")

                st.subheader(f"1️⃣ Codon Usage Classification per {compare_by} (Under / Neutral / Over)")
                try:
                    fig_class = plot_codon_usage_classification_horizontal(rscu_df, group_col=compare_by)
                    render_plotly_chart(fig_class, "codon_usage_classification", key="stat_class_bar_chart")
                except Exception as e:
                    st.warning(f"Codon usage classification unavailable: {e}")

                st.divider()

                st.subheader("2️⃣ Codon Usage Bias Analysis per Gene")
                detail_df, summary_df = get_gene_codon_classification_table(rscu_df)

                if summary_df is not None:
                    all_genes_tab3 = sorted(summary_df["Gene"].unique().tolist())
                    selected_genes_3 = st.multiselect(
                        "🔍 Select/Filter Genes for Display:",
                        options=all_genes_tab3,
                        default=all_genes_tab3,
                        key="ms_tab3"
                    )

                    filtered_summary = summary_df[summary_df["Gene"].isin(selected_genes_3)]
                    filtered_detail = detail_df[detail_df["Gene"].isin(selected_genes_3)]

                    col1, col2 = st.columns([3, 2])
                    with col1:
                        st.subheader("Categorized Proportion per Gene")
                        fig_bar = plot_gene_codon_classification_bar(filtered_summary)
                        render_plotly_chart(fig_bar, "gene_codon_classification", key="gene_codon_class_bar_chart")

                    with col2:
                        st.subheader("Percentage Summary")
                        st.dataframe(
                            filtered_summary[["Gene", "% Under", "% Neutral", "% Over", "Total_Codons"]],
                            use_container_width=True,
                            hide_index=True
                        )

                    st.subheader("📋 Detailed Table per Gene and Codon")
                    selected_class = st.multiselect(
                        "Filter by Codon Category:",
                        options=["Under", "Neutral", "Over"],
                        default=["Under", "Neutral", "Over"],
                        key="class_filter_tab3"
                    )
                    filtered_detail_view = filtered_detail[filtered_detail["Class"].isin(selected_class)]
                    st.dataframe(filtered_detail_view, use_container_width=True, hide_index=True)

                st.divider()

                st.subheader(f"3️⃣ Comparative Statistics (ANOVA / Kruskal-Wallis across {compare_by})")
                try:
                    results = compute_anova_kruskal_by_codon(rscu_df, group_col=compare_by)
                    if results.empty:
                        st.info("No codons with sufficient data for statistical tests.")
                    else:
                        st.dataframe(results, use_container_width=True, height=300)
                        st.caption(
                            "Exploratory: the replicates are the genes of each group (RSCU per gene), which share "
                            "a genome, a mutational bias and a phylogeny, so they are not independent samples, and "
                            "species are not independent of each other either. Low q-values point to codons worth "
                            "a look, not to tested differences; for a formal comparison account for phylogeny.")
                except Exception as e:
                    st.warning(f"Error executing statistical tests: {e}")

                st.divider()

                st.subheader(f"4️⃣ Pairwise {compare_by} RSCU Differences by Codon")
                try:
                    diffs_df = species_pair_rscu_differences(rscu_df, group_col=compare_by)
                    if diffs_df.empty:
                        st.info("Not enough data to calculate pairwise differences.")
                    else:
                        st.dataframe(diffs_df.head(20), use_container_width=True)
                except Exception as e:
                    st.warning(f"Error calculating group pair differences: {e}")

                st.divider()

                st.subheader(f"5️⃣ Clustered Heatmap of Codons across {compare_by}")
                try:
                    fig_heatmap = clustering_codons_heatmap(rscu_df, group_col=compare_by)
                    render_plotly_chart(fig_heatmap, "codon_cluster_heatmap", key="stat_cluster_heatmap_chart", use_container_width=False, fit_export_to_figure=True)
                except Exception as e:
                    st.error(f"Failed to generate cluster heatmap: {e}")

                st.divider()

                st.subheader("6️⃣ Mean and Standard Deviation of Amino Acid Usage per Gene (CDS)")
                try:
                    stats_aa_df = compute_aa_usage_per_gene(cds_features, current_selected_code)
                    if stats_aa_df.empty:
                        st.info("No CDS sequence data available to compute amino acid usage.")
                    else:
                        all_aa_genes = sorted(stats_aa_df["Gene"].unique().tolist())
                        selected_aa_genes = st.multiselect(
                            "🔍 Select/Filter Genes for Amino Acid Usage Chart:",
                            options=all_aa_genes,
                            default=all_aa_genes,
                            key="aa_gene_filter"
                        )

                        aa_color_by = st.radio(
                            "Cell colour:", ["Mean usage", "Standard deviation (variability among species)"],
                            horizontal=True, key="aa_usage_color_by",
                        )
                        fig_aa_usage = plot_aa_usage_per_gene(
                            stats_aa_df, selected_aa_genes,
                            color_by="Std" if aa_color_by.startswith("Standard") else "Mean",
                        )
                        if fig_aa_usage:
                            render_plotly_chart(fig_aa_usage, "aa_usage_per_gene", key="aa_usage_mean_std_chart",
                                                use_container_width=False, fit_export_to_figure=True)

                        st.subheader("📋 Amino Acid Usage Table (Mean ± Std Dev)")
                        filtered_aa_stats = stats_aa_df[stats_aa_df["Gene"].isin(selected_aa_genes)]
                        st.dataframe(
                            filtered_aa_stats.style.format({
                                "Mean_Usage": "{:.2f}%",
                                "Std_Usage": "{:.2f}%"
                            }),
                            use_container_width=True,
                            hide_index=True
                        )
                except Exception as e:
                    st.error(f"Failed to generate amino acid usage statistics: {e}")

    # ----------------------------------------------------
    # TAB 4: NEUTRALITY & PR2 ANALYSIS
    # ----------------------------------------------------
    with tab4:
        st.header("⚖️ Neutrality Analyses & PR2 Gene Deviation")
        if cds_features is None or cds_features.empty:
            st.warning("⚠️ Run Feature Extraction first in Tab 1.")
        else:
            st.subheader(f"1️⃣ Neutrality Plot (Global & Per-{compare_by} Multi-Panel)")

            neut_mode = st.radio(
                "Neutrality Plot View Mode:",
                options=["Global Plot", f"Per-{compare_by} Multi-Panel Grid"],
                horizontal=True
            )

            if neut_mode == "Global Plot":
                try:
                    fig, slope, p, r2 = plot_neutrality_plot(cds_features, group_col=compare_by)
                    render_plotly_chart(fig, "neutrality_plot_global", key="neut_plot_chart")
                    st.markdown(f"**Regression slope = {slope:.4f}, R² = {r2:.3f}, p = {p:.4e}** — "
                                f"mutation pressure ≈ **{100 * slope:.1f}%**, natural selection ≈ "
                                f"**{100 * (1 - slope):.1f}%** (relative neutrality, Sueoka 1988; "
                                f"meaningful when 0 ≤ slope ≤ 1 and the regression is significant).")
                except Exception as e:
                    st.warning(f"Neutrality Plot unavailable: {e}")
            else:
                try:
                    cols_panel = st.slider("Number of Grid Columns:", min_value=1, max_value=5, value=3)
                    fig_panel = plot_neutrality_multi_panel(cds_features, cols_per_row=cols_panel, group_col=compare_by)

                    if fig_panel:
                        render_plotly_chart(fig_panel, "neutrality_multipanel", key="neut_panel_chart")
                except Exception as e:
                    st.error(f"Error generating multi-panel plot: {e}")

            st.divider()

            st.subheader(f"2️⃣ Global PR2 Plot (A3/(A3+T3) × G3/(G3+C3)) by {compare_by}")
            try:
                fig = plot_pr2_plot(cds_features, group_col=compare_by)
                render_plotly_chart(fig, "pr2_plot_global", key="pr2_plot_chart")
            except Exception as e:
                st.warning(f"PR2 Plot unavailable: {e}")

            st.divider()

            st.subheader("3️⃣ PR2 Plot Analysis & Neutrality Deviation per Gene")
            try:
                df_pr2_calc, gene_dev_summary = compute_pr2_gene_deviation(cds_features)

                all_genes_tab4 = sorted(gene_dev_summary["Gene"].unique().tolist())

                col_filter1, col_filter2 = st.columns([3, 1])
                with col_filter1:
                    selected_genes_4 = st.multiselect(
                        "🔍 Select Genes to Display in Charts:",
                        options=all_genes_tab4,
                        default=all_genes_tab4,
                        key="ms_tab4"
                    )
                with col_filter2:
                    min_deviation = st.slider(
                        "Filter by Minimum Deviation (D):",
                        min_value=0.0,
                        max_value=float(gene_dev_summary["Mean_Deviation_D"].max()),
                        value=0.0,
                        step=0.01
                    )

                genes_filtered_by_dev = gene_dev_summary[gene_dev_summary["Mean_Deviation_D"] >= min_deviation]["Gene"].tolist()
                final_selected_genes = list(set(selected_genes_4).intersection(genes_filtered_by_dev))

                col_pr2, col_rank = st.columns([3, 2])

                with col_pr2:
                    st.subheader("PR2 Plot Grouped by Gene")
                    fig_pr2 = plot_pr2_by_gene(df_pr2_calc, final_selected_genes)
                    render_plotly_chart(fig_pr2, "pr2_by_gene", key="pr2_by_gene_chart")

                with col_rank:
                    st.subheader("🏆 Deviation Ranking (Highest Bias)")
                    fig_rank = plot_gene_deviation_ranking(gene_dev_summary, final_selected_genes)
                    render_plotly_chart(fig_rank, "gene_deviation_ranking", key="gene_deviation_ranking_chart")

                st.subheader("📋 Deviation Calculation Table (Euclidean Distance D)")
                st.latex(r"D = \sqrt{\left(\frac{G_3}{G_3 + C_3} - 0.5\right)^2 + \left(\frac{A_3}{A_3 + T_3} - 0.5\right)^2}")

                filtered_dev_summary = gene_dev_summary[gene_dev_summary["Gene"].isin(final_selected_genes)]

                st.dataframe(
                    filtered_dev_summary.style.format({
                        "Mean_G3_GC": "{:.4f}",
                        "Mean_A3_AT": "{:.4f}",
                        "Mean_Deviation_D": "{:.4f}",
                        "Std_Deviation_D": "{:.4f}"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
            except Exception as e:
                st.warning(f"Gene-level PR2 analysis unavailable: {e}")

            st.divider()

            st.subheader(f"4️⃣ ENc–GC3s Plot (Global & Per-{compare_by} Multi-Panel)")

            enc_mode = st.radio(
                "ENc–GC3s Plot View Mode:",
                options=["Global Plot", f"Per-{compare_by} Multi-Panel Grid"],
                horizontal=True,
                key="enc_view_mode"
            )

            if enc_mode == "Global Plot":
                try:
                    fig, slope, p = plot_enc_gc3s(cds_features, group_col=compare_by)
                    render_plotly_chart(fig, "enc_plot_global", key="enc_plot_chart")
                    st.markdown(f"**Regression slope = {slope:.4f}, p = {p:.4e}**")
                except Exception as e:
                    st.warning(f"ENc–GC3s plot unavailable: {e}")
            else:
                try:
                    cols_enc_panel = st.slider("Number of Grid Columns (ENc–GC3s):", min_value=1, max_value=5, value=3, key="enc_cols_slider")
                    fig_enc_panel = plot_enc_gc3s_multi_panel(cds_features, cols_per_row=cols_enc_panel, group_col=compare_by)

                    if fig_enc_panel:
                        render_plotly_chart(fig_enc_panel, "enc_multipanel", key="enc_panel_chart")
                except Exception as e:
                    st.error(f"Error generating ENc–GC3s multi-panel plot: {e}")

            st.caption("ENc: Wright (1990), from in-frame sense codons of the chosen genetic code; "
                       "GC3s: GC at synonymous third positions (single-codon amino acids and stops excluded). "
                       "The table also gives ENc of Sun, Yang & Xia (2013), robust for short genes such as ATP8 and ND4L.")

            st.divider()
            st.subheader("5️⃣ ENc Ratio (expected − observed) / expected")
            enc_ratio_df = compute_enc_ratio(cds_features, group_col=compare_by)
            if enc_ratio_df.empty:
                st.info("No CDS with ENc and GC3s.")
            else:
                render_plotly_chart(plot_enc_ratio(enc_ratio_df), "enc_ratio_distribution", key="enc_ratio_chart")
                share = (enc_ratio_df["ENc ratio"] > 0.1).mean() * 100
                st.markdown(f"**{share:.1f}%** of the CDS have ENc ratio > 0.1, i.e. more codon bias than GC3s "
                            "mutation pressure alone predicts; values near 0 mean mutation explains the bias.")
                st.dataframe(enc_ratio_df, use_container_width=True, hide_index=True)

    # ----------------------------------------------------
    # TAB 5: NUCLEOTIDE SKEWS & COMPOSITION
    # ----------------------------------------------------
    with tab5:
        st.header("🧬 Composition & Nucleotide Skew Analysis")
        all_features = st.session_state.get("all_features")
        species_order_data = st.session_state.get("species_order_data")

        if all_features is None or all_features.empty:
            st.warning("⚠️ Run Feature Extraction first in Tab 1.")
        else:
            st.subheader("📊 Basic Summary by Species & Category")
            df_sp_summary = compute_species_genome_summary(all_features, species_order_data)

            if not df_sp_summary.empty:
                st.dataframe(df_sp_summary, use_container_width=True, hide_index=True)

                sp_summary_csv = df_sp_summary.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download Species Summary (CSV)",
                    data=sp_summary_csv,
                    file_name="mitochondrial_species_summary.csv",
                    mime="text/csv",
                    key="sp_summary_download", on_click="ignore"
                )
            else:
                st.info("No species data available for display.")

            st.divider()

            df_skew = compute_nucleotide_skews(all_features)

            st.subheader("1️⃣ AT-skew vs GC-skew Scatter Plot")
            selected_features = st.multiselect(
                "Filter by Feature Type:",
                options=sorted(df_skew["Feature"].unique().tolist()),
                default=sorted(df_skew["Feature"].unique().tolist()),
                key="skew_feature_filter"
            )
            filtered_skew_df = df_skew[df_skew["Feature"].isin(selected_features)]

            color_by_option = st.radio("Color Scatter Plot By:", options=["Feature", compare_by], horizontal=True, key="skew_color_by")

            fig_skew = px.scatter(
                filtered_skew_df.dropna(subset=["AT_skew", "GC_skew"]),
                x="GC_skew",
                y="AT_skew",
                color=color_by_option,
                symbol="Strand",
                hover_data=["Species", "Category", "Gene", "Length", "GC%"],
                title="Nucleotide Bias: AT-skew vs GC-skew across Genomic Features",
                template="simple_white"
            )
            fig_skew.add_shape(type="line", x0=0, x1=0, y0=-1, y1=1, line=dict(dash="dash", color="gray", width=1))
            fig_skew.add_shape(type="line", x0=-1, x1=1, y0=0, y1=0, line=dict(dash="dash", color="gray", width=1))
            fig_skew.update_layout(xaxis=dict(range=[-1, 1]), yaxis=dict(range=[-1, 1]), height=600)
            render_plotly_chart(fig_skew, "at_skew_vs_gc_skew", key="skew_scatter_chart")

            st.divider()

            st.subheader("2️⃣ Feature Metrics Distribution")
            col_len, col_gc = st.columns(2)

            with col_len:
                fig_len = px.box(
                    filtered_skew_df,
                    x="Feature",
                    y="Length",
                    color="Feature",
                    title="Length Distribution by Feature Type",
                    template="simple_white"
                )
                render_plotly_chart(fig_len, "feature_length_distribution", key="feature_length_box")

            with col_gc:
                fig_gc_box = px.box(
                    filtered_skew_df,
                    x="Feature",
                    y="GC%",
                    color="Feature",
                    title="GC% Content Distribution by Feature Type",
                    template="simple_white"
                )
                render_plotly_chart(fig_gc_box, "feature_gc_distribution", key="feature_gc_box")

            st.divider()

            st.subheader("3️⃣ GC% Content Distribution per CDS Gene")
            cds_df = filtered_skew_df[
                (filtered_skew_df["Feature"].str.upper() == "CDS") &
                (filtered_skew_df["Gene"].notna())
            ]

            if not cds_df.empty:
                fig_cds_gc = px.box(
                    cds_df,
                    x="Gene",
                    y="GC%",
                    color="Gene",
                    title="GC% Content Distribution Across Individual CDS Genes",
                    labels={"Gene": "CDS Gene", "GC%": "GC Content (%)"},
                    template="simple_white"
                )
                fig_cds_gc.update_layout(height=500, showlegend=False)
                render_plotly_chart(fig_cds_gc, "cds_gene_gc_distribution", key="cds_gc_box_chart")
            else:
                st.info("No CDS features available for individual GC% distribution analysis.")

            st.divider()

            st.subheader("📋 Complete Nucleotide Skew Table")
            cols_to_show = ["Species", "Category", "Accession", "Feature", "Gene", "Strand", "Length", "GC%", "AT_skew", "GC_skew"]
            existing_cols = [c for c in cols_to_show if c in filtered_skew_df.columns]
            st.dataframe(
                filtered_skew_df[existing_cols],
                use_container_width=True,
                hide_index=True
            )

            skew_csv = filtered_skew_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "📥 Download Nucleotide Skews Report (CSV)",
                data=skew_csv,
                file_name="nucleotide_skews_report.csv",
                mime="text/csv", on_click="ignore"
            )

if __name__ == "__main__":
    main()
