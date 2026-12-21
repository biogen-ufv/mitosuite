import io
import math
import re
import itertools
from itertools import combinations
import numpy as np
import pandas as pd
import streamlit as st

from common import workspace
from common.genes import canonical
from common.plots import PREVIEW_DPI, show_matplotlib
import matplotlib.pyplot as plt

from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices


def protein_aligner() -> PairwiseAligner:
    """Global protein aligner with BLOSUM62 and real gap costs. PairwiseAligner's defaults
    (mismatch 0, gaps 0) align every amino-acid change as two gaps: identities came out as the
    longest common subsequence and dN/dS skipped the non-synonymous codons (dN ~ 0)."""
    a = PairwiseAligner()
    a.mode = "global"
    a.substitution_matrix = substitution_matrices.load("BLOSUM62")
    a.open_gap_score = -10
    a.extend_gap_score = -0.5
    return a
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from Bio.Data import CodonTable

# Kyte-Doolittle Hydropathy Scale
KD_SCALE = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

# Standardized Mitochondrial Gene Map (CDS)
GENE_NORM_MAP = {
    # ATP Synthase (ATP6, ATP8)
    'ATP6': 'ATP6', 'ATP 6': 'ATP6', 'ATPASE6': 'ATP6', 'ATPASE 6': 'ATP6', 'A6': 'ATP6',
    'ATP8': 'ATP8', 'ATP 8': 'ATP8', 'ATPASE8': 'ATP8', 'ATPASE 8': 'ATP8', 'A8': 'ATP8',

    # Cytochrome c oxidase (COX1, COX2, COX3)
    'COX1': 'COX1', 'COX 1': 'COX1', 'CO1': 'COX1', 'CO 1': 'COX1', 'COI': 'COX1', 'CO I': 'COX1', 'COXI': 'COX1', 'COX I': 'COX1',
    'COX2': 'COX2', 'COX 2': 'COX2', 'CO2': 'COX2', 'CO 2': 'COX2', 'COII': 'COX2', 'CO II': 'COX2', 'COXII': 'COX2', 'COX II': 'COX2',
    'COX3': 'COX3', 'COX 3': 'COX3', 'CO3': 'COX3', 'CO 3': 'COX3', 'COIII': 'COX3', 'CO III': 'COX3', 'COXIII': 'COX3', 'COX III': 'COX3',

    # Cytochrome b (CYTB)
    'CYTB': 'CYTB', 'CYT B': 'CYTB', 'COB': 'CYTB', 'CYTOCHROME B': 'CYTB', 'CYTOCHROMEB': 'CYTB',

    # NADH Dehydrogenase (NAD1-6, NAD4L)
    'NAD1': 'NAD1', 'ND1': 'NAD1', 'NADH1': 'NAD1', 'NAD 1': 'NAD1', 'ND 1': 'NAD1', 'NADH 1': 'NAD1',
    'NAD2': 'NAD2', 'ND2': 'NAD2', 'NADH2': 'NAD2', 'NAD 2': 'NAD2', 'ND 2': 'NAD2', 'NADH 2': 'NAD2',
    'NAD3': 'NAD3', 'ND3': 'NAD3', 'NADH3': 'NAD3', 'NAD 3': 'NAD3', 'ND 3': 'NAD3', 'NADH 3': 'NAD3',
    'NAD4': 'NAD4', 'ND4': 'NAD4', 'NADH4': 'NAD4', 'NAD 4': 'NAD4', 'ND 4': 'NAD4', 'NADH 4': 'NAD4',
    'NAD4L': 'NAD4L', 'ND4L': 'NAD4L', 'NADH4L': 'NAD4L', 'NAD 4L': 'NAD4L', 'ND 4L': 'NAD4L', 'NADH 4L': 'NAD4L',
    'NAD5': 'NAD5', 'ND5': 'NAD5', 'NADH5': 'NAD5', 'NAD 5': 'NAD5', 'ND 5': 'NAD5', 'NADH 5': 'NAD5',
    'NAD6': 'NAD6', 'ND6': 'NAD6', 'NADH6': 'NAD6', 'NAD 6': 'NAD6', 'ND 6': 'NAD6', 'NADH 6': 'NAD6',
}


def get_codon_map(table_id: int = 5) -> dict:
    """Returns a dictionary mapping all 64 uppercase DNA codons to 1-letter amino acids or '*'."""
    try:
        table = CodonTable.unambiguous_dna_by_id[table_id]
    except KeyError:
        table = CodonTable.unambiguous_dna_by_id[5]

    codon_map = {k.upper(): v for k, v in table.forward_table.items()}
    for stop_c in table.stop_codons:
        codon_map[stop_c.upper()] = '*'
    return codon_map


def translate_dna(dna_seq: str, table_id: int = 5) -> str:
    """Translates a DNA sequence into an amino acid sequence using Biopython's CodonTable."""
    if not dna_seq:
        return ""
    codon_map = get_codon_map(table_id)
    dna_seq = dna_seq.upper().replace("U", "T")
    aa_list = []
    for i in range(0, len(dna_seq) - len(dna_seq) % 3, 3):
        codon = dna_seq[i:i+3]
        if "N" in codon or "-" in codon or len(codon) < 3:
            aa_list.append("X")
            continue
        aa = codon_map.get(codon, "X")
        if aa == "*":
            break
        aa_list.append(aa)
    return "".join(aa_list)


def normalize_gene_name(raw_name: str) -> str:
    """Standardizes CDS gene names into: COX1-3, NAD1-6 (and NAD4L), ATP6, ATP8, and CYTB."""
    if not raw_name or not isinstance(raw_name, str) or raw_name.strip() in ["", "N/A"]:
        return "N/A"

    clean = raw_name.strip().upper()
    clean_no_punct = re.sub(r'[^A-Z0-9]', ' ', clean)
    clean_space = " ".join(clean_no_punct.split())
    no_space = clean_space.replace(" ", "")

    if clean_space in GENE_NORM_MAP:
        return GENE_NORM_MAP[clean_space]
    if no_space in GENE_NORM_MAP:
        return GENE_NORM_MAP[no_space]

    if re.search(r'^(COX|CO)\s*(1|I)$', clean_space) or no_space in ['COX1', 'CO1', 'COXI', 'COI']:
        return 'COX1'
    if re.search(r'^(COX|CO)\s*(2|II)$', clean_space) or no_space in ['COX2', 'CO2', 'COXII', 'COII']:
        return 'COX2'
    if re.search(r'^(COX|CO)\s*(3|III)$', clean_space) or no_space in ['COX3', 'CO3', 'COXIII', 'COIII']:
        return 'COX3'

    if 'CYTB' in no_space or 'CYTOCHROMEB' in no_space or 'COB' in no_space:
        return 'CYTB'

    if 'ATP6' in no_space or 'ATPASE6' in no_space:
        return 'ATP6'
    if 'ATP8' in no_space or 'ATPASE8' in no_space:
        return 'ATP8'

    match_nad = re.search(r'^(NAD|ND|NADH)\s*(4L|[1-6])$', clean_space) or re.search(r'^(NAD|ND|NADH)(4L|[1-6])$', no_space)
    if match_nad:
        target = match_nad.group(2) if match_nad.group(2) else match_nad.group(1)
        return f"NAD{target}"

    return raw_name.strip()


_STANDARD = {"COX1", "COX2", "COX3", "CYTB", "ATP6", "ATP8", "NAD1", "NAD2", "NAD3", "NAD4", "NAD4L", "NAD5", "NAD6"}


def standard_gene_name(*texts) -> str:
    """First of /gene, /product, /locus_tag... that names a mitochondrial protein gene (the product counts when
    /gene is missing or is a locus tag); otherwise the first text given."""
    texts = [str(t) for t in texts if t and t != "N/A"]
    for t in texts:
        for name in (normalize_gene_name(t), re.sub(r"^ND", "NAD", canonical(t, "cds"))):
            if name in _STANDARD:
                return name
    return normalize_gene_name(texts[0]) if texts else "N/A"


def label_individuals(rows: list) -> list:
    """Genomes of the same species become "Species (accession)": they are different individuals, to be
    compared with each other and not merged into one."""
    seen = {}
    for r in rows:
        seen.setdefault(r["Species / Organism"], {}).setdefault(r["Accession ID"], len(seen))
    for r in rows:
        if len(seen[r["Species / Organism"]]) > 1:
            r["Species / Organism"] = f"{r['Species / Organism']} ({r['Accession ID']})"
    return rows


def safe_get_qualifier(qualifiers: dict, key: str, fallback: str = "N/A") -> str:
    """Safely extracts GenBank/GFF qualifiers."""
    if not qualifiers or not isinstance(qualifiers, dict):
        return fallback
    val = qualifiers.get(key)
    if val and isinstance(val, list) and len(val) > 0 and val[0] is not None:
        return str(val[0])
    elif val and isinstance(val, str):
        return val
    return fallback


def extract_cds_data(uploaded_files, codon_table: int = 5) -> list:
    """Extracts DNA and Protein sequences from CDS features with gene standardization."""
    records_data = []

    for uploaded_file in uploaded_files:
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        content = uploaded_file.getvalue().decode("utf-8", errors="replace")

        if ext in ["gbk", "gb", "gbff"]:
            string_io = io.StringIO(content)
            for record in SeqIO.parse(string_io, "genbank"):
                annotations = record.annotations if record.annotations is not None else {}

                raw_organism = annotations.get("organism")
                access_code = record.id or "Unknown"
                if not raw_organism or str(raw_organism).strip() in ["", "."]:
                    organism = access_code.replace("_", " ")
                else:
                    organism = str(raw_organism)

                for feature in (record.features or []):
                    if feature.type == "CDS":
                        qualifiers = feature.qualifiers if feature.qualifiers is not None else {}

                        try:
                            seq_dna = str(feature.extract(record.seq)).upper() if record.seq else ""
                        except Exception:
                            seq_dna = ""
                        try:                       # /codon_start: keep DNA in frame with /translation
                            seq_dna = seq_dna[max(int(qualifiers.get("codon_start", ["1"])[0]), 1) - 1:]
                        except ValueError:
                            pass

                        # the code stated in the file wins over the one chosen on the page
                        stated = safe_get_qualifier(qualifiers, "transl_table", fallback="")
                        table_id = int(stated) if stated.isdigit() and int(stated) in CodonTable.unambiguous_dna_by_id \
                            else codon_table
                        translation = safe_get_qualifier(qualifiers, "translation", fallback="")
                        if not translation and seq_dna:
                            translation = translate_dna(seq_dna, table_id=table_id)

                        gene_name = standard_gene_name(*(safe_get_qualifier(qualifiers, k)
                                                         for k in ("gene", "product", "locus_tag", "note")))
                        product = safe_get_qualifier(qualifiers, "product", fallback="N/A")

                        records_data.append({
                            "File": uploaded_file.name,
                            "Species / Organism": organism,
                            "Accession ID": record.id or "N/A",
                            "Gene": gene_name,
                            "Product": product,
                            "Genetic Code": table_id,
                            "DNA Length (bp)": len(seq_dna),
                            "Protein Length (aa)": len(translation) if translation else 0,
                            "DNA Sequence": seq_dna,
                            "Amino Acid Sequence": translation if translation else "Not provided"
                        })

        elif ext in ["gff", "gff3"]:
            lines = content.splitlines()
            organism_fallback = uploaded_file.name.rsplit(".", 1)[0]

            for line in lines:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 9:
                    seqid, source, ftype, start, end, score, strand, phase, attributes_raw = parts[:9]
                    if ftype == "CDS":
                        attr_dict = {}
                        for item in attributes_raw.split(";"):
                            if "=" in item:
                                k, v = item.split("=", 1)
                                attr_dict[k.strip()] = v.strip()

                        raw_organism = attr_dict.get("organism", attr_dict.get("species", ""))
                        if not raw_organism or str(raw_organism).strip() in ["", "."]:
                            organism = seqid.replace("_", " ") if seqid else organism_fallback.replace("_", " ")
                        else:
                            organism = str(raw_organism)

                        gene_name = standard_gene_name(*(attr_dict.get(k) for k in ("gene", "Name", "product", "ID")))
                        translation = attr_dict.get("translation", "")
                        product = attr_dict.get("product", "N/A")

                        records_data.append({
                            "File": uploaded_file.name,
                            "Species / Organism": organism,
                            "Accession ID": seqid,
                            "Gene": gene_name,
                            "Product": product,
                            "Genetic Code": codon_table,
                            "DNA Length (bp)": 0,
                            "Protein Length (aa)": len(translation) if translation else 0,
                            "DNA Sequence": "",
                            "Amino Acid Sequence": translation if translation else "Not provided"
                        })

    return label_individuals(records_data)


def concatenate_cds_data(df: pd.DataFrame, selected_genes: list = None) -> pd.DataFrame:
    """Concatenates CDS sequences (DNA and AA) per organism."""
    if df.empty:
        return pd.DataFrame()

    df_filtered = df[df["Gene"].isin(selected_genes)].copy() if selected_genes else df.copy()
    concat_records = []

    for organism, group in df_filtered.groupby("Species / Organism"):
        if selected_genes:
            group["Gene_Cat"] = pd.Categorical(group["Gene"], categories=selected_genes, ordered=True)
            group = group.sort_values("Gene_Cat")
        else:
            group = group.sort_values("Gene")

        group_unique = group.drop_duplicates(subset=["Gene"])

        concat_dna = "".join(group_unique["DNA Sequence"].fillna("").tolist())
        valid_aa = [
            seq for seq in group_unique["Amino Acid Sequence"]
            if seq and seq != "Not provided"
        ]
        concat_aa = "".join(valid_aa)

        file_ref = group_unique["File"].iloc[0] if not group_unique.empty else "N/A"
        access_ref = group_unique["Accession ID"].iloc[0] if not group_unique.empty else "N/A"
        genes_included = ", ".join(group_unique["Gene"].tolist())

        concat_records.append({
            "File": file_ref,
            "Species / Organism": organism,
            "Accession ID": access_ref,
            "Gene": "CONCATENATED",
            "Product": f"Concatenation ({len(group_unique)} genes): {genes_included}",
            "DNA Length (bp)": len(concat_dna),
            "Protein Length (aa)": len(concat_aa),
            "DNA Sequence": concat_dna,
            "Amino Acid Sequence": concat_aa if concat_aa else "Not provided"
        })

    return pd.DataFrame(concat_records)


def analyze_protein_properties(aa_seq: str) -> dict:
    """Calculates global physicochemical properties including Aromaticity (AROMO)."""
    if not aa_seq or not isinstance(aa_seq, str):
        return {"mw_kda": 0.0, "pi": 0.0, "gravy": 0.0, "aromo": 0.0, "instability": 0.0, "hydrophobic_pct": 0.0, "charged_pct": 0.0}

    valid_aa = "".join([c for c in aa_seq.upper() if c in "ACDEFGHIKLMNPQRSTVWY"])
    if len(valid_aa) < 5:
        return {"mw_kda": 0.0, "pi": 0.0, "gravy": 0.0, "aromo": 0.0, "instability": 0.0, "hydrophobic_pct": 0.0, "charged_pct": 0.0}

    pa = ProteinAnalysis(valid_aa)
    # fractions (0-1); the amino_acids_percent attribute stays None until this is called
    # (Biopython <= 1.81), which left hydrophobic% and charged% at 0
    counts = pa.get_amino_acids_percent() or {}

    hydrophobic = sum(counts.get(a, 0) for a in ['A', 'V', 'I', 'L', 'M', 'F', 'W', 'P']) * 100
    charged = sum(counts.get(a, 0) for a in ['R', 'H', 'K', 'D', 'E']) * 100

    return {
        "mw_kda": round(pa.molecular_weight() / 1000.0, 2),
        "pi": round(pa.isoelectric_point(), 2),
        "gravy": round(pa.gravy(), 3),
        "aromo": round(pa.aromaticity(), 3),
        "instability": round(pa.instability_index(), 2),
        "hydrophobic_pct": round(hydrophobic, 1),
        "charged_pct": round(charged, 1)
    }


def compute_kyte_doolittle(aa_seq: str, window_size: int = 19):
    """Calculates Kyte-Doolittle hydropathy profile."""
    if not aa_seq:
        return [], []
    valid_seq = [c for c in aa_seq.upper() if c in KD_SCALE]
    if len(valid_seq) < window_size:
        return [], []

    scores, positions = [], []
    half = window_size // 2
    for i in range(len(valid_seq) - window_size + 1):
        window = valid_seq[i:i + window_size]
        score = sum(KD_SCALE[aa] for aa in window) / window_size
        scores.append(round(score, 3))
        positions.append(i + half + 1)

    return positions, scores


def compute_identity_matrix(sub_df: pd.DataFrame) -> pd.DataFrame:
    """Calculates percentage identity matrix without memory overflow."""
    species = sub_df["Species / Organism"].tolist()
    seqs = sub_df["Amino Acid Sequence"].tolist()
    n = len(species)
    matrix = np.zeros((n, n))
    aligner = protein_aligner()

    for i in range(n):
        for j in range(n):
            if i == j:
                matrix[i][j] = 100.0
            elif i < j:
                s1, s2 = seqs[i], seqs[j]
                if not s1 or not s2 or s1 == "Not provided" or s2 == "Not provided":
                    val = 0.0
                else:
                    aln = aligner.align(s1.replace("*", ""), s2.replace("*", ""))[0]
                    same = sum(x == y and x != "-" for x, y in zip(aln[0], aln[1]))
                    max_len = max(len(s1), len(s2))
                    val = round((same / max_len) * 100.0, 2) if max_len > 0 else 0.0
                matrix[i][j] = val
                matrix[j][i] = val

    return pd.DataFrame(matrix, index=species, columns=species)


def count_pathways_2diff(c1: str, c2: str, diff_positions: list, codon_map: dict) -> tuple:
    """Calculates average Sd and Nd for 2 differences between c1 and c2 across valid pathways."""
    pos1, pos2 = diff_positions
    int1 = c1[:pos1] + c2[pos1] + c1[pos1+1:]
    int2 = c1[:pos2] + c2[pos2] + c1[pos2+1:]

    pathways = [[int1], [int2]]
    valid_sd, valid_nd = [], []

    for path in pathways:
        step_c = c1
        sd_path, nd_path = 0.0, 0.0
        stop_found = False
        for next_c in path + [c2]:
            aa_start = codon_map.get(step_c, '*')
            aa_end = codon_map.get(next_c, '*')
            if aa_end == '*':
                stop_found = True
                break
            if aa_start == aa_end:
                sd_path += 1.0
            else:
                nd_path += 1.0
            step_c = next_c

        if not stop_found:
            valid_sd.append(sd_path)
            valid_nd.append(nd_path)

    if valid_sd:
        return sum(valid_sd) / len(valid_sd), sum(valid_nd) / len(valid_nd)
    else:
        aa1 = codon_map.get(c1, '*')
        aa2 = codon_map.get(c2, '*')
        return (2.0, 0.0) if aa1 == aa2 else (0.5, 1.5)


def count_pathways_3diff(c1: str, c2: str, codon_map: dict) -> tuple:
    """Calculates average Sd and Nd for 3 differences between c1 and c2 across 6 pathways."""
    permutations = list(itertools.permutations([0, 1, 2]))
    valid_sd, valid_nd = [], []

    for perm in permutations:
        curr = list(c1)
        path = []
        for pos in perm[:2]:
            curr[pos] = c2[pos]
            path.append("".join(curr))

        step_c = c1
        sd_path, nd_path = 0.0, 0.0
        stop_found = False
        for next_c in path + [c2]:
            aa_start = codon_map.get(step_c, '*')
            aa_end = codon_map.get(next_c, '*')
            if aa_end == '*':
                stop_found = True
                break
            if aa_start == aa_end:
                sd_path += 1.0
            else:
                nd_path += 1.0
            step_c = next_c

        if not stop_found:
            valid_sd.append(sd_path)
            valid_nd.append(nd_path)

    if valid_sd:
        return sum(valid_sd) / len(valid_sd), sum(valid_nd) / len(valid_nd)
    else:
        aa1 = codon_map.get(c1, '*')
        aa2 = codon_map.get(c2, '*')
        return (3.0, 0.0) if aa1 == aa2 else (0.75, 2.25)


def nei_gojobori_dnds(dna1: str, dna2: str, aa1: str = "", aa2: str = "", table_id: int = 5) -> dict:
    """Estimates dN/dS ratio using Nei-Gojobori (1986) method with Jukes-Cantor distance correction."""
    if not dna1 or not dna2 or len(dna1) < 9 or len(dna2) < 9:
        return None

    dna1 = dna1.upper().replace("U", "T")
    dna2 = dna2.upper().replace("U", "T")

    # Fallback to translation if AA sequence is missing
    if not aa1 or aa1 == "Not provided":
        aa1 = translate_dna(dna1, table_id=table_id)
    if not aa2 or aa2 == "Not provided":
        aa2 = translate_dna(dna2, table_id=table_id)

    if not aa1 or not aa2:
        return None

    aligner = protein_aligner()

    try:
        aln = next(iter(aligner.align(aa1.replace("*", "X"), aa2.replace("*", "X"))))
    except (StopIteration, Exception):
        return None

    aligned_aa1, aligned_aa2 = aln[0], aln[1]
    codon_map = get_codon_map(table_id)

    S_sites, N_sites = 0.0, 0.0
    Sd, Nd = 0.0, 0.0
    valid_codons = 0
    idx1, idx2 = 0, 0

    for a1, a2 in zip(aligned_aa1, aligned_aa2):
        c1 = dna1[idx1*3 : (idx1+1)*3] if a1 != '-' else '---'
        c2 = dna2[idx2*3 : (idx2+1)*3] if a2 != '-' else '---'

        if a1 != '-':
            idx1 += 1
        if a2 != '-':
            idx2 += 1

        if len(c1) != 3 or len(c2) != 3 or '-' in c1 or '-' in c2:
            continue
        if any(base not in 'ACGT' for base in c1 + c2):
            continue

        aa_c1 = codon_map.get(c1, 'X')
        aa_c2 = codon_map.get(c2, 'X')

        if aa_c1 == '*' or aa_c2 == '*' or aa_c1 == 'X' or aa_c2 == 'X':
            continue

        valid_codons += 1

        # 1. Calculate S and N sites for the codon pair
        s_pair = 0.0
        for c in (c1, c2):
            s_c = 0.0
            orig_aa = codon_map[c]
            for pos in range(3):
                syn_count = 0
                for base in ('A', 'C', 'G', 'T'):
                    if base != c[pos]:
                        mut_c = c[:pos] + base + c[pos+1:]
                        mut_aa = codon_map.get(mut_c, 'X')
                        if mut_aa == orig_aa and mut_aa != '*':
                            syn_count += 1
                s_c += (syn_count / 3.0)
            s_pair += s_c

        s_pair /= 2.0
        n_pair = 3.0 - s_pair

        S_sites += s_pair
        N_sites += n_pair

        # 2. Calculate Sd and Nd differences
        if c1 != c2:
            diff_positions = [i for i in range(3) if c1[i] != c2[i]]
            k = len(diff_positions)

            if k == 1:
                if aa_c1 == aa_c2:
                    Sd += 1.0
                else:
                    Nd += 1.0
            elif k == 2:
                sd_inc, nd_inc = count_pathways_2diff(c1, c2, diff_positions, codon_map)
                Sd += sd_inc
                Nd += nd_inc
            elif k == 3:
                sd_inc, nd_inc = count_pathways_3diff(c1, c2, codon_map)
                Sd += sd_inc
                Nd += nd_inc

    if S_sites == 0 or N_sites == 0 or valid_codons == 0:
        return None

    pS = Sd / S_sites
    pN = Nd / N_sites

    # Jukes-Cantor correction; undefined (saturated) when p >= 0.75, and then so is the ratio
    dS = -0.75 * math.log(1.0 - (4.0 / 3.0) * pS) if pS < 0.75 else float("nan")
    dN = -0.75 * math.log(1.0 - (4.0 / 3.0) * pN) if pN < 0.75 else float("nan")

    ratio = dN / dS if dS > 0 else float("nan")      # dS = 0: no synonymous change, ratio undefined

    return {
        "aligned_codons": valid_codons,
        "Sd": round(Sd, 2),
        "Nd": round(Nd, 2),
        "pS": round(pS, 4),
        "pN": round(pN, 4),
        "dS": round(dS, 4),
        "dN": round(dN, 4),
        "dN/dS": round(ratio, 4)
    }


def mean_ratio(d: pd.DataFrame) -> float:
    """Mean dN / mean dS over the pairs where both are defined. The mean of the ratios would be ruled by the
    pairs with a tiny dS."""
    d = d.dropna(subset=["dN", "dS"])
    return float(d["dN"].sum() / d["dS"].sum()) if d["dS"].sum() > 0 else float("nan")


def compute_batch_dnds(df: pd.DataFrame, codon_table: int = 5) -> pd.DataFrame:
    """Calculates dN/dS for all species combinations across all genes automatically."""
    results = []
    df_valid = df[(df["DNA Sequence"].notna()) & (df["DNA Sequence"].str.len() >= 9)].copy()

    for gene, group in df_valid.groupby("Gene"):
        group_unique = group.drop_duplicates(subset=["Species / Organism"])
        species_list = group_unique["Species / Organism"].tolist()

        for sp1, sp2 in combinations(species_list, 2):
            row1 = group_unique[group_unique["Species / Organism"] == sp1].iloc[0]
            row2 = group_unique[group_unique["Species / Organism"] == sp2].iloc[0]

            codes = sorted({int(r.get("Genetic Code", codon_table)) for r in (row1, row2)})
            res = nei_gojobori_dnds(
                row1["DNA Sequence"], row2["DNA Sequence"],
                row1["Amino Acid Sequence"], row2["Amino Acid Sequence"],
                table_id=codes[0] if len(codes) == 1 else codon_table
            )

            if res:
                ratio = res["dN/dS"]
                if math.isnan(res["dS"]):
                    status = "⛔ dS saturated (pS ≥ 0.75)"
                elif math.isnan(ratio):
                    status = "— dS = 0 (ratio undefined)"
                elif math.isnan(res["dN"]):
                    status = "⛔ dN saturated (pN ≥ 0.75)"
                elif ratio < 0.25:
                    status = "dN/dS < 0.25 (strong constraint)"
                elif ratio < 0.9:
                    status = "dN/dS 0.25–0.9 (constraint)"
                elif ratio <= 1.1:
                    status = "dN/dS ≈ 1"
                else:
                    # a whole-gene pairwise ratio is not a test of positive selection (no p-value; a few
                    # selected sites are swamped by the constrained rest, and a small dS inflates it)
                    status = "dN/dS > 1.1 (descriptive; not a test)"

                results.append({
                    "Gene": gene,
                    "Species 1": sp1,
                    "Species 2": sp2,
                    "Aligned Codons": res["aligned_codons"],
                    "dS": res["dS"],
                    "dN": res["dN"],
                    "dN/dS": ratio,
                    "Evolutionary Regime": status
                })

    return pd.DataFrame(results)


def main():
    st.markdown('<p class="main-header">🧪 Protein & Functional Suite</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Two-step extraction: parse CDS sequences (DNA/AA) and execute automated evolutionary and physicochemical analyses.</p>',
        unsafe_allow_html=True
    )
    st.divider()

    # STEP 1: EXTRACTION CONTROLS
    st.markdown("### 1️⃣ Step 1: Upload & Extract CDS Sequences")
    col_cfg, col_up = st.columns([1, 2])

    with col_cfg:
        code_options = [1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 16, 21, 22, 23, 24, 25]
        format_func = lambda x: f"Table {x} - {CodonTable.unambiguous_dna_by_id[x].names[0]}" if x in CodonTable.unambiguous_dna_by_id else f"Table {x}"
        default_idx = code_options.index(5) if 5 in code_options else 0

        codon_table = st.selectbox(
            "Genetic Code Table",
            options=code_options,
            index=default_idx,
            format_func=format_func,
            help="Used for the CDS whose file does not state /transl_table; otherwise the stated code is used."
        )

    with col_up:
        uploaded_files = workspace.uploader(
            "Select files (.gbk, .gb, .gbff, .gff, .gff3)",
            type=["gbk", "gb", "gbff", "gff", "gff3"],
            accept_multiple_files=True
        )

    btn_extract = st.button("🚀 Extract DNA & Proteins", type="primary", use_container_width=True)

    if btn_extract:
        if not uploaded_files:
            st.warning("⚠️ Upload at least one file to extract.")
            return

        with st.spinner("Extracting and standardizing CDS sequences..."):
            extracted_records = extract_cds_data(uploaded_files, codon_table=codon_table)

        if not extracted_records:
            st.error("No CDS features were found in the uploaded files.")
            return

        df_raw = pd.DataFrame(extracted_records)
        st.session_state["df_extracted"] = df_raw
        st.session_state["df_analyzed"] = None
        st.session_state["df_dnds_results"] = None
        st.success(f"✅ Extraction completed! **{len(df_raw)}** CDS features standardized.")

    # DISPLAY EXTRACTED DATA
    if "df_extracted" in st.session_state and st.session_state["df_extracted"] is not None:
        df_ext = st.session_state["df_extracted"]

        with st.expander("📋 View Extracted Sequences (DNA & Protein)", expanded=False):
            st.dataframe(df_ext[["File", "Species / Organism", "Gene", "Product", "DNA Length (bp)", "Protein Length (aa)"]], use_container_width=True)

        st.divider()
        st.markdown("### 2️⃣ Step 2: Physicochemical & Evolutionary Analyses")

        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Physicochemical & Pseudogenes",
            "📈 Hydropathy (Kyte-Doolittle)",
            "🔀 Identity Matrix",
            "🧬 Evolutionary Selection (dN/dS)"
        ])

        # TAB 1: PHYSICOCHEMICAL & PSEUDOGENES
        with tab1:
            st.subheader("📊 Physicochemical Analysis & Pseudogene Screening")

            if st.button("⚡ Run Physicochemical Analysis", key="run_pq"):
                with st.spinner("Calculating MW, pI, GRAVY, AROMO, and truncation status..."):
                    df_calc = df_ext.copy()

                    pq_list = [analyze_protein_properties(seq) for seq in df_calc["Amino Acid Sequence"]]
                    df_pq = pd.DataFrame(pq_list)

                    for col in df_pq.columns:
                        df_calc[col] = df_pq[col]

                    gene_medians = df_calc.groupby("Gene")["Protein Length (aa)"].transform("median")
                    df_calc["Pseudogene Status"] = df_calc.apply(
                        lambda r: "⚠️ Truncated / Pseudogene" if (
                            gene_medians.get(r.name) is not None
                            and gene_medians[r.name] > 0
                            and r["Protein Length (aa)"] < 0.8 * gene_medians[r.name]
                        ) else "OK Functional",
                        axis=1
                    )

                    st.session_state["df_analyzed"] = df_calc

            if "df_analyzed" in st.session_state and st.session_state["df_analyzed"] is not None:
                df_a = st.session_state["df_analyzed"]

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Total CDS", len(df_a))
                m2.metric("Potential Pseudogenes", len(df_a[df_a["Pseudogene Status"].str.contains("Truncated")]))
                m3.metric("Mean GRAVY", round(df_a["gravy"].mean(), 3))
                m4.metric("Mean AROMO", round(df_a["aromo"].mean(), 3))
                m5.metric("Mean pI", round(df_a["pi"].mean(), 2))

                cols_view = [
                    "File", "Species / Organism", "Gene", "Product",
                    "Protein Length (aa)", "mw_kda", "pi", "gravy", "aromo",
                    "instability", "hydrophobic_pct", "Pseudogene Status"
                ]
                st.dataframe(df_a[cols_view], use_container_width=True)

                c_csv, c_excel = st.columns(2)
                c_csv.download_button(
                    "📄 Download Full CSV",
                    df_a.to_csv(index=False).encode("utf-8"),
                    "protein_physicochemical.csv",
                    "text/csv",
                    use_container_width=True, on_click="ignore"
                )

                output = io.BytesIO()
                with pd.ExcelWriter(output, engine="openpyxl") as writer:
                    df_a.to_excel(writer, index=False, sheet_name="Proteins")
                c_excel.download_button(
                    "📊 Download Full Excel",
                    output.getvalue(),
                    "protein_physicochemical.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True, on_click="ignore"
                )

        # TAB 2: KYTE-DOOLITTLE HYDROPATHY
        with tab2:
            st.subheader("📈 Transmembrane Domain Mapping & Comparative Hydropathy")
            c1, c2, c3 = st.columns([1, 2, 1])

            sel_gene_kd = c1.selectbox("Target Gene", options=sorted(df_ext["Gene"].unique()), key="kd_gene")
            sub_kd = df_ext[df_ext["Gene"] == sel_gene_kd]

            species_avail = sorted(sub_kd["Species / Organism"].unique())
            sel_sps_kd = c2.multiselect(
                "Select Species to Compare",
                options=species_avail,
                default=species_avail,
                key="kd_sps"
            )

            window_size = c3.slider("Sliding Window", min_value=7, max_value=25, value=19, step=2)

            if st.button("📉 Generate Comparative Hydropathy Plot", key="run_kd"):
                if not sel_sps_kd:
                    st.warning("Please select at least one species to plot.")
                else:
                    fig, ax = plt.subplots(figsize=(11, 5), dpi=PREVIEW_DPI)

                    plotted_count = 0
                    single_mode = (len(sel_sps_kd) == 1)

                    for sp in sel_sps_kd:
                        row_sp = sub_kd[sub_kd["Species / Organism"] == sp]
                        if not row_sp.empty:
                            aa_seq_kd = row_sp.iloc[0]["Amino Acid Sequence"]
                            pos, scores = compute_kyte_doolittle(aa_seq_kd, window_size=window_size)

                            if pos:
                                plotted_count += 1
                                line, = ax.plot(pos, scores, linewidth=1.8, alpha=0.85, label=sp)

                                if single_mode:
                                    ax.fill_between(pos, scores, 0, where=(np.array(scores) > 0), color='#3B82F6', alpha=0.25)
                                    ax.fill_between(pos, scores, 0, where=(np.array(scores) <= 0), color='#EF4444', alpha=0.25)

                    if plotted_count > 0:
                        ax.axhline(0, color="gray", linestyle="--", alpha=0.6, label="Neutral (0.0)")
                        ax.axhline(1.6, color="red", linestyle=":", label="Transmembrane Threshold (> 1.6)")
                        ax.set_xlabel("Amino Acid Position")
                        ax.set_ylabel("Kyte-Doolittle Hydropathy Score")
                        ax.set_title(f"Hydropathy Profile Comparison: Gene {sel_gene_kd} ({plotted_count} species)")
                        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
                        ax.grid(True, linestyle=":", alpha=0.4)
                        plt.tight_layout()
                        show_matplotlib(fig, f"hydropathy_{sel_gene_kd}", key="prot_kd")
                    else:
                        plt.close(fig)
                        st.warning("Sequences are too short for the selected sliding window.")

        # TAB 3: IDENTITY MATRIX
        with tab3:
            st.subheader("🔀 Percent Identity Matrix (%)")

            modo_identidade = st.radio(
                "Analysis Mode:",
                ["Single Gene", "Concatenated CDS (Multigene)"],
                horizontal=True,
                key="modo_matriz"
            )

            if modo_identidade == "Single Gene":
                sel_gene_id = st.selectbox("Select Gene", options=sorted(df_ext["Gene"].unique()), key="id_gene")
                sub_id = df_ext[df_ext["Gene"] == sel_gene_id].drop_duplicates(subset=["Species / Organism"])
            else:
                genes_disponiveis = sorted([g for g in df_ext["Gene"].unique() if g != "N/A"])
                genes_selecionados = st.multiselect(
                    "Select genes to concatenate:",
                    options=genes_disponiveis,
                    default=genes_disponiveis,
                    key="genes_concat_tab3"
                )

                if genes_selecionados:
                    sub_id = concatenate_cds_data(df_ext, selected_genes=genes_selecionados)
                    st.info(f"Concatenation active containing {len(genes_selecionados)} selected genes.")
                else:
                    sub_id = pd.DataFrame()
                    st.warning("Select at least one gene to perform concatenation.")

            if st.button("⚡ Calculate Identity Matrix", key="run_mat"):
                if len(sub_id) > 1:
                    with st.spinner("Aligning sequences and calculating identity matrix..."):
                        id_matrix = compute_identity_matrix(sub_id)
                        st.dataframe(id_matrix.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

                        n = len(id_matrix)
                        triu_indices = np.triu_indices(n, k=1)
                        pairwise_values = id_matrix.values[triu_indices]

                        if len(pairwise_values) > 0:
                            mean_global = np.mean(pairwise_values)
                            min_global = np.min(pairwise_values)
                            max_global = np.max(pairwise_values)

                            st.markdown("#### 📊 Global Identity Summary")
                            g1, g2, g3 = st.columns(3)
                            g1.metric("Global Mean Identity", f"{mean_global:.2f}%")
                            g2.metric("Minimum Identity", f"{min_global:.2f}%")
                            g3.metric("Maximum Identity", f"{max_global:.2f}%")
                else:
                    st.info("At least 2 species are required to compute an identity matrix.")

        # TAB 4: AUTOMATED dN/dS SELECTION ANALYSIS
        with tab4:
            st.subheader("🧬 Automated Evolutionary Selection Analysis (dN/dS)")
            st.caption("Batch pairwise analysis using Nei-Gojobori (1986) across all species and genes.")

            col_btn, col_flt = st.columns([1, 2])

            with col_btn:
                btn_calc_all = st.button("🚀 Calculate Batch dN/dS (All Genes)", type="primary", use_container_width=True)

            with col_flt:
                genes_disponiveis = sorted(df_ext[df_ext["DNA Sequence"] != ""]["Gene"].unique())
                gene_filter = st.multiselect("Filter visualization by Gene:", options=genes_disponiveis, default=genes_disponiveis)

            if btn_calc_all:
                with st.spinner("Aligning codons and computing batch dN/dS matrices..."):
                    df_dnds_all = compute_batch_dnds(df_ext, codon_table=codon_table)
                    st.session_state["df_dnds_results"] = df_dnds_all

            if "df_dnds_results" in st.session_state and st.session_state["df_dnds_results"] is not None:
                df_res = st.session_state["df_dnds_results"]

                if df_res.empty:
                    st.warning("Could not calculate dN/dS. Ensure valid DNA sequences are available.")
                else:
                    df_view = df_res[df_res["Gene"].isin(gene_filter)]

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Pairs Analyzed", len(df_view))
                    m2.metric("Mean dN / mean dS", f"{mean_ratio(df_view):.4f}" if not df_view.empty else "0")
                    m3.metric("Mean dS (Synonymous)", f"{df_view['dS'].mean():.4f}" if not df_view.empty else "0")
                    m4.metric("Mean dN (Nonsynonymous)", f"{df_view['dN'].mean():.4f}" if not df_view.empty else "0")

                    st.caption(
                        "Nei–Gojobori (1986) counts with the Jukes–Cantor correction, one ratio per pair of whole "
                        "genes. It is descriptive: it ignores the transition/transversion bias (strong in mtDNA), "
                        "which biases the synonymous-site count, and it is not a test of selection. For selection "
                        "use a likelihood method on a tree (codeml / HyPhy: branch-site, site models) or at least "
                        "a Ts/Tv-aware estimator (Yang & Nielsen 2000). Pairs with dS > ~1 are near saturation."
                    )
                    st.markdown("---")
                    st.markdown("### 📈 dN/dS Graphical Visualizations")

                    col_g1, col_g2 = st.columns(2)

                    # GRAPH 1: Mean dN/dS per Gene (Bar Chart)
                    with col_g1:
                        fig1, ax1 = plt.subplots(figsize=(6, 4), dpi=PREVIEW_DPI)
                        df_bar = pd.DataFrame([{"Gene": g, "dN/dS": mean_ratio(d)} for g, d in df_view.groupby("Gene")],
                                              columns=["Gene", "dN/dS"])

                        ax1.bar(df_bar["Gene"], df_bar["dN/dS"], color="#3B82F6", edgecolor="black", alpha=0.8)
                        ax1.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Neutral (dN/dS = 1.0)")
                        ax1.axhline(0.25, color="green", linestyle=":", linewidth=1.2, label="Strong Selection (< 0.25)")

                        ax1.set_ylabel("Mean dN / mean dS")
                        ax1.set_title("Mean dN / mean dS per Gene")
                        ax1.tick_params(axis='x', rotation=45)
                        ax1.legend(fontsize=8)
                        ax1.grid(axis='y', linestyle=':', alpha=0.6)
                        plt.tight_layout()
                        show_matplotlib(fig1, "protein_mean_dnds", key="prot_dnds_bar")

                    # GRAPH 2: dN vs dS Scatter Plot
                    with col_g2:
                        fig2, ax2 = plt.subplots(figsize=(6, 4), dpi=PREVIEW_DPI)

                        genes_unicos = df_view["Gene"].unique()
                        for g in genes_unicos:
                            sub_g = df_view[df_view["Gene"] == g]
                            ax2.scatter(sub_g["dS"], sub_g["dN"], label=g, alpha=0.7, s=40)

                        max_lim = max(df_view["dS"].max(), df_view["dN"].max(), 0.05) * 1.1
                        ax2.plot([0, max_lim], [0, max_lim], color="red", linestyle="--", alpha=0.7, label="dN = dS")

                        ax2.set_xlim(0, max_lim)
                        ax2.set_ylim(0, max_lim)
                        ax2.set_xlabel("dS (Synonymous Rate)")
                        ax2.set_ylabel("dN (Nonsynonymous Rate)")
                        ax2.set_title("dN vs dS Scatter Plot (Neutrality Boundary)")
                        ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
                        ax2.grid(True, linestyle=":", alpha=0.5)
                        plt.tight_layout()
                        show_matplotlib(fig2, "protein_dn_vs_ds", key="prot_dn_ds")

                    # GRAPH 3: Pairwise Heatmap per Gene
                    st.markdown("#### 🌡️ Pairwise Heatmap Between Species")
                    gene_sel_hm = st.selectbox("Select Gene for Heatmap:", options=sorted(df_view["Gene"].unique()))

                    sub_hm = df_view[df_view["Gene"] == gene_sel_hm]
                    if not sub_hm.empty:
                        # Build square matrix for dN/dS
                        sps = sorted(list(set(sub_hm["Species 1"].tolist() + sub_hm["Species 2"].tolist())))
                        hm_df = pd.DataFrame(index=sps, columns=sps, dtype=float)

                        for sp in sps:
                            hm_df.loc[sp, sp] = np.nan          # a genome with itself has no ratio

                        for _, r in sub_hm.iterrows():
                            hm_df.loc[r["Species 1"], r["Species 2"]] = r["dN/dS"]
                            hm_df.loc[r["Species 2"], r["Species 1"]] = r["dN/dS"]

                        fig3, ax3 = plt.subplots(figsize=(7, 5), dpi=PREVIEW_DPI)
                        cax = ax3.matshow(hm_df.astype(float), cmap="YlOrRd")
                        fig3.colorbar(cax)

                        ax3.set_xticks(range(len(sps)))
                        ax3.set_yticks(range(len(sps)))
                        ax3.set_xticklabels(sps, rotation=45, ha="left", fontsize=9)
                        ax3.set_yticklabels(sps, fontsize=9)
                        ax3.set_title(f"dN/dS Heatmap - Gene {gene_sel_hm}", pad=20)

                        plt.tight_layout()
                        show_matplotlib(fig3, f"protein_dnds_heatmap_{gene_sel_hm}", key="prot_dnds_hm")

                    st.markdown("---")
                    st.markdown("#### 📊 Evolutionary Means Summary Table")
                    df_summary = df_view.groupby("Gene").agg(
                        Pairs=("dN", "count"),
                        Mean_dS=("dS", "mean"),
                        Mean_dN=("dN", "mean"),
                    ).reset_index()
                    df_summary["Mean_dNdS"] = [mean_ratio(df_view[df_view["Gene"] == g]) for g in df_summary["Gene"]]

                    df_summary["Mean_dS"] = df_summary["Mean_dS"].round(4)
                    df_summary["Mean_dN"] = df_summary["Mean_dN"].round(4)
                    df_summary["Mean_dNdS"] = df_summary["Mean_dNdS"].round(4)

                    st.dataframe(df_summary, use_container_width=True)

                    st.markdown("#### 📋 Pairwise Analysis Details")
                    st.dataframe(
                        df_view.style.background_gradient(subset=["dN/dS"], cmap="YlOrRd"),
                        use_container_width=True
                    )

                    c1, c2 = st.columns(2)
                    c1.download_button(
                        "📄 Download dN/dS Report (CSV)",
                        df_view.to_csv(index=False).encode("utf-8"),
                        "evolutionary_selection_dnds.csv",
                        "text/csv",
                        use_container_width=True, on_click="ignore"
                    )

                    output_dnds = io.BytesIO()
                    with pd.ExcelWriter(output_dnds, engine="openpyxl") as writer:
                        df_summary.to_excel(writer, index=False, sheet_name="Gene Summary")
                        df_view.to_excel(writer, index=False, sheet_name="Pairwise Details")
                    c2.download_button(
                        "📊 Download dN/dS Report (Excel)",
                        output_dnds.getvalue(),
                        "evolutionary_selection_dnds.xlsx",
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True, on_click="ignore"
                    )


if __name__ == "__main__":
    main()
