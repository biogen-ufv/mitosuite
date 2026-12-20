import io
import csv
import json
import re
import unicodedata
import streamlit as st
from typing import Dict, Any, List
from Bio import SeqIO
from Bio.SeqFeature import AfterPosition, BeforePosition

from common.genes import feature_name

AMINO_ACID_MAP: Dict[str, str] = {
    "phenylalanine": "Phe", "phenylalanin": "Phe", "phe": "Phe",
    "leucine": "Leu", "leu": "Leu",
    "isoleucine": "Ile", "ile": "Ile",
    "methionine": "Met", "fmet": "fMet", "met": "Met",
    "valine": "Val", "val": "Val",
    "serine": "Ser", "ser": "Ser",
    "proline": "Pro", "pro": "Pro",
    "threonine": "Thr", "thr": "Thr",
    "alanine": "Ala", "ala": "Ala",
    "tyrosine": "Tyr", "tyr": "Tyr",
    "histidine": "His", "his": "His",
    "glutamine": "Gln", "gln": "Gln",
    "asparagine": "Asn", "asn": "Asn",
    "lysine": "Lys", "lys": "Lys",
    "aspartic acid": "Asp", "aspartate": "Asp", "asp": "Asp",
    "glutamic acid": "Glu", "glutamate": "Glu", "glu": "Glu",
    "cysteine": "Cys", "cys": "Cys",
    "tryptophan": "Trp", "trp": "Trp",
    "arginine": "Arg", "arg": "Arg",
    "glycine": "Gly", "gly": "Gly",
    "selenocysteine": "Sec", "sec": "Sec",
    "pyrrolysine": "Pyl", "pyl": "Pyl",
}

TRN_GENE_MAP: Dict[str, str] = {
    "trna": "Ala", "trnc": "Cys", "trnd": "Asp", "trne": "Glu",
    "trnf": "Phe", "trng": "Gly", "trnh": "His", "trni": "Ile",
    "trnk": "Lys", "trnl": "Leu", "trnm": "Met", "trnn": "Asn",
    "trnp": "Pro", "trnq": "Gln", "trnr": "Arg", "trns": "Ser",
    "trnt": "Thr", "trnv": "Val", "trnw": "Trp", "trny": "Tyr",
}

IGNORED_QUALIFIERS = {"mol_type", "transcript", "transcript_id", "translation"}


def clean_text(text: Any) -> str:
    """Converts input text to pure ASCII by removing accents and special characters."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKD", str(text))
    return normalized.encode("ascii", "ignore").decode("utf-8")


# whole words only: "conserved" is not Ser, and the word "tRNA" is not trnA (Ala)
_AA_WORD = re.compile(r"(?:(?<![a-z])|(?<=trna))(" + "|".join(sorted(AMINO_ACID_MAP, key=len, reverse=True))
                      + r")(?![a-z])", re.I)
_TRN_GENE = re.compile(r"(?<![A-Za-z])trn([ACDEFGHIKLMNPQRSTVWY])(?![a-z])")


def tbl_intervals(loc) -> List[str]:
    """Feature-table lines "start<TAB>end" of a location, one per piece, 5' -> 3' (minus strand: start > end);
    "<" marks a partial 5' end and ">" a partial 3' end."""
    out = []
    parts = list(loc.parts)
    for i, p in enumerate(parts):
        low, high = int(p.start) + 1, int(p.end)
        cut_low = isinstance(p.start, BeforePosition)
        cut_high = isinstance(p.end, AfterPosition)
        a, b, cut5, cut3 = (high, low, cut_high, cut_low) if p.strand == -1 else (low, high, cut_low, cut_high)
        out.append(f"{'<' if cut5 and i == 0 else ''}{a}\t{'>' if cut3 and i == len(parts) - 1 else ''}{b}")
    return out


def feature_span(feat, genome_len: int):
    """`(start, end, wraps_origin)`, 1-based inclusive, in the coordinates of the deposited genome.

    A feature written across the origin is a join of two pieces, one ending at the last base and
    one starting at the first. Biopython's `location.start` and `location.end` then give the outer
    bounds of that join, 1 and the genome length, so such a gene was exported as covering the whole
    genome. It is written here as start > end, the convention used elsewhere in MitoSuite."""
    parts = list(feat.location.parts)
    starts = [int(p.start) + 1 for p in parts]
    ends = [int(p.end) for p in parts]
    wraps = len(parts) > 1 and min(starts) == 1 and max(ends) == genome_len and genome_len > 0
    if not wraps:
        return min(starts), max(ends), False
    # the piece reaching the end of the genome runs into the piece starting at base 1
    tail_start = min(s for s, e in zip(starts, ends) if e == genome_len)
    head_end = max(e for s, e in zip(starts, ends) if s == 1)
    return tail_start, head_end, True


def format_trna_product(qualifiers: dict) -> str:
    """Extracts and formats tRNA amino acid into the standard tRNA-Xaa format."""
    candidates: List[str] = []
    for key in ["product", "gene", "note", "description"]:
        vals = qualifiers.get(key, [])
        if isinstance(vals, str):
            vals = [vals]
        candidates.extend(vals)

    for cand in candidates:
        m = _AA_WORD.search(cand)
        if m:
            return f"tRNA-{AMINO_ACID_MAP[m.group(1).lower()]}"
        m = _TRN_GENE.search(cand)
        if m:
            return f"tRNA-{TRN_GENE_MAP['trn' + m.group(1).lower()]}"

    return "tRNA-Xxx"


def extract_feature_name(feat: Any) -> str:
    """Extracts feature name with a clean fallback sequence."""
    qualifiers = feat.qualifiers
    ftype = clean_text(feat.type)

    if ftype.lower() == "trna":
        return format_trna_product(qualifiers)

    for key in ["gene", "product", "locus_tag", "note"]:
        if key in qualifiers and qualifiers[key]:
            val = qualifiers[key][0] if isinstance(qualifiers[key], (list, tuple)) else qualifiers[key]
            if val:
                return clean_text(val)

    return ftype


def extract_taxonomy_ranks(taxonomy_list: List[str]) -> Dict[str, str]:
    """Extracts Order and Family from taxonomic lineage (Metazoa / ICZN rules)."""
    if not taxonomy_list:
        return {"order": "", "family": ""}

    tokens = [clean_text(t).strip() for t in taxonomy_list if t.strip()]

    family = ""
    order = ""

    # 1. Family in Metazoa (ICZN Suffix: -idae)
    for token in reversed(tokens):
        if token.lower().endswith("idae"):
            family = token
            break

    # 2. Known Metazoan Orders
    known_orders = {
        "primates", "rodentia", "carnivora", "chiroptera", "cetacea", "cetartiodactyla",
        "lagomorpha", "diprotodontia", "perissodactyla", "artiodactyla", "eulipotyphla",
        "decapoda", "araneae", "opiliones", "scorpiones", "squamata", "testudines",
        "crocodilia", "anura", "caudata", "hymenoptera", "coleoptera", "diptera",
        "lepidoptera", "hemiptera", "orthoptera", "odonata", "blattodea"
    }

    for token in tokens:
        if token.lower() in known_orders:
            order = token
            break

    # 3. Common ordinal zoological suffixes (-iformes, -ptera, -odea)
    if not order:
        for token in reversed(tokens):
            t_lower = token.lower()
            if t_lower.endswith("iformes") or t_lower.endswith("ptera") or t_lower.endswith("odea"):
                order = token
                break

    # 4. Fallback: search for taxon immediately preceding Family
    if not order and family:
        try:
            fam_idx = tokens.index(family)
            if fam_idx > 0:
                for i in range(fam_idx - 1, max(-1, fam_idx - 6), -1):
                    cand = tokens[i]
                    cand_lower = cand.lower()
                    if not (cand_lower.endswith("aceae") or cand_lower.endswith("oidea") or cand_lower.endswith("inae")):
                        order = cand
                        break
        except ValueError:
            pass

    return {"order": order, "family": family}


def gbk_to_tbl(gbk_str: str) -> str:
    """Converts a GenBank (.gbk) string to NCBI TBL format."""
    tbl_lines: List[str] = []
    records = SeqIO.parse(io.StringIO(gbk_str), "genbank")

    for record in records:
        org_name = record.annotations.get("organism")
        if not org_name:
            for feat in record.features:
                if feat.type == "source" and "organism" in feat.qualifiers:
                    org_qual = feat.qualifiers["organism"]
                    org_name = org_qual[0] if isinstance(org_qual, (list, tuple)) else org_qual
                    break

        if org_name:
            rec_id = clean_text(str(org_name).replace(" ", "_"))
        else:
            rec_id = clean_text(record.id)

        tbl_lines.append(f">Feature {rec_id}")

        for feat in record.features:
            ftype = clean_text(feat.type)
            intervals = tbl_intervals(feat.location)
            tbl_lines.append(f"{intervals[0]}\t{ftype}")
            tbl_lines.extend(intervals[1:])

            qualifiers = dict(feat.qualifiers)

            if ftype == "source" and "organism" not in qualifiers:
                org = record.annotations.get("organism")
                if org:
                    qualifiers["organism"] = [org]

            if ftype.lower() == "trna":
                trna_prod = format_trna_product(qualifiers)
                qualifiers["product"] = [trna_prod]

            for qual, vals in qualifiers.items():
                qual_clean = clean_text(qual)
                if qual_clean.lower() in IGNORED_QUALIFIERS:
                    continue
                if isinstance(vals, (list, tuple)):
                    for val in vals:
                        tbl_lines.append(f"\t\t\t{qual_clean}\t{clean_text(val)}")
                else:
                    tbl_lines.append(f"\t\t\t{qual_clean}\t{clean_text(vals)}")

    return "\n".join(tbl_lines)


def generate_wp_csv(gbk_str: str) -> str:
    """Generates an RFC 4180 compliant CSV containing species metadata, complete nucleotide sequence, and structured feature JSON."""
    records = SeqIO.parse(io.StringIO(gbk_str), "genbank")
    output = io.StringIO()

    writer = csv.writer(output, quoting=csv.QUOTE_ALL, lineterminator="\n")

    # Header section including full_sequence for complete DNA retrieval
    writer.writerow([
        "mitobase_code", "species_name", "order_name", "family_name",
        "genbank_acc", "genome_size", "gc_content", "taxonomy_lineage",
        "dloop_size", "dloop_gc", "gene_order", "full_sequence", "features_data"
    ])

    dloop_keys = {"d_loop", "d-loop", "control_region", "at_rich_region"}

    for record in records:
        # Extract full DNA sequence
        seq_str = clean_text(str(record.seq).upper().strip())
        size = len(seq_str)
        gc_content = round((seq_str.count('G') + seq_str.count('C')) / size * 100, 2) if size > 0 else 0.0

        species = clean_text(record.annotations.get("organism", "Unknown"))
        acc = clean_text(record.id)

        tax_list = record.annotations.get("taxonomy", [])
        taxonomy_str = clean_text("; ".join(tax_list))

        tax_ranks = extract_taxonomy_ranks(tax_list)
        order_name = tax_ranks["order"]
        family_name = tax_ranks["family"]

        mb_code = f"MB_{acc}"

        features_list: List[Dict[str, Any]] = []
        gene_order_items: List[str] = []

        dloop_size = 0
        dloop_gc = 0.0

        for feat in record.features:
            if feat.type.lower() in ["source"]:
                continue

            f_start, f_end, f_wraps = feature_span(feat, len(record.seq))
            f_size = len(feat.location)
            strand_str = "+" if feat.location.strand == 1 else ("-" if feat.location.strand == -1 else "+")

            try:
                f_seq = str(feat.extract(record.seq)).upper()
                f_gc = round((f_seq.count('G') + f_seq.count('C')) / f_size * 100, 2) if f_size > 0 else 0.0
            except Exception:
                f_seq = ""
                f_gc = 0.0

            f_name = extract_feature_name(feat)
            ftype_lower = feat.type.lower()

            # Check for D-loop / Control Region
            is_dloop = ftype_lower in dloop_keys or feature_name(feat) == "CR"
            if not is_dloop and ftype_lower in ["misc_feature", "region"]:
                prod = "".join(feat.qualifiers.get("product", [])).lower()
                note = "".join(feat.qualifiers.get("note", [])).lower()
                gene = "".join(feat.qualifiers.get("gene", [])).lower()
                if any(k in prod or k in note or k in gene for k in ["d-loop", "d_loop", "control region", "at-rich"]):
                    is_dloop = True

            if is_dloop and dloop_size == 0:
                dloop_size = f_size
                dloop_gc = f_gc

            # Populate gene order sequence
            if f_name and f_name.lower() not in ["source"]:
                gene_order_items.append(f"{f_name}({strand_str})")

            features_list.append({
                "type": clean_text(feat.type),
                "name": f_name,
                "start": f_start,
                "end": f_end,
                "wraps_origin": f_wraps,
                "strand": strand_str,
                "size": f_size,
                "gc": f_gc,
                "seq": f_seq
            })

        gene_order_str = "; ".join(gene_order_items)
        features_json = json.dumps(features_list, ensure_ascii=True)

        writer.writerow([
            mb_code, species, order_name, family_name,
            acc, size, gc_content, taxonomy_str,
            dloop_size, dloop_gc, gene_order_str, seq_str, features_json
        ])

    return output.getvalue()


def gff_to_tbl(gff_str: str) -> str:
    """Converts a GFF3 (.gff) string to NCBI TBL format."""
    tbl_lines: List[str] = []
    current_seq = None
    lengths: Dict[str, int] = {}              # of each sequence: a feature across the origin ends past it

    for line in gff_str.splitlines():
        line = line.strip()
        region = re.match(r"##sequence-region\s+(\S+)\s+1\s+(\d+)", line)
        if region:
            lengths[region.group(1)] = int(region.group(2))
        if line.startswith("#") or not line:
            continue

        parts = line.split("\t")
        if len(parts) < 9:
            continue

        seqid, _, ftype, start, end, _, strand, _, attrs_str = parts
        seqid_clean = clean_text(seqid)
        ftype_clean = clean_text(ftype)

        if seqid_clean != current_seq:
            current_seq = seqid_clean
            tbl_lines.append(f">Feature {current_seq}")

        if ftype.lower() in ("region", "source") and start == "1":
            lengths.setdefault(seqid, int(end))
        length = lengths.get(seqid, 0)
        pieces = [(start, end)]
        if length and int(start) <= length < int(end):
            pieces = [(start, str(length)), ("1", str(int(end) - length))]
        if strand == "-":
            pieces = [(b, a) for a, b in reversed(pieces)]
        tbl_lines.append(f"{pieces[0][0]}\t{pieces[0][1]}\t{ftype_clean}")
        tbl_lines.extend(f"{a}\t{b}" for a, b in pieces[1:])

        attr_dict = {}
        for attr in attrs_str.split(";"):
            if "=" in attr:
                k, v = attr.split("=", 1)
                attr_dict[clean_text(k.strip())] = clean_text(v.strip())

        if ftype_clean.lower() in ["trna", "trna_gene", "trna-gene"]:
            trna_prod = format_trna_product({k: [v] for k, v in attr_dict.items()})
            attr_dict["product"] = trna_prod

        for key, val in attr_dict.items():
            if key.lower() in IGNORED_QUALIFIERS:
                continue
            tbl_lines.append(f"\t\t\t{key}\t{val}")

    return "\n".join(tbl_lines)


def run():
    st.title("Genomic Annotation Converter & MitoBase Extractor")
    st.markdown("Upload `.gbk` or `.gff` files to generate NCBI `.tbl` and MitoBase `.csv` imports.")

    uploaded_file = st.file_uploader(
        "Select a .gbk, .gb, .gff, or .gff3 file",
        type=["gbk", "gb", "gff", "gff3"]
    )

    if uploaded_file is not None:
        file_ext = uploaded_file.name.split(".")[-1].lower()
        content = uploaded_file.getvalue().decode("utf-8", errors="replace")

        if st.button("Process and Convert"):
            try:
                base_name = uploaded_file.name.rsplit(".", 1)[0]

                if file_ext in ["gbk", "gb"]:
                    tbl_result = gbk_to_tbl(content)
                    wp_csv_result = generate_wp_csv(content)

                    st.success("Conversion completed successfully!")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.download_button(
                            label="📥 Download NCBI .TBL",
                            data=tbl_result,
                            file_name=f"{base_name}.tbl",
                            mime="text/plain", on_click="ignore"
                        )
                    with col2:
                        st.download_button(
                            label="📥 Download MitoBase .CSV",
                            data=wp_csv_result,
                            file_name=f"{base_name}_MitoBase.csv",
                            mime="text/csv", on_click="ignore"
                        )
                else:
                    tbl_result = gff_to_tbl(content)
                    st.success("Conversion completed successfully!")
                    st.info("Note: CSV extraction for MitoBase requires sequence data and is currently supported for .gbk files.")

                    st.download_button(
                        label="📥 Download NCBI .TBL",
                        data=tbl_result,
                        file_name=f"{base_name}.tbl",
                        mime="text/plain", on_click="ignore"
                    )

            except Exception as e:
                st.error(f"Error processing file: {str(e)}")


if __name__ == "__main__":
    run()
