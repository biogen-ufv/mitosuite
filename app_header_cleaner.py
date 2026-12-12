import io
import re
import pandas as pd
import streamlit as st
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


_UNKNOWN = re.compile(r"\bunknown[\s_]+(?:sp|species|organism)\b\.?", re.IGNORECASE)


def _accession(header: str) -> str:
    """First word of the header (the sequence ID / accession), safe as a FASTA ID."""
    first = header.strip().lstrip(">").split()
    return re.sub(r"[^\w.-]", "_", first[0]) if first else ""


def extract_species_name(header: str) -> str:
    """
    Extracts species name from a FASTA header:
    - Strips initial accession numbers
    - Removes dots (.) and keywords: voucher, isolate, mitochondrion, mitochondrial, aff
    - Replaces spaces with underscores
    - "Unknown sp." (e.g. The One RingMap output without an organism), or no species name at all:
      the accession (first word of the header) is used instead
    """
    acc = _accession(header)
    if _UNKNOWN.search(header):
        return acc or "Unknown_species"
    text = header.strip().lstrip(">")

    # Strip initial accession numbers (e.g., NC_012345.1, MN123456.1, AY123456)
    text = re.sub(r"^[A-Za-z0-9_]+\.\d+\s*", "", text)
    text = re.sub(r"^[A-Z]{1,2}_?\d{5,8}(\.\d+)?\s*", "", text)

    # Remove all dots (.)
    text_no_dots = text.replace(".", "")

    # Remove specific unwanted terms (case-insensitive whole words)
    unwanted_patterns = [
        r"\bvoucher\b",
        r"\bisolate\b",
        r"\bmitochondrion\b",
        r"\bmitochondrial\b",
        r"\baff\b",
    ]
    for pattern in unwanted_patterns:
        text_no_dots = re.sub(pattern, "", text_no_dots, flags=re.IGNORECASE)

    # Normalize remaining spaces
    text_clean = " ".join(text_no_dots.split())

    # Extract binomial/trinomial species name (Genus species [subspecies])
    match = re.search(r"([A-Z][a-z]+(?:\s+[a-z]+){1,2})", text_clean)
    if match:
        sp_raw = match.group(1)
    else:
        tokens = text_clean.split()
        if len(tokens) >= 2:
            sp_raw = f"{tokens[0]} {tokens[1]}"
        elif len(tokens) == 1:
            sp_raw = tokens[0]
        else:
            return acc or "Unknown_species"          # header was only an accession

    # Clean remaining special symbols except spaces and hyphens
    sp_raw = re.sub(r"[^\w\s-]", "", sp_raw).strip()
    sp_raw = sp_raw.replace(".", "")

    # Convert spaces to underscores
    sp_clean = re.sub(r"\s+", "_", sp_raw)

    return sp_clean if sp_clean else "Unknown_species"


def process_fasta(file_content: str):
    """
    Parses multi-FASTA content and renames headers to sanitized species names,
    enumerating duplicate species sequentially with an underscore suffix.
    """
    records = list(SeqIO.parse(io.StringIO(file_content), "fasta"))

    counts = {}
    cleaned_records = []
    summary_data = []

    for rec in records:
        original_header = rec.description
        base_species = extract_species_name(original_header)

        if base_species not in counts:
            counts[base_species] = 1
            new_header = base_species
        else:
            new_header = f"{base_species}_{counts[base_species]}"
            counts[base_species] += 1

        new_rec = SeqRecord(
            rec.seq,
            id=new_header,
            name=new_header,
            description=""
        )
        cleaned_records.append(new_rec)

        summary_data.append({
            "Original Header": original_header,
            "Sanitized Header": new_header,
            "Length (bp)": len(rec.seq)
        })

    fasta_io = io.StringIO()
    SeqIO.write(cleaned_records, fasta_io, "fasta")
    fasta_str = fasta_io.getvalue()

    return fasta_str, pd.DataFrame(summary_data)


def render_header_cleaner_page():
    st.title("🏷️ FASTA Header Species Normalizer")
    st.markdown("""
    Upload a multi-FASTA file to standardize sequence headers into species names.
    - Strips accession numbers, dots (`.`), and metadata terms (`voucher`, `isolate`, `mitochondrion`, `mitochondrial`, `aff`).
    - Replaces spaces with underscores (`_`).
    - Duplicate species are automatically enumerated sequentially (`Species`, `Species_1`, `Species_2`, etc.).
    - `Unknown sp.` (e.g. The One RingMap output without an organism) and headers without a species name keep the accession (first word of the header).
    """)

    uploaded_file = st.file_uploader(
        "📂 Upload multi-FASTA file (.fasta, .fa, .fas, .fna)",
        type=["fasta", "fa", "fas", "fna"]
    )

    if uploaded_file:
        file_bytes = uploaded_file.getvalue()
        content_str = file_bytes.decode("utf-8", errors="ignore")

        if st.button("🚀 Process FASTA Headers", key="btn_process_fasta"):
            try:
                cleaned_fasta, summary_df = process_fasta(content_str)

                st.success(f"Successfully processed **{len(summary_df)}** sequence(s)!")

                st.markdown("### 📋 Renaming Summary")
                st.dataframe(summary_df, use_container_width=True)

                st.markdown("### 📥 Download Processed FASTA")
                original_name = uploaded_file.name.rsplit(".", 1)[0]
                output_filename = f"{original_name}_clean_headers.fasta"

                st.download_button(
                    label="📥 Download Cleaned FASTA File",
                    data=cleaned_fasta,
                    file_name=output_filename,
                    mime="text/plain",
                    key="dl_cleaned_fasta", on_click="ignore"
                )

            except Exception as e:
                st.error(f"Error processing FASTA file: {e}")


if __name__ == "__main__":
    st.set_page_config(page_title="FASTA Header Normalizer", page_icon="🏷️", layout="wide")
    render_header_cleaner_page()
