import io
import re
from collections import defaultdict
import streamlit as st
from Bio import SeqIO

from common.genes import translate_cds


def sanitize_filename(name: str) -> str:
    """Sanitize string to be used as a valid filename component."""
    return re.sub(r"[^\w\-.]", "_", name)


def extract_features(
    gbk_files, selected_features, header_format, genetic_code, include_full_seq=False
):
    """Parses GenBank files (single or multi-record) and groups sequences by feature type.

    Generates dedicated Multi-FASTA datasets for each selected feature category
    and optionally for full sequences.
    """
    # Keys will be feature category names (e.g. 'CDS_nucleotides', 'CDS_aminoacids', 'tRNA', etc.)
    extracted_data = defaultdict(list)

    for uploaded_file in gbk_files:
        try:
            content = uploaded_file.getvalue().decode("utf-8")
            records = list(SeqIO.parse(io.StringIO(content), "genbank"))
            if not records:
                st.warning(f"No valid GenBank records found in '{uploaded_file.name}'.")
                continue
        except Exception as e:
            st.error(f"Error reading file '{uploaded_file.name}': {e}")
            continue

        for record in records:
            organism = (
                record.annotations.get("organism", "Unknown_species").replace(" ", "_")
            )
            accession = record.id

            # Extract full nucleotide sequence if requested
            if include_full_seq:
                if header_format == "Organism_Gene":
                    full_header = f">{organism}_Complete"
                elif header_format == "Accession_Organism_Gene":
                    full_header = f">{accession}_{organism}_Complete"
                else:  # Gene_Organism
                    full_header = f">Complete_{organism}"

                extracted_data["Complete_sequences"].append(
                    f"{full_header}\n{str(record.seq)}\n"
                )

            for feature in record.features:
                f_type = feature.type.upper()

                # Match feature type with selected features (case & symbol insensitive)
                matched_feature = None
                for sel in selected_features:
                    if sel.upper().replace("-", "_") == f_type.replace("-", "_"):
                        matched_feature = sel
                        break

                if not matched_feature:
                    continue

                # Determine gene/product label for header
                if "gene" in feature.qualifiers:
                    gene_name = feature.qualifiers["gene"][0]
                elif "product" in feature.qualifiers:
                    gene_name = feature.qualifiers["product"][0]
                elif "note" in feature.qualifiers:
                    gene_name = feature.qualifiers["note"][0]
                else:
                    gene_name = f"{f_type}_{feature.location.start}_{feature.location.end}"

                gene_name = sanitize_filename(gene_name.replace(" ", "_"))

                # Construct FASTA header
                if header_format == "Organism_Gene":
                    header = f">{organism}_{gene_name}"
                elif header_format == "Accession_Organism_Gene":
                    header = f">{accession}_{organism}_{gene_name}"
                else:  # Gene_Organism
                    header = f">{gene_name}_{organism}"

                try:
                    seq_obj = feature.extract(record.seq)

                    if f_type == "CDS":
                        # 1. CDS in Nucleotides (.fasta)
                        nt_seq = str(seq_obj)
                        extracted_data["CDS_nucleotides"].append(f"{header}\n{nt_seq}\n")

                        # 2. CDS in Amino Acids (.faa)
                        if "translation" in feature.qualifiers:
                            aa_seq = feature.qualifiers["translation"][0]
                        else:
                            # Automatic translation fallback using specified genetic code
                            # (or the one stated in the file), from /codon_start, alternative starts as Met
                            q = feature.qualifiers
                            table = str(q.get("transl_table", [""])[0])
                            start = str(q.get("codon_start", ["1"])[0])
                            aa_seq = translate_cds(seq_obj, int(table) if table.isdigit() else genetic_code,
                                                   int(start) if start in ("2", "3") else 1)
                        extracted_data["CDS_aminoacids"].append(f"{header}\n{aa_seq}\n")
                    else:
                        # Non-CDS features (tRNA, rRNA, D-loop, etc.)
                        nt_seq = str(seq_obj)
                        cat_key = matched_feature.replace("-", "_")
                        extracted_data[cat_key].append(f"{header}\n{nt_seq}\n")

                except Exception as err:
                    st.warning(
                        f"Could not extract sequence for '{gene_name}' from accession '{accession}': {err}"
                    )

    return extracted_data


def main():
    st.title("🧬 GBK Feature Extractor (By Feature Type)")
    st.write(
        "Extract features or full sequences from single or multi-record GenBank files. "
        "Generates dedicated Multi-FASTA files grouped by feature type or full genomes."
    )

    st.divider()

    uploaded_files = st.file_uploader(
        "Upload GenBank File(s)",
        type=["gb", "gbk", "genbank"],
        accept_multiple_files=True,
        help="Upload one or multiple GenBank files.",
    )

    if not uploaded_files:
        st.info("👆 Please upload one or more GenBank files to start.")
        return

    st.subheader("⚙️ Extraction Settings")

    col1, col2 = st.columns(2)

    with col1:
        selected_features = st.multiselect(
            "Target Features",
            options=["CDS", "tRNA", "rRNA", "D-loop", "misc_feature"],
            default=["CDS", "tRNA", "rRNA", "D-loop"],
            help="Select feature types to extract.",
        )

        include_full_seq = st.checkbox(
            "Include Complete Sequences (Full Genomes/Contigs)",
            value=False,
            help="Extract the complete nucleotide sequence of each uploaded GenBank record into a separate Multi-FASTA.",
        )

    with col2:
        header_format = st.selectbox(
            "FASTA Header Format",
            options=["Organism_Gene", "Accession_Organism_Gene", "Gene_Organism"],
            help="Configure header styling for output entries.",
        )

        genetic_code = st.selectbox(
            "Fallback NCBI Genetic Code (for CDS Translation)",
            options=[
                (2, "2: Vertebrate Mitochondrial"),
                (5, "5: Invertebrate Mitochondrial"),
                (1, "1: Standard Code"),
                (4, "4: Mold, Protozoan, Coelenterate Mito"),
                (9, "9: Echinoderm & Flatworm Mito"),
                (13, "13: Ascidian Mito"),
            ],
            format_func=lambda x: x[1],
            index=0,
            help="Genetic code used if the `/translation` qualifier is missing in GenBank CDS.",
        )[0]

    if st.button("🚀 Extract Features", type="primary", use_container_width=True):
        if not selected_features and not include_full_seq:
            st.error("Please select at least one feature type or enable Complete Sequences.")
            return

        with st.spinner("Processing GenBank files..."):
            extracted_data = extract_features(
                uploaded_files,
                selected_features,
                header_format,
                genetic_code,
                include_full_seq,
            )

        if not extracted_data:
            st.warning("No matching features or sequences found in the uploaded file(s).")
            return

        st.success("Extraction completed successfully!")
        st.divider()

        st.subheader("📥 Download Feature Multi-FASTA Files")

        # Map display labels and file extensions per feature category
        feature_metadata = {
            "Complete_sequences": (
                "🌐 Complete Sequences",
                "complete_sequences.fasta",
                "text/plain",
            ),
            "CDS_nucleotides": ("🧬 CDS Nucleotides", "CDS_nucleotides.fasta", "text/plain"),
            "CDS_aminoacids": ("🧪 CDS Amino Acids", "CDS_aminoacids.faa", "text/plain"),
            "tRNA": ("🧬 tRNA Sequences", "tRNA.fasta", "text/plain"),
            "rRNA": ("🧬 rRNA Sequences", "rRNA.fasta", "text/plain"),
            "D_loop": ("🧬 D-loop Sequences", "D_loop.fasta", "text/plain"),
            "misc_feature": ("🧬 Misc Features", "misc_feature.fasta", "text/plain"),
        }

        cols = st.columns(2)
        col_idx = 0

        for cat_key, entries in extracted_data.items():
            if not entries:
                continue

            label, filename, mime = feature_metadata.get(
                cat_key, (f"📄 {cat_key}", f"{cat_key}.fasta", "text/plain")
            )
            fasta_content = "".join(entries)

            with cols[col_idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{label}**")
                    st.caption(f"Total sequences: {len(entries)}")
                    st.download_button(
                        label=f"Download {filename}",
                        data=fasta_content,
                        file_name=filename,
                        mime=mime,
                        key=f"dl_{cat_key}",
                        use_container_width=True, on_click="ignore"
                    )
            col_idx += 1


if __name__ == "__main__":
    main()
