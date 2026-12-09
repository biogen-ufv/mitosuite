import io
import streamlit as st
from Bio import SeqIO

def run():
    """
    Main function to render the Multi-format sequence filtering tool in a Streamlit app.
    Supports GBK, FASTA, and GFF formats.
    """
    st.title("🧬 Multi-Format Sequence Filter (GBK, FASTA, GFF)")
    st.write(
        "Upload a GenBank, FASTA, or GFF file containing multiple sequences or annotations, "
        "select which ones you want to remove, and download the filtered file."
    )

    # File uploader covering GBK, FASTA, and GFF extensions
    file_types = ["gbk", "gb", "fasta", "fa", "fna", "faa", "gff", "gff3", "txt"]
    uploaded_file = st.file_uploader(
        "Choose a sequence or annotation file", type=file_types
    )

    if uploaded_file is not None:
        filename = uploaded_file.name.lower()
        content = uploaded_file.getvalue().decode("utf-8", errors="ignore")

        # Automatically determine file format based on extension
        if filename.endswith((".gbk", ".gb")):
            fmt = "genbank"
        elif filename.endswith((".fasta", ".fa", ".fna", ".faa")):
            fmt = "fasta"
        elif filename.endswith((".gff", ".gff3")):
            fmt = "gff"
        else:
            fmt = st.radio(
                "Could not auto-detect format. Select file type:",
                ["genbank", "fasta", "gff"],
                horizontal=True,
            )

        # -------------------------------------------------------------
        # Processing GBK and FASTA formats with Biopython SeqIO
        # -------------------------------------------------------------
        if fmt in ["genbank", "fasta"]:
            string_io = io.StringIO(content)
            records = list(SeqIO.parse(string_io, fmt))

            if not records:
                st.error(f"No valid {fmt.upper()} records were found in the uploaded file.")
            else:
                st.success(f"Total sequences found: {len(records)}")

                # Map records to user-friendly labels
                seq_options = {}
                for idx, rec in enumerate(records):
                    organism = rec.annotations.get("organism", "")
                    desc = f" — {rec.description}" if rec.description and rec.description != rec.id else ""
                    org_str = f" [{organism}]" if organism else ""
                    label = f"[{rec.id}]{org_str}{desc}"
                    seq_options[label] = idx

                to_remove = st.multiselect(
                    "Select sequences to REMOVE:",
                    options=list(seq_options.keys()),
                    help="Selected sequences will be excluded from the generated file.",
                )

                indices_to_remove = {seq_options[label] for label in to_remove}
                filtered_records = [
                    rec for idx, rec in enumerate(records) if idx not in indices_to_remove
                ]

                st.metric("Remaining Sequences", len(filtered_records))

                if filtered_records:
                    output_io = io.StringIO()
                    SeqIO.write(filtered_records, output_io, fmt)
                    modified_file = output_io.getvalue()

                    st.download_button(
                        label=f"📥 Download Filtered {fmt.upper()}",
                        data=modified_file,
                        file_name=f"filtered_{uploaded_file.name}",
                        mime="text/plain", on_click="ignore"
                    )
                else:
                    st.warning("All sequences have been removed. Keep at least one sequence to download.")

        # -------------------------------------------------------------
        # Processing GFF format line-by-line (filtering by seqid)
        # -------------------------------------------------------------
        elif fmt == "gff":
            lines = content.splitlines()

            # Extract unique sequence IDs (column 1 in GFF specifications)
            seq_ids = set()
            for line in lines:
                if line.strip() and not line.startswith("#"):
                    parts = line.split("\t")
                    if parts:
                        seq_ids.add(parts[0])

            if not seq_ids:
                st.error("No valid sequence IDs (seqid) were found in the GFF file.")
            else:
                seq_ids_list = sorted(list(seq_ids))
                st.success(f"Total sequence IDs (seqid) found: {len(seq_ids_list)}")

                to_remove_ids = st.multiselect(
                    "Select sequence IDs (seqid) to REMOVE from GFF:",
                    options=seq_ids_list,
                    help="All annotation features belonging to selected IDs will be excluded.",
                )

                to_remove_set = set(to_remove_ids)

                # Filter out lines matching selected seqids
                filtered_lines = []
                for line in lines:
                    if line.startswith("#"):
                        filtered_lines.append(line)
                    else:
                        parts = line.split("\t")
                        if parts and parts[0] not in to_remove_set:
                            filtered_lines.append(line)

                remaining_count = len(seq_ids_list) - len(to_remove_set)
                st.metric("Remaining Sequence IDs", remaining_count)

                if remaining_count > 0:
                    modified_gff = "\n".join(filtered_lines) + "\n"

                    st.download_button(
                        label="📥 Download Filtered GFF",
                        data=modified_gff,
                        file_name=f"filtered_{uploaded_file.name}",
                        mime="text/plain", on_click="ignore"
                    )
                else:
                    st.warning("All sequence IDs were removed. Keep at least one ID to download.")

if __name__ == "__main__":
    st.set_page_config(page_title="Multi-Format Filter", layout="wide")
    run()
