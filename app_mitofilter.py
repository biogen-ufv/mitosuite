import io
from copy import deepcopy
from Bio import SeqIO
from Bio.Align import PairwiseAligner
import streamlit as st


def main():
    st.title("🧬 Mitochondrial Sequence Extractor")
    st.write(
        "Evaluates the nucleotide content of each sequence using local alignment against a reference sequence."
    )

    # 1. Query file (Multi-FASTA)
    query_file = st.file_uploader(
        "1. Upload the Multi-FASTA file to analyze",
        type=["fasta", "fa", "fas", "txt"],
    )

    # 2. Reference Sequence
    st.subheader("Mitochondrial Reference Sequence")
    ref_file = st.file_uploader(
        "2. Upload reference file (e.g., mitochondrial genome or COI/CYTB gene)",
        type=["fasta", "fa", "fas", "txt"],
        key="ref",
    )

    ref_text = st.text_area(
        "Or paste the reference sequence in text/FASTA format here:", value=""
    )

    # 3. Parameters and Output Configuration
    st.subheader("Output Settings & Parameters")

    col1, col2 = st.columns(2)

    with col1:
        header_name = st.text_input(
            "FASTA header label (no spaces):",
            value="Mitochondrial_Sequence",
        )

    with col2:
        file_name_input = st.text_input(
            "Output file name (no spaces):",
            value="mitochondrial_sequences",
        )

    min_identity = st.slider(
        "Minimum approximate identity/coverage percentage (%)",
        min_value=10,
        max_value=100,
        value=50,
        step=5,
    )

    # Space validation
    has_space_header = " " in header_name
    has_space_file = " " in file_name_input

    if has_space_header:
        st.error(
            "⚠️ FASTA header label cannot contain spaces! Use underscores (_) or hyphens (-)."
        )

    if has_space_file:
        st.error(
            "⚠️ Output file name cannot contain spaces! Use underscores (_) or hyphens (-)."
        )

    run_disabled = (
        has_space_header
        or has_space_file
        or not header_name.strip()
        or not file_name_input.strip()
    )

    # Session State Initialization
    if "results" not in st.session_state:
        st.session_state.results = None

    if st.button("Run", type="primary", disabled=run_disabled):
        if not query_file:
            st.warning("Please upload the main Multi-FASTA file.")
        elif not ref_file and not ref_text.strip():
            st.warning(
                "Please provide a mitochondrial reference sequence (via file or text area)."
            )
        else:
            ref_seq = None
            if ref_file:
                ref_string = io.StringIO(ref_file.getvalue().decode("utf-8"))
                for r in SeqIO.parse(ref_string, "fasta"):
                    ref_seq = str(r.seq).upper()
                    break
            elif ref_text.strip():
                lines = ref_text.strip().split("\n")
                seq_str = "".join([l.strip() for l in lines if not l.startswith(">")])
                ref_seq = seq_str.upper()

            if not ref_seq:
                st.error("Failed to extract reference sequence.")
            else:
                aligner = PairwiseAligner()
                aligner.mode = "local"
                aligner.match_score = 1
                aligner.mismatch_score = -1
                aligner.open_gap_score = -2
                aligner.extend_gap_score = -0.5

                query_string = io.StringIO(query_file.getvalue().decode("utf-8"))
                records = list(SeqIO.parse(query_string, "fasta"))

                mito_records = []
                progress_bar = st.progress(0)

                for idx, record in enumerate(records):
                    seq_str = str(record.seq).upper()
                    score = aligner.score(seq_str, ref_seq)
                    min_len = min(len(seq_str), len(ref_seq))
                    identity_approx = (
                        (score / min_len) * 100 if min_len > 0 else 0
                    )

                    if identity_approx >= min_identity:
                        mito_records.append(record)

                    progress_bar.progress((idx + 1) / len(records))

                formatted_records = []
                for i, rec in enumerate(mito_records):
                    rec_copy = deepcopy(rec)
                    rec_copy.id = (
                        f"{header_name.strip()}_{i+1}"
                        if len(mito_records) > 1
                        else header_name.strip()
                    )
                    rec_copy.description = ""
                    formatted_records.append(rec_copy)

                output_io = io.StringIO()
                SeqIO.write(formatted_records, output_io, "fasta")

                clean_filename = file_name_input.strip()
                if not clean_filename.endswith(".fasta") and not clean_filename.endswith(".fa"):
                    clean_filename += ".fasta"

                st.session_state.results = {
                    "total": len(records),
                    "count": len(mito_records),
                    "data": output_io.getvalue(),
                    "filename": clean_filename,
                }

    # Render persisted results
    if st.session_state.results:
        res = st.session_state.results
        st.write("---")
        st.write(f"**Total sequences analyzed:** {res['total']}")

        if res["count"] > 0:
            st.success(
                f"Identified **{res['count']}** sequences with mitochondrial similarity!"
            )
            st.download_button(
                label=f"📥 Download {res['filename']}",
                data=res["data"],
                file_name=res["filename"],
                mime="text/plain", on_click="ignore"
            )
        else:
            st.error(
                "No sequences reached the specified similarity threshold."
            )


# Compatibility aliases for dynamic loaders
run_app = main
run = main

if __name__ == "__main__":
    main()
