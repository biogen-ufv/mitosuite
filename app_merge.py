import streamlit as st


def merge_records(uploaded_files):
    """FASTA and GenBank: concatenates the files (each record is self-delimited)."""
    merged_text = []
    for file in uploaded_files:
        content = file.getvalue().decode("utf-8", errors="replace").strip()
        if content:
            merged_text.append(content)
    return "\n\n".join(merged_text) + "\n"


def merge_gff(uploaded_files):
    merged_lines = ["##gff-version 3\n"]
    for file in uploaded_files:
        content = file.getvalue().decode("utf-8", errors="replace").splitlines()
        for line in content:
            if line.startswith("##gff-version"):
                continue
            merged_lines.append(line + "\n")
    return "".join(merged_lines)


def main():
    st.title("🔀 File Merger")
    st.caption(
        "Consolidate multiple FASTA, GenBank, or GFF files into a single unified file."
    )

    file_type = st.selectbox(
        "Select file format to merge:",
        ["FASTA (.fasta, .fa, .fna)", "GenBank (.gbk, .gb)", "GFF (.gff, .gff3)"],
    )

    ext_map = {
        "FASTA (.fasta, .fa, .fna)": ["fasta", "fa", "fna"],
        "GenBank (.gbk, .gb)": ["gbk", "gb", "genbank"],
        "GFF (.gff, .gff3)": ["gff", "gff3"],
    }

    allowed_exts = ext_map[file_type]

    uploaded_files = st.file_uploader(
        f"Upload {file_type.split()[0]} files",
        type=allowed_exts,
        accept_multiple_files=True,
    )

    if uploaded_files:
        st.info(f"📁 **{len(uploaded_files)}** file(s) selected for merging.")
        output_filename = st.text_input(
            "Output Filename:", value=f"merged_output.{allowed_exts[0]}"
        )

        if st.button("Merge Files", type="primary"):
            try:
                if "GFF" in file_type:
                    result = merge_gff(uploaded_files)
                else:
                    result = merge_records(uploaded_files)

                st.success("Files merged successfully!")
                st.download_button(
                    label="📥 Download Merged File",
                    data=result,
                    file_name=output_filename,
                    mime="text/plain", on_click="ignore"
                )
            except Exception as e:
                st.error(f"❌ Error merging files: {e}")


if __name__ == "__main__":
    main()
