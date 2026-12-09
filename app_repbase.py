import glob
import os
import re
import shutil
import subprocess
import tempfile
import pandas as pd
import streamlit as st

from common import workspace

DATA_DIR = "./data/RepBase31.07.embl"  # Path to folder with EMBL .ref files
BLAST_DB = "./data/RepBase31.07.fasta/repbase_db"  # BLAST database prefix


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def check_blast_installed() -> bool:
    """Checks whether blastn executable is present in system PATH."""
    return shutil.which("blastn") is not None


def run_blastn(
    query_fasta_path: str,
    db_prefix: str,
    evalue: float = 1e-5,
    max_target_seqs: int = 20,
    task: str = "dc-megablast",
) -> pd.DataFrame:
    """Executes blastn command and returns formatted DataFrame."""
    with tempfile.NamedTemporaryFile(
        mode="w+", delete=False, suffix=".tsv"
    ) as out_file:
        out_path = out_file.name

    cmd = [
        "blastn",
        "-query",
        query_fasta_path,
        "-db",
        db_prefix,
        "-evalue",
        str(evalue),
        "-outfmt",
        "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore stitle",
        "-out",
        out_path,
        "-max_target_seqs",
        str(max_target_seqs),
        # megablast (blastn's default) needs ~28-bp exact seeds: it missed an Alu fragment at 85%
        # identity that dc-megablast / blastn find at E = 1e-95. Repeats of other species diverge.
        "-task",
        task,
        "-num_threads",
        "2",
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=3600)

        column_names = [
            "qseqid",
            "sseqid",
            "pident",
            "length",
            "mismatch",
            "gapopen",
            "qstart",
            "qend",
            "sstart",
            "send",
            "evalue",
            "bitscore",
            "stitle",
        ]

        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            df = pd.read_csv(out_path, sep="\t", names=column_names, quoting=3)
        else:
            df = pd.DataFrame(columns=column_names)
        # RepBase titles: "name<tab or spaces>class<...>species"
        parts = df["stitle"].astype(str).str.split(r"\s{2,}|\t", n=2, regex=True)
        df["repeat class"] = parts.str[1].fillna("")
        df["repeat species"] = parts.str[2].fillna("")
        df["strand"] = (df["sstart"] <= df["send"]).map({True: "+", False: "-"})
        return df.drop(columns=["stitle"])

    finally:
        if os.path.exists(out_path):
            os.remove(out_path)


def find_embl_record(ref_dir: str, seq_id: str):
    """Searches .ref EMBL files for a matching sequence record ID."""
    ref_files = glob.glob(os.path.join(ref_dir, "*.ref"))
    pattern = re.compile(r"^ID\s+" + re.escape(seq_id) + r"\b")

    for ref_file in ref_files:
        with open(ref_file, "r", encoding="utf-8", errors="replace") as file:
            lines = file.readlines()

        start_line = None
        for i, line in enumerate(lines):
            if pattern.match(line):
                start_line = i
                break

        if start_line is not None:
            end_line = None
            for j in range(start_line + 1, len(lines)):
                if lines[j].startswith("ID"):
                    end_line = j
                    break

            if end_line is None:
                end_line = len(lines)

            record_text = "".join(lines[start_line:end_line])
            return record_text, os.path.basename(ref_file)

    return None, None


def best_hits(df: pd.DataFrame, max_overlap: float = 0.5) -> pd.DataFrame:
    """One hit per region of each query: hits sorted by bit score, a hit is dropped when it
    overlaps an already kept one by more than max_overlap of its own length (as RepeatMasker /
    dfamscan resolve redundant matches)."""
    keep = []
    for q, g in df.sort_values("bitscore", ascending=False).groupby("qseqid", sort=False):
        kept = []
        for idx, r in g.iterrows():
            a, b = sorted((int(r["qstart"]), int(r["qend"])))
            if all(min(b, y) - max(a, x) + 1 <= max_overlap * (b - a + 1) for x, y in kept):
                kept.append((a, b))
                keep.append(idx)
    return df.loc[keep].sort_values(["qseqid", "qstart"])


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts DataFrame to CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------------------------------------------------------
# Streamlit Application Interface
# -----------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="RepBase BLAST Search", page_icon="🧬", layout="wide"
    )
    st.title("🧬 RepBase Repeat Element Search & Annotation")

    if not check_blast_installed():
        st.error(
            "⚠️ **BLAST+ Error:** `blastn` was not found in system PATH. "
            "Please install NCBI BLAST+ to run searches."
        )

    with st.expander("⚙️ BLAST parameters", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        evalue_cutoff = c1.number_input("E-value cutoff", value=1e-5, format="%e", key="rb_ev")
        min_pident = c2.slider("Min identity (%)", 0.0, 100.0, 70.0, step=0.5, key="rb_id")
        max_alignments = c3.number_input("Max alignments per query", min_value=1, max_value=500, value=50,
                                         key="rb_max")
        task = c4.selectbox("BLAST task", ["dc-megablast", "blastn", "megablast"], key="rb_task",
                            help="dc-megablast (default) finds diverged copies of repeats from other species; "
                                 "blastn is the most sensitive and slowest; megablast only near-identical copies.")

    uploaded_file = workspace.uploader(
        "Upload Query FASTA File", type=["fasta", "fa", "fna"]
    )
    if not uploaded_file:
        st.info("Please upload a FASTA file to start the RepBase search.")
        return

    if st.button("🚀 Run BLAST Search"):
        with tempfile.NamedTemporaryFile(
            mode="wb", delete=False, suffix=".fasta"
        ) as query_file:
            query_file.write(uploaded_file.getbuffer())
            query_path = query_file.name

        try:
            with st.spinner("Executing blastn query against RepBase..."):
                blast_results = run_blastn(
                    query_fasta_path=query_path,
                    db_prefix=BLAST_DB,
                    evalue=evalue_cutoff,
                    max_target_seqs=max_alignments,
                    task=task,
                )

            # Filter by Identity %
            if not blast_results.empty:
                blast_results = blast_results[
                    blast_results["pident"] >= min_pident
                ]

            st.session_state["blast_results"] = blast_results
            st.success("BLAST search successfully completed!")

        except Exception as e:
            st.error(f"Execution failed: {e}")
            return
        finally:
            if os.path.exists(query_path):
                os.remove(query_path)

    # Display Results
    if "blast_results" in st.session_state:
        df_hits = st.session_state["blast_results"]

        if df_hits.empty:
            st.warning("No significant BLAST hits found for the query.")
            return

        st.subheader("📊 BLAST Results Table")
        if st.checkbox("Non-redundant: best hit per region of each query", True, key="rb_best",
                       help="Overlapping hits of different RepBase entries to the same place are reduced to "
                            "the highest bit score."):
            df_hits = best_hits(df_hits)
        st.dataframe(df_hits.style.format({"evalue": "{:.2e}", "pident": "{:.1f}"}), use_container_width=True)

        st.download_button(
            "📥 Download BLAST Results (CSV)",
            data=convert_df_to_csv(df_hits),
            file_name="repbase_blast_results.csv",
            mime="text/csv", on_click="ignore"
        )

        st.markdown("---")
        st.subheader("🔍 RepBase Record Inspection")

        unique_sseqids = df_hits["sseqid"].unique()
        selected_sseqid = st.selectbox(
            "Select Subject Sequence ID (sseqid) to fetch EMBL annotation:",
            unique_sseqids,
        )

        if selected_sseqid:
            record_text, file_name = find_embl_record(
                DATA_DIR, selected_sseqid
            )
            if record_text:
                st.success(
                    f"Found record in **{file_name}** for ID: `{selected_sseqid}`"
                )
                st.text_area(
                    "EMBL Record Content",
                    record_text,
                    height=380,
                )
            else:
                st.warning(
                    f"Record with ID '{selected_sseqid}' was not found in local EMBL reference files."
                )


if __name__ == "__main__":
    main()
