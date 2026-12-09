import glob
import os
import re
import subprocess
from io import BytesIO
from bs4 import BeautifulSoup
import pandas as pd
import streamlit as st

from common import workspace

from common.files import reset_dir, safe_filename, session_dir

# The TRF binary ships next to this file; inputs and results go to a per-session directory
# outside the source tree (several users can run TRF at the same time).
BIN_DIR = os.path.dirname(os.path.abspath(__file__))
TRF_EXEC = os.path.join(BIN_DIR, "trf")
TRF_TIMEOUT = 1800  # seconds


def work_dir() -> str:
    return str(session_dir("trf"))


def clean_trf_results():
    """Removes this session's previous inputs and results."""
    reset_dir(session_dir("trf"))


def run_trf(fasta_filename: str) -> bool:
    """Executes the TRF binary on the target FASTA file (in this session's directory)."""
    exec_path = TRF_EXEC

    cmd = [
        exec_path,
        fasta_filename,
        "2",
        "7",
        "7",
        "80",
        "10",
        "50",
        "500",
        "-f",
        "-d",
        "-m",
    ]

    proc = subprocess.Popen(
        cmd, cwd=work_dir(), stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        stdout, stderr = proc.communicate(timeout=TRF_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        st.error(f"TRF did not finish within {TRF_TIMEOUT // 60} min and was stopped.")
        return False

    stderr_text = stderr.decode("utf-8", errors="ignore")
    stdout_text = stdout.decode("utf-8", errors="ignore")

    progress_keywords = [
        "Tandem Repeats Finder",           # banner, not an error
        "Copyright",
        "Loading sequence",
        "Allocating Memory",
        "Initializing data",
        "Computing TR Model",
        "Scanning",
        "Freeing Memory",
        "Resolving output",
        "Done.",
    ]

    error_lines = [
        line
        for line in stderr_text.splitlines()
        if line.strip() and not any(kw in line for kw in progress_keywords)
    ]

    if error_lines:
        st.warning("TRF messages:\n" + "\n".join(error_lines))

    dat_files = glob.glob(os.path.join(work_dir(), f"{fasta_filename}*.dat"))
    summary_files = glob.glob(
        os.path.join(work_dir(), f"{fasta_filename}*.summary.html")
    )

    has_done_msg = "Done." in stderr_text or "Done." in stdout_text
    files_created = len(dat_files) > 0 or len(summary_files) > 0

    return proc.returncode in (0, 124) or has_done_msg or files_created


def parse_summary_table(summary_path: str) -> pd.DataFrame:
    try:
        tables = pd.read_html(summary_path)
        if tables:
            df = tables[0]
            df.columns = [
                "Sequence Index",
                "Sequence Description",
                "Number of Repeats",
            ]
            return df
        return pd.DataFrame()
    except Exception as e:
        st.error(f"Failed to parse summary HTML: {e}")
        return pd.DataFrame()


def clean_species_name(html_string: str) -> str:
    soup = BeautifulSoup(html_string, "html.parser")
    return soup.get_text().strip()


def parse_dat_file(dat_path: str) -> pd.DataFrame:
    with open(dat_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    blocks = re.split(r"\nSequence:\s*", content)[1:]
    records = []

    for block in blocks:
        lines = block.strip().splitlines()
        species = lines[0].strip() if lines else "Unknown"

        data_lines = [
            line.strip() for line in lines[1:] if re.match(r"^\d", line.strip())
        ]

        for data_line in data_lines:
            parts = data_line.split()
            if len(parts) < 14:
                continue

            period = int(parts[2])
            record = {
                "Species": species,
                "Start Index": int(parts[0]),
                "End Index": int(parts[1]),
                "Length (bp)": int(parts[1]) - int(parts[0]) + 1,
                "Period Size": period,
                "Class": "microsatellite (1-6 bp)" if period <= 6 else
                         "minisatellite (7-100 bp)" if period <= 100 else "satellite (> 100 bp)",
                "Copy Number": float(parts[3]),
                "Consensus Size": int(parts[4]),
                "Percent Matches": int(parts[5]),
                "Percent Indels": int(parts[6]),
                "Score": int(parts[7]),
                "A": int(parts[8]),
                "C": int(parts[9]),
                "G": int(parts[10]),
                "T": int(parts[11]),
                "Entropy (0-2)": float(parts[12]),
                # the .dat line ends with the consensus unit and then the repeat itself; they were
                # glued together into one 'Consensus Pattern'
                "Consensus Pattern": parts[13],
                "Repeat Sequence": parts[14] if len(parts) > 14 else "",
            }
            records.append(record)

    return pd.DataFrame(records)


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def convert_df_to_excel(df: pd.DataFrame) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, sheet_name="TRF Details", index=False)
    return output.getvalue()


# ==============================================================================
# ENTRY POINTS FOR STREAMLIT / ORCHESTRATOR
# ==============================================================================
def render_trf_page():
    st.title("🧬 TRF - Tandem Repeats Finder")

    if st.button("🧹 Clear Old Temporary Files"):
        clean_trf_results()
        st.success("Old files removed!")

    uploaded_file = workspace.uploader(
        "Upload multi-FASTA file", type=["fasta", "fa"]
    )

    if uploaded_file is not None:
        fasta_bytes = uploaded_file.getvalue()
        fasta_basename = safe_filename(uploaded_file.name, "input.fasta")
        fasta_path = os.path.join(work_dir(), fasta_basename)

        with open(fasta_path, "wb") as f:
            f.write(fasta_bytes)

        st.success(f"FASTA '{fasta_basename}' saved.")

        if st.button("🚀 Run TRF"):
            clean_trf_results()
            with open(fasta_path, "wb") as f:
                f.write(fasta_bytes)
            with st.spinner("Executing TRF analysis..."):
                st.session_state["trf_done"] = (fasta_basename, run_trf(fasta_basename))

        done = st.session_state.get("trf_done")
        if done and done[0] == fasta_basename:   # results stay while other widgets are used
            success = done[1]
            if success:
                st.success("TRF execution completed.")

                dat_pattern = os.path.join(work_dir(), f"{fasta_basename}*.dat")
                dat_files = glob.glob(dat_pattern)
                if dat_files:
                    dat_file = dat_files[0]
                    st.write(f"Using DAT file for details: `{os.path.basename(dat_file)}`")
                    df_details = parse_dat_file(dat_file)
                    if not df_details.empty:
                        # summary per sequence from the .dat itself (the HTML summary needed lxml,
                        # which the image does not have, and always failed)
                        st.subheader("TRF Summary Table")
                        summ = df_details.groupby("Species").agg(
                            **{"Number of Repeats": ("Start Index", "size"),
                               "Repeat bp (sum)": ("Length (bp)", "sum")}).reset_index()
                        for cls in ("microsatellite (1-6 bp)", "minisatellite (7-100 bp)", "satellite (> 100 bp)"):
                            summ[cls] = summ["Species"].map(
                                df_details[df_details["Class"] == cls].groupby("Species").size()).fillna(0).astype(int)
                        st.dataframe(summ, use_container_width=True, hide_index=True)
                        st.subheader("Detailed TRF Data from DAT")
                        st.dataframe(df_details, use_container_width=True)

                        col_dl1, col_dl2 = st.columns(2)
                        with col_dl1:
                            st.download_button(
                                "📥 Download CSV",
                                convert_df_to_csv(df_details),
                                file_name=f"{fasta_basename}_trf_detailed.csv",
                                mime="text/csv", on_click="ignore"
                            )
                        with col_dl2:
                            st.download_button(
                                "📥 Download Excel",
                                convert_df_to_excel(df_details),
                                file_name=f"{fasta_basename}_trf_detailed.xlsx",
                                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore"
                            )
                    else:
                        st.warning("DAT file is empty or could not be parsed.")
                else:
                    st.warning(".dat file not found for detailed data.")
            else:
                st.error("TRF failed to run. Check binary permissions and input FASTA.")


def main():
    render_trf_page()


def run():
    render_trf_page()


if __name__ == "__main__":
    main()
