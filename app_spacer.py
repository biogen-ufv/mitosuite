import io
import os
import shutil
import subprocess
from io import StringIO
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from common import workspace
from common.genes import LEU_SER, feature_name, infer_leu_ser_anticodons
from ringmap.genes import ALL_GENES
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio.SeqUtils import gc_fraction

from common.files import reset_dir, session_dir
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes


def tmp_dir() -> str:
    """Working directory of this browser session (was a shared ./tmp wiped by every run)."""
    return str(session_dir("spacer"))

DEFAULT_MIN_LEN = 10
DEFAULT_MAX_LEN = 500


# -----------------------------------------------------------------------------
# State & Helper Functions
# -----------------------------------------------------------------------------
def clear_app_state() -> None:
    """Resets Streamlit session state and cleans up temporary directory."""
    keys_to_clear = [
        "df_all",
        "df_dloops",
        "df_blast",
        "df_overlaps",
        "spacers_fa",
        "dloops_fa",
        "extraction_complete",
        "gb_text",
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]

    reset_dir(session_dir("spacer"))


def reset_spacer_limits() -> None:
    """Resets min/max spacer limits, clears cache, session state, and temporary files."""
    st.session_state.min_length = DEFAULT_MIN_LEN
    st.session_state.max_length = DEFAULT_MAX_LEN

    clear_app_state()
    st.cache_data.clear()
    st.cache_resource.clear()


def check_blast_installed() -> bool:
    """Checks if makeblastdb and blastn executables are available in PATH."""
    return (
        shutil.which("makeblastdb") is not None
        and shutil.which("blastn") is not None
    )


def run_cross_blast(
    query_fasta: str,
    subject_fasta: str,
    evalue: float = 10.0,
    word_size: int = 7,
    task: str = "blastn-short",
) -> pd.DataFrame:
    """Executes local BLASTn comparing query spacers against D-loop database."""
    db_prefix = os.path.join(tmp_dir(), "dloop_db")

    make_db_cmd = [
        "makeblastdb",
        "-in",
        subject_fasta,
        "-dbtype",
        "nucl",
        "-out",
        db_prefix,
    ]
    res_db = subprocess.run(make_db_cmd, capture_output=True, text=True, timeout=600)
    if res_db.returncode != 0:
        raise RuntimeError(f"makeblastdb failed: {res_db.stderr}")

    out_file = os.path.join(tmp_dir(), "blast_results.tsv")
    outfmt = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore"

    blast_cmd = [
        "blastn",
        "-query",
        query_fasta,
        "-db",
        db_prefix,
        "-task",
        task,
        "-evalue",
        str(evalue),
        "-word_size",
        str(word_size),
        "-outfmt",
        outfmt,
        "-out",
        out_file,
    ]
    res_blast = subprocess.run(blast_cmd, capture_output=True, text=True, timeout=3600)
    if res_blast.returncode != 0:
        raise RuntimeError(f"blastn failed: {res_blast.stderr}")

    cols = [
        "Query_ID",
        "Subject_ID",
        "%_Identity",
        "Alignment_Length",
        "Mismatches",
        "Gap_Opens",
        "Q_Start",
        "Q_End",
        "S_Start",
        "S_End",
        "E_Value",
        "Bit_Score",
    ]

    if os.path.exists(out_file) and os.path.getsize(out_file) > 0:
        return pd.read_csv(out_file, sep="\t", names=cols)
    return pd.DataFrame(columns=cols)


def save_dataframe_and_fastas(
    df_all: pd.DataFrame, df_dloops: pd.DataFrame, df_overlaps: pd.DataFrame
) -> None:
    """Saves extracted dataframes and generates corresponding FASTA files."""
    df_all.to_csv(os.path.join(tmp_dir(), "all_spacers_dloops.csv"), index=False)
    if not df_dloops.empty:
        df_dloops.to_csv(os.path.join(tmp_dir(), "dloops_only.csv"), index=False)
    if not df_overlaps.empty:
        df_overlaps.to_csv(os.path.join(tmp_dir(), "feature_overlaps.csv"), index=False)

    spacers_fa = os.path.join(tmp_dir(), "spacers.fasta")
    with open(spacers_fa, "w", encoding="utf-8") as f:
        for _, record in df_all[df_all["Type"] == "Spacer"].iterrows():
            f.write(f">{record['Spacer_ID']}\n{record['Sequence']}\n")

    dloops_fa = os.path.join(tmp_dir(), "dloops.fasta")
    with open(dloops_fa, "w", encoding="utf-8") as f:
        for _, record in df_dloops.iterrows():
            f.write(f">{record['Spacer_ID']}\n{record['Sequence']}\n")

    st.session_state.df_all = df_all
    st.session_state.df_dloops = df_dloops
    st.session_state.df_overlaps = df_overlaps
    st.session_state.spacers_fa = spacers_fa
    st.session_state.dloops_fa = dloops_fa
    st.session_state.extraction_complete = True


def detect_feature_type(feature) -> str:
    """Categorizes GenBank feature into gene, tRNA, rRNA, or D-loop."""
    qualifiers_text = " ".join(
        [str(v) for v in feature.qualifiers.values()]
    ).lower()
    dloop_patterns = [
        "d-loop",
        "control region",
        "control-region",
        "control_region",
        "displacement loop",
    ]
    # "non-coding region" is not a D-loop (The One RingMap uses it for long intergenic spacers)
    if feature.type == "D-loop" or (
        feature.type in ("misc_feature", "D-loop", "rep_origin")
        and any(pattern in qualifiers_text for pattern in dloop_patterns)
    ):
        return "dloop"
    if feature.type in ("gene", "CDS"):
        return "gene"
    elif feature.type == "tRNA":
        return "trna"
    elif feature.type == "rRNA":
        return "rrna"
    return "other"


def _linear_spans(location, genome_len: int) -> List[Tuple[int, int]]:
    """[(start, end)] of a location; one crossing the origin of a circular genome (e.g.
    join(16024..16569,1..576)) is split into its two pieces instead of spanning the whole genome."""
    parts = list(getattr(location, "parts", [location]))
    for i in range(len(parts) - 1):
        a, b = parts[i], parts[i + 1]
        if int(a.end) == genome_len and int(b.start) == 0 or int(b.end) == genome_len and int(a.start) == 0:
            first, second = parts[: i + 1], parts[i + 1:]
            return [(min(int(p.start) for p in grp), max(int(p.end) for p in grp)) for grp in (first, second)]
    return [(int(location.start), int(location.end))]


def extract_sequence_features(
    record: SeqRecord,
) -> Tuple[List[Dict], str]:
    """Parses GenBank Record and extracts feature boundaries and sequence.

    Each locus is kept once: GenBank files carry a 'gene' feature next to every CDS, tRNA and rRNA
    (same span), which counted as overlapping itself and split spacers; the tRNA/rRNA/D-loop
    feature wins over its 'gene', and a CDS stands for a protein gene that has no 'gene' feature."""
    features = []
    seq = str(record.seq).upper()
    infer_leu_ser_anticodons(record)
    prio = {"dloop": 0, "trna": 1, "rrna": 1, "gene": 2}

    for idx, feature in enumerate(record.features):
        try:
            ftype = detect_feature_type(feature)
            spans = _linear_spans(feature.location, len(seq))
            start, end = spans[0]
            canon = feature_name(feature) if ftype != "other" else ""
            if ftype == "gene" and canon.startswith(("trn", "rrn")):
                ftype = "trna" if canon.startswith("trn") else "rrna"   # a tRNA/rRNA 'gene' feature

            if ftype in ("trna", "rrna") and (canon in ALL_GENES or canon in LEU_SER):
                name = canon
            elif ftype == "gene" and canon in ALL_GENES:
                name = canon
            elif ftype == "gene":
                name = feature.qualifiers.get("gene", [""])[0]
                if not name:
                    name = feature.qualifiers.get("product", [f"gene_{start}"])[0]
                name = (
                    name.replace("COX1", "COI")
                    .replace("COX2", "COII")
                    .replace("COX3", "COIII")
                )

            elif ftype == "trna":
                name = "tRNA"
                product = feature.qualifiers.get("product", [""])[0].lower()
                if "trna-" in product:
                    aa_code = product.split("trna-")[-1][:3]
                    name = f"tRNA-{aa_code.upper()}"

            elif ftype == "rrna":
                product = feature.qualifiers.get("product", [""])[0].lower()
                if "12s" in product or "12 s" in product:
                    name = "12S rRNA"
                elif "16s" in product or "16 s" in product:
                    name = "16S rRNA"
                else:
                    name = "rRNA"

            elif ftype == "dloop":
                name = "D-loop"
            else:
                continue

            for start, end in spans:   # a feature across the origin becomes two pieces
                features.append(
                    {
                        "name": name,
                        "type": ftype,
                        "start": start,
                        "end": end,
                        "strand": feature.location.strand,
                    }
                )
        except Exception as e:
            st.warning(f"Ignored feature #{idx} due to error: {e}")
            continue

    best = {}
    for f in features:                 # one feature per span: the most specific type, first seen
        k = (f["start"], f["end"])
        if k not in best or prio[f["type"]] < prio[best[k]["type"]]:
            best[k] = f
    return sorted(best.values(), key=lambda x: (x["start"], x["end"])), seq


def intergenic_spacers(features: List[Dict], seq_len: int, circular: bool = True) -> List[Dict]:
    """Gaps not covered by any feature, between the feature that ends last so far and the next
    feature (a feature nested in a longer one does not open a false spacer); on a circular
    molecule also the gap across the origin. [{'after', 'before', 'start', 'end'}], 0-based."""
    out, reach, last = [], None, None
    for f in sorted(features, key=lambda x: (x["start"], x["end"])):
        if reach is not None and f["start"] > reach:
            out.append({"after": last, "before": f, "start": reach, "end": f["start"]})
        if reach is None or f["end"] > reach:
            reach, last = f["end"], f
    if circular and features and reach is not None:
        first = min(features, key=lambda x: x["start"])
        if (seq_len - reach) + first["start"] > 0:
            out.append({"after": last, "before": first, "start": reach, "end": first["start"], "wraps": True})
    return out


def find_feature_overlaps(
    features: List[Dict], species: str, accession: str
) -> List[Dict]:
    """Identifies overlapping features and detects strand orientations (+/+, -/-, +/- or -/+)."""
    overlaps = []
    sorted_features = sorted(features, key=lambda x: x["start"])
    n = len(sorted_features)

    for i in range(n):
        f1 = sorted_features[i]
        for j in range(i + 1, n):
            f2 = sorted_features[j]

            # If the next feature starts after the current one ends, there is no overlap
            if f2["start"] >= f1["end"]:
                break

            overlap_start = max(f1["start"], f2["start"])
            overlap_end = min(f1["end"], f2["end"])

            if overlap_start < overlap_end:
                overlap_size = overlap_end - overlap_start

                # Strand (+ or -)
                s1 = "+" if f1["strand"] == 1 else ("-" if f1["strand"] == -1 else "?")
                s2 = "+" if f2["strand"] == 1 else ("-" if f2["strand"] == -1 else "?")
                strand_combination = f"{s1}{s2}"

                overlaps.append(
                    {
                        "Species": species,
                        "Accession": accession,
                        "Feature_1": f1["name"],
                        "Feature_1_Type": f1["type"],
                        "Feature_1_Start": f1["start"],
                        "Feature_1_End": f1["end"],
                        "Feature_1_Strand": s1,
                        "Feature_2": f2["name"],
                        "Feature_2_Type": f2["type"],
                        "Feature_2_Start": f2["start"],
                        "Feature_2_End": f2["end"],
                        "Feature_2_Strand": s2,
                        "Overlap_Start": overlap_start,
                        "Overlap_End": overlap_end,
                        "Overlap_Size (bp)": overlap_size,
                        "Strand_Combination": strand_combination,
                    }
                )

    return overlaps


def prepare_dloop_multifasta(df_dloops: pd.DataFrame) -> List[SeqRecord]:
    """Converts D-loop DataFrame entries into standard BioPython SeqRecords."""
    seen = {}
    records = []
    for _, row in df_dloops.iterrows():
        sp_name = row["Species"]
        count = seen.get(sp_name, 0) + 1
        seen[sp_name] = count
        header = sp_name if count == 1 else f"{sp_name}_{count}"
        seq_rec = SeqRecord(Seq(row["Sequence"]), id=header, description="")
        records.append(seq_rec)
    return records


# -----------------------------------------------------------------------------
# Streamlit Main Interface
# -----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="🧬 Mito-Spacer Analyzer", layout="wide")
    st.title("🧬 Mito-Spacer Analyzer")

    if st.sidebar.button("🔄 Reset app state"):
        clear_app_state()
        st.cache_data.clear()
        st.cache_resource.clear()
        st.success("App state reset! Upload a new file to start fresh.")

    if "min_length" not in st.session_state:
        st.session_state.min_length = DEFAULT_MIN_LEN
    if "max_length" not in st.session_state:
        st.session_state.max_length = DEFAULT_MAX_LEN

    st.markdown("### ⚙️ Spacer Length Parameters")
    col_min, col_max, col_reset = st.columns([2, 2, 1])

    with col_min:
        min_length = st.number_input(
            "Minimum spacer length (bp)",
            min_value=1,
            max_value=500,
            step=1,
            key="min_length",
        )
    with col_max:
        max_length = st.number_input(
            "Maximum spacer length (bp)",
            min_value=50,
            max_value=5000,
            step=50,
            key="max_length",
        )
    with col_reset:
        st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
        st.button(
            "🔄 Reset Parameters",
            on_click=reset_spacer_limits,
            use_container_width=True,
        )

    st.markdown("---")

    uploaded_file = workspace.uploader("📂 Upload GenBank file", type=["gb", "gbk"])
    run_extract = st.button("▶️ Run Extraction")

    if uploaded_file and run_extract:
        clear_app_state()
        gb_path = os.path.join(tmp_dir(), "input.gb")
        with open(gb_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.gb_text = uploaded_file.getvalue().decode("utf-8")

        try:
            gb_text = st.session_state.gb_text
            records = list(SeqIO.parse(StringIO(gb_text), "genbank"))

            if not records:
                st.error("No valid GenBank records found.")
            else:
                all_records, dloop_records, all_overlaps = [], [], []

                with st.spinner("Processing GenBank records and extracting features..."):
                    for rec_idx, record in enumerate(records):
                        species = record.annotations.get("organism", "")
                        if not species or species.strip() == ".":
                            accessions = record.annotations.get(
                                "accessions", ["Unknown"]
                            )
                            species = accessions[0].replace("_", " ")

                        accession = record.annotations.get(
                            "accessions", ["Unknown"]
                        )[0]
                        features, seq = extract_sequence_features(record)

                        # Detect overlaps between features
                        overlaps = find_feature_overlaps(features, species, accession)
                        all_overlaps.extend(overlaps)

                        # Intergenic spacers (gaps covered by no feature; across the origin if circular)
                        circular = str(record.annotations.get("topology", "circular")).lower() != "linear"
                        for k, gap in enumerate(intergenic_spacers(features, len(seq), circular), 1):
                            if gap.get("wraps"):
                                spacer_seq = seq[gap["start"]:] + seq[: gap["end"]]
                            else:
                                spacer_seq = seq[gap["start"]: gap["end"]]
                            spacer_len = len(spacer_seq)
                            if min_length <= spacer_len <= max_length:
                                all_records.append(
                                    {
                                        "Species": species,
                                        "Accession": accession,
                                        "Spacer_ID": f"{accession}_spacer_{k}",
                                        "Between": f"{gap['after']['name']} -> {gap['before']['name']}",
                                        "Length (bp)": spacer_len,
                                        "GC%": round(gc_fraction(spacer_seq) * 100, 2),
                                        "Sequence": spacer_seq,
                                        "Type": "Spacer",
                                        "Start_Position": gap["start"],
                                        "End_Position": gap["end"],
                                    }
                                )

                        # Identify D-loops
                        dloops = [f for f in features if f["type"] == "dloop"]
                        for dloop_feat in dloops:
                            start, end = dloop_feat["start"], dloop_feat["end"]
                            dloop_seq = seq[start:end]
                            dloop_record = {
                                "Species": species,
                                "Accession": accession,
                                "Spacer_ID": f"{accession}_Dloop",
                                "Between": "Control region (D-loop)",
                                "Length (bp)": len(dloop_seq),
                                "GC%": round(gc_fraction(dloop_seq) * 100, 2),
                                "Sequence": dloop_seq,
                                "Type": "D-loop",
                                "Start_Position": start,
                                "End_Position": end,
                            }
                            dloop_records.append(dloop_record)
                            all_records.append(dloop_record)

                if not all_records:
                    st.warning(
                        "No spacers or D-loops found matching parameters."
                    )
                else:
                    df_all = pd.DataFrame(all_records)
                    df_dloops = (
                        pd.DataFrame(dloop_records)
                        if dloop_records
                        else pd.DataFrame()
                    )
                    df_overlaps = (
                        pd.DataFrame(all_overlaps)
                        if all_overlaps
                        else pd.DataFrame()
                    )
                    save_dataframe_and_fastas(df_all, df_dloops, df_overlaps)
                    st.success(
                        f"Extraction complete: {len(df_all)} sequences found, "
                        f"including {len(df_dloops)} D-loop regions and "
                        f"{len(df_overlaps)} overlapping feature pairs."
                    )
                    st.dataframe(df_all, use_container_width=True)

        except Exception as e:
            st.error(f"Extraction failed: {e}")

    # Results & Visualization View
    if st.session_state.get("df_all") is not None:
        df_all = st.session_state.df_all

        filtered_spacers = df_all[
            (df_all["Type"] == "Spacer")
            & (df_all["Length (bp)"] >= min_length)
            & (df_all["Length (bp)"] <= max_length)
        ]

        st.subheader(f"Filtered Spacers ({min_length}-{max_length} bp)")
        st.dataframe(filtered_spacers, use_container_width=True)

        if not filtered_spacers.empty:
            spacer_fasta_io = StringIO()
            for _, record in filtered_spacers.iterrows():
                spacer_fasta_io.write(
                    f">{record['Spacer_ID']} {record['Between']} | {record['Species']}\n{record['Sequence']}\n"
                )
            spacer_fasta_data = spacer_fasta_io.getvalue()

            st.download_button(
                label="📥 Download Filtered Spacers (FASTA)",
                data=spacer_fasta_data,
                file_name=f"filtered_spacers_{min_length}_{max_length}bp.fasta",
                mime="text/fasta", on_click="ignore"
            )

            stats_df = (
                filtered_spacers.groupby("Between")["Length (bp)"]
                .agg(["mean", "std"])
                .reset_index()
            )
            stats_df = stats_df.sort_values("mean", ascending=False)

            fig, ax = plt.subplots(figsize=(10, max(4, len(stats_df) * 0.4)), dpi=PREVIEW_DPI)
            ax.barh(
                stats_df["Between"],
                stats_df["mean"],
                xerr=stats_df["std"],
                color="#4c72b0",
                ecolor="black",
                capsize=4,
            )
            ax.set_xlabel("Spacer Length (bp)", fontsize=12)
            ax.set_title(
                "Mean and Standard Deviation of Spacer Length by Between Features",
                fontsize=14,
                fontweight="bold",
            )
            ax.grid(axis="x", linestyle="--", alpha=0.7)
            ax.invert_yaxis()
            st.pyplot(fig)

            buf_png = fig_to_bytes(fig, "png", dpi=PUBLICATION_DPI)
            buf_svg = fig_to_bytes(fig, "svg")

            plt.close(fig)

            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label=f"Download graph (PNG, {PUBLICATION_DPI} DPI)",
                    data=buf_png,
                    file_name="spacer_length_stats.png",
                    mime="image/png",
                    use_container_width=True, on_click="ignore"
                )
            with col2:
                st.download_button(
                    label="Download graph (SVG)",
                    data=buf_svg,
                    file_name="spacer_length_stats.svg",
                    mime="image/svg+xml",
                    use_container_width=True, on_click="ignore"
                )

        if (
            st.session_state.get("df_dloops") is not None
            and not st.session_state.df_dloops.empty
        ):
            st.subheader("D-loop Regions")
            st.dataframe(st.session_state.df_dloops, use_container_width=True)

            dloop_records = prepare_dloop_multifasta(
                st.session_state.df_dloops
            )
            fasta_io = StringIO()
            SeqIO.write(dloop_records, fasta_io, "fasta")
            fasta_data = fasta_io.getvalue()

            st.download_button(
                label="📥 Download D-loop sequences (multi-FASTA)",
                data=fasta_data,
                file_name="dloops_sequences.fasta",
                mime="text/fasta", on_click="ignore"
            )

        # -----------------------------------------------------------------------------
        # Feature Overlaps Section
        # -----------------------------------------------------------------------------
        st.markdown("---")
        st.subheader("🔗 Feature Overlaps Analysis")

        if (
            st.session_state.get("df_overlaps") is not None
            and not st.session_state.df_overlaps.empty
        ):
            df_overlaps = st.session_state.df_overlaps
            st.dataframe(df_overlaps, use_container_width=True)

            col_dl, col_summary = st.columns([1, 1])
            with col_dl:
                overlap_csv = df_overlaps.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Overlaps (CSV)",
                    data=overlap_csv,
                    file_name="feature_overlaps.csv",
                    mime="text/csv",
                    use_container_width=True, on_click="ignore"
                )

            with col_summary:
                strand_counts = df_overlaps["Strand_Combination"].value_counts()
                summary_str = ", ".join([f"**{k}**: {v}" for k, v in strand_counts.items()])
                st.info(f"**Strand Combinations Summary:** {summary_str}")
        else:
            st.info("No overlapping features detected in the loaded sequences.")

        # -----------------------------------------------------------------------------
        # Cross-BLAST Section (Spacers vs D-loops)
        # -----------------------------------------------------------------------------
        st.markdown("---")
        st.subheader("⚔️ Cross-BLAST: Spacers vs. D-loops")

        if (
            st.session_state.get("df_dloops") is None
            or st.session_state.df_dloops.empty
        ):
            st.warning(
                "No D-loops extracted. Cross-BLAST requires at least one D-loop region."
            )
        elif filtered_spacers.empty:
            st.warning("No spacers available matching current length filters.")
        else:
            if not check_blast_installed():
                st.error(
                    "NCBI BLAST+ (`blastn` / `makeblastdb`) was not found in your system PATH. "
                    "Please install `ncbi-blast+` to execute local cross-alignments."
                )
            else:
                c1, c2, c3 = st.columns(3)
                with c1:
                    evalue_val = st.number_input(
                        "E-value Cutoff",
                        value=10.0,
                        format="%.1e",
                        min_value=1e-10,
                        max_value=1000.0,
                    )
                with c2:
                    word_size_val = st.slider(
                        "Word Size", min_value=4, max_value=11, value=7
                    )
                with c3:
                    blast_task = st.selectbox(
                        "BLAST Task",
                        ["blastn-short", "blastn"],
                        index=0,
                        help="`blastn-short` is optimized for sequences < 50 bp.",
                    )

                if st.button("🚀 Run Cross-BLAST"):
                    with st.spinner(
                        "Building BLAST database and aligning spacers against D-loops..."
                    ):
                        try:
                            query_fa_path = os.path.join(
                                tmp_dir(), "filtered_spacers_query.fasta"
                            )
                            with open(
                                query_fa_path, "w", encoding="utf-8"
                            ) as f:
                                for _, record in filtered_spacers.iterrows():
                                    f.write(
                                        f">{record['Spacer_ID']}\n{record['Sequence']}\n"
                                    )

                            df_blast = run_cross_blast(
                                query_fasta=query_fa_path,
                                subject_fasta=st.session_state.dloops_fa,
                                evalue=evalue_val,
                                word_size=word_size_val,
                                task=blast_task,
                            )

                            st.session_state.df_blast = df_blast

                            if df_blast.empty:
                                st.info(
                                    "No significant BLAST alignments found with current parameters."
                                )
                            else:
                                st.success(
                                    f"Found {len(df_blast)} alignment hit(s)!"
                                )

                        except Exception as e:
                            st.error(f"BLAST execution error: {e}")

                if (
                    st.session_state.get("df_blast") is not None
                    and not st.session_state.df_blast.empty
                ):
                    df_blast = st.session_state.df_blast
                    st.dataframe(df_blast, use_container_width=True)

                    blast_csv = df_blast.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download BLAST Results (CSV)",
                        data=blast_csv,
                        file_name="cross_blast_spacers_vs_dloops.csv",
                        mime="text/csv", on_click="ignore"
                    )


if __name__ == "__main__":
    main()
