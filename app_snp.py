import io
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from Bio import SeqIO
from Bio.Align import PairwiseAligner

from common.files import safe_filename, session_dir, unique_safe_names
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes, show_matplotlib

# Path definitions
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUILTIN_HUMAN_GB = DATA_DIR / "homo_sapiens-mitNC_012920.gb"
NORMALIZED_DB = DATA_DIR / "normalized" / "merged_all.csv"

# tRNA gene to amino acid one-letter code mapping
TRNA_AA_CODE = {
    "TRNF": "F",
    "TRNI": "I",
    "TRNL1": "L",
    "TRNL2": "L",
    "TRNK": "K",
    "TRNM": "M",
    "TRNR": "R",
    "TRNS1": "S",
    "TRNS2": "S",
    "TRNT": "T",
    "TRNV": "V",
    "TRNW": "W",
    "TRNY": "Y",
    "TRNA": "A",
    "TRNC": "C",
    "TRNE": "E",
    "TRNP": "P",
    "TRND": "D",
    "TRNG": "G",
    "TRNQ": "Q",
    "TRNH": "H",
    "TRNN": "N",
}


# -----------------------------------------------------------------------------
# Caching & Helper Functions
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading reference genome...")
def load_reference(
    ref_path_str: str,
) -> Tuple[str, int, Optional[SeqIO.SeqRecord]]:
    """Loads and caches reference sequence from GenBank or FASTA."""
    ref_path = Path(ref_path_str)
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference not found: {ref_path}")

    fmt = "genbank" if ref_path.suffix.lower() in (".gb", ".gbk") else "fasta"
    rec = next(SeqIO.parse(str(ref_path), fmt))
    seq = str(rec.seq).upper()
    return seq, len(seq), rec if fmt == "genbank" else None


@st.cache_data(show_spinner="Loading annotation database...")
def load_annotation_db(db_path_str: str) -> pd.DataFrame:
    """Loads and caches normalized variant annotation database."""
    return pd.read_csv(db_path_str, dtype=str, on_bad_lines="skip")


def is_minimap2_available() -> bool:
    """Checks if minimap2 executable is available in system PATH."""
    try:
        subprocess.run(
            ["minimap2", "--version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except Exception:
        return False


def run_minimap2_align(
    ref_fasta: Path, query_fasta: Path, out_sam: Path
) -> bool:
    """Executes minimap2 alignment and writes output to SAM file."""
    cmd = ["minimap2", "-a", str(ref_fasta), str(query_fasta)]
    try:
        with open(out_sam, "wb") as fh:
            proc = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.PIPE, check=True
            )
        return proc.returncode == 0
    except Exception:
        return False


def parse_sam_for_variants(sam_path: Path, ref_seq: str) -> List[Dict]:
    """Parses SAM file CIGAR strings to call SNPs, Insertions, and Deletions."""
    variants = []
    with open(sam_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("@"):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 11:
                continue

            (
                qname,
                flag_str,
                rname,
                pos_str,
                mapq,
                cigar,
                rnext,
                pnext,
                tlen,
                seq,
                qual,
            ) = fields[:11]
            flag = int(flag_str)

            # Skip unmapped reads
            if (flag & 4) != 0:
                continue

            try:
                ref_pos = int(pos_str) - 1
            except ValueError:
                continue

            cigar_tuples = re.findall(r"(\d+)([MIDNSHP=X])", cigar)
            seq_pos = 0

            for length_str, op in cigar_tuples:
                length = int(length_str)
                if op in ("M", "=", "X"):
                    for i in range(length):
                        if (
                            seq_pos + i >= len(seq)
                            or ref_pos + i >= len(ref_seq)
                        ):
                            break
                        rbase = ref_seq[ref_pos + i]
                        qbase = seq[seq_pos + i]
                        if rbase != qbase:
                            variants.append(
                                {
                                    "position": ref_pos + i + 1,
                                    "ref": rbase,
                                    "alt": qbase,
                                    "type": "SNP",
                                    "seq_id": qname,
                                }
                            )
                    seq_pos += length
                    ref_pos += length
                elif op == "I":
                    ins_seq = seq[seq_pos : seq_pos + length]
                    variants.append(
                        {
                            "position": ref_pos,
                            "ref": "-",
                            "alt": ins_seq,
                            "type": "INS",
                            "seq_id": qname,
                        }
                    )
                    seq_pos += length
                elif op == "D":
                    del_seq = ref_seq[ref_pos : ref_pos + length]
                    variants.append(
                        {
                            "position": ref_pos + 1,
                            "ref": del_seq,
                            "alt": "-",
                            "type": "DEL",
                            "seq_id": qname,
                        }
                    )
                    ref_pos += length
                elif op in ("S", "H"):
                    seq_pos += length
                elif op in ("N", "P"):
                    ref_pos += length
    return variants


def pairwise_extract_variants_aligner(
    ref_seq: str, query_seq: str, seq_id: str
) -> List[Dict]:
    """Fallback pairwise alignment variant caller using Bio.Align.PairwiseAligner."""
    variants = []
    aligner = PairwiseAligner()
    aligner.mode = "global"
    alignments = aligner.align(ref_seq, query_seq)
    if not alignments:
        return variants

    aln = alignments[0]
    ref_aln = aln.sequences[0]
    query_aln = aln.sequences[1]

    ref_pos = 0
    for r, q in zip(ref_aln, query_aln):
        if r != "-":
            ref_pos += 1
        if r != q:
            if r == "-":
                variants.append(
                    {
                        "position": max(1, ref_pos),
                        "ref": "-",
                        "alt": q,
                        "type": "INS",
                        "seq_id": seq_id,
                    }
                )
            elif q == "-":
                variants.append(
                    {
                        "position": ref_pos,
                        "ref": r,
                        "alt": "-",
                        "type": "DEL",
                        "seq_id": seq_id,
                    }
                )
            else:
                variants.append(
                    {
                        "position": ref_pos,
                        "ref": r,
                        "alt": q,
                        "type": "SNP",
                        "seq_id": seq_id,
                    }
                )
    return variants


def format_mutation_string(row: pd.Series) -> str:
    """Formats variant attributes into standard HGVS notation."""
    try:
        pos = int(row.get("position") or row.get("pos"))
        ref = str(row.get("ref", "")).upper()
        alt = str(row.get("alt", "")).upper()
        if ref != "-" and alt != "-":
            return f"m.{pos}{ref}>{alt}"
        elif alt in ("-", ""):
            return f"m.{pos}del{ref}"
        elif ref in ("-", ""):
            return f"m.{pos}ins{alt}"
        else:
            return f"m.{pos}"
    except Exception:
        return ""


def classify_feature_with_name(genbank_record, pos: int) -> str:
    """Classifies genomic region for a given position using GenBank annotations."""
    ref_len = len(genbank_record.seq)
    for feature in genbank_record.features:
        start = int(feature.location.start) + 1
        end = int(feature.location.end)
        if end < start:
            in_feat = (start <= pos <= ref_len) or (1 <= pos <= end)
        else:
            in_feat = start <= pos <= end

        if in_feat and feature.type in ("rRNA", "tRNA", "CDS"):
            name = feature.qualifiers.get(
                "gene", feature.qualifiers.get("product", [feature.type])
            )[0]
            return f"{feature.type}:{name}"

    if pos >= 16024 or pos <= 576:
        return "D-loop"
    return "intergenic"


# -----------------------------------------------------------------------------
# Plotting Functions
# -----------------------------------------------------------------------------
def make_variant_count_plot(
    variants_df: pd.DataFrame, ref_name: str, mode: str
) -> Tuple[bytes, bytes, str]:
    """Generates a bar plot summarizing variant counts by type."""
    fig, ax = plt.subplots(figsize=(8, 4), dpi=PREVIEW_DPI)
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if variants_df.empty or "type" not in variants_df.columns:
        ax.text(0.5, 0.5, "No variants to plot", ha="center", va="center")
        ax.axis("off")
        caption = "No variant counts available."
    else:
        counts = variants_df["type"].value_counts()
        counts.plot(kind="bar", ax=ax, color="skyblue", edgecolor="black")
        ax.set_title("Variant Counts by Type")
        ax.set_xlabel("Variant Type")
        ax.set_ylabel("Count")
        caption = (
            f"Figure: Variant counts by type (SNP/INS/DEL). "
            f"Generated on {today_str}.\nMode: {mode}. Reference: {ref_name}."
        )

    plt.tight_layout()
    png_bytes = fig_to_bytes(fig, "png", dpi=PUBLICATION_DPI)
    svg_bytes = fig_to_bytes(fig, "svg")
    plt.close(fig)
    return png_bytes, svg_bytes, caption


def make_variant_position_plot(
    variants_df: pd.DataFrame, ref_len: int, ref_name: str, mode: str
) -> Tuple[bytes, bytes, str]:
    """Generates a scatter plot mapping variant positions across the genome."""
    fig, ax = plt.subplots(figsize=(10, 3), dpi=PREVIEW_DPI)
    if variants_df.empty or "position" not in variants_df.columns:
        ax.text(0.5, 0.5, "No variants to plot", ha="center", va="center")
        ax.axis("off")
        caption = "No variant positions available."
    else:
        pos = variants_df["position"].dropna().astype(int)
        ax.scatter(pos, np.ones_like(pos), s=12, color="crimson", alpha=0.7)
        ax.set_xlim(1, max(ref_len, 1))
        ax.set_ylim(0.8, 1.2)
        ax.set_yticks([])
        ax.set_xlabel("Reference Position (bp)")
        ax.set_title("Variant Distribution Across Mitogenome")
        caption = f"Figure: Variant positions along the reference genome ({ref_name}). Mode: {mode}."

    plt.tight_layout()
    png_bytes = fig_to_bytes(fig, "png", dpi=PUBLICATION_DPI)
    svg_bytes = fig_to_bytes(fig, "svg")
    plt.close(fig)
    return png_bytes, svg_bytes, caption


def plot_variants_with_annotations(
    variants_df: pd.DataFrame, genbank_record, ref_len: int
):
    """Draws an annotated map of the mitogenome overlaid with detected SNPs."""
    fig, ax = plt.subplots(figsize=(12, 2.5), dpi=PREVIEW_DPI)
    y_level = 0.5
    height = 0.3
    colors = {
        "rRNA": "lightgreen",
        "tRNA": "lightpink",
        "CDS": "orange",
        "D-loop": "lightblue",
        "intergenic": "grey",
    }

    # Draw D-loop regions
    ax.add_patch(
        patches.Rectangle(
            (16024, y_level - height / 2),
            (ref_len - 16024 + 1),
            height,
            color=colors["D-loop"],
            alpha=0.4,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (1, y_level - height / 2),
            576,
            height,
            color=colors["D-loop"],
            alpha=0.4,
        )
    )
    ax.text(
        (16024 + ref_len) // 2,
        y_level,
        "D-loop",
        ha="center",
        va="center",
        fontsize=7,
    )
    ax.text(576 // 2, y_level, "D-loop", ha="center", va="center", fontsize=7)

    # Draw GenBank Features
    for feature in genbank_record.features:
        if feature.type not in ("rRNA", "tRNA", "CDS"):
            continue
        start = int(feature.location.start) + 1
        end = int(feature.location.end)
        color = colors.get(feature.type, "grey")

        ax.add_patch(
            patches.Rectangle(
                (start, y_level - height / 2),
                end - start,
                height,
                color=color,
                alpha=0.6,
            )
        )

        if feature.type == "tRNA":
            gene_name = feature.qualifiers.get("gene", [None])[0]
            label = (
                TRNA_AA_CODE.get(gene_name, "tRNA") if gene_name else "tRNA"
            )
        elif feature.type == "rRNA":
            gene_name = feature.qualifiers.get("gene", [None])[0]
            label = (
                "12S"
                if gene_name == "RNR1"
                else ("16S" if gene_name == "RNR2" else "rRNA")
            )
        else:
            label = feature.qualifiers.get(
                "gene", feature.qualifiers.get("product", [feature.type])
            )[0]

        ax.text(
            (start + end) / 2,
            y_level + height / 2 + 0.05,
            label,
            ha="center",
            va="bottom",
            fontsize=6,
            rotation=45,
        )

    # Overlay SNP positions
    if not variants_df.empty and "type" in variants_df.columns:
        snp_positions = variants_df.loc[
            variants_df["type"] == "SNP", "position"
        ]
        ax.scatter(
            snp_positions,
            np.repeat(y_level, len(snp_positions)),
            color="red",
            s=20,
            zorder=5,
            label="SNPs",
        )

    ax.set_xlim(1, ref_len)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    ax.set_xlabel("Reference Position (bp)")
    ax.set_title("Variants Overlaid on Mitogenome Annotation")
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig


def convert_df_to_csv(df: pd.DataFrame) -> bytes:
    """Converts a DataFrame to CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


# -----------------------------------------------------------------------------
# Streamlit Main Interface
# -----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="MitoSNP", page_icon="🧬", layout="wide")
    st.title("🧬 MitoSNP — Mitogenome Variant Caller & Annotator")

    # Reference selection
    ref_choice = st.radio(
        "Reference Source:",
        ("Built-in human RefSeq (NC_012920)", "Upload custom GenBank/FASTA"),
    )
    ref_path = None

    if ref_choice.startswith("Built-in"):
        if BUILTIN_HUMAN_GB.exists():
            ref_path = BUILTIN_HUMAN_GB
            st.success(
                f"Using built-in human reference: `{BUILTIN_HUMAN_GB.name}`"
            )
        else:
            st.error(
                f"Built-in human reference not found at `{BUILTIN_HUMAN_GB}`. "
                "Please upload a custom file."
            )
    else:
        uploaded_ref = st.file_uploader(
            "Upload GenBank/FASTA Reference", type=["gb", "gbk", "fasta", "fa"]
        )
        if uploaded_ref is not None:
            # one file per session (NamedTemporaryFile(delete=False) leaked a file on every rerun)
            ref_path = session_dir("snp") / ("reference" + Path(safe_filename(uploaded_ref.name)).suffix)
            ref_path.write_bytes(uploaded_ref.getbuffer())
            st.success(f"Custom reference uploaded: `{uploaded_ref.name}`")

    if not ref_path:
        st.warning("Select or upload a reference genome to continue.")
        st.stop()

    analysis_mode = (
        "human"
        if ("NC_012920" in ref_path.name or "homo" in ref_path.name.lower())
        else "universal"
    )
    st.info(f"Analysis Mode: **{analysis_mode.upper()}**")

    # Built-in Annotation DB loading
    variant_db = None
    if analysis_mode == "human" and NORMALIZED_DB.exists():
        if st.checkbox("Load built-in annotation DB (MITOMAP/ClinVar/HmtVar)"):
            try:
                variant_db = load_annotation_db(str(NORMALIZED_DB))
                st.success(
                    f"Loaded annotation DB with {len(variant_db)} record variants."
                )
            except Exception as e:
                st.error(f"Failed to load built-in DB: {e}")

    # Query samples upload
    uploaded_samples = st.file_uploader(
        "Upload Sample Mitogenome FASTA(s)",
        type=["fasta", "fa"],
        accept_multiple_files=True,
    )
    if not uploaded_samples:
        st.info("Upload one or more mitogenome FASTA files to begin analysis.")
        st.stop()

    # Load reference sequence
    try:
        ref_seq, ref_len, genbank_record = load_reference(str(ref_path))
    except Exception as e:
        st.error(f"Failed to parse reference genome: {e}")
        st.stop()

    # Alignment and Variant Calling
    st.header("⚡ Alignment & Variant Calling")
    use_minimap2 = is_minimap2_available()
    st.info(
        f"Alignment Engine: **{'minimap2' if use_minimap2 else 'PairwiseAligner (Fallback)'}**"
    )

    all_variants = []
    with tempfile.TemporaryDirectory(prefix="mitosnp_run_") as tmp_dir:
        tmp_dir_path = Path(tmp_dir)

        # Prepare reference FASTA if input was GenBank
        if ref_path.suffix.lower() in (".gb", ".gbk"):
            ref_fa_path = tmp_dir_path / "ref_temp.fasta"
            rec = next(SeqIO.parse(str(ref_path), "genbank"))
            SeqIO.write(rec, str(ref_fa_path), "fasta")
        else:
            ref_fa_path = ref_path

        safe_names = unique_safe_names([u.name for u in uploaded_samples])
        for uf, fname in zip(uploaded_samples, safe_names):
            sample_path = tmp_dir_path / fname
            with open(sample_path, "wb") as fh:
                fh.write(uf.getbuffer())

            if use_minimap2:
                out_sam = tmp_dir_path / f"{fname}.sam"
                if run_minimap2_align(ref_fa_path, sample_path, out_sam):
                    vlist = parse_sam_for_variants(out_sam, ref_seq)
                    all_variants.extend(vlist)
                else:
                    st.warning(
                        f"minimap2 alignment failed for `{uf.name}`. Executing fallback caller..."
                    )
                    for rec in SeqIO.parse(str(sample_path), "fasta"):
                        vlist = pairwise_extract_variants_aligner(
                            ref_seq, str(rec.seq).upper(), rec.id
                        )
                        all_variants.extend(vlist)
            else:
                for rec in SeqIO.parse(str(sample_path), "fasta"):
                    vlist = pairwise_extract_variants_aligner(
                        ref_seq, str(rec.seq).upper(), rec.id
                    )
                    all_variants.extend(vlist)

    # Process and format called variants
    if not all_variants:
        st.warning("No variants detected across submitted samples.")
        variants_df = pd.DataFrame(
            columns=[
                "position",
                "ref",
                "alt",
                "type",
                "seq_id",
                "mutation",
                "feature",
            ]
        )
    else:
        variants_df = pd.DataFrame(all_variants)
        variants_df = variants_df[variants_df["position"].notna()]
        variants_df["position"] = variants_df["position"].astype(int)
        variants_df = variants_df.drop_duplicates(
            subset=["seq_id", "position", "ref", "alt"]
        ).sort_values(["seq_id", "position"])

        variants_df["mutation"] = variants_df.apply(
            format_mutation_string, axis=1
        )
        if genbank_record is not None:
            variants_df["feature"] = variants_df["position"].apply(
                lambda pos: classify_feature_with_name(genbank_record, pos)
            )
        else:
            variants_df["feature"] = "N/A"

    st.subheader("📋 Variant Calls")
    st.dataframe(variants_df.head(200), use_container_width=True)

    # Database cross-annotation
    if variant_db is not None and not variants_df.empty:
        annotated = variants_df.merge(
            variant_db,
            how="left",
            left_on=["position", "ref", "alt"],
            right_on=["position", "ref", "alt"],
        )
        st.subheader("📌 Annotated Variants (Cross-referenced with DB)")
        st.dataframe(annotated.head(200), use_container_width=True)
    else:
        annotated = variants_df.copy()

    # Results Export
    st.header("📥 Export Results")
    if not annotated.empty:
        st.download_button(
            "Download Annotated Variants CSV",
            data=convert_df_to_csv(annotated),
            file_name="mitosnp_variants_annotated.csv",
            mime="text/csv", on_click="ignore"
        )
    else:
        st.info("No variants available for export.")

    # Visualizations
    st.header("📊 Visualization Figures")
    png1, svg1, caption1 = make_variant_count_plot(
        variants_df, ref_path.name, analysis_mode
    )
    png2, svg2, caption2 = make_variant_position_plot(
        variants_df, ref_len, ref_path.name, analysis_mode
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Variant Counts")
        st.image(png1, use_container_width=True)
        st.caption(caption1)
        st.download_button(
            "Download Figure 1 PNG",
            data=png1,
            file_name="mitosnp_counts.png",
            mime="image/png", on_click="ignore"
        )
        st.download_button(
            "Download Figure 1 SVG",
            data=svg1,
            file_name="mitosnp_counts.svg",
            mime="image/svg+xml", on_click="ignore"
        )

    with col2:
        st.markdown("### Variant Distribution")
        st.image(png2, use_container_width=True)
        st.caption(caption2)
        st.download_button(
            "Download Figure 2 PNG",
            data=png2,
            file_name="mitosnp_positions.png",
            mime="image/png", on_click="ignore"
        )
        st.download_button(
            "Download Figure 2 SVG",
            data=svg2,
            file_name="mitosnp_positions.svg",
            mime="image/svg+xml", on_click="ignore"
        )

    if genbank_record is not None and not variants_df.empty:
        st.markdown("### Mitogenome Feature Overlay Map")
        fig_ann = plot_variants_with_annotations(
            variants_df, genbank_record, ref_len
        )
        show_matplotlib(fig_ann, "mitosnp_feature_map", key="snp_ann")

    st.success(
        "Analysis complete! Review called variants and download output tables."
    )


if __name__ == "__main__":
    main()
