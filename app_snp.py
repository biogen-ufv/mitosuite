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

from common.files import safe_filename, session_dir, unique_safe_names
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes, show_matplotlib
from common.variants import load_table, shift_deletion, shift_insertion

# Path definitions
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
BUILTIN_HUMAN_GB = DATA_DIR / "homo_sapiens-mitNC_012920.gb"
NORMALIZED_DB = DATA_DIR / "normalized" / "merged_all.csv"
# variant databases shipped with MitoSuite (column "mutation", e.g. m.3243A>G, rCRS numbering)
VARIANT_DB_FILES = {
    "MITOMAP RNA": DATA_DIR / "MutationsRNA_normalized_v3.csv",
    "MITOMAP confirmed": DATA_DIR / "ConfirmedMutations_Foswiki.csv",
    "MITOMAP somatic": DATA_DIR / "MutationsSomatic_normalized.csv",
    "ClinVar": DATA_DIR / "clinvar_mtDNA.csv",
    "ClinGen": DATA_DIR / "ClinGenApproved.csv",
}
ACGT = set("ACGT")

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
def load_annotation_db(db_path_str: str = "") -> pd.DataFrame:
    """Variant annotations keyed by "mutation" (m.3243A>G): a merged table when given, else the MITOMAP /
    ClinVar / ClinGen tables shipped in data/, one column group per source."""
    if db_path_str and Path(db_path_str).exists():
        return pd.read_csv(db_path_str, dtype=str, on_bad_lines="skip")
    merged = None
    rcrs = str(next(SeqIO.parse(str(BUILTIN_HUMAN_GB), "genbank")).seq).upper()
    for name, path in VARIANT_DB_FILES.items():
        if not path.exists():
            continue
        df = load_table(path, rcrs)
        if "mutation" not in df.columns:
            continue
        df = df.rename(columns={c: f"{name}: {c}" for c in df.columns if c != "mutation"})
        merged = df if merged is None else merged.merge(df, on="mutation", how="outer")
    return merged if merged is not None else pd.DataFrame(columns=["mutation"])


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
    ref_fasta: Path, query_fasta: Path, out_sam: Path, errors: list | None = None
) -> bool:
    """Executes minimap2 alignment and writes output to SAM file. minimap2 is required: the variants come
    only from its alignments (a plain pairwise alignment of whole mitogenomes misplaces indels and calls
    false SNPs around them). On failure, the reason is appended to `errors`."""
    # asm20: assembled sequences against a reference, up to ~20% divergence (mtDNA of other individuals or
    # close species); the default preset is for long noisy reads
    cmd = ["minimap2", "-a", "-x", "asm20", str(ref_fasta), str(query_fasta)]
    try:
        with open(out_sam, "wb") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.PIPE, timeout=600)
    except Exception as exc:
        if errors is not None:
            errors.append(str(exc))
        return False
    if proc.returncode != 0 and errors is not None:
        errors.append(proc.stderr.decode("utf-8", "replace").strip()[-500:])
    return proc.returncode == 0


def sam_mapped_queries(sam_path: Path) -> set:
    """Names of the queries with a primary or supplementary alignment in a SAM file."""
    names = set()
    with open(sam_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("@"):
                continue
            f = line.split("\t", 2)
            if len(f) > 1 and f[1].isdigit() and not int(f[1]) & 0x104:
                names.add(f[0])
    return names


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

            # Skip unmapped reads and secondary alignments (the same query part again). Supplementary
            # alignments stay: a sample whose sequence starts elsewhere on the circle maps in two pieces;
            # variants seen twice in the overlap are removed later (drop_duplicates).
            if (flag & 4) or (flag & 256):
                continue
            seq = seq.upper()

            try:
                ref_pos = int(pos_str) - 1
            except ValueError:
                continue

            cigar_tuples = re.findall(r"(\d+)([MIDNSHP=X])", cigar)
            seq_pos = 0
            indels, differs = [], []          # of this alignment; 0-based columns where the bases differ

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
                            differs.append(ref_pos + i)
                        # N / IUPAC on either side is missing data, not a variant (rCRS has N at 3107)
                        if rbase != qbase and rbase in ACGT and qbase in ACGT:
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
                    indels.append(("INS", ref_pos, ins_seq))
                    seq_pos += length
                elif op == "D":
                    # the N at 3107 of the rCRS is a placeholder: every human sequence "lacks" it
                    for m in re.finditer(r"[ACGT]+", ref_seq[ref_pos : ref_pos + length]):
                        indels.append(("DEL", ref_pos + m.start(), m.group()))
                    ref_pos += length
                elif op == "S":                  # soft-clipped bases are in SEQ, hard-clipped ones are not
                    seq_pos += length
                elif op == "N":
                    ref_pos += length

            # 3' rule, from the last indel to the first: a shift stops at the next difference of the sample
            stop = min(ref_pos, len(ref_seq))
            for kind, at, bases in reversed(indels):
                limit = min([d for d in differs if d >= at] + [stop])
                if kind == "DEL":
                    at = shift_deletion(ref_seq, at, len(bases), limit)
                    position, ref, alt = at + 1, ref_seq[at : at + len(bases)], "-"
                else:
                    at, bases = shift_insertion(ref_seq, at, bases, limit)
                    position, ref, alt = at, "-", bases
                stop = min(stop, at)
                variants.append({"position": position, "ref": ref, "alt": alt, "type": kind, "seq_id": qname})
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
            return f"m.{pos}del{ref}" if len(ref) == 1 else f"m.{pos}_{pos + len(ref) - 1}del{ref}"
        elif ref in ("-", ""):
            return f"m.{pos}_{pos + 1}ins{alt}"          # HGVS: between the two flanking positions
        else:
            return f"m.{pos}"
    except Exception:
        return ""


def classify_feature_with_name(genbank_record, pos: int, human_rcrs: bool = False) -> str:
    """Region of a 1-based position from the reference's own annotation (genes across the origin
    included); the control region from a D-loop feature, or 16024-576 only for the rCRS."""
    region = None
    for feature in genbank_record.features:
        if feature.location is None or (pos - 1) not in feature.location:
            continue
        if feature.type in ("rRNA", "tRNA", "CDS"):
            name = feature.qualifiers.get(
                "gene", feature.qualifiers.get("product", [feature.type])
            )[0]
            return f"{feature.type}:{name}"
        text = " ".join(str(v) for k in ("note", "product", "gene") for v in feature.qualifiers.get(k, []))
        if feature.type == "D-loop" or re.search(r"control region|d-loop", text, re.I):
            region = "D-loop"
    if region:
        return region
    if human_rcrs and (pos >= 16024 or pos <= 576):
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
    if analysis_mode == "human":
        if st.checkbox("Annotate with the built-in databases (MITOMAP, ClinVar, ClinGen; rCRS numbering)"):
            try:
                variant_db = load_annotation_db(str(NORMALIZED_DB) if NORMALIZED_DB.exists() else "")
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
    if not is_minimap2_available():
        st.error("minimap2 is not installed on this server: variants are called only from minimap2 "
                 "alignments, so no analysis was run.")
        st.stop()
    st.info("Alignment engine: **minimap2** (`-x asm20`).")
    failed, unaligned = [], []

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

            out_sam = tmp_dir_path / f"{fname}.sam"
            errs: list = []
            if not run_minimap2_align(ref_fa_path, sample_path, out_sam, errs):
                failed.append(f"`{uf.name}`" + (f": {errs[0]}" if errs and errs[0] else ""))
                continue
            names = {r.id for r in SeqIO.parse(str(sample_path), "fasta")}
            unaligned += sorted(names - sam_mapped_queries(out_sam))
            all_variants.extend(parse_sam_for_variants(out_sam, ref_seq))

    if failed:
        st.error("minimap2 failed for " + "; ".join(failed) + ". These samples were left out.")
    if unaligned:
        st.warning(f"{len(unaligned)} sequence(s) did not align to the reference and have no calls: "
                   + ", ".join(unaligned[:20]) + (" …" if len(unaligned) > 20 else ""))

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
                lambda pos: classify_feature_with_name(genbank_record, pos, analysis_mode == "human")
            )
        else:
            variants_df["feature"] = "N/A"

    st.subheader("📋 Variant Calls")
    st.dataframe(variants_df.head(200), use_container_width=True)

    # Database cross-annotation
    if variant_db is not None and not variants_df.empty:
        if "mutation" in variant_db.columns:
            annotated = variants_df.merge(variant_db, how="left", on="mutation")
        else:
            annotated = variants_df.merge(variant_db, how="left", on=["position", "ref", "alt"])
        info_cols = [c for c in annotated.columns if c not in variants_df.columns]
        n_hit = int(annotated[info_cols].notna().any(axis=1).sum()) if info_cols else 0
        st.caption(f"{n_hit} of {len(variants_df)} variant(s) found in the databases.")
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
