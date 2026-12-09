import base64
import glob
import io
import math
import os
import re
import shutil
import subprocess
import tempfile
import pandas as pd
import streamlit as st

from common import workspace
from Bio import SeqIO
from Bio.Seq import Seq


# ==============================================================================
# 1. BINARY DETECTION & VIENNARNA PIPELINE (RNAfold + RNAplot)
# ==============================================================================
def find_binary(binary_name: str) -> str | None:
    """Searches for a binary executable in System PATH and common Docker directories."""
    path = shutil.which(binary_name)
    if path:
        return path

    docker_paths = [
        f"/usr/bin/{binary_name}",
        f"/usr/local/bin/{binary_name}",
        f"/opt/conda/bin/{binary_name}",
        f"/opt/vienna/bin/{binary_name}",
        f"/root/miniconda3/bin/{binary_name}",
        f"/root/anaconda3/bin/{binary_name}",
    ]
    for p in docker_paths:
        if os.path.exists(p) and os.access(p, os.X_OK):
            return p
    return None


def generate_python_fallback_svg(sequence: str, dot_bracket: str = "") -> str:
    """Fallback 2D layout generator using pure Python when RNAplot is unavailable."""
    seq = str(sequence).upper().replace("T", "U")
    n = len(seq)
    if n == 0:
        return '<svg width="200" height="100"><text x="10" y="50" fill="red">Empty Sequence</text></svg>'

    center_x, center_y = 200, 200
    radius = max(130, n * 2.2)

    coords = []
    for i in range(n):
        angle = (2 * math.pi * i / n) - (math.pi / 2)
        x = center_x + radius * math.cos(angle)
        y = center_y + radius * math.sin(angle)
        coords.append((x, y))

    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400" width="100%" height="auto">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
    ]

    for i in range(n - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]
        svg_lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#CBD5E1" stroke-width="2"/>'
        )

    for i, (x, y) in enumerate(coords):
        svg_lines.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="#F1F5F9" stroke="#64748B" stroke-width="1.5"/>'
        )
        svg_lines.append(
            f'<text x="{x:.1f}" y="{y + 3.5:.1f}" font-family="sans-serif" font-size="11" font-weight="bold" text-anchor="middle" fill="#0F172A">{seq[i]}</text>'
        )

    svg_lines.append("</svg>")
    return "\n".join(svg_lines)


def run_vienna_pipeline(
    sequence: str, rnafold_bin: str | None, rnaplot_bin: str | None
) -> tuple[str, float, str, str]:
    """
    1. Runs RNAfold (--noPS) to calculate Minimum Free Energy (MFE) and dot-bracket structure.
    2. Runs RNAplot (-f svg) to render the official ViennaRNA SVG diagram.
    """
    if not sequence or len(sequence.strip()) == 0:
        return "", 0.0, generate_python_fallback_svg("N/A"), "Error: Empty sequence."

    seq_clean = sequence.upper().replace("T", "U").strip()

    if not rnafold_bin:
        fallback_svg = generate_python_fallback_svg(seq_clean)
        return "...", 0.0, fallback_svg, "Warning: RNAfold not installed. Using Python fallback."

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Step 1: Execute RNAfold
            proc_fold = subprocess.Popen(
                [rnafold_bin, "--noPS"],
                cwd=tmpdir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            stdout_fold, stderr_fold = proc_fold.communicate(input=f">seq\n{seq_clean}\n")

            if proc_fold.returncode != 0:
                fallback_svg = generate_python_fallback_svg(seq_clean)
                return (
                    "...",
                    0.0,
                    fallback_svg,
                    f"RNAfold Error (Code {proc_fold.returncode}): {stderr_fold}",
                )

            # Extract Dot-Bracket and MFE from stdout
            dot_bracket = ""
            mfe = 0.0
            for line in stdout_fold.splitlines():
                match = re.search(r"([.\(\)]+)\s+\(\s*([-\d\.]+)\)", line)
                if match:
                    dot_bracket = match.group(1)
                    mfe = float(match.group(2))
                    break

            if not dot_bracket:
                fallback_svg = generate_python_fallback_svg(seq_clean)
                return "", 0.0, fallback_svg, f"Failed to parse structure. Output: {stdout_fold}"

            # Step 2: Generate SVG with RNAplot
            svg_content = ""
            if rnaplot_bin:
                proc_plot = subprocess.Popen(
                    [rnaplot_bin, "-f", "svg"],
                    cwd=tmpdir,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                proc_plot.communicate(input=f">seq\n{seq_clean}\n{dot_bracket}\n")

                svg_files = glob.glob(os.path.join(tmpdir, "*.svg"))
                if svg_files:
                    with open(svg_files[0], "r", encoding="utf-8", errors="ignore") as f:
                        svg_content = f.read()

            if not svg_content:
                svg_content = generate_python_fallback_svg(seq_clean, dot_bracket)
                log_msg = "Folded via RNAfold | SVG generated via Python fallback (RNAplot missing or failed)."
            else:
                log_msg = "Success (RNAfold + RNAplot SVG)"

            return dot_bracket, mfe, svg_content, log_msg

    except Exception as e:
        fallback_svg = generate_python_fallback_svg(seq_clean)
        return "", 0.0, fallback_svg, f"Exception during processing: {str(e)}"


# ==============================================================================
# 2. FILE PARSERS (GENBANK AND GFF3 + FASTA)
# ==============================================================================
def parse_genbank(file_bytes: bytes) -> list[dict]:
    """Parses GenBank files and extracts tRNA features and sequences."""
    records = []
    text_stream = io.StringIO(file_bytes.decode("utf-8", errors="ignore"))

    for record in SeqIO.parse(text_stream, "genbank"):
        organism = record.annotations.get("organism", record.id)
        for feature in record.features:
            if "trna" in feature.type.lower():
                raw_parts = [
                    v
                    for k in ["product", "gene", "label", "note"]
                    if k in feature.qualifiers
                    for v in feature.qualifiers[k]
                ]
                label = " | ".join(raw_parts) if raw_parts else "tRNA"
                seq = str(feature.extract(record.seq))

                records.append({
                    "species": organism,
                    "name": label,
                    "start": int(feature.location.start) + 1,
                    "end": int(feature.location.end),
                    "strand": "+" if feature.location.strand >= 0 else "-",
                    "sequence": seq,
                })
    return records


def parse_gff3_with_fasta(
    gff_bytes: bytes, fasta_bytes: bytes | None = None, filename: str = ""
) -> list[dict]:
    """Parses GFF3 files and extracts tRNA features using embedded or external FASTA sequences."""
    records = []
    gff_text = gff_bytes.decode("utf-8", errors="ignore")
    fasta_dict = {}

    if fasta_bytes:
        fasta_text = fasta_bytes.decode("utf-8", errors="ignore")
        for rec in SeqIO.parse(io.StringIO(fasta_text), "fasta"):
            fasta_dict[rec.id] = str(rec.seq)

    if "##FASTA" in gff_text:
        gff_part, fasta_part = gff_text.split("##FASTA", 1)
        gff_lines = gff_part.splitlines()
        for rec in SeqIO.parse(io.StringIO(fasta_part), "fasta"):
            fasta_dict[rec.id] = str(rec.seq)
    else:
        gff_lines = gff_text.splitlines()

    organism = (
        os.path.splitext(filename)[0].replace("_", " ").strip()
        if filename
        else "Unknown Organism"
    )

    for line in gff_lines:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 9 and "trna" in parts[2].lower():
            seqid = parts[0]
            start_pos = int(parts[3])
            end_pos = int(parts[4])
            strand = parts[6]
            attributes = parts[8]

            seq = ""
            ref_seq = fasta_dict.get(seqid, "")
            if not ref_seq and len(fasta_dict) == 1:
                ref_seq = list(fasta_dict.values())[0]

            if ref_seq and end_pos <= len(ref_seq):
                sub_seq = ref_seq[start_pos - 1 : end_pos]
                seq = (
                    str(Seq(sub_seq).reverse_complement())
                    if strand == "-"
                    else sub_seq
                )

            records.append({
                "species": organism,
                "name": attributes[:40] + "..." if len(attributes) > 40 else attributes,
                "start": start_pos,
                "end": end_pos,
                "strand": strand,
                "sequence": seq,
            })
    return records


# ==============================================================================
# 3. BASE64 SVG RENDERER FOR STREAMLIT
# ==============================================================================
def render_svg_html(svg_str: str, max_width: int = 380):
    """Encodes SVG string as Base64 to prevent blank rendering issues in browsers."""
    if not svg_str:
        st.error("No SVG content available.")
        return
    b64 = base64.b64encode(svg_str.encode("utf-8")).decode("utf-8")
    html_code = f'<div style="display:flex; justify-content:center;"><img src="data:image/svg+xml;base64,{b64}" style="width:100%; max-width:{max_width}px; height:auto;"/></div>'
    st.markdown(html_code, unsafe_allow_html=True)


# ==============================================================================
# 4. STREAMLIT INTERFACE (UI)
# ==============================================================================
def main():
    st.set_page_config(page_title="tRNA Secondary Structure", layout="wide")
    st.title("🧬 tRNA Secondary Structure & Annotation Pipeline")

    rnafold_bin = find_binary("RNAfold")
    rnaplot_bin = find_binary("RNAplot")

    # Tool Detection Status
    col_a, col_b = st.columns(2)
    with col_a:
        if rnafold_bin:
            st.success(f"🟢 **RNAfold Detected:** `{rnafold_bin}`")
        else:
            st.error("🔴 **RNAfold Not Found.**")

    with col_b:
        if rnaplot_bin:
            st.success(f"🟢 **RNAplot Detected:** `{rnaplot_bin}`")
        else:
            st.warning("🟡 **RNAplot Not Found:** Python fallback will be used for SVG rendering.")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_annot = workspace.uploader(
            "1. Upload GenBank (.gb, .gbk) or GFF3 (.gff, .gff3)",
            type=["gb", "gbk", "gff", "gff3"],
            accept_multiple_files=True,
        )
    with col2:
        uploaded_fasta = st.file_uploader(
            "2. (Optional for GFF3) Upload Genome FASTA (.fasta, .fa)",
            type=["fasta", "fa", "fna"],
            help="Upload the matching FASTA file if your GFF3 file lacks an embedded ##FASTA section.",
        )

    fasta_bytes = uploaded_fasta.getvalue() if uploaded_fasta else None

    if uploaded_annot:
        all_trnas = []
        for file in uploaded_annot:
            file_bytes = file.getvalue()
            fname = file.name

            if fname.lower().endswith((".gb", ".gbk")):
                parsed = parse_genbank(file_bytes)
            else:
                parsed = parse_gff3_with_fasta(
                    file_bytes, fasta_bytes=fasta_bytes, filename=fname
                )

            all_trnas.extend(parsed)

        if not all_trnas:
            st.error("No tRNA annotations were found in the uploaded files.")
            return

        df = pd.DataFrame(all_trnas)
        st.subheader(f"📊 Extracted Annotations ({len(all_trnas)} tRNAs)")

        df["seq_len"] = df["sequence"].apply(len)
        st.dataframe(
            df[["species", "name", "start", "end", "strand", "seq_len"]],
            use_container_width=True,
        )

        missing_seqs = df[df["seq_len"] == 0]
        if not missing_seqs.empty:
            st.warning(
                f"⚠️ {len(missing_seqs)} tRNA(s) have sequence length 0. Please upload the corresponding FASTA file if using GFF3."
            )

        if st.button("🚀 Process & Generate 2D Structures"):
            st.markdown("---")
            st.subheader("🖼️ Secondary Structures")

            for idx, row in df.iterrows():
                seq = row["sequence"]
                db, mfe, svg, log_msg = run_vienna_pipeline(
                    seq, rnafold_bin, rnaplot_bin
                )

                with st.expander(
                    f"📌 {row['species']} — {row['name']} ({row['start']}-{row['end']} | {row['strand']})",
                    expanded=True,
                ):
                    col_img, col_info = st.columns([1, 1])

                    with col_img:
                        render_svg_html(svg, max_width=380)

                    with col_info:
                        st.markdown(f"**Length:** {len(seq)} bp")
                        st.markdown(f"**Minimum Free Energy (MFE):** `{mfe:.2f} kcal/mol`")
                        st.markdown("**Dot-Bracket Structure:**")
                        st.code(db if db else "N/A", language="text")
                        st.caption(f"Log: {log_msg}")

                        if svg:
                            st.download_button(
                                label="📥 Download SVG",
                                data=svg,
                                file_name=f"tRNA_{row['start']}_{row['end']}.svg",
                                mime="image/svg+xml",
                                key=f"dl_{idx}", on_click="ignore"
                            )


if __name__ == "__main__":
    main()
