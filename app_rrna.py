import base64
import glob
import io
import os
import re
import shutil
import subprocess
import tempfile
import pandas as pd
import streamlit as st

from common import bg, workspace
import streamlit.components.v1 as components
from Bio import SeqIO
from Bio.Seq import Seq

# ==============================================================================
# 1. HELPER FUNCTIONS & PARAMETERS
# ==============================================================================
RRNA_PATTERNS = {
    '12S rRNA': r'(?i)\b(12s|rrns|small\s+subunit\s+ribosomal\s+rna|ssu\s+rrna|small\s+subunit)\b',
    '16S rRNA': r'(?i)\b(16s|rrnl|large\s+subunit\s+ribosomal\s+rna|lsu\s+rrna|large\s+subunit)\b'
}

EXPECTED_LENGTHS = {
    '12S rRNA': (750, 1100),
    '16S rRNA': (1200, 1700)
}

def calculate_gc_content(sequence: str) -> float:
    """Calculates the GC percentage of a DNA/RNA sequence."""
    if not sequence:
        return 0.0
    seq_upper = sequence.upper()
    g_count = seq_upper.count('G')
    c_count = seq_upper.count('C')
    return round(((g_count + c_count) / len(seq_upper)) * 100, 2)

def standardize_mtdna_rrna_name(raw_annotation: str) -> str:
    """Standardizes annotation labels to 12S rRNA or 16S rRNA."""
    text = str(raw_annotation).strip() if raw_annotation else ""
    for standard_name, pattern in RRNA_PATTERNS.items():
        if re.search(pattern, text):
            return standard_name
    return "Non-Target / Other rRNA"

# ==============================================================================
# 2. SVG PREPARATION & RENDERER
# ==============================================================================
def prepare_svg_for_display(svg_str: str) -> str:
    """Adjusts the <svg> tag so it scales, keeping the RNAplot viewBox."""
    if not svg_str or "<svg" not in svg_str.lower():
        return ""

    # Make sure the XML namespace needed by browsers is present
    if 'xmlns=' not in svg_str.lower():
        svg_str = re.sub(r'<svg', '<svg xmlns="http://www.w3.org/2000/svg"', svg_str, count=1, flags=re.IGNORECASE)

    # Without a viewBox, build one from the fixed width/height
    if not re.search(r'viewBox=["\'][^"\']+["\']', svg_str, re.IGNORECASE):
        w_match = re.search(r'width=["\']([\d\.]+)["\']', svg_str, re.IGNORECASE)
        h_match = re.search(r'height=["\']([\d\.]+)["\']', svg_str, re.IGNORECASE)
        if w_match and h_match:
            w_val, h_val = w_match.group(1), h_match.group(1)
            svg_str = re.sub(r'<svg', f'<svg viewBox="0 0 {w_val} {h_val}"', svg_str, count=1, flags=re.IGNORECASE)

    # Drop the fixed pixel/point size, keeping the aspect ratio
    svg_str = re.sub(r'<svg([^>]*)width=["\'][\d\.]+(?:px|pt)?["\']', r'<svg\1', svg_str, flags=re.IGNORECASE)
    svg_str = re.sub(r'<svg([^>]*)height=["\'][\d\.]+(?:px|pt)?["\']', r'<svg\1', svg_str, flags=re.IGNORECASE)
    svg_str = re.sub(
        r'<svg',
        '<svg width="100%" height="100%" preserveAspectRatio="xMidYMid meet"',
        svg_str,
        count=1,
        flags=re.IGNORECASE
    )

    return svg_str


def svg_for_download(svg_str: str) -> str:
    """SVG file for download: keeps RNAplot's width/height (the screen version sets them to 100%,
    which leaves the file without a size in Inkscape/Illustrator/PowerPoint) and adds a viewBox
    so it also scales."""
    if not svg_str or "<svg" not in svg_str.lower():
        return svg_str
    if 'xmlns=' not in svg_str.lower():
        svg_str = re.sub(r'<svg', '<svg xmlns="http://www.w3.org/2000/svg"', svg_str, count=1, flags=re.IGNORECASE)
    tag = re.search(r'<svg[^>]*>', svg_str, re.IGNORECASE).group(0)
    if not re.search(r'viewBox=', tag, re.IGNORECASE):
        w = re.search(r'\bwidth=["\']([\d.]+)', tag)
        h = re.search(r'\bheight=["\']([\d.]+)', tag)
        if w and h:
            svg_str = svg_str.replace(tag, tag[:-1].rstrip("/") + f' viewBox="0 0 {w.group(1)} {h.group(1)}">', 1) \
                if not tag.endswith("/>") else svg_str
    return svg_str


def render_svg_in_streamlit(svg_string: str, height: int = 600):
    """Shows the SVG in Streamlit as Base64, avoiding HTML/XML parsing problems."""
    if not svg_string:
        st.warning("⚠️ No SVG diagram available for this sequence.")
        return

    clean_svg = prepare_svg_for_display(svg_string)
    b64_svg = base64.b64encode(clean_svg.encode('utf-8')).decode('utf-8')

    html_content = f"""
    <div style="
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
        height: {height - 20}px;
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 10px;
        box-sizing: border-box;
        overflow: hidden;">
        <img src="data:image/svg+xml;base64,{b64_svg}" 
             style="max-width: 100%; max-height: 100%; object-fit: contain;" />
    </div>
    """
    components.html(html_content, height=height, scrolling=False)

# ==============================================================================
# 3. GENBANK & GFF3 PARSERS WITH GC% & LENGTH CALCULATIONS
# ==============================================================================
def parse_genbank_mtdna_rrnas(file_bytes: bytes, filename: str = "") -> list[dict]:
    rrna_records = []
    text_stream = io.StringIO(file_bytes.decode('utf-8', errors='ignore'))

    for record in SeqIO.parse(text_stream, "genbank"):
        organism = record.annotations.get('organism', '')
        if not organism or organism.strip() in ['.', '']:
            raw_acc = record.id if record.id and record.id != 'unknown' else os.path.splitext(filename)[0]
            organism = raw_acc.replace('_', ' ').strip()

        for feature in record.features:
            if 'rrna' in feature.type.lower():
                raw_parts = []
                for key in ['product', 'gene', 'label', 'note']:
                    if key in feature.qualifiers:
                        raw_parts.extend(feature.qualifiers[key])

                raw_text = " | ".join(raw_parts) if raw_parts else "rRNA"
                std_name = standardize_mtdna_rrna_name(raw_text)

                if std_name in ['12S rRNA', '16S rRNA']:
                    seq = str(feature.extract(record.seq))
                    strand = "+" if feature.location.strand == 1 else "-"
                    seq_len = len(seq)
                    gc_val = calculate_gc_content(seq)

                    rrna_records.append({
                        'organism': organism,
                        'record_id': record.id,
                        'standard_name': std_name,
                        'length': seq_len,
                        'gc_percent': gc_val,
                        'raw_annotation': raw_text,
                        'start': int(feature.location.start) + 1,
                        'end': int(feature.location.end),
                        'strand': strand,
                        'sequence': seq
                    })
    return rrna_records

def parse_gff_mtdna_rrnas(gff_bytes: bytes, fasta_bytes: bytes = None, filename: str = "") -> list[dict]:
    gff_text = gff_bytes.decode('utf-8', errors='ignore')
    fasta_dict = {}

    if fasta_bytes:
        for rec in SeqIO.parse(io.StringIO(fasta_bytes.decode('utf-8', errors='ignore')), "fasta"):
            fasta_dict[rec.id] = rec.seq

    rrna_records = []
    for line in gff_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 9:
            continue

        seqid, _, ftype, start, end, _, strand, _, attributes = parts

        if "rrna" in ftype.lower():
            std_name = standardize_mtdna_rrna_name(attributes)
            if std_name in ['12S rRNA', '16S rRNA']:
                organism = seqid.replace('_', ' ').strip() if seqid else os.path.splitext(filename)[0].replace('_', ' ').strip()
                start_idx, end_idx = int(start) - 1, int(end)
                seq_str = ""
                if seqid in fasta_dict:
                    seq_str = str(fasta_dict[seqid][start_idx:end_idx])
                    if strand == "-":
                        seq_str = str(Seq(seq_str).reverse_complement())

                seq_len = len(seq_str) if seq_str else (end_idx - start_idx)
                gc_val = calculate_gc_content(seq_str) if seq_str else 0.0

                rrna_records.append({
                    'organism': organism,
                    'record_id': seqid,
                    'standard_name': std_name,
                    'length': seq_len,
                    'gc_percent': gc_val,
                    'raw_annotation': attributes,
                    'start': start_idx + 1,
                    'end': end_idx,
                    'strand': strand,
                    'sequence': seq_str
                })
    return rrna_records

# ==============================================================================
# 4. VIENNARNA EXECUTION & EVALUATION
# ==============================================================================
def evaluate_mtdna_rrna(seq: str, mfe: float, std_name: str) -> dict:
    length = len(seq)
    flags = []
    score = 0

    exp_range = EXPECTED_LENGTHS.get(std_name, (750, 1700))
    if exp_range[0] <= length <= exp_range[1]:
        score += 50
    else:
        flags.append(f"Length out of mitochondrial range ({length} nt; expected {exp_range[0]}-{exp_range[1]} nt)")
        score += 20

    mfe_density = (mfe / length) if length > 0 else 0.0
    if mfe_density <= -0.22:
        score += 50
    elif -0.22 < mfe_density <= -0.12:
        score += 30
        flags.append(f"Moderate MFE density ({mfe_density:.2f} kcal/mol/nt)")
    else:
        flags.append(f"Structural instability (MFE density {mfe_density:.2f} kcal/mol/nt)")

    if score >= 80:
        status = "🟢 Functional / Intact Genome"
    elif 50 <= score < 80:
        status = "🟡 Fragmented / Borderline"
    else:
        status = "🔴 Potential Pseudogene / NUMT"

    return {
        'score': score,
        'status': status,
        'mfe_density': round(mfe_density, 3),
        'flags': "; ".join(flags) if flags else "No structural issues detected"
    }


def generate_svg_with_rnaplot(rnaplot_bin: str, seq_id: str, seq: str, dot_bracket: str, tmpdir: str) -> str | None:
    """Runs RNAplot (trying several command variants) and reads the SVG it writes."""
    if not rnaplot_bin or not dot_bracket:
        return None

    plot_input = f">{seq_id}\n{seq}\n{dot_bracket}\n"
    commands = [
        [rnaplot_bin, "--output-format=svg"],
        [rnaplot_bin, "-o", "svg"]
    ]

    for cmd in commands:
        try:
            # Remove leftover SVG files from the temporary folder
            for old_svg in glob.glob(os.path.join(tmpdir, "*.svg")):
                try:
                    os.remove(old_svg)
                except Exception:
                    pass

            res = subprocess.run(
                cmd,
                cwd=tmpdir,
                input=plot_input,
                text=True,
                capture_output=True,
                timeout=30
            )

            if res.returncode == 0:
                svg_files = glob.glob(os.path.join(tmpdir, "*.svg"))
                if svg_files:
                    with open(svg_files[0], "r", encoding="utf-8") as sf:
                        content = sf.read()
                    return content
        except Exception:
            continue

    return None


def run_vienna_rrna_fold(rrna_subset: list[dict]) -> tuple[list[dict] | None, str | None]:
    rnafold_bin, rnaplot_bin = shutil.which("RNAfold"), shutil.which("RNAplot")
    if not rnafold_bin:
        return None, "❌ Executable 'RNAfold' not found in system PATH."

    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, r in enumerate(rrna_subset):
            seq = r['sequence']
            seq_id = f"mtdna_rrna_{idx}"
            fa_input = f">{seq_id}\n{seq}\n"

            dot_bracket, mfe, svg_content = "", 0.0, None

            try:
                fold_res = subprocess.run([rnafold_bin, "--noPS"], cwd=tmpdir, input=fa_input, text=True, capture_output=True, check=True)
                for line in fold_res.stdout.splitlines():
                    match = re.search(r'^([\(\)\.]+)\s+\(\s*([-\d\.]+)\)', line.strip())
                    if match:
                        dot_bracket, mfe = match.group(1), float(match.group(2))
                        break
            except Exception:
                pass

            if dot_bracket and rnaplot_bin:
                svg_content = generate_svg_with_rnaplot(rnaplot_bin, seq_id, seq, dot_bracket, tmpdir)

            results.append({
                'organism': r.get('organism', 'Unknown'),
                'standard_name': r.get('standard_name', 'rRNA'),
                'start': r.get('start', ''),
                'end': r.get('end', ''),
                'strand': r.get('strand', '+'),
                'sequence': seq,
                'structure': dot_bracket,
                'mfe': mfe,
                'svg_content': svg_content
            })

    return results, None

# ==============================================================================
# 5. STREAMLIT INTERFACE
# ==============================================================================
def fold_job(rrna_subset: list[dict], gene: str) -> dict:
    """Background folding (common.bg): the structures, and what the page needs to show them in a new session."""
    res, err = run_vienna_rrna_fold(rrna_subset)
    return {"res": res, "err": err, "gene": gene, "extracted": rrna_subset}


def _apply_fold_job(result: dict) -> None:
    """A finished background folding: kept like a fold made on the page (and the rRNAs, in a new session)."""
    if result["err"]:
        st.session_state["rrna_bg_error"] = result["err"]
        return
    st.session_state.setdefault('folded_mtdna_rrnas', {})[result["gene"]] = result["res"]
    if not st.session_state.get('extracted_mtdna_rrnas'):
        st.session_state['extracted_mtdna_rrnas'] = result["extracted"]
    st.session_state["rrna_gene_pending"] = result["gene"]


def render_mtdna_rrna_module():
    st.title("🧬 Mitochondrial rRNA Analysis Pipeline (12S & 16S)")

    if 'extracted_mtdna_rrnas' not in st.session_state:
        st.session_state['extracted_mtdna_rrnas'] = []
    if 'folded_mtdna_rrnas' not in st.session_state:
        st.session_state['folded_mtdna_rrnas'] = {}

    tab1, tab2 = st.tabs([
        "📥 1. Extraction & 2D Secondary Structures",
        "📊 2. Functional Integrity & Calculation Methodology"
    ])

    bg.watch("rrna", _apply_fold_job)

    with tab1:
        st.header("Step 1: Upload Mitochondrial Genomes")
        uploaded_files = workspace.uploader("Select GenBank (.gb, .gbk) or GFF (.gff, .gff3) files:", type=["gb", "gbk", "gff", "gff3"], accept_multiple_files=True)
        companion_fasta = st.file_uploader("Optional: Complementary FASTA file for GFF input:", type=["fasta", "fa", "fna"])

        if uploaded_files and st.button("🔍 Extract 12S and 16S mtDNA rRNAs"):
            extracted = []
            for f in uploaded_files:
                f_bytes = f.getvalue()
                if f.name.lower().endswith(('gb', 'gbk')):
                    extracted.extend(parse_genbank_mtdna_rrnas(f_bytes, filename=f.name))
                elif f.name.lower().endswith(('gff', 'gff3')):
                    fa_bytes = companion_fasta.getvalue() if companion_fasta else None
                    extracted.extend(parse_gff_mtdna_rrnas(f_bytes, fa_bytes, filename=f.name))

            st.session_state['extracted_mtdna_rrnas'] = extracted
            st.success(f"Successfully extracted {len(extracted)} mitochondrial rRNA genes (12S/16S).")

        data = st.session_state['extracted_mtdna_rrnas']
        if data:
            df_display = pd.DataFrame(data)[
                ['organism', 'standard_name', 'length', 'gc_percent', 'start', 'end', 'strand', 'raw_annotation']
            ].rename(columns={
                'organism': 'Organism / Accession',
                'standard_name': 'Gene',
                'length': 'Length (bp)',
                'gc_percent': 'GC (%)',
                'start': 'Start',
                'end': 'End',
                'strand': 'Strand',
                'raw_annotation': 'Raw Annotation'
            })
            st.dataframe(df_display, use_container_width=True)

            st.markdown("---")
            st.header("Step 2: Secondary Structure Folding (ViennaRNA)")
            if st.session_state.get("rrna_gene_pending"):          # a background fold just finished
                st.session_state["rrna_gene"] = st.session_state.pop("rrna_gene_pending")
            if st.session_state.get("rrna_bg_error"):
                st.error(st.session_state.pop("rrna_bg_error"))
            target_gene = st.radio("Select target gene for structural folding:", ["12S rRNA", "16S rRNA"],
                                   horizontal=True, key="rrna_gene")
            if st.session_state.get("bg_loaded_rrna") and target_gene in st.session_state['folded_mtdna_rrnas']:
                bg.loaded_caption("rrna")

            subset = [r for r in data if r['standard_name'] == target_gene and r['sequence']]
            choice = bg.controls("rrna", default_background=len(subset) > 10,
                                 hint="RNAfold + RNAplot take several seconds per rRNA (16S more than 12S).")
            if st.button(f"⚡ Fold Secondary Structures for {target_gene}", disabled=not choice.ok):
                if choice.background:
                    bg.submit("rrna", "app_rrna:fold_job", dict(rrna_subset=subset, gene=target_gene),
                              label=f"{target_gene}, {len(subset)} genomes", email=choice.email)
                with st.spinner(f"Predicting secondary structures for {target_gene}..."):
                    res, err = run_vienna_rrna_fold(subset)
                    if err:
                        st.error(err)
                    else:
                        st.session_state['folded_mtdna_rrnas'][target_gene] = res

            if target_gene in st.session_state['folded_mtdna_rrnas']:
                for r_item in st.session_state['folded_mtdna_rrnas'][target_gene]:
                    st.markdown(f"### *{r_item['organism']}* — {r_item['standard_name']}")
                    st.caption(f"**Coordinates:** {r_item['start']}-{r_item['end']} ({r_item['strand']}) | **Length:** {len(r_item['sequence'])} nt | **MFE:** {r_item['mfe']} kcal/mol")

                    if r_item['svg_content']:
                        render_svg_in_streamlit(r_item['svg_content'])

                        clean_svg = svg_for_download(r_item['svg_content'])
                        file_label = f"{r_item['organism'].replace(' ', '_')}_{r_item['standard_name'].replace(' ', '_')}.svg"
                        st.download_button(
                            label=f"📥 Download SVG Structure ({r_item['organism']})",
                            data=clean_svg,
                            file_name=file_label,
                            mime="image/svg+xml",
                            key=f"dl_{file_label}", on_click="ignore"
                        )

    with tab2:
        st.header("Functional Integrity Analysis & Calculation Methodology")

        st.markdown(r"""
        **1. Minimum Free Energy (MFE) Density ($\text{MFE Density}$)**

        The structural stability of mitochondrial ribosomal RNA is evaluated by normalizing the Minimum Free Energy ($\Delta G$) obtained from ViennaRNA over the total sequence length ($L$):

        $$\text{MFE Density} = \frac{\Delta G}{L} \quad (\text{kcal/mol/nt})$$

        * **High Stability ($\le -0.22 \text{ kcal/mol/nt}$):** Typical for native, fully folded mitochondrial rRNAs.
        * **Moderate Stability ($-0.22 < \text{MFE Density} \le -0.12 \text{ kcal/mol/nt}$):** Borderline structural fold; may indicate partial truncation or pseudogenization.
        * **Unstable ($>-0.12 \text{ kcal/mol/nt}$):** Structural disruption, characteristic of Nuclear Mitochondrial DNA segments (NUMTs).

        ---

        **2. Length Constraints for Mitochondrial rRNAs**

        Mitochondrial rRNA length boundaries are strictly conserved across Metazoa:
        * **12S rRNA ($rrnS$):** $750 - 1100 \text{ nucleotides}$
        * **16S rRNA ($rrnL$):** $1200 - 1700 \text{ nucleotides}$

        ---

        **3. Functional Integrity Scoring (0–100 Scale)**

        The integrity score $S_{\text{total}}$ is calculated as:

        $$S_{\text{total}} = S_{\text{length}} + S_{\text{stability}}$$

        * **Length Score ($S_{\text{length}}$):** $50 \text{ points}$ if $L_{\text{min}} \le L \text{ nt} \le L_{\text{max}}$; $20 \text{ points}$ if out of range.
        * **Thermodynamic Score ($S_{\text{stability}}$):** $50 \text{ points}$ if $\text{MFE Density} \le -0.22$; $30 \text{ points}$ if $-0.22 < \text{MFE Density} \le -0.12$; $0 \text{ points}$ otherwise.
        """)

        st.markdown("---")
        st.subheader("Run Functional Evaluation")

        data = st.session_state['extracted_mtdna_rrnas']

        if data and st.button("📊 Evaluate Functional Integrity"):
            report = []
            for r in data:
                if not r['sequence']:
                    continue
                folded, _ = run_vienna_rrna_fold([r])
                mfe = folded[0]['mfe'] if folded else 0.0
                eval_res = evaluate_mtdna_rrna(r['sequence'], mfe, r['standard_name'])

                report.append({
                    'Organism / Accession': r['organism'],
                    'Gene': r['standard_name'],
                    'Length (nt)': len(r['sequence']),
                    'GC (%)': r.get('gc_percent', calculate_gc_content(r['sequence'])),
                    'MFE (kcal/mol)': mfe,
                    'MFE Density (kcal/mol/nt)': eval_res['mfe_density'],
                    'Integrity Score': eval_res['score'],
                    'Status': eval_res['status'],
                    'Remarks': eval_res['flags']
                })

            st.dataframe(pd.DataFrame(report), use_container_width=True)

def main():
    render_mtdna_rrna_module()

if __name__ == "__main__":
    main()
