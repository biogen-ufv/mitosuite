import base64
import glob
import io
import os
import re
import shutil
import tempfile

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from Bio import SeqIO
from Bio.Seq import Seq

from common import bg, workspace
from common.rna_analysis import (
    build_rrna_supplement_pages,
    build_supplement_html,
    detect_rna_tools,
    export_svgs_zip,
    find_ncrna_cm_dir,
    fold_rna_structure,
    prepare_svg_for_display,
    render_supplement_pdf,
    run_locarna_analysis,
    run_tool,
    svg_for_download,
)

# ==============================================================================
# 1. HELPER FUNCTIONS & PARAMETERS
# ==============================================================================
RRNA_PATTERNS = {
    "12S rRNA": r"(?i)\b(12s|rrns|small\s+subunit\s+ribosomal\s+rna|ssu\s+rrna|small\s+subunit)\b",
    "16S rRNA": r"(?i)\b(16s|rrnl|large\s+subunit\s+ribosomal\s+rna|lsu\s+rrna|large\s+subunit)\b",
}

EXPECTED_LENGTHS = {
    "12S rRNA": (750, 1100),
    "16S rRNA": (1200, 1700),
}


def calculate_gc_content(sequence: str) -> float:
    """Calculate the GC percentage of a DNA/RNA sequence."""
    if not sequence:
        return 0.0
    seq_upper = sequence.upper()
    g_count = seq_upper.count("G")
    c_count = seq_upper.count("C")
    return round(((g_count + c_count) / len(seq_upper)) * 100, 2)


def standardize_mtdna_rrna_name(raw_annotation: str) -> str:
    """Standardize annotation labels to 12S rRNA or 16S rRNA."""
    text = str(raw_annotation).strip() if raw_annotation else ""
    for standard_name, pattern in RRNA_PATTERNS.items():
        if re.search(pattern, text):
            return standard_name
    return "Non-Target / Other rRNA"


# ==============================================================================
# 2. SVG RENDERER FOR STREAMLIT
# ==============================================================================
def render_svg_in_streamlit(svg_string: str, height: int = 600):
    """Show an SVG in Streamlit as Base64, avoiding HTML/XML parsing issues."""
    if not svg_string:
        st.warning("⚠️ No SVG diagram available for this sequence.")
        return

    clean_svg = prepare_svg_for_display(svg_string)
    b64_svg = base64.b64encode(clean_svg.encode("utf-8")).decode("utf-8")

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
    text_stream = io.StringIO(file_bytes.decode("utf-8", errors="ignore"))

    for record in SeqIO.parse(text_stream, "genbank"):
        organism = record.annotations.get("organism", "")
        if not organism or organism.strip() in [".", ""]:
            raw_acc = record.id if record.id and record.id != "unknown" else os.path.splitext(filename)[0]
            organism = raw_acc.replace("_", " ").strip()

        for feature in record.features:
            if "rrna" in feature.type.lower():
                raw_parts = []
                for key in ["product", "gene", "label", "note"]:
                    if key in feature.qualifiers:
                        raw_parts.extend(feature.qualifiers[key])

                raw_text = " | ".join(raw_parts) if raw_parts else "rRNA"
                std_name = standardize_mtdna_rrna_name(raw_text)

                if std_name in ["12S rRNA", "16S rRNA"]:
                    seq = str(feature.extract(record.seq))
                    strand = "+" if feature.location.strand == 1 else "-"
                    seq_len = len(seq)
                    gc_val = calculate_gc_content(seq)

                    rrna_records.append({
                        "organism": organism,
                        "record_id": record.id,
                        "standard_name": std_name,
                        "length": seq_len,
                        "gc_percent": gc_val,
                        "raw_annotation": raw_text,
                        "start": int(feature.location.start) + 1,
                        "end": int(feature.location.end),
                        "strand": strand,
                        "sequence": seq,
                    })
    return rrna_records


def parse_gff_mtdna_rrnas(gff_bytes: bytes, fasta_bytes: bytes = None, filename: str = "") -> list[dict]:
    gff_text = gff_bytes.decode("utf-8", errors="ignore")
    fasta_dict = {}

    if fasta_bytes:
        for rec in SeqIO.parse(io.StringIO(fasta_bytes.decode("utf-8", errors="ignore")), "fasta"):
            fasta_dict[rec.id] = rec.seq

    if "##FASTA" in gff_text:
        gff_part, fasta_part = gff_text.split("##FASTA", 1)
        gff_lines = gff_part.splitlines()
        for rec in SeqIO.parse(io.StringIO(fasta_part), "fasta"):
            fasta_dict[rec.id] = rec.seq
    else:
        gff_lines = gff_text.splitlines()

    rrna_records = []
    for line in gff_lines:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 9:
            continue

        seqid, _, ftype, start, end, _, strand, _, attributes = parts

        if "rrna" in ftype.lower():
            std_name = standardize_mtdna_rrna_name(attributes)
            if std_name in ["12S rRNA", "16S rRNA"]:
                organism = (
                    seqid.replace("_", " ").strip()
                    if seqid
                    else os.path.splitext(filename)[0].replace("_", " ").strip()
                )
                start_idx, end_idx = int(start) - 1, int(end)
                seq_str = ""
                if seqid in fasta_dict:
                    seq_str = str(fasta_dict[seqid][start_idx:end_idx])
                    if strand == "-":
                        seq_str = str(Seq(seq_str).reverse_complement())

                seq_len = len(seq_str) if seq_str else (end_idx - start_idx)
                gc_val = calculate_gc_content(seq_str) if seq_str else 0.0

                rrna_records.append({
                    "organism": organism,
                    "record_id": seqid,
                    "standard_name": std_name,
                    "length": seq_len,
                    "gc_percent": gc_val,
                    "raw_annotation": attributes,
                    "start": start_idx + 1,
                    "end": end_idx,
                    "strand": strand,
                    "sequence": seq_str,
                })
    return rrna_records


# ==============================================================================
# 4. VIENNARNA / CM-GUIDED EXECUTION & EVALUATION
# ==============================================================================
# Of 500 animal rRNAs of RefSeq (250 12S, 250 16S), about 95% cover at least this share of the model;
# shuffled and reverse-complemented rRNAs do not match it at all
COMPLETE_COVERAGE = 0.80


def rrna_model_hits(seq: str, gene: str) -> tuple[list[tuple], int] | None:
    """Matches of `seq` to the mitochondrial rRNA model (Infernal): [(model from, model to, from, to, bits)] and the
    model length. None when cmsearch or the models are not installed, or the search fails."""
    exe, cm_dir = shutil.which("cmsearch"), find_ncrna_cm_dir()
    cm = cm_dir / f"{gene}.cm" if cm_dir else None
    if not exe or cm is None or not cm.is_file():
        return None
    with open(cm) as fh:
        length = next((int(x.split()[1]) for x in fh if x.startswith("CLEN")), 0)
    with tempfile.TemporaryDirectory() as tmp:
        fa, tbl = os.path.join(tmp, "q.fa"), os.path.join(tmp, "q.tbl")
        with open(fa, "w") as fh:
            fh.write(f">q\n{seq.upper().replace('-', '')}\n")
        for mode in (["--hmmonly"], []):         # sequence profile; then the structure too, for divergent rRNAs
            try:
                res = run_tool([exe, "--cpu", "2", *mode, "--toponly", "--noali", "-E", "1e-3", "--tblout", tbl,
                                str(cm), fa], cwd=tmp, timeout=300)
            except Exception:
                return None
            if res.returncode != 0:
                return None
            with open(tbl) as fh:
                rows = [x.split() for x in fh if x.strip() and not x.startswith("#")]
            if rows:
                break
    return sorted((int(r[5]), int(r[6]), int(r[7]), int(r[8]), float(r[14])) for r in rows), length


def evaluate_mtdna_rrna(seq: str, mfe: float | None, std_name: str) -> dict:
    """Completeness of an rRNA: the share of the mitochondrial 12S/16S model it covers (score, 0-100).
    Length and folding energy do not enter it: any random sequence of the right length folds as stably."""
    length = len(seq)
    density = round(mfe / length, 3) if length and mfe is not None else None
    found = rrna_model_hits(seq, "rrnS" if "12S" in std_name else "rrnL") if length else ([], 1)
    if found is None:
        return {"score": None, "status": "⚪ Not evaluated", "mfe_density": density,
                "flags": "Infernal or its rRNA models are not available on this server"}
    hits, model = found
    covered = set()
    for lo, hi, *_ in hits:
        covered.update(range(lo, hi + 1))
    coverage = len(covered) / model
    flags = []
    exp = EXPECTED_LENGTHS.get(std_name)
    if exp and not exp[0] <= length <= exp[1]:
        flags.append(f"Length {length} nt, outside the usual {exp[0]}-{exp[1]} nt")
    if not hits:
        status = "🔴 Not recognized as this rRNA"
        flags.append("No match to the mitochondrial model: wrong gene or strand, or a very divergent rRNA "
                     "(some nematodes, for example)")
    else:
        status = ("🟢 Complete" if coverage >= COMPLETE_COVERAGE and len(hits) == 1
                  else "🟡 Partial, interrupted or divergent")
        if len(hits) > 1:
            flags.append(f"Matches the model in {len(hits)} separate pieces: insertion, deletion or rearrangement")
        for n, what in ((hits[0][0] - 1, "first"), (model - max(h[1] for h in hits), "last")):
            if n > 0.1 * model:
                flags.append(f"The {what} {n} positions of the model are missing")
        for n, what in ((min(h[2] for h in hits) - 1, "5'"), (length - max(h[3] for h in hits), "3'")):
            if n > 100:
                flags.append(f"{n} nt beyond the model at the {what} end: check the gene boundary")
    return {
        "score": round(100 * coverage),
        "status": status,
        "mfe_density": density,
        "flags": "; ".join(flags) if flags else "No issues detected",
    }


def generate_svg_with_rnaplot(rnaplot_bin: str, seq_id: str, seq: str, dot_bracket: str, tmpdir: str) -> str | None:
    """Run RNAplot (trying command variants) and read the SVG it writes."""
    if not rnaplot_bin or not dot_bracket:
        return None

    plot_input = f">{seq_id}\n{seq}\n{dot_bracket}\n"
    commands = [
        [rnaplot_bin, "--output-format=svg"],
        [rnaplot_bin, "-o", "svg"],
    ]

    for cmd in commands:
        try:
            for old_svg in glob.glob(os.path.join(tmpdir, "*.svg")):
                try:
                    os.remove(old_svg)
                except Exception:
                    pass

            res = run_tool(cmd, cwd=tmpdir, input=plot_input, timeout=60)

            if res.returncode == 0:
                svg_files = glob.glob(os.path.join(tmpdir, "*.svg"))
                if svg_files:
                    with open(svg_files[0], "r", encoding="utf-8") as sf:
                        return sf.read()
        except Exception:
            continue

    return None


def run_vienna_rrna_fold(
    rrna_subset: list[dict],
    method: str = "mfe",
    progress=None,
) -> tuple[list[dict] | None, str | None]:
    """Fold a list of mitochondrial rRNA records (ViennaRNA MFE or CM-guided + RNAfold)."""
    step = progress or (lambda _f, _t: None)
    if method == "cm":
        cm_dir = find_ncrna_cm_dir()
        results = []
        total = max(1, len(rrna_subset))
        for idx, r in enumerate(rrna_subset):
            step(idx / total, f"Folding {r.get('organism', '')} {r.get('standard_name', '')} ({idx + 1}/{total})")
            res = fold_rna_structure(
                r["sequence"],
                gene_name=r.get("standard_name", "rRNA"),
                rna_type="rRNA",
                method="cm",
                cm_dir=cm_dir,
            )
            results.append({
                "organism": r.get("organism", "Unknown"),
                "record_id": r.get("record_id", ""),
                "standard_name": r.get("standard_name", "rRNA"),
                "start": r.get("start", ""),
                "end": r.get("end", ""),
                "strand": r.get("strand", "+"),
                "gc_percent": r.get("gc_percent", calculate_gc_content(r["sequence"])),
                "sequence": r["sequence"],
                "structure": res["structure"],
                "mfe": res["mfe"],
                "method": res["method"],
                "svg_content": res["svg"],
            })
        step(1.0, "Done")
        return results, None

    rnafold_bin, rnaplot_bin = shutil.which("RNAfold"), shutil.which("RNAplot")
    if not rnafold_bin:
        return None, "❌ Executable 'RNAfold' not found in system PATH."

    results = []
    total = max(1, len(rrna_subset))
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, r in enumerate(rrna_subset):
            step(idx / total, f"Folding {r.get('organism', '')} {r.get('standard_name', '')} ({idx + 1}/{total})")
            seq = r["sequence"]
            seq_id = f"mtdna_rrna_{idx}"
            fa_input = f">{seq_id}\n{seq}\n"

            dot_bracket, mfe, svg_content = "", 0.0, None

            try:
                fold_res = run_tool([rnafold_bin, "--noPS"], cwd=tmpdir, input=fa_input, timeout=600)
                if fold_res.returncode != 0:
                    raise RuntimeError(fold_res.stderr[-200:])
                for line in fold_res.stdout.splitlines():
                    match = re.search(r"^([\(\)\.]+)\s+\(\s*([-\d\.]+)\)", line.strip())
                    if match:
                        dot_bracket, mfe = match.group(1), float(match.group(2))
                        break
            except Exception:
                pass

            if dot_bracket and rnaplot_bin:
                svg_content = generate_svg_with_rnaplot(rnaplot_bin, seq_id, seq, dot_bracket, tmpdir)

            results.append({
                "organism": r.get("organism", "Unknown"),
                "record_id": r.get("record_id", ""),
                "standard_name": r.get("standard_name", "rRNA"),
                "start": r.get("start", ""),
                "end": r.get("end", ""),
                "strand": r.get("strand", "+"),
                "gc_percent": r.get("gc_percent", calculate_gc_content(seq)),
                "sequence": seq,
                "structure": dot_bracket,
                "mfe": mfe,
                "method": "RNAfold MFE",
                "svg_content": svg_content,
            })
    step(1.0, "Done")
    return results, None


# ==============================================================================
# 5. BACKGROUND JOB ENTRYPOINTS (common.bg)
# ==============================================================================
def fold_job(rrna_subset: list[dict], gene: str, method: str = "mfe", progress=None) -> dict:
    """Background folding (common.bg) for 12S/16S rRNAs."""
    res, err = run_vienna_rrna_fold(rrna_subset, method=method, progress=progress)
    return {"kind": "fold", "res": res, "err": err, "gene": gene, "extracted": rrna_subset}


def locarna_rrna_job(
    gene_groups: dict[str, list[dict]],
    max_diff: int = 60,
    plfold_span: int = 150,
    linkage_method: str = "average",
    show_heatmap: bool = True,
    max_gap_frac: float = 0.5,
    extracted_all: list[dict] | None = None,
    progress=None,
) -> dict:
    """Background worker entrypoint (common.bg) for rRNA LocARNA consensus & dendrogram."""
    step = progress or (lambda _f, _t: None)
    results: dict[str, dict] = {}
    genes = list(gene_groups.keys())
    total = max(1, len(genes))
    for i, g in enumerate(genes):
        base = i / total
        span = 1.0 / total
        res = run_locarna_analysis(
            gene_groups[g],
            label_key="label",
            seq_key="sequence",
            title=f"{g} Consensus",
            max_diff=max_diff,
            plfold_span=plfold_span,
            linkage_method=linkage_method,
            show_heatmap=show_heatmap,
            max_gap_frac=max_gap_frac,
            italic_labels=True,
            timeout=1200,
            progress=lambda f, t, _b=base, _s=span, _g=g: step(_b + f * _s, f"{_g}: {t}"),
        )
        res["gene"] = g
        results[g] = res
    step(1.0, "Done")
    return {"kind": "locarna", "results": results, "extracted": extracted_all or []}


def _apply_fold_job(result: dict) -> None:
    """Load finished background rRNA folding or LocARNA job results into session_state."""
    if not isinstance(result, dict):
        return
    if result.get("kind") == "locarna":
        store = st.session_state.setdefault("rrna_locarna_results", {})
        for g, r in result.get("results", {}).items():
            if r.get("error"):
                st.session_state["rrna_bg_error"] = f"{g}: {r['error']}"
            else:
                store[g] = r
        if result.get("extracted") and not st.session_state.get("extracted_mtdna_rrnas"):
            st.session_state["extracted_mtdna_rrnas"] = result["extracted"]
        return

    if result.get("err"):
        st.session_state["rrna_bg_error"] = result["err"]
        return
    folded = result.get("res") or []
    gene = result.get("gene", "")
    if gene == "Both (12S & 16S rRNA)":
        for gname in ("12S rRNA", "16S rRNA"):
            part = [x for x in folded if x["standard_name"] == gname]
            if part:
                st.session_state.setdefault("folded_mtdna_rrnas", {})[gname] = part
    else:
        st.session_state.setdefault("folded_mtdna_rrnas", {})[gene] = folded
    if not st.session_state.get("extracted_mtdna_rrnas"):
        st.session_state["extracted_mtdna_rrnas"] = result.get("extracted", [])
    st.session_state["rrna_gene_pending"] = gene


# ==============================================================================
# 6. STREAMLIT INTERFACE
# ==============================================================================
def _rrna_species_label(row: dict, multi_acc: set[str]) -> str:
    org = row.get("organism", "Unknown")
    rid = row.get("record_id", "")
    if org in multi_acc and rid and rid not in org:
        return f"{org} ({rid})"
    return org


def render_mtdna_rrna_module():
    st.title("🧬 Mitochondrial rRNA Analysis Pipeline (12S & 16S)")
    st.caption(
        "Extract and fold 12S/16S rRNA secondary structures, run LocARNA structural alignments "
        "with consensus drawings & dendrograms, export publication-ready supplementary PDF plates, "
        "and check rRNA completeness."
    )

    tools = detect_rna_tools()
    cm_dir = find_ncrna_cm_dir()

    c_t1, c_t2, c_t3, c_t4 = st.columns(4)
    c_t1.markdown(f"{'🟢' if tools['RNAfold'] else '🔴'} **ViennaRNA** (`RNAfold`/`RNAplot`)")
    c_t2.markdown(
        f"{'🟢' if (tools['cmalign'] and cm_dir) else '🟡'} **Infernal CMs** "
        f"({'ready' if (tools['cmalign'] and cm_dir) else 'MFE fallback'})"
    )
    c_t3.markdown(
        f"{'🟢' if tools['mlocarna'] else '🟡'} **LocARNA** "
        f"({'`mlocarna`' if tools['mlocarna'] else 'MAFFT fallback'})"
    )
    c_t4.markdown(
        f"{'🟢' if tools['RNAalifold'] else '🟡'} **RNAalifold** "
        f"({'ready' if tools['RNAalifold'] else 'unavailable'})"
    )

    if "extracted_mtdna_rrnas" not in st.session_state:
        st.session_state["extracted_mtdna_rrnas"] = []
    if "folded_mtdna_rrnas" not in st.session_state:
        st.session_state["folded_mtdna_rrnas"] = {}
    if "rrna_locarna_results" not in st.session_state:
        st.session_state["rrna_locarna_results"] = {}

    bg.watch("rrna", _apply_fold_job)
    if st.session_state.get("rrna_bg_error"):
        st.error(st.session_state.pop("rrna_bg_error"))

    tab1, tab_cons, tab_pdf, tab2 = st.tabs([
        "📥 1. Extraction & 2D Secondary Structures",
        "🧩 2. Consensus Structure & LocARNA Dendrogram",
        "📄 3. Publication Supplement (PDF Plate)",
        "📊 4. rRNA Completeness",
    ])

    # ==========================================================================
    # TAB 1: EXTRACTION & INDIVIDUAL 2D SECONDARY STRUCTURES
    # ==========================================================================
    with tab1:
        st.header("Step 1: Upload Mitochondrial Genomes")
        uploaded_files = workspace.uploader(
            "Select GenBank (.gb, .gbk) or GFF (.gff, .gff3) files:",
            type=["gb", "gbk", "gff", "gff3"],
            accept_multiple_files=True,
        )
        companion_fasta = st.file_uploader(
            "Optional: Complementary FASTA file for GFF input:",
            type=["fasta", "fa", "fna"],
        )

        if uploaded_files and st.button("🔍 Extract 12S and 16S mtDNA rRNAs"):
            extracted = []
            for f in uploaded_files:
                f_bytes = f.getvalue()
                if f.name.lower().endswith(("gb", "gbk")):
                    extracted.extend(parse_genbank_mtdna_rrnas(f_bytes, filename=f.name))
                elif f.name.lower().endswith(("gff", "gff3")):
                    fa_bytes = companion_fasta.getvalue() if companion_fasta else None
                    extracted.extend(parse_gff_mtdna_rrnas(f_bytes, fa_bytes, filename=f.name))

            st.session_state["extracted_mtdna_rrnas"] = extracted
            st.session_state["folded_mtdna_rrnas"] = {}
            st.session_state["rrna_locarna_results"] = {}
            st.session_state.pop("rrna_pdf_cache", None)
            st.success(f"Successfully extracted {len(extracted)} mitochondrial rRNA genes (12S/16S).")

        data = st.session_state["extracted_mtdna_rrnas"]
        if data:
            df_display = pd.DataFrame(data)[
                ["organism", "standard_name", "length", "gc_percent", "start", "end", "strand", "raw_annotation"]
            ].rename(columns={
                "organism": "Organism / Accession",
                "standard_name": "Gene",
                "length": "Length (bp)",
                "gc_percent": "GC (%)",
                "start": "Start",
                "end": "End",
                "strand": "Strand",
                "raw_annotation": "Raw Annotation",
            })
            st.dataframe(df_display, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.header("Step 2: Secondary Structure Folding (ViennaRNA / Infernal)")
            if st.session_state.get("rrna_gene_pending"):
                st.session_state["rrna_gene"] = st.session_state.pop("rrna_gene_pending")

            rc1, rc2 = st.columns([2, 1.5])
            target_gene = rc1.radio(
                "Select target gene for structural folding:",
                ["12S rRNA", "16S rRNA", "Both (12S & 16S rRNA)"],
                horizontal=True,
                key="rrna_gene",
            )
            has_cm = bool(tools["cmalign"] and cm_dir)
            fold_method_lbl = rc2.radio(
                "Folding method:",
                ["ViennaRNA MFE (RNAfold)", "Infernal CM-guided + RNAfold"] if has_cm else ["ViennaRNA MFE (RNAfold)"],
                horizontal=True,
                key="rrna_fold_method",
            )
            fold_method = "cm" if "CM-guided" in fold_method_lbl else "mfe"

            if st.session_state.get("bg_loaded_rrna") and st.session_state["folded_mtdna_rrnas"]:
                bg.loaded_caption("rrna")

            if target_gene == "Both (12S & 16S rRNA)":
                subset = [r for r in data if r["standard_name"] in ("12S rRNA", "16S rRNA") and r["sequence"]]
            else:
                subset = [r for r in data if r["standard_name"] == target_gene and r["sequence"]]

            choice = bg.controls(
                "rrna",
                default_background=len(subset) > 10,
                hint="RNAfold + RNAplot take several seconds per rRNA (16S more than 12S).",
            )
            if st.button(f"⚡ Fold Secondary Structures for {target_gene}", disabled=not choice.ok):
                if choice.background:
                    bg.submit(
                        "rrna",
                        "app_rrna:fold_job",
                        dict(rrna_subset=subset, gene=target_gene, method=fold_method),
                        label=f"{target_gene}, {len(subset)} sequences",
                        email=choice.email,
                    )
                with st.spinner(f"Predicting secondary structures for {target_gene}…"):
                    res, err = run_vienna_rrna_fold(subset, method=fold_method)
                    if err:
                        st.error(err)
                    else:
                        if target_gene == "Both (12S & 16S rRNA)":
                            for gname in ("12S rRNA", "16S rRNA"):
                                part = [x for x in res if x["standard_name"] == gname]
                                if part:
                                    st.session_state["folded_mtdna_rrnas"][gname] = part
                        else:
                            st.session_state["folded_mtdna_rrnas"][target_gene] = res
                        st.session_state.pop("rrna_pdf_cache", None)

            genes_to_show = (
                [g for g in ("12S rRNA", "16S rRNA") if g in st.session_state["folded_mtdna_rrnas"]]
                if target_gene == "Both (12S & 16S rRNA)"
                else ([target_gene] if target_gene in st.session_state["folded_mtdna_rrnas"] else [])
            )
            for gname in genes_to_show:
                for idx, r_item in enumerate(st.session_state["folded_mtdna_rrnas"][gname]):
                    st.markdown(f"### *{r_item['organism']}* — {r_item['standard_name']}")
                    st.caption(
                        f"**Coordinates:** {r_item['start']}-{r_item['end']} ({r_item['strand']}) | "
                        f"**Length:** {len(r_item['sequence'])} nt | **MFE:** {r_item['mfe']} kcal/mol | "
                        f"**Method:** {r_item.get('method', 'RNAfold MFE')}"
                    )

                    if r_item.get("svg_content"):
                        render_svg_in_streamlit(r_item["svg_content"])

                        clean_svg = svg_for_download(r_item["svg_content"])
                        file_label = f"{r_item['organism'].replace(' ', '_')}_{r_item['standard_name'].replace(' ', '_')}.svg"
                        st.download_button(
                            label=f"📥 Download SVG Structure ({r_item['organism']} · {r_item['standard_name']})",
                            data=clean_svg,
                            file_name=file_label,
                            mime="image/svg+xml",
                            key=f"dl_{gname}_{idx}_{file_label}",
                            on_click="ignore",
                        )

    # ==========================================================================
    # TAB 2: CONSENSUS STRUCTURE & LOCARNA DENDROGRAM
    # ==========================================================================
    with tab_cons:
        st.header("Consensus Secondary Structure & LocARNA Dendrogram")
        st.caption(
            "Align mitochondrial 12S or 16S rRNA sequences structurally using LocARNA (`mlocarna` with "
            "banded `--max-diff` and local `--plfold-span` folding for long rRNAs), draw the conservation "
            "& covariation annotated consensus 2D structure, and build the LocARNA structural dendrogram."
        )

        data = st.session_state["extracted_mtdna_rrnas"]
        if not data:
            st.info("Extract 12S and 16S rRNAs in **Tab 1** first.")
        else:
            org_rids: dict[str, set[str]] = {}
            for r in data:
                org_rids.setdefault(r["organism"], set()).add(r.get("record_id", ""))
            multi_acc = {o for o, s in org_rids.items() if len(s) > 1}

            avail_12s = [r for r in data if r["standard_name"] == "12S rRNA" and r["sequence"]]
            avail_16s = [r for r in data if r["standard_name"] == "16S rRNA" and r["sequence"]]

            gene_opts = []
            if len(avail_12s) >= 2:
                gene_opts.append("12S rRNA")
            if len(avail_16s) >= 2:
                gene_opts.append("16S rRNA")
            if len(avail_12s) >= 2 and len(avail_16s) >= 2:
                gene_opts.append("Both (12S & 16S rRNA)")

            if not gene_opts:
                st.warning(
                    "Consensus structure and LocARNA dendrogram require at least **2 genomes** with "
                    "the same rRNA gene (12S rRNA or 16S rRNA). Upload multiple genomes in Tab 1."
                )
            else:
                loc_target = st.radio(
                    "Select rRNA gene for LocARNA analysis:",
                    gene_opts,
                    horizontal=True,
                    key="rrna_loc_target",
                )

                lc1, lc2, lc3, lc4 = st.columns(4)
                max_diff = lc1.number_input(
                    "LocARNA --max-diff:",
                    min_value=20, max_value=300, value=60, step=10,
                    key="rrna_loc_maxdiff",
                    help="Banded alignment deviation limit for fast, memory-safe rRNA structural alignment.",
                )
                plfold_span = lc2.number_input(
                    "Base-pair span (--plfold-span):",
                    min_value=50, max_value=400, value=150, step=25,
                    key="rrna_loc_span",
                    help="Maximum base-pair span for local RNAplfold pairing probabilities.",
                )
                linkage_method = lc3.selectbox(
                    "Dendrogram linkage:",
                    ["average", "complete", "single"],
                    format_func=lambda m: {"average": "UPGMA (average)", "complete": "Complete", "single": "Single"}[m],
                    key="rrna_loc_link",
                )
                max_gap_frac = lc4.slider(
                    "Consensus max gap fraction:",
                    min_value=0.1, max_value=0.9, value=0.5, step=0.05,
                    key="rrna_loc_gap",
                )
                show_heatmap = st.checkbox(
                    "Include pairwise structural similarity heatmap next to dendrogram",
                    value=True,
                    key="rrna_loc_hm",
                )

                gene_groups: dict[str, list[dict]] = {}
                if loc_target in ("12S rRNA", "Both (12S & 16S rRNA)") and len(avail_12s) >= 2:
                    gene_groups["12S rRNA"] = [
                        {"label": _rrna_species_label(r, multi_acc), "sequence": r["sequence"]}
                        for r in avail_12s
                    ]
                if loc_target in ("16S rRNA", "Both (12S & 16S rRNA)") and len(avail_16s) >= 2:
                    gene_groups["16S rRNA"] = [
                        {"label": _rrna_species_label(r, multi_acc), "sequence": r["sequence"]}
                        for r in avail_16s
                    ]

                total_seqs = sum(len(v) for v in gene_groups.values())
                bg_loc = bg.controls(
                    "rrna_locarna",
                    default_background=total_seqs > 8,
                    hint="LocARNA on 12S/16S rRNAs may take 30 s – several minutes for many species.",
                )

                if st.button(
                    f"🧬 Run LocARNA Consensus & Dendrogram ({loc_target})",
                    type="primary",
                    disabled=not bg_loc.ok,
                    key="rrna_run_locarna",
                ):
                    if bg_loc.background:
                        bg.submit(
                            "rrna",
                            "app_rrna:locarna_rrna_job",
                            dict(
                                gene_groups=gene_groups,
                                max_diff=int(max_diff),
                                plfold_span=int(plfold_span),
                                linkage_method=linkage_method,
                                show_heatmap=show_heatmap,
                                max_gap_frac=max_gap_frac,
                                extracted_all=data,
                            ),
                            label=f"LocARNA {loc_target} ({total_seqs} seqs)",
                            email=bg_loc.email,
                        )
                    bar = st.progress(0.0, "Running LocARNA…")
                    genes_run = list(gene_groups.keys())
                    for i, g in enumerate(genes_run):
                        res = run_locarna_analysis(
                            gene_groups[g],
                            title=f"{g} Consensus",
                            max_diff=int(max_diff),
                            plfold_span=int(plfold_span),
                            linkage_method=linkage_method,
                            show_heatmap=show_heatmap,
                            max_gap_frac=max_gap_frac,
                            italic_labels=True,
                            timeout=1200,
                            progress=lambda f, t, _i=i, _n=len(genes_run), _g=g: bar.progress(
                                min(1.0, (_i + f) / _n), text=f"{_g}: {t}"
                            ),
                        )
                        if res.get("error"):
                            st.error(f"{g}: {res['error']}")
                        else:
                            res["gene"] = g
                            st.session_state["rrna_locarna_results"][g] = res
                    bar.empty()
                    st.session_state.pop("rrna_pdf_cache", None)

            loc_store: dict[str, dict] = st.session_state.get("rrna_locarna_results", {})
            if loc_store:
                st.markdown("---")
                for gname in [g for g in ("12S rRNA", "16S rRNA") if g in loc_store]:
                    res = loc_store[gname]
                    st.markdown(f"### 🧬 {gname} — Consensus Structure & LocARNA Dendrogram")
                    for w in res.get("warnings", []):
                        st.warning(w)
                    st_d = res.get("consensus", {}).get("stats", {})
                    st.caption(f"Engine: **{res.get('engine', '')}** · Matrix: {res.get('matrix_kind', '')}")

                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Sequences", st_d.get("n_seqs", 0))
                    m2.metric("Consensus Length", f"{st_d.get('consensus_length', 0)} nt")
                    m3.metric("Mean Conservation", f"{st_d.get('mean_conservation_pct', 0):.1f}%")
                    m4.metric(
                        "Covarying Pairs",
                        f"{st_d.get('compensatory_pairs', 0) + st_d.get('consistent_pairs', 0)} / {st_d.get('total_pairs', 0)}",
                    )
                    mfe_v = st_d.get("consensus_mfe")
                    m5.metric("Consensus ΔG", f"{mfe_v:.2f} kcal/mol" if mfe_v is not None else "N/A")

                    stem = gname.replace(" ", "_")
                    st.markdown("#### Consensus 2D Structure")
                    render_svg_in_streamlit(res["consensus_svg"], height=640)
                    st.download_button(
                        f"📥 Download {gname} Consensus SVG",
                        data=svg_for_download(res["consensus_svg"]),
                        file_name=f"{stem}_consensus.svg",
                        mime="image/svg+xml",
                        key=f"dl_rrna_cons_{stem}",
                        on_click="ignore",
                    )

                    st.markdown("#### 🌳 LocARNA Structural Dendrogram")
                    if res.get("dendrogram_png"):
                        st.image(res["dendrogram_png"], use_container_width=True)
                    elif res.get("dendrogram_svg"):
                        render_svg_in_streamlit(res["dendrogram_svg"], height=520)

                    dc1, dc2, dc3, dc4, dc5 = st.columns(5)
                    if res.get("dendrogram_svg"):
                        dc1.download_button(
                            "📥 Dendrogram SVG",
                            data=svg_for_download(res["dendrogram_svg"]),
                            file_name=f"{stem}_locarna_dendrogram.svg",
                            mime="image/svg+xml",
                            key=f"dl_rrna_dsvg_{stem}",
                            on_click="ignore",
                        )
                    if res.get("dendrogram_png"):
                        dc2.download_button(
                            "📥 Dendrogram PNG",
                            data=res["dendrogram_png"],
                            file_name=f"{stem}_locarna_dendrogram.png",
                            mime="image/png",
                            key=f"dl_rrna_dpng_{stem}",
                            on_click="ignore",
                        )
                    if res.get("newick"):
                        dc3.download_button(
                            "📥 Newick (.nwk)",
                            data=res["newick"],
                            file_name=f"{stem}_locarna.nwk",
                            mime="text/plain",
                            key=f"dl_rrna_nwk_{stem}",
                            on_click="ignore",
                        )
                    dc4.download_button(
                        "📥 Clustal (.aln)",
                        data=res.get("clustal_aln", ""),
                        file_name=f"{stem}_locarna.aln",
                        mime="text/plain",
                        key=f"dl_rrna_aln_{stem}",
                        on_click="ignore",
                    )
                    dc5.download_button(
                        "📥 Stockholm (.stk)",
                        data=res.get("stockholm_stk", ""),
                        file_name=f"{stem}_locarna.stk",
                        mime="text/plain",
                        key=f"dl_rrna_stk_{stem}",
                        on_click="ignore",
                    )

                    with st.expander(f"📄 {gname} Pairwise Score Matrix & Consensus Dot-Bracket", expanded=False):
                        mat_df = pd.DataFrame(res["score_matrix"], index=res["labels"], columns=res["labels"])
                        st.dataframe(mat_df, use_container_width=True)
                        st.download_button(
                            "📥 Matrix (.tsv)",
                            data=mat_df.to_csv(sep="\t"),
                            file_name=f"{stem}_locarna_matrix.tsv",
                            mime="text/tab-separated-values",
                            key=f"dl_rrna_mat_{stem}",
                            on_click="ignore",
                        )
                        cons_obj = res["consensus"]
                        st.code(f">{stem}_consensus\n{cons_obj['consensus_seq']}\n{cons_obj['consensus_db']}", language="text")

    # ==========================================================================
    # TAB 3: PUBLICATION SUPPLEMENT (MULTI-PAGE PDF PLATE)
    # ==========================================================================
    with tab_pdf:
        st.header("Publication-Ready Supplementary Plates & Multi-Page PDF")
        st.caption(
            "Organize individual 12S/16S rRNA structures, consensus structures, and LocARNA dendrograms "
            "into journal-ready supplementary pages and download all pages as a single vector PDF."
        )

        folded_dict = st.session_state.get("folded_mtdna_rrnas", {})
        all_folded_rrnas = []
        for gname in ("12S rRNA", "16S rRNA"):
            all_folded_rrnas.extend(folded_dict.get(gname, []))
        loc_store = st.session_state.get("rrna_locarna_results", {})

        if not all_folded_rrnas and not loc_store:
            st.info(
                "Fold individual rRNA structures in **Tab 1** and/or run LocARNA consensus analysis in **Tab 2** "
                "first to generate the supplementary PDF."
            )
        else:
            p1, p2, p3, p4 = st.columns(4)
            layout_label = p1.selectbox(
                "Page organization:",
                [
                    "One page per species (12S & 16S together)",
                    "All structures on one single page",
                    "One structure per page (full-page detail)",
                    "Consensus & LocARNA plates only",
                ],
                index=0 if all_folded_rrnas else 3,
                key="rrna_suppl_layout",
            )
            layout_mode = (
                "per_species"
                if layout_label.startswith("One page")
                else (
                    "single_page"
                    if layout_label.startswith("All structures")
                    else ("one_per_page" if layout_label.startswith("One structure") else "consensus_only")
                )
            )
            paper_size = p2.selectbox("Paper size:", ["A4", "Letter"], key="rrna_suppl_paper")
            orientation = p3.selectbox("Orientation:", ["Portrait", "Landscape"], index=1, key="rrna_suppl_orient")
            fig_prefix = p4.text_input("Figure label prefix:", value="Supplementary Figure S", key="rrna_suppl_prefix")

            o1, o2, o3 = st.columns(3)
            inc_cons = o1.checkbox(
                f"Include consensus structure(s) ({len(loc_store)})",
                value=bool(loc_store),
                disabled=not loc_store,
                key="rrna_suppl_inc_cons",
            )
            inc_dend = o2.checkbox(
                "Include LocARNA dendrogram(s)",
                value=bool(loc_store),
                disabled=not loc_store,
                key="rrna_suppl_inc_dend",
            )
            show_meta = o3.checkbox("Show length, GC%, ΔG & coordinates", value=True, key="rrna_suppl_meta")

            cons_list = [loc_store[g] for g in ("12S rRNA", "16S rRNA") if g in loc_store]
            pages = build_rrna_supplement_pages(
                all_folded_rrnas,
                layout_mode=layout_mode,
                fig_prefix=fig_prefix,
                consensus_results=cons_list,
                include_consensus=inc_cons,
                include_dendrogram=inc_dend,
                show_metadata=show_meta,
            )

            if not pages:
                st.warning("No pages match the selected options.")
            else:
                suppl_html = build_supplement_html(
                    pages,
                    paper_size=paper_size,
                    orientation=orientation.lower(),
                    doc_title="Mitochondrial rRNA Secondary Structures Supplement (12S & 16S)",
                )
                st.info(
                    f"📄 Ready: **{len(pages)} publication page(s)** ({paper_size} {orientation}) — "
                    + ", ".join(p["figure_label"] for p in pages[:8])
                    + (" …" if len(pages) > 8 else "")
                )

                b1, b2, b3 = st.columns(3)
                if b1.button(f"📕 Build Multi-Page PDF ({len(pages)} pages)", type="primary", key="rrna_build_pdf"):
                    with st.spinner(f"Rendering {len(pages)}-page vector PDF…"):
                        pdf_bytes, pdf_engine = render_supplement_pdf(
                            suppl_html, pages=pages, paper_size=paper_size, orientation=orientation.lower()
                        )
                    st.session_state["rrna_pdf_cache"] = {
                        "bytes": pdf_bytes,
                        "engine": pdf_engine,
                        "pages": len(pages),
                    }
                b2.download_button(
                    "🌐 Download Print-Ready HTML",
                    data=suppl_html,
                    file_name="mitosuite_rrna_supplement.html",
                    mime="text/html",
                    key="rrna_dl_suppl_html",
                    on_click="ignore",
                )
                b3.download_button(
                    "📦 Download All SVGs & LocARNA (.zip)",
                    data=export_svgs_zip(all_folded_rrnas, cons_list, cons_list),
                    file_name="mitosuite_rrna_structures_bundle.zip",
                    mime="application/zip",
                    key="rrna_dl_suppl_zip",
                    on_click="ignore",
                )

                pdf_cache = st.session_state.get("rrna_pdf_cache")
                if pdf_cache:
                    if pdf_cache["bytes"]:
                        st.success(f"PDF generated ({pdf_cache['pages']} pages · {pdf_cache['engine']}).")
                        st.download_button(
                            label=f"⬇️ Download Complete Supplement PDF ({pdf_cache['pages']} pages)",
                            data=pdf_cache["bytes"],
                            file_name="mitosuite_rrna_supplement.pdf",
                            mime="application/pdf",
                            key="rrna_dl_suppl_pdf",
                            on_click="ignore",
                        )
                    else:
                        st.warning(pdf_cache["engine"])

                with st.expander("👁️ Preview Publication Supplement Pages", expanded=True):
                    components.html(suppl_html, height=900, scrolling=True)

    # ==========================================================================
    # TAB 4: FUNCTIONAL INTEGRITY & METHODOLOGY
    # ==========================================================================
    with tab2:
        st.header("rRNA Completeness Check")

        st.markdown("""
        Each rRNA is compared with the mitochondrial 12S or 16S model of the MITOS project (Infernal `cmsearch`).
        The **score** is the percentage of the model that the sequence covers.

        * 🟢 **Complete:** one continuous match over at least 80% of the model. About 95% of 500 animal rRNAs from
          RefSeq reach this coverage.
        * 🟡 **Partial, interrupted or divergent:** less than 80%, or a match in separate pieces.
        * 🔴 **Not recognized:** no match. Shuffled and reverse-complemented rRNAs fall here, and so can very
          divergent real ones, such as those of some nematodes.

        Length is shown as a remark. The folding energy (MFE) is only informative: random sequences of the same
        composition fold with a similar energy, so it does not tell a real rRNA from another sequence.

        A complete rRNA is not proof of function. A recent nuclear copy (NUMT) can also be complete; telling them
        apart takes read coverage, the neighbouring genes or a phylogeny.
        """)

        st.markdown("---")
        st.subheader("Run the check")

        data = st.session_state["extracted_mtdna_rrnas"]

        if data and st.button("📊 Check rRNA Completeness"):
            report = []
            for r in data:
                if not r["sequence"]:
                    continue
                folded, _ = run_vienna_rrna_fold([r])
                mfe = folded[0]["mfe"] if folded else None
                eval_res = evaluate_mtdna_rrna(r["sequence"], mfe, r["standard_name"])

                report.append({
                    "Organism / Accession": r["organism"],
                    "Gene": r["standard_name"],
                    "Length (nt)": len(r["sequence"]),
                    "GC (%)": r.get("gc_percent", calculate_gc_content(r["sequence"])),
                    "MFE (kcal/mol)": mfe,
                    "MFE Density (kcal/mol/nt)": eval_res["mfe_density"],
                    "Model Coverage (%)": eval_res["score"],
                    "Status": eval_res["status"],
                    "Remarks": eval_res["flags"],
                })

            st.dataframe(pd.DataFrame(report), use_container_width=True, hide_index=True)


def main():
    render_mtdna_rrna_module()


if __name__ == "__main__":
    main()
