"""SMAUG — Simple Mitochondrial ORF Finder (MitoSuite Module).

Discovers hidden/cryptic mitochondrial ORFs and mitochondrial-derived peptides (MDPs),
maps exact host-gene containment/overlap (rRNA, CDS alt-frame, CDS antisense, tRNA, D-loop),
supports multi-GenBank (multi-GBK) and multi-sample comparative ORF analysis with interactive
graphical visualizations, annotates candidates via remote NCBI QBLAST, and renders
publication-grade circular, host-gene, and comparative synteny maps (SVG & high-DPI PNG)
plus self-contained interactive HTML reports.
"""
from __future__ import annotations

import hashlib
import os
import statistics
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from common import bg, plots, workspace
from common import files as common_files
from smaug.annotator import (
    export_fasta,
    export_genbank,
    export_gff3,
    export_json,
    export_tabular,
)
from smaug.comparative import (
    export_comparative_all_orfs_tsv,
    export_comparative_clusters_tsv,
    export_comparative_conserved_fasta,
    export_comparative_json,
    export_comparative_multigbk,
    export_comparative_summary_tsv,
    run_comparative_analysis,
)
from smaug.comparative_viz import (
    render_comparative_html_report,
    render_comparative_overview_svg,
    render_comparative_synteny_svg,
)
from smaug.context import summarize_by_host_gene
from smaug.genetic_codes import list_genetic_codes
from smaug.models import (
    AnalysisConfig,
    AnalysisResult,
    BlastConfig,
    ComparativeAnalysisResult,
    GenomeRecord,
    DEFAULT_PRESET,
    MAX_GENOME_BP,
    PRESETS,
)
from smaug.parsers import fetch_ncbi_genbank, format_genome_header_label, load_genomes_from_text, preferred_genome_stem
from smaug.pipeline import run_analysis
from smaug.report import render_html_report
from smaug.visualizer import (
    CONTEXT_COLORS,
    png_backend_available,
    render_circular_svg,
    render_host_genes_svg,
    svg_to_png_bytes,
    svg_viewer_html,
)

K = "smaug_"
MAX_UPLOAD_BYTES = int(os.environ.get("SMAUG_MAX_UPLOAD_MB", 64)) * 1024 * 1024

_CONTEXT_ORDER = [
    "contained_in_rrna",
    "contained_cds_alt_frame",
    "contained_cds_antisense",
    "contained_in_dloop",
    "contained_in_trna",
    "spanning_genes",
    "partial_overlap",
    "contained_in_other",
    "intergenic",
]

_TIER_STYLE = {
    "core": ("#DB2777", "Core (100% samples)"),
    "shared": ("#4F46E5", "Shared (≥2 samples)"),
    "unique": ("#94A3B8", "Unique (1 sample)"),
}


def _blast_cache_dir() -> str:
    """Return a writable BLAST cache directory compatible with read-only /app mounts."""
    candidates = [
        Path(os.environ.get("SMAUG_DATA_DIR", "/app/data/smaug")) / "blast_cache",
        Path(__file__).resolve().parent / "data" / "smaug" / "blast_cache",
        common_files.WORK_ROOT / "smaug_blast_cache",
    ]
    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return str(path)
        except OSError:
            continue
    return str(common_files.session_dir("smaug") / "blast_cache")


def _gunzip_capped(raw: bytes, limit: int) -> bytes:
    """Decompress gzip data, refusing output beyond `limit` bytes (no decompression bombs)."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    out = d.decompress(raw, limit + 1)
    if len(out) > limit or d.unconsumed_tail:
        raise ValueError(f"Decompressed file exceeds {limit // (1024 * 1024)} MB.")
    return out


def _decode_upload(uploaded) -> str:
    raw = uploaded.getvalue()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{uploaded.name}: file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if raw[:2] == b"\x1f\x8b":
        raw = _gunzip_capped(raw, MAX_UPLOAD_BYTES)
    return raw.decode("utf-8", errors="replace")


def _render_svg_browser_fallback(svg_text: str, filename_stem: str, height_px: int = 860) -> None:
    """Interactive inline SVG viewer with client-side 300-DPI PNG download button."""
    components.html(svg_viewer_html(svg_text, f"{filename_stem}_300dpi.png"), height=height_px, scrolling=True)


def _genome_fingerprint(genome: GenomeRecord) -> str:
    h = hashlib.sha256(genome.sequence.encode("utf-8", errors="replace"))
    h.update(f"|{genome.record_id}|{len(genome.features)}".encode("utf-8", errors="replace"))
    return h.hexdigest()


def _multi_genome_fingerprint(genomes: List[GenomeRecord]) -> str:
    h = hashlib.sha256()
    for g in genomes:
        h.update(_genome_fingerprint(g).encode("ascii"))
        h.update(b";")
    return h.hexdigest()


def _cached(name: str, build):
    """Per-result memo in session_state: figures and exports are built once, not on every rerun."""
    store = st.session_state.setdefault(f"{K}derived", {})
    if name not in store:
        store[name] = build()
    return store[name]


def _render_figure_panel(
    title: str,
    svg_text: str,
    filename_stem: str,
    key_prefix: str,
    png_scale: float = 3.0,
    fallback_height: int = 860,
) -> None:
    """Display crisp figure preview with SVG & high-DPI PNG download buttons."""
    st.subheader(title)
    has_png = png_backend_available() is not None
    png_300 = _cached(f"{key_prefix}_png", lambda: svg_to_png_bytes(svg_text, scale=png_scale)) if has_png else None

    c1, c2, c3, _ = st.columns([1.2, 1.3, 1.4, 3])
    c1.download_button(
        "📐 Download SVG",
        data=svg_text.encode("utf-8"),
        file_name=f"{filename_stem}.svg",
        mime="image/svg+xml",
        key=f"{key_prefix}_dl_svg",
        on_click="ignore",
        use_container_width=True,
    )
    if png_300:
        dpi_lbl = int(round(96 * png_scale))
        c2.download_button(
            f"🖼 Download PNG ({dpi_lbl} DPI)",
            data=png_300,
            file_name=f"{filename_stem}_{dpi_lbl}dpi.png",
            mime="image/png",
            key=f"{key_prefix}_dl_png300",
            on_click="ignore",
            use_container_width=True,
        )
        # Lazy 600 DPI PNG generation on demand
        c3.download_button(
            "🖼 Download PNG (600 DPI)",
            data=lambda s=svg_text: svg_to_png_bytes(s, scale=6.0) or png_300,
            file_name=f"{filename_stem}_600dpi.png",
            mime="image/png",
            key=f"{key_prefix}_dl_png600",
            on_click="ignore",
            use_container_width=True,
        )
        st.image(png_300, use_container_width=True)
    else:
        _render_svg_browser_fallback(svg_text, filename_stem, height_px=fallback_height)


def _load_uploaded_genomes(uploaded_files, gff_file) -> List[GenomeRecord]:
    """Load one or more mitochondrial genomes from uploaded single/multi GenBank or FASTA files."""
    gff_text = _decode_upload(gff_file) if gff_file is not None else None
    records: List[GenomeRecord] = []
    for f in uploaded_files:
        text = _decode_upload(f)
        recs = load_genomes_from_text(text, filename=f.name, gff_text=gff_text)
        records.extend(recs)
    return records


def _clear_single_state() -> None:
    for k in ("result", "circ_svg", "host_svg", "result_fp"):
        st.session_state.pop(f"{K}{k}", None)


def _clear_comp_state() -> None:
    for k in ("comp_result", "comp_ov_svg", "comp_syn_svg", "comp_fp"):
        st.session_state.pop(f"{K}{k}", None)


def _store_result(result: AnalysisResult, circ_svg: str, host_svg: str) -> None:
    _clear_comp_state()
    st.session_state[f"{K}result"] = result
    st.session_state[f"{K}circ_svg"] = circ_svg
    st.session_state[f"{K}host_svg"] = host_svg
    st.session_state[f"{K}result_fp"] = _genome_fingerprint(result.genome)
    st.session_state.pop(f"{K}derived", None)
    st.session_state.pop("bg_loaded_smaug", None)  # common.bg sets it again for a background result


def _store_comparative_result(
    comp: ComparativeAnalysisResult,
    overview_svg: str,
    synteny_svg: str,
    fp: Optional[str] = None,
) -> None:
    _clear_single_state()
    st.session_state[f"{K}comp_result"] = comp
    st.session_state[f"{K}comp_ov_svg"] = overview_svg
    st.session_state[f"{K}comp_syn_svg"] = synteny_svg
    st.session_state[f"{K}comp_fp"] = fp or _multi_genome_fingerprint([comp.samples[s].genome for s in comp.sample_order])
    st.session_state.pop(f"{K}derived", None)
    st.session_state.pop("bg_loaded_smaug", None)


def _apply_bg_result(res: dict) -> None:
    """Load a finished background job (single or comparative) into the page's session state."""
    if not isinstance(res, dict):
        return
    if isinstance(res.get("comparative_result"), ComparativeAnalysisResult):
        _store_comparative_result(
            res["comparative_result"],
            res.get("overview_svg", ""),
            res.get("synteny_svg", ""),
        )
    elif isinstance(res.get("result"), AnalysisResult):
        _store_result(res["result"], res.get("circ_svg", ""), res.get("host_svg", ""))


def main() -> None:
    st.title("🐉 smAUG - mito ORFs finder")
    bg.watch("smaug", _apply_bg_result)
    st.markdown(
        "Discover hidden mitochondrial ORFs and mitochondrial-derived peptides (**MDPs** such as *Humanin*, "
        "*MOTS-c*, and *SHLPs*), identify **exactly which canonical gene contains each hidden ORF**, "
        "upload **multi-GenBank (multi-GBK)** or multiple samples for **comparative ORF conservation & graphical analysis**, "
        "annotate candidates via **remote NCBI BLAST**, and export publication-grade circular, host-gene, and "
        "comparative maps (**SVG** & **PNG 300/600 DPI**)."
    )

    # ------------------------------------------------------------------
    # 1. Input Section (single/multi GenBank, FASTA+GFF3, Workspace, or NCBI)
    # ------------------------------------------------------------------
    st.markdown("### 1. Input Mitochondrial Genome(s)")
    col_up1, col_up2 = st.columns([3, 2])
    with col_up1:
        uploaded_files = workspace.uploader(
            "📂 Upload GenBank / multi-GBK or FASTA file(s) (.gb, .gbk, .gbff, .fa, .fasta)",
            type=["gb", "gbk", "gbff", "genbank", "fa", "fasta", "fna", "fas"],
            accept_multiple_files=True,
            key=f"{K}genome_up",
            annotated_only=False,
        )
    with col_up2:
        gff_file = st.file_uploader(
            "📌 Optional GFF3 annotation (for single FASTA)",
            type=["gff", "gff3"],
            key=f"{K}gff_up",
            help="Attach a GFF3 file if your genome upload is an unannotated FASTA so SMAUG can identify host genes.",
        )

    with st.expander("🌐 Or fetch an annotated mitochondrial genome directly from NCBI (Accession)", expanded=False):
        nc1, nc2 = st.columns([3, 1])
        ncbi_acc = nc1.text_input(
            "NCBI Nucleotide Accession",
            value="",
            placeholder="e.g., NC_012920.1 (Homo sapiens), NC_005089.1 (Mus musculus)",
            key=f"{K}ncbi_acc",
        )
        nc2.write("")
        if nc2.button("⬇ Fetch from NCBI", key=f"{K}ncbi_btn", use_container_width=True):
            if not ncbi_acc.strip():
                st.warning("Enter an NCBI accession ID first (for example, `NC_012920.1`).")
            else:
                with st.spinner(f"Fetching {ncbi_acc.strip()} from NCBI Entrez..."):
                    try:
                        rec, _ = fetch_ncbi_genbank(ncbi_acc.strip())
                        st.session_state[f"{K}ncbi_record"] = rec
                        st.success(
                            f"Loaded **{rec.name}** ({rec.accession}, {rec.length:,} bp, "
                            f"{len(rec.features)} canonical features)."
                        )
                    except Exception as exc:
                        st.error(f"NCBI fetch failed: {exc}")

    # Collect candidate genomes
    candidate_genomes: List[GenomeRecord] = []
    if uploaded_files:
        try:
            candidate_genomes = _load_uploaded_genomes(uploaded_files, gff_file)
        except Exception as exc:
            st.error(f"Could not parse uploaded genome file(s): {exc}")
            return
    elif f"{K}ncbi_record" in st.session_state:
        candidate_genomes = [st.session_state[f"{K}ncbi_record"]]

    if not candidate_genomes:
        if f"{K}comp_result" in st.session_state:
            _render_comparative_results()
            return
        if f"{K}result" in st.session_state:
            # e.g. a background job opened from 📋 My Jobs: its genome travels with the result
            _render_results()
            return
        st.info(
            "Upload a **single or multi-record GenBank** (`.gb`/`.gbk`/`.gbff`), multiple GenBank/FASTA files, "
            "or select genomes from the **MitoSuite Workspace** in the sidebar to run single-genome or "
            "**multi-sample comparative SMAUG analysis**."
        )
        return

    # ------------------------------------------------------------------
    # Mode selection: Single Genome vs Multi-Sample Comparative (when >=2 loaded)
    # ------------------------------------------------------------------
    is_comparative = False
    selected_genome: Optional[GenomeRecord] = None
    selected_genomes: List[GenomeRecord] = []

    if len(candidate_genomes) == 1:
        selected_genome = candidate_genomes[0]
        st.caption(
            f"Loaded genome: **{format_genome_header_label(selected_genome)}** · "
            f"{selected_genome.length:,} bp · GC {selected_genome.gc_content:.1f}% · "
            f"{len(selected_genome.features)} canonical features ({selected_genome.source_format})"
        )
    else:
        st.success(
            f"Loaded **{len(candidate_genomes)} mitochondrial genomes** — choose **Multi-Sample Comparative Analysis** "
            f"to search and compare hidden ORFs across all samples, or **Single Genome** to inspect one record."
        )
        analysis_mode = st.radio(
            "Analysis Mode",
            options=["🔬 Multi-Sample Comparative Analysis", "🧬 Single Genome Analysis"],
            index=0,
            horizontal=True,
            key=f"{K}analysis_mode",
        )
        is_comparative = analysis_mode.startswith("🔬")

        if is_comparative:
            all_indices = list(range(len(candidate_genomes)))
            chosen_indices = st.multiselect(
                f"Samples to include in comparative ORF analysis ({len(candidate_genomes)} loaded)",
                options=all_indices,
                default=all_indices,
                format_func=lambda i: (
                    f"{format_genome_header_label(candidate_genomes[i])} · "
                    f"{candidate_genomes[i].length:,} bp · {len(candidate_genomes[i].features)} features"
                ),
                key=f"{K}comp_samples_sel",
            )
            selected_genomes = [candidate_genomes[i] for i in chosen_indices]
            with st.expander(f"📋 Loaded Samples Summary ({len(selected_genomes)} selected)", expanded=False):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Accession / ID": g.accession or g.record_id,
                                "Organism / Name": g.organism or g.name,
                                "Length (bp)": g.length,
                                "GC %": g.gc_content,
                                "Canonical Features": len(g.features),
                                "Detected Code": g.genetic_code,
                                "Format": g.source_format,
                            }
                            for g in selected_genomes
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            if len(selected_genomes) < 2:
                st.warning("Select at least **2 genomes** to run multi-sample comparative analysis (or switch to Single Genome mode).")
                return
        else:
            idx = st.selectbox(
                f"Select genome to analyze ({len(candidate_genomes)} loaded)",
                options=list(range(len(candidate_genomes))),
                format_func=lambda i: (
                    f"{format_genome_header_label(candidate_genomes[i])} · "
                    f"{candidate_genomes[i].length:,} bp · "
                    f"{len(candidate_genomes[i].features)} features"
                ),
                key=f"{K}genome_select",
            )
            selected_genome = candidate_genomes[idx]

    # Validate genome size limits & clear stale session results on input change
    if is_comparative:
        oversized = [g for g in selected_genomes if g.length > MAX_GENOME_BP]
        if oversized:
            g0 = oversized[0]
            st.error(
                f"{g0.record_id}: {g0.length:,} bp exceeds the smAUG limit of "
                f"{MAX_GENOME_BP:,} bp. smAUG is designed for mitochondrial genomes."
            )
            return
        comp_fp = _multi_genome_fingerprint(selected_genomes)
        if st.session_state.get(f"{K}comp_fp") not in (None, comp_fp):
            _clear_comp_state()
            st.session_state.pop(f"{K}derived", None)
        ref_genome = selected_genomes[0]
    else:
        assert selected_genome is not None
        if selected_genome.length > MAX_GENOME_BP:
            st.error(
                f"{selected_genome.record_id}: {selected_genome.length:,} bp exceeds the smAUG limit of "
                f"{MAX_GENOME_BP:,} bp. smAUG is designed for mitochondrial genomes."
            )
            return
        genome_fp = _genome_fingerprint(selected_genome)
        if st.session_state.get(f"{K}result_fp") not in (None, genome_fp):
            _clear_single_state()
            st.session_state.pop(f"{K}derived", None)
        ref_genome = selected_genome

    # ------------------------------------------------------------------
    # 2. Detection, Comparative & BLAST Parameters
    # ------------------------------------------------------------------
    st.markdown(
        "### 2. Hidden ORF Detection & Comparative Settings"
        if is_comparative
        else "### 2. Hidden ORF Detection & Remote BLAST Settings"
    )
    p1, p2, p3, p4 = st.columns([2, 2.5, 1, 1])

    preset_key = p1.selectbox(
        "Detection Preset",
        options=[DEFAULT_PRESET] + [k for k in PRESETS if k != DEFAULT_PRESET] + ["custom"],
        format_func=lambda k: PRESETS[k]["label"] if k in PRESETS else "Custom parameters",
        index=0,
        key=f"{K}preset",
    )

    codes = list_genetic_codes()
    code_ids = [tid for tid, _, _, _ in codes]
    code_labels = {tid: f"Table {tid} — {name}" for tid, name, _, _ in codes}
    default_code = ref_genome.genetic_code if ref_genome.genetic_code in code_ids else 2
    genetic_code = p2.selectbox(
        "Default Genetic Code" if is_comparative else "Mitochondrial Genetic Code",
        options=code_ids,
        format_func=lambda tid: code_labels[tid],
        index=code_ids.index(default_code),
        key=f"{K}gcode",
    )

    base_cfg = AnalysisConfig.from_preset(
        DEFAULT_PRESET if preset_key == "custom" else preset_key,
        genetic_code=genetic_code,
    )
    min_aa = int(p3.number_input("Min aa", min_value=5, max_value=500, value=base_cfg.min_aa, key=f"{K}min_aa_{preset_key}"))
    max_aa = int(p4.number_input("Max aa", min_value=15, max_value=3000, value=base_cfg.max_aa, key=f"{K}max_aa_{preset_key}"))

    if preset_key in PRESETS:
        st.caption(PRESETS[preset_key]["description"])
    if preset_key != DEFAULT_PRESET:
        st.warning(
            f"The default preset, {PRESETS[DEFAULT_PRESET]['label']}, is the one that recovers the "
            "curated peptides (Humanin, MOTS-c, SHLPs, SHMOOSE). The settings chosen here may miss them."
        )

    identity_threshold = 70.0
    use_record_gcode = True
    if is_comparative:
        cc1, cc2 = st.columns([2.2, 2.8])
        identity_threshold = float(
            cc1.slider(
                "Conserved ORF clustering identity threshold (%)",
                min_value=50,
                max_value=100,
                value=70,
                step=5,
                key=f"{K}comp_ident",
                help=(
                    "Minimum amino-acid sequence identity (%) to cluster syntenic hidden ORFs across samples "
                    "into Core (100% of samples), Shared (≥2 samples), or Unique clusters."
                ),
            )
        )
        cc2.write("")
        use_record_gcode = cc2.checkbox(
            "Use each genome's annotated GenBank genetic code when present",
            value=True,
            key=f"{K}comp_per_gcode",
            help="When checked, each GenBank record uses its own /transl_table qualifier (falling back to the default table above).",
        )

    with st.expander("⚙️ Advanced ORF & Topology Options", expanded=False):
        a1, a2, a3, a4 = st.columns(4)
        alt_starts = a1.checkbox(
            "Alternative mtDNA start codons",
            value=base_cfg.use_alternative_starts,
            key=f"{K}alt_starts_{preset_key}",
            help="Include ATA, ATT, ATC, GTG according to the selected genetic code table.",
        )
        excl_suborfs = a2.checkbox(
            "Exclude in-frame CDS sub-ORFs",
            value=base_cfg.exclude_inframe_cds_suborfs,
            key=f"{K}excl_sub_{preset_key}",
            help="Exclude internal in-frame truncations of already annotated canonical CDS.",
        )
        allow_nested = a3.checkbox(
            "Allow nested ORFs (multi-start)",
            value=base_cfg.allow_nested_orfs,
            key=f"{K}nested_{preset_key}",
        )
        is_circular = a4.checkbox(
            "Circular topology",
            value=(ref_genome.topology != "linear"),
            key=f"{K}circular",
        )

    with st.expander("🌐 Remote NCBI BLAST Annotation (HTTP QBLAST — no local DB required)", expanded=False):
        if is_comparative:
            st.caption(
                "In comparative mode, remote NCBI QBLAST runs once on the top prioritized conserved ORF cluster "
                "representatives across the cohort (and propagates hits to all members of each cluster), keeping "
                "NCBI usage polite and fast."
            )
        enable_blast = st.checkbox(
            "Run remote NCBI BLAST on top prioritized conserved clusters" if is_comparative
            else "Run remote NCBI BLAST on top prioritized hidden ORFs",
            value=False,
            key=f"{K}blast_on",
            help="Queries NCBI QBLAST servers directly via HTTP with short-peptide tuning (WORD_SIZE=2, PAM30, GAPCOSTS 9 1) and local disk caching.",
        )
        b1, b2, b3, b4 = st.columns(4)
        blast_program = b1.selectbox("Program", ["blastp", "blastx"], index=0, key=f"{K}blast_prog", disabled=not enable_blast)
        blast_db = b2.selectbox("NCBI Database", ["swissprot", "refseq_protein", "nr"], index=0, key=f"{K}blast_db", disabled=not enable_blast)
        blast_evalue = float(
            b3.number_input("Max E-value", min_value=1e-10, max_value=100.0, value=10.0, format="%.2g", key=f"{K}blast_eval", disabled=not enable_blast)
        )
        blast_max_q = int(
            b4.slider("Max prioritized ORFs", min_value=1, max_value=40, value=12, key=f"{K}blast_maxq", disabled=not enable_blast)
        )
        blast_entrez = st.text_input(
            "Optional Entrez taxonomic filter",
            value="",
            placeholder="e.g., txid7742[ORGN] (Vertebrata) or txid40674[ORGN] (Mammalia)",
            key=f"{K}blast_entrez",
            disabled=not enable_blast,
        )

    choice = None
    if enable_blast or (is_comparative and len(selected_genomes) >= 20):
        choice = bg.controls(
            "smaug",
            default_background=enable_blast,
            hint="Remote BLAST or large multi-GBK cohorts can run in the background on the server, "
                 "appear in 📋 My Jobs, and e-mail you when finished.",
        )

    btn_label = (
        f"🚀 Run SMAUG Comparative Analysis ({len(selected_genomes)} samples)"
        if is_comparative
        else "🚀 Run SMAUG Analysis"
    )
    run_btn = st.button(
        btn_label, type="primary", key=f"{K}run_btn", use_container_width=True,
        disabled=choice is not None and not choice.ok,
    )

    # ------------------------------------------------------------------
    # 3. Execute Pipeline (Single or Multi-Sample Comparative)
    # ------------------------------------------------------------------
    if run_btn and min_aa > max_aa:
        st.error(f"Min aa ({min_aa}) must not exceed Max aa ({max_aa}).")
        run_btn = False
    if run_btn and enable_blast and not (choice and choice.background):
        st.info(
            "Remote BLAST follows NCBI's usage rules (one request every 10 s, each job polled once a minute): "
            "expect a few minutes per batch of 10 ORFs. Results are cached for later runs."
        )

    if run_btn:
        blast_cfg = BlastConfig(
            enabled=enable_blast,
            program=blast_program,
            database=blast_db,
            evalue=blast_evalue,
            max_queries=blast_max_q,
            entrez_query=blast_entrez.strip(),
            cache_dir=_blast_cache_dir(),
        )
        cfg = AnalysisConfig(
            preset=preset_key,
            genetic_code=genetic_code,
            min_aa=min_aa,
            max_aa=max_aa,
            use_alternative_starts=alt_starts,
            exclude_inframe_cds_suborfs=excl_suborfs,
            allow_nested_orfs=allow_nested,
            circular=is_circular,
            blast=blast_cfg,
        )

        if is_comparative:
            if choice is not None and choice.background:
                bg.submit(
                    "smaug",
                    "smaug.pipeline:run_comparative_job",
                    dict(
                        genomes=selected_genomes,
                        config=cfg,
                        identity_threshold=identity_threshold,
                        use_record_genetic_code=use_record_gcode,
                    ),
                    label=f"Comparative · {len(selected_genomes)} samples · {preset_key}",
                    email=choice.email,
                )
                return

            prog_bar = st.progress(0.0, text=f"Initializing comparative ORF scan across {len(selected_genomes)} samples...")

            def _on_comp_progress(done: int, total: int, msg: str) -> None:
                if total > 0:
                    scale = 0.5 if enable_blast else 1.0
                    prog_bar.progress(min(1.0, (done / total) * scale), text=msg)

            def _on_comp_blast_progress(done: int, total: int, msg: str) -> None:
                if total > 0:
                    prog_bar.progress(min(0.98, 0.5 + 0.48 * (done / total)), text=f"Cohort NCBI BLAST ({done}/{total}): {msg}")

            try:
                with st.spinner(f"Scanning {len(selected_genomes)} mitogenomes, clustering conserved ORFs, and building graphics..."):
                    comp = run_comparative_analysis(
                        selected_genomes,
                        cfg,
                        identity_threshold=identity_threshold,
                        use_record_genetic_code=use_record_gcode,
                        on_progress=_on_comp_progress,
                        on_blast_progress=_on_comp_blast_progress if enable_blast else None,
                    )
                    ov_svg = render_comparative_overview_svg(comp)
                    syn_svg = render_comparative_synteny_svg(comp)
                prog_bar.progress(1.0, text="SMAUG comparative analysis complete!")
                _store_comparative_result(comp, ov_svg, syn_svg, fp=comp_fp)
            except Exception as exc:
                st.error(f"SMAUG comparative analysis failed: {exc}")
                return
        else:
            assert selected_genome is not None
            if choice is not None and choice.background:
                bg.submit(
                    "smaug",
                    "smaug.pipeline:run_job",
                    dict(genome=selected_genome, config=cfg),
                    label=f"{selected_genome.accession or selected_genome.record_id} · {blast_db} {blast_program}",
                    email=choice.email,
                )
                return  # bg.submit reruns the page; never run the same analysis here as well

            prog_bar = (
                st.progress(0.0, text="Scanning hidden ORFs and preparing NCBI BLAST queries...")
                if enable_blast
                else None
            )

            def _on_blast_progress(done: int, total: int, msg: str) -> None:
                if prog_bar is not None and total > 0:
                    prog_bar.progress(min(1.0, done / total), text=f"NCBI BLAST ({done}/{total}): {msg}")

            try:
                with st.spinner("Scanning 6 reading frames, mapping host genes, and generating maps..."):
                    result = run_analysis(
                        selected_genome,
                        cfg,
                        on_blast_progress=_on_blast_progress if enable_blast else None,
                    )
                    circ_svg = render_circular_svg(result)
                    host_svg = render_host_genes_svg(result)
                if prog_bar is not None:
                    prog_bar.progress(1.0, text="SMAUG analysis complete!")

                _store_result(result, circ_svg, host_svg)
            except Exception as exc:
                st.error(f"SMAUG analysis failed: {exc}")
                return

    if is_comparative:
        _render_comparative_results()
    else:
        _render_results()


# ==============================================================================
# COMPARATIVE PLOTLY FIGURE BUILDERS
# ==============================================================================

def _blast_cell(orf) -> str:
    """BLAST hit of an ORF, saying when the values come from its cluster representative."""
    bh = orf.top_blast_hit
    if not bh:
        return f"{orf.blast_status} (inferred)" if orf.blast_inferred_from else orf.blast_status
    tail = " ↳ inferred" if orf.blast_inferred_from else ""
    return f"{bh.accession} ({bh.identity_pct:.0f}%, E={bh.evalue:.1e}){tail}"


def _plotly_tick_axis(comp: ComparativeAnalysisResult, sample_ids: List[str], *, reverse: bool = False) -> dict:
    """Render species display labels in italics on Plotly axes without altering underlying sample strings."""
    vals = [comp.sample_labels[sid] for sid in sample_ids]
    texts = [
        f"<i>{comp.sample_labels[sid]}</i>" if comp.samples[sid].genome.organism else comp.sample_labels[sid]
        for sid in sample_ids
    ]
    cfg = dict(tickmode="array", tickvals=vals, ticktext=texts, automargin=True)
    if reverse:
        cfg["autorange"] = "reversed"
    return cfg


def _build_context_stacked_fig(comp: ComparativeAnalysisResult) -> go.Figure:
    metrics = comp.sample_metrics
    sample_ids = [m.sample_id for m in metrics]
    labels = [m.display_label for m in metrics]
    fig = go.Figure()
    for ctx in _CONTEXT_ORDER:
        vals = [m.context_counts.get(ctx, 0) for m in metrics]
        if not any(vals):
            continue
        color, desc = CONTEXT_COLORS.get(ctx, ("#64748B", ctx))
        short_name = desc.replace("Hidden ORF ", "")
        fig.add_trace(
            go.Bar(
                name=short_name,
                y=labels,
                x=vals,
                orientation="h",
                marker_color=color,
                hovertemplate="<b>%{y}</b><br>" + short_name + ": %{x} ORFs<extra></extra>",
            )
        )
    fig.update_layout(
        title=("Hidden ORF Repertoire by Genomic Context Across Samples"
               "<br><sub>Nested ORFs sharing a stop codon are counted separately.</sub>"),
        barmode="stack",
        xaxis_title="Number of Hidden ORFs",
        yaxis_title="",
        yaxis=_plotly_tick_axis(comp, sample_ids, reverse=True),
        height=max(380, 34 * len(metrics) + 140),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=95, b=40),
    )
    return fig


def _build_density_strand_fig(comp: ComparativeAnalysisResult) -> go.Figure:
    metrics = comp.sample_metrics
    sample_ids = [m.sample_id for m in metrics]
    labels = [m.display_label for m in metrics]
    fwd_dens = [round(m.forward_orfs / max(0.001, m.genome_length / 1000.0), 2) for m in metrics]
    rev_dens = [round(m.reverse_orfs / max(0.001, m.genome_length / 1000.0), 2) for m in metrics]
    tot_dens = [m.orf_density_per_kb for m in metrics]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="+ strand ORFs/kb",
            x=labels,
            y=fwd_dens,
            marker_color="#2563EB",
            hovertemplate="<b>%{x}</b><br>+ strand: %{y:.2f} ORFs/kb<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="− strand ORFs/kb",
            x=labels,
            y=rev_dens,
            marker_color="#DB2777",
            hovertemplate="<b>%{x}</b><br>− strand: %{y:.2f} ORFs/kb<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Total Density (ORFs/kb)",
            x=labels,
            y=tot_dens,
            mode="lines+markers+text",
            text=[f"{v:.1f}" for v in tot_dens],
            textposition="top center",
            line=dict(color="#0F172A", width=2, dash="dot"),
            marker=dict(size=7, color="#0F172A"),
            hovertemplate="<b>%{x}</b><br>Total: %{y:.2f} ORFs/kb<extra></extra>",
        )
    )
    x_ax = _plotly_tick_axis(comp, sample_ids)
    x_ax["tickangle"] = -32 if len(metrics) > 4 else 0
    fig.update_layout(
        title=("Normalized Hidden ORF Density (ORFs / kb) & Strand Distribution"
               "<br><sub>Nested ORFs sharing a stop codon are counted separately.</sub>"),
        barmode="stack",
        xaxis_title="Sample",
        yaxis_title="Hidden ORFs per kb",
        xaxis=x_ax,
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=90, b=110),
    )
    return fig


def _annotated_host_genes(comp: ComparativeAnalysisResult) -> Dict[str, set]:
    """Canonical host genes annotated in each sample. What is missing has no data, not a zero."""
    return {
        m.sample_id: set(m.host_gene_lengths) | {"Intergenic"}
        for m in comp.sample_metrics
    }


def _build_host_heatmap_fig(
    comp: ComparativeAnalysisResult,
    *,
    metric_mode: str,
    include_trna: bool,
) -> go.Figure:
    genes = [
        g for g in comp.host_gene_order
        if include_trna or not g.lower().startswith("trn")
    ]
    if not genes:
        genes = list(comp.host_gene_order)

    y_labels = [comp.sample_labels[sid] for sid in comp.sample_order]
    z_rows: List[List[float]] = []
    text_rows: List[List[str]] = []

    if metric_mode == "count":
        src = comp.host_gene_matrix
        cbar_title = "ORF Count"
        title = "Hidden ORF Count per Canonical Host Gene Across Samples"
        cscale = "YlGnBu"
    elif metric_mode == "density":
        src = comp.host_gene_density_matrix
        cbar_title = "ORFs / kb"
        title = "Hidden ORF Density (ORFs / kb of Host Gene) Across Samples"
        cscale = "Magma_r"
    else:
        src = comp.host_gene_top_score_matrix
        cbar_title = "Max MDP Score"
        title = "Highest Hidden ORF Priority Score per Host Gene Across Samples"
        cscale = "RdPu"

    annotated = _annotated_host_genes(comp)
    n_missing = 0
    for sid in comp.sample_order:
        row_dict = src.get(sid, {})
        z_row: List[Optional[float]] = []
        t_row: List[str] = []
        for g in genes:
            if g not in annotated[sid]:
                z_row.append(None)  # not annotated in this sample: left blank
                t_row.append("n/a")
                n_missing += 1
                continue
            val = float(row_dict.get(g, 0.0))
            z_row.append(val)
            if val == 0:
                t_row.append("0")
            elif metric_mode == "count":
                t_row.append(str(int(val)))
            else:
                t_row.append(f"{val:.1f}")
        z_rows.append(z_row)
        text_rows.append(t_row)

    show_text = len(genes) <= 24 and len(y_labels) <= 25
    fig = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            x=genes,
            y=y_labels,
            text=text_rows if show_text else None,
            texttemplate="%{text}" if show_text else None,
            textfont=dict(size=10),
            colorscale=cscale,
            colorbar=dict(title=cbar_title),
            hoverongaps=False,
            hovertemplate="<b>%{y}</b><br>Host Gene: %{x}<br>" + cbar_title + ": %{z}<extra></extra>",
        )
    )
    if n_missing:
        title += "<br><sub>Blank (n/a): gene not annotated in that sample. "
        title += "Nested ORFs sharing a stop codon are counted separately.</sub>"
    else:
        title += "<br><sub>Nested ORFs sharing a stop codon are counted separately.</sub>"
    fig.update_layout(
        title=title,
        xaxis_title="Canonical Host Gene",
        yaxis_title="",
        yaxis=_plotly_tick_axis(comp, comp.sample_order, reverse=True),
        xaxis_tickangle=-35,
        height=max(380, 32 * len(y_labels) + 180),
        margin=dict(l=20, r=20, t=95, b=95),
    )
    return fig


def _build_hotspot_bar_fig(comp: ComparativeAnalysisResult, *, include_trna: bool) -> go.Figure:
    genes = [
        g for g in comp.host_gene_order
        if include_trna or not g.lower().startswith("trn")
    ]
    annotated = _annotated_host_genes(comp)
    n_tot = len(comp.sample_order)
    rows = []
    for g in genes:
        # Only samples where the gene is annotated: elsewhere there is no data, not a zero
        vals = [comp.host_gene_matrix[sid].get(g, 0) for sid in comp.sample_order if g in annotated[sid]]
        if not vals:
            continue
        mean_v = statistics.mean(vals)
        sd_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        rows.append((g, round(mean_v, 2), round(sd_v, 2), len(vals)))
    rows.sort(key=lambda x: x[1], reverse=True)
    rows = rows[:18]
    partial = any(r[3] < n_tot for r in rows)

    fig = go.Figure(
        go.Bar(
            x=[r[1] for r in rows],
            y=[f"{r[0]} ({r[3]}/{n_tot})" if r[3] < n_tot else r[0] for r in rows],
            error_x=dict(type="data", array=[r[2] for r in rows], visible=True, color="#475569"),
            orientation="h",
            marker_color="#0D9488",
            customdata=[r[3] for r in rows],
            hovertemplate=(
                "<b>%{y}</b><br>Mean: %{x:.1f} ORFs (±%{error_x.array:.1f} SD)"
                "<br>Samples with the gene annotated: %{customdata}<extra></extra>"
            ),
        )
    )
    title = "Mean Hidden ORF Burden per Host Gene (± SD, samples where the gene is annotated)"
    if partial:
        title += f"<br><sub>(n/{n_tot}) marks a gene annotated in only some samples. "
        title += "Nested ORFs sharing a stop codon are counted separately.</sub>"
    else:
        title += "<br><sub>Nested ORFs sharing a stop codon are counted separately.</sub>"
    fig.update_layout(
        title=title,
        xaxis_title="Mean Hidden ORFs per Sample",
        yaxis_title="",
        yaxis=dict(autorange="reversed"),
        height=max(360, 26 * len(rows) + 150),
        margin=dict(l=20, r=20, t=95, b=45),
    )
    return fig


def _build_pan_orf_figs(comp: ComparativeAnalysisResult):
    s = comp.summary
    # Donut chart: Core / Shared / Unique
    donut = go.Figure(
        data=go.Pie(
            labels=[_TIER_STYLE["core"][1], _TIER_STYLE["shared"][1], _TIER_STYLE["unique"][1]],
            values=[s["core_clusters"], s["shared_clusters"], s["unique_clusters"]],
            hole=0.52,
            marker_colors=[_TIER_STYLE["core"][0], _TIER_STYLE["shared"][0], _TIER_STYLE["unique"][0]],
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>%{value:,} clusters (%{percent})<extra></extra>",
        )
    )
    donut.update_layout(
        title="Pan-ORF Conservation Breakdown",
        height=370,
        showlegend=False,
        margin=dict(l=15, r=15, t=60, b=20),
    )

    # Conservation frequency histogram (clusters shared by k = 1..N samples)
    n_tot = s["total_samples"]
    freq = Counter(c.sample_count for c in comp.clusters)
    xs = list(range(1, n_tot + 1))
    ys = [freq.get(k, 0) for k in xs]
    colors = [
        _TIER_STYLE["core"][0] if k == n_tot else (_TIER_STYLE["shared"][0] if k >= 2 else _TIER_STYLE["unique"][0])
        for k in xs
    ]
    hist = go.Figure(
        data=go.Bar(
            x=[f"{k}/{n_tot}" for k in xs],
            y=ys,
            marker_color=colors,
            text=ys,
            textposition="outside",
            hovertemplate="Present in <b>%{x}</b> samples<br>Clusters: %{y:,}<extra></extra>",
        )
    )
    hist.update_layout(
        title="Cluster Conservation Spectrum (Samples Carrying Cluster)",
        xaxis_title="Samples Present (k / N)",
        yaxis_title="Number of ORF Clusters",
        height=370,
        margin=dict(l=35, r=20, t=60, b=45),
    )
    return donut, hist


def _build_conserved_matrix_fig(comp: ComparativeAnalysisResult, *, top_n: int) -> Optional[go.Figure]:
    conserved = [c for c in comp.clusters if c.sample_count >= 2]
    shown = (conserved if conserved else comp.clusters)[:top_n]
    if not shown:
        return None

    x_labels = [comp.sample_labels[sid] for sid in comp.sample_order]
    y_labels = []
    z_rows: List[List[Optional[float]]] = []
    text_rows: List[List[str]] = []
    hover_rows: List[List[str]] = []

    for c in shown:
        mdp_badge = f" ★{c.known_mdp_match.split(' (')[0]}" if c.known_mdp_match else ""
        y_labels.append(
            f"{c.cluster_id} · {c.canonical_host_gene} ({c.mean_aa_length:.0f}aa, {c.sample_count}/{c.total_samples}){mdp_badge}"
        )
        z_r: List[Optional[float]] = []
        t_r: List[str] = []
        h_r: List[str] = []
        for sid in comp.sample_order:
            mem = c.members.get(sid)
            if mem is None:
                z_r.append(None)
                t_r.append("—")
                h_r.append(f"<b>{c.cluster_id}</b><br>Sample: {comp.sample_labels[sid]}<br>Status: Absent")
            else:
                z_r.append(mem.identity_to_rep)
                t_r.append(f"{mem.identity_to_rep:.0f}%")
                seq_prev = mem.aa_sequence if len(mem.aa_sequence) <= 32 else mem.aa_sequence[:32] + "…"
                h_r.append(
                    f"<b>{c.cluster_id}</b> ({c.conservation_tier.upper()})<br>"
                    f"Sample: {mem.sample_label}<br>"
                    f"ORF: {mem.orf_id} ({mem.start}..{mem.end}, strand {'+' if mem.strand == 1 else '−'})<br>"
                    f"Identity: {mem.identity_to_rep:.1f}% · Length: {mem.aa_length} aa · Start: {mem.start_codon}<br>"
                    f"Host: {c.canonical_host_gene} ({mem.genomic_context}) · Score: {mem.mdp_score}<br>"
                    f"Peptide: {seq_prev}"
                )
        z_rows.append(z_r)
        text_rows.append(t_r)
        hover_rows.append(h_r)

    show_text = len(x_labels) <= 18
    fig = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            x=x_labels,
            y=y_labels,
            text=text_rows if show_text else None,
            texttemplate="%{text}" if show_text else None,
            textfont=dict(size=10),
            customdata=hover_rows,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[[0.0, "#FCE7F3"], [0.5, "#EC4899"], [1.0, "#9D174D"]],
            zmin=max(40.0, comp.identity_threshold - 5.0),
            zmax=100.0,
            colorbar=dict(title="AA Identity %"),
            hoverongaps=True,
        )
    )
    x_ax = _plotly_tick_axis(comp, comp.sample_order)
    x_ax["tickangle"] = -32
    fig.update_layout(
        title=f"Top {len(shown)} Conserved Hidden ORF Clusters — Presence & Amino-Acid Identity Across Samples",
        xaxis_title="Sample",
        yaxis_title="",
        xaxis=x_ax,
        yaxis=dict(autorange="reversed", automargin=True),
        plot_bgcolor="#F1F5F9",
        height=max(420, 26 * len(shown) + 190),
        margin=dict(l=20, r=20, t=75, b=115),
    )
    return fig


def _build_jaccard_heatmap_fig(comp: ComparativeAnalysisResult) -> go.Figure:
    labels = [comp.sample_labels[sid] for sid in comp.sample_order]
    z_rows = []
    text_rows = []
    hover_rows = []
    for s1 in comp.sample_order:
        zr, tr, hr = [], [], []
        for s2 in comp.sample_order:
            jv = comp.jaccard_matrix[s1][s2] * 100.0
            sh = comp.shared_cluster_matrix[s1][s2]
            zr.append(round(jv, 1))
            tr.append("100%" if s1 == s2 else f"{jv:.1f}%\n({sh})")
            hr.append(
                f"<b>{comp.sample_labels[s1]}</b> vs <b>{comp.sample_labels[s2]}</b><br>"
                f"Jaccard Similarity: {jv:.1f}%<br>"
                f"Shared ORF Clusters: {sh}"
            )
        z_rows.append(zr)
        text_rows.append(tr)
        hover_rows.append(hr)

    show_text = len(labels) <= 14
    fig = go.Figure(
        data=go.Heatmap(
            z=z_rows,
            x=labels,
            y=labels,
            text=text_rows if show_text else None,
            texttemplate="%{text}" if show_text else None,
            textfont=dict(size=9.5),
            customdata=hover_rows,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale="Blues",
            zmin=0.0,
            zmax=100.0,
            colorbar=dict(title="Jaccard %"),
        )
    )
    x_ax = _plotly_tick_axis(comp, comp.sample_order)
    x_ax["tickangle"] = -32
    fig.update_layout(
        title="Pairwise Sample Hidden-ORF Repertoire Similarity (Jaccard Index %)",
        xaxis=x_ax,
        yaxis=_plotly_tick_axis(comp, comp.sample_order, reverse=True),
        height=max(440, 38 * len(labels) + 180),
        margin=dict(l=20, r=20, t=75, b=115),
    )
    return fig


def _build_length_violin_fig(comp: ComparativeAnalysisResult) -> go.Figure:
    fig = go.Figure()
    palette = ["#2563EB", "#DB2777", "#059669", "#D97706", "#7C3AED", "#0891B2", "#EA580C", "#4F46E5"]
    for idx, sid in enumerate(comp.sample_order):
        orfs = comp.samples[sid].orfs
        lens = [o.aa_length for o in orfs]
        if not lens:
            continue
        col = palette[idx % len(palette)]
        fig.add_trace(
            go.Violin(
                y=lens,
                name=comp.sample_labels[sid],
                box_visible=True,
                meanline_visible=True,
                line_color=col,
                fillcolor=col,
                opacity=0.65,
                points=False,
            )
        )
    violin_sids = [sid for sid in comp.sample_order if comp.samples[sid].orfs]
    x_ax = _plotly_tick_axis(comp, violin_sids)
    x_ax["tickangle"] = -30 if len(violin_sids) > 4 else 0
    fig.update_layout(
        title="Hidden ORF Amino-Acid Length Distribution Across Samples",
        yaxis_title="ORF Length (amino acids)",
        xaxis=x_ax,
        showlegend=False,
        height=460,
        margin=dict(l=40, r=20, t=70, b=110),
    )
    return fig


def _build_biophysical_scatter_fig(
    comp: ComparativeAnalysisResult,
    *,
    view_mode: str,
) -> Tuple[go.Figure, bool]:
    clust_tier = {c.cluster_id: c.conservation_tier for c in comp.clusters}
    tier_points: Dict[str, List[dict]] = {"core": [], "shared": [], "unique": []}

    for sid in comp.sample_order:
        slbl = comp.sample_labels[sid]
        for o in comp.samples[sid].orfs:
            cid = comp.orf_to_cluster.get((sid, o.orf_id), "")
            tier = clust_tier.get(cid, "unique")
            tier_points[tier].append(
                {
                    "sample": slbl,
                    "orf_id": o.orf_id,
                    "cluster_id": cid,
                    "host": o.primary_host_gene or "Intergenic",
                    "aa_len": o.aa_length,
                    "score": o.mdp_score,
                    "gravy": o.gravy,
                    "pi": o.isoelectric_point,
                    "mw": o.molecular_weight_da,
                    "mdp": o.known_mdp_match or "",
                }
            )

    # Cap unique points if cohort is very large so browser plotting stays instant
    downsampled = False
    max_unique = 2000
    if len(tier_points["unique"]) > max_unique:
        tier_points["unique"].sort(key=lambda r: (-r["score"], -r["aa_len"]))
        tier_points["unique"] = tier_points["unique"][:max_unique]
        downsampled = True

    fig = go.Figure()
    for tier in ("unique", "shared", "core"):
        pts = tier_points[tier]
        if not pts:
            continue
        col, lbl = _TIER_STYLE[tier]
        if view_mode == "gravy_pi":
            xs = [p["gravy"] for p in pts]
            ys = [p["pi"] for p in pts]
            x_title, y_title = "GRAVY Hydropathy Index", "Theoretical Isoelectric Point (pI)"
            title = "Biophysical Landscape (Hydropathy vs pI) by Conservation Tier"
        else:
            xs = [p["aa_len"] for p in pts]
            ys = [p["score"] for p in pts]
            x_title, y_title = "ORF Length (aa)", "SMAUG Priority Score (0–100)"
            title = "ORF Length vs Priority Score by Conservation Tier"

        size = 8.5 if tier == "core" else (6.5 if tier == "shared" else 4.5)
        alpha = 0.90 if tier == "core" else (0.72 if tier == "shared" else 0.35)
        hover = [
            f"<b>{p['cluster_id']}</b> ({tier.upper()})<br>"
            f"Sample: {p['sample']} · {p['orf_id']}<br>"
            f"Host: {p['host']} · {p['aa_len']} aa · Score: {p['score']}<br>"
            f"GRAVY: {p['gravy']:.2f} · pI: {p['pi']:.2f} · MW: {p['mw']:.0f} Da"
            + (f"<br>★ MDP: {p['mdp']}" if p["mdp"] else "")
            for p in pts
        ]
        fig.add_trace(
            go.Scattergl(
                name=lbl,
                x=xs,
                y=ys,
                mode="markers",
                marker=dict(color=col, size=size, opacity=alpha, line=dict(width=0.5, color="#FFFFFF") if tier == "core" else dict(width=0)),
                text=hover,
                hovertemplate="%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=45, r=20, t=85, b=45),
    )
    return fig, downsampled


def _build_start_codon_fig(comp: ComparativeAnalysisResult) -> go.Figure:
    metrics = comp.sample_metrics
    labels = [m.display_label for m in metrics]
    all_codons: Counter = Counter()
    for m in metrics:
        all_codons.update(m.start_codon_counts)
    ordered_codons = [c for c, _ in all_codons.most_common()]
    codon_colors = {
        "ATG": "#2563EB",
        "ATA": "#DB2777",
        "ATT": "#059669",
        "ATC": "#D97706",
        "GTG": "#7C3AED",
        "TTG": "#0891B2",
    }
    fallback = ["#64748B", "#EA580C", "#0D9488", "#9333EA"]

    fig = go.Figure()
    for idx, codon in enumerate(ordered_codons):
        pcts = [
            round((m.start_codon_counts.get(codon, 0) / max(1, m.total_orfs)) * 100.0, 1)
            for m in metrics
        ]
        col = codon_colors.get(codon, fallback[idx % len(fallback)])
        fig.add_trace(
            go.Bar(
                name=codon,
                x=labels,
                y=pcts,
                marker_color=col,
                hovertemplate="<b>%{x}</b><br>Start " + codon + ": %{y:.1f}%<extra></extra>",
            )
        )
    x_ax = _plotly_tick_axis(comp, [m.sample_id for m in metrics])
    x_ax["tickangle"] = -30 if len(metrics) > 4 else 0
    fig.update_layout(
        title="Start Codon Usage Among Hidden ORFs (% per Sample)",
        barmode="stack",
        xaxis_title="Sample",
        yaxis_title="Percentage of Hidden ORFs (%)",
        xaxis=x_ax,
        height=410,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=40, r=20, t=85, b=105),
    )
    return fig


# ==============================================================================
# COMPARATIVE RESULTS VIEW
# ==============================================================================

def _render_comparative_results() -> None:
    if f"{K}comp_result" not in st.session_state:
        return
    if st.session_state.get("bg_loaded_smaug"):
        bg.loaded_caption("smaug")

    comp: ComparativeAnalysisResult = st.session_state[f"{K}comp_result"]
    ov_svg: str = st.session_state.get(f"{K}comp_ov_svg", "") or _cached(
        "comp_ov_svg", lambda: render_comparative_overview_svg(comp)
    )
    syn_svg: str = st.session_state.get(f"{K}comp_syn_svg", "") or _cached(
        "comp_syn_svg", lambda: render_comparative_synteny_svg(comp)
    )
    s = comp.summary
    stem = f"smaug_comparative_{s['total_samples']}_samples"

    st.divider()
    for w in comp.warnings[:8]:
        st.warning(w)
    if len(comp.warnings) > 8:
        with st.expander(f"⚠️ {len(comp.warnings) - 8} more analysis notes"):
            for w in comp.warnings[8:]:
                st.write(f"- {w}")

    # KPI Summary Row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Samples Analyzed",
        s["total_samples"],
        f"{s['total_orfs_across_samples']:,} ORFs from {s.get('total_distinct_orf_loci', 0):,} distinct stop codons",
    )
    k2.metric("Mean ORFs / Sample", f"{s['mean_orfs_per_sample']:.1f}", f"{s['mean_orf_density_per_kb']:.1f} ORFs/kb")
    k3.metric("Core Clusters", s["core_clusters"], "100% of samples")
    k4.metric("Conserved Clusters", s["conserved_clusters"], f"{s['shared_clusters']} shared (≥2)")
    k5.metric("Mean Jaccard", f"{s['mean_pairwise_jaccard_pct']:.1f}%", f"ID ≥ {comp.identity_threshold:.0f}%")
    k6.metric(
        "Top Hotspot Gene",
        str(s["top_hotspot_host_gene"]),
        f"{s['total_known_mdp_matches']} MDP / {s['total_blast_hits']} BLAST",
    )

    tab_ov, tab_host, tab_cons, tab_bio, tab_maps, tab_exp = st.tabs(
        [
            "📊 Overview & Context",
            "🔥 Host-Gene Heatmap",
            f"🧬 Conserved ORFs & Similarity ({s['conserved_clusters']})",
            "📏 Length & Biophysical",
            "🗺️ Synteny & Sample Maps",
            "💾 Export & Reports",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Overview & Genomic Context Composition
    # ------------------------------------------------------------------
    with tab_ov:
        st.subheader("Per-Sample Hidden ORF Repertoire & Genomic Context")
        fig_ctx = _cached("fig_ctx", lambda: _build_context_stacked_fig(comp))
        plots.show_plotly(fig_ctx, f"{stem}_context_composition", key=f"{K}plt_ctx", use_container_width=True)

        fig_dens = _cached("fig_dens", lambda: _build_density_strand_fig(comp))
        plots.show_plotly(fig_dens, f"{stem}_orf_density_strand", key=f"{K}plt_dens", use_container_width=True)

        st.subheader("Per-Sample Comparative Metrics Table")
        df_samples = pd.DataFrame(
            [
                {
                    "Sample": m.display_label,
                    "Length (bp)": m.genome_length,
                    "GC %": m.gc_content,
                    "Code": m.genetic_code,
                    "Canonical Genes": m.canonical_features,
                    "Hidden ORFs": m.total_orfs,
                    "Distinct Loci": m.distinct_orf_loci,
                    "ORFs / kb": m.orf_density_per_kb,
                    "In-Gene": m.inside_gene_orfs,
                    "Intergenic": m.intergenic_orfs,
                    "Strand (+ / −)": f"{m.forward_orfs} / {m.reverse_orfs}",
                    "Core": m.core_clusters,
                    "Shared": m.shared_clusters,
                    "Unique": m.unique_clusters,
                    "Mean aa": m.mean_aa_length,
                    "Curated MDPs": m.known_mdp_matches,
                }
                for m in comp.sample_metrics
            ]
        )
        st.dataframe(df_samples, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: Host-Gene Enrichment Heatmap
    # ------------------------------------------------------------------
    with tab_host:
        st.subheader("Canonical Host-Gene Hidden ORF Enrichment Across Samples")
        hc1, hc2 = st.columns([2.5, 1.5])
        metric_choice = hc1.radio(
            "Heatmap Metric",
            options=["count", "density", "score"],
            format_func=lambda m: {
                "count": "ORF Count per Host Gene",
                "density": "Normalized ORF Density (ORFs / kb of host gene)",
                "score": "Highest MDP Priority Score",
            }[m],
            horizontal=True,
            key=f"{K}hm_metric",
        )
        hc2.write("")
        include_trna = hc2.checkbox("Include individual tRNA genes", value=False, key=f"{K}hm_trna")

        fig_hm = _build_host_heatmap_fig(comp, metric_mode=metric_choice, include_trna=include_trna)
        plots.show_plotly(
            fig_hm,
            f"{stem}_host_gene_{metric_choice}",
            key=f"{K}plt_hm_{metric_choice}_{int(include_trna)}",
            use_container_width=True,
        )

        fig_hot = _build_hotspot_bar_fig(comp, include_trna=include_trna)
        plots.show_plotly(
            fig_hot,
            f"{stem}_host_gene_hotspots",
            key=f"{K}plt_hot_{int(include_trna)}",
            use_container_width=True,
        )

    # ------------------------------------------------------------------
    # TAB 3: Conserved ORFs, Identity Matrix & Pairwise Sample Similarity
    # ------------------------------------------------------------------
    with tab_cons:
        st.subheader("Pan-ORF Conservation Spectrum & Sample Repertoire Similarity")
        donut_fig, hist_fig = _cached("pan_orf_figs", lambda: _build_pan_orf_figs(comp))
        c_left, c_right = st.columns(2)
        with c_left:
            plots.show_plotly(donut_fig, f"{stem}_pan_orf_donut", key=f"{K}plt_donut", use_container_width=True)
        with c_right:
            plots.show_plotly(hist_fig, f"{stem}_conservation_spectrum", key=f"{K}plt_hist", use_container_width=True)

        conserved_list = [c for c in comp.clusters if c.sample_count >= 2]
        if conserved_list:
            max_top = min(50, len(conserved_list))
            default_top = min(20, max_top)
            top_n = (
                st.slider(
                    "Number of top conserved clusters in identity matrix",
                    min_value=min(5, max_top),
                    max_value=max_top,
                    value=default_top,
                    key=f"{K}top_clust_n",
                )
                if max_top > 5
                else max_top
            )
            fig_cmat = _build_conserved_matrix_fig(comp, top_n=top_n)
            if fig_cmat is not None:
                plots.show_plotly(
                    fig_cmat,
                    f"{stem}_conserved_identity_matrix",
                    key=f"{K}plt_cmat_{top_n}",
                    use_container_width=True,
                )
        else:
            st.info(
                f"No ORF clusters were shared across ≥2 samples at {comp.identity_threshold:.0f}% amino-acid identity. "
                "Try lowering the sequence identity threshold in Section 2 to detect more divergent orthologs."
            )

        fig_jac = _cached("fig_jac", lambda: _build_jaccard_heatmap_fig(comp))
        plots.show_plotly(fig_jac, f"{stem}_pairwise_jaccard", key=f"{K}plt_jac", use_container_width=True)

        st.divider()
        st.subheader("Explore & Inspect Conserved Hidden ORF Clusters")
        f1, f2, f3, f4 = st.columns([1.8, 1.8, 1.5, 1.2])
        tier_filter = f1.selectbox(
            "Conservation Tier",
            options=["conserved", "core", "shared", "unique", "all"],
            format_func=lambda t: {
                "conserved": "Core + Shared (≥2 samples)",
                "core": "Core only (100% samples)",
                "shared": "Shared only (2..N-1 samples)",
                "unique": "Unique only (1 sample)",
                "all": "All clusters",
            }[t],
            index=0,
            key=f"{K}cf_tier",
        )
        host_filter = f2.selectbox(
            "Canonical Host Gene",
            options=["All"] + comp.host_gene_order,
            key=f"{K}cf_host",
        )
        ctx_filter = f3.selectbox(
            "Genomic Context",
            options=["All"] + sorted({c.genomic_context for c in comp.clusters}),
            key=f"{K}cf_ctx",
        )
        only_mdp = f4.checkbox("Curated MDP only", key=f"{K}cf_mdp")

        filtered_clusters = [
            c
            for c in comp.clusters
            if (
                tier_filter == "all"
                or (tier_filter == "conserved" and c.sample_count >= 2)
                or c.conservation_tier == tier_filter
            )
            and (host_filter == "All" or c.canonical_host_gene == host_filter)
            and (ctx_filter == "All" or c.genomic_context == ctx_filter)
            and (not only_mdp or c.known_mdp_match)
        ]

        df_cl = pd.DataFrame(
            [
                {
                    "Cluster ID": c.cluster_id,
                    "Tier": c.conservation_tier.upper(),
                    "Samples": f"{c.sample_count}/{c.total_samples} ({c.conservation_pct:.0f}%)",
                    "Host Gene": c.canonical_host_gene,
                    "Context": c.genomic_context,
                    "Strand Rel": c.strand_relation,
                    "Mean aa": c.mean_aa_length,
                    "Range (aa)": f"{c.min_aa_length}–{c.max_aa_length}",
                    "Mean ID %": c.mean_identity_pct,
                    "Mean Score": c.mean_mdp_score,
                    "Curated MDP": c.known_mdp_match or "",
                    "Representative Peptide": (
                        c.representative_aa if len(c.representative_aa) <= 36 else c.representative_aa[:36] + "…"
                    ),
                }
                for c in filtered_clusters[:1000]
            ]
        )
        st.dataframe(df_cl, use_container_width=True, hide_index=True)
        if len(filtered_clusters) > 1000:
            st.caption(f"Showing top 1,000 of {len(filtered_clusters):,} matching clusters. Export TSV for the complete set.")

        if filtered_clusters:
            inspect_opts = [c.cluster_id for c in filtered_clusters[:200]]
            cl_by_id = {c.cluster_id: c for c in filtered_clusters[:200]}
            sel_cid = st.selectbox(
                "Inspect conserved cluster members across samples",
                options=inspect_opts,
                format_func=lambda cid: (
                    f"{cid} [{cl_by_id[cid].conservation_tier.upper()} {cl_by_id[cid].sample_count}/{cl_by_id[cid].total_samples}] "
                    f"— {cl_by_id[cid].canonical_host_gene} ({cl_by_id[cid].mean_aa_length:.0f} aa, score {cl_by_id[cid].mean_mdp_score})"
                ),
                key=f"{K}cf_inspect",
            )
            sel_c = cl_by_id[sel_cid]
            st.markdown(
                f"**{sel_c.cluster_id}** · Host: `{sel_c.canonical_host_gene}` (`{sel_c.genomic_context}`, "
                f"`{sel_c.strand_relation}`) · Present in **{sel_c.sample_count}/{sel_c.total_samples}** samples "
                f"({sel_c.conservation_pct:.1f}%) · Mean Identity: **{sel_c.mean_identity_pct:.1f}%**"
                + (f" · ★ **{sel_c.known_mdp_match}**" if sel_c.known_mdp_match else "")
            )
            mem_rows = []
            fasta_lines = []
            for sid in comp.sample_order:
                mem = sel_c.members.get(sid)
                if mem:
                    mem_rows.append(
                        {
                            "Sample": mem.sample_label,
                            "Status": "Present",
                            "ORF ID": mem.orf_id,
                            "Coords": f"{mem.start}..{mem.end}",
                            "Rel Pos": f"{mem.rel_pos_pct:.1f}%",
                            "Strand": "+" if mem.strand == 1 else "−",
                            "aa": mem.aa_length,
                            "Start→Stop": f"{mem.start_codon}→{mem.stop_codon}",
                            "ID %": mem.identity_to_rep,
                            "Score": mem.mdp_score,
                            "Top BLAST Hit": mem.blast_hit_summary,
                            "Peptide Sequence": mem.aa_sequence,
                        }
                    )
                    fasta_lines.append(
                        f">{sel_c.cluster_id}|{mem.sample_id}|{mem.orf_id}|{sel_c.canonical_host_gene}|{mem.aa_length}aa|{mem.identity_to_rep:.0f}%id\n{mem.aa_sequence}"
                    )
                else:
                    mem_rows.append(
                        {
                            "Sample": comp.sample_labels[sid],
                            "Status": "Absent",
                            "ORF ID": "—",
                            "Coords": "—",
                            "Rel Pos": "—",
                            "Strand": "—",
                            "aa": 0,
                            "Start→Stop": "—",
                            "ID %": 0.0,
                            "Score": 0.0,
                            "Top BLAST Hit": "",
                            "Peptide Sequence": "",
                        }
                    )
            st.dataframe(pd.DataFrame(mem_rows), use_container_width=True, hide_index=True)
            with st.expander("🧬 Multi-sample cluster peptide sequences (FASTA)"):
                st.code("\n".join(fasta_lines), language="text")

    # ------------------------------------------------------------------
    # TAB 4: Length & Biophysical Distributions
    # ------------------------------------------------------------------
    with tab_bio:
        st.subheader("Hidden ORF Length, Biophysical Signatures & Start-Codon Usage")
        fig_len = _cached("fig_len", lambda: _build_length_violin_fig(comp))
        plots.show_plotly(fig_len, f"{stem}_orf_length_distribution", key=f"{K}plt_len", use_container_width=True)

        bio_view = st.radio(
            "Biophysical Scatter Axes",
            options=["gravy_pi", "len_score"],
            format_func=lambda v: (
                "GRAVY Hydropathy vs Theoretical pI" if v == "gravy_pi" else "ORF Length (aa) vs MDP Priority Score"
            ),
            horizontal=True,
            key=f"{K}bio_view",
        )
        fig_bio, was_downsampled = _build_biophysical_scatter_fig(comp, view_mode=bio_view)
        plots.show_plotly(
            fig_bio,
            f"{stem}_biophysical_{bio_view}",
            key=f"{K}plt_bio_{bio_view}",
            use_container_width=True,
        )
        if was_downsampled:
            st.caption("All Core and Shared conserved ORFs are shown; Unique ORFs are capped at the top 2,000 by priority score for responsive rendering.")

        fig_codons = _cached("fig_codons", lambda: _build_start_codon_fig(comp))
        plots.show_plotly(fig_codons, f"{stem}_start_codons", key=f"{K}plt_codons", use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 5: Publication Comparative Synteny & Individual Sample Maps
    # ------------------------------------------------------------------
    with tab_maps:
        _render_figure_panel(
            title="Comparative Mitogenome Synteny & Conserved Hidden ORFs (Normalized 0%–100%)",
            svg_text=syn_svg,
            filename_stem=f"{stem}_synteny_map",
            key_prefix=f"{K}comp_syn",
            png_scale=3.0,
            fallback_height=680,
        )

        st.divider()
        _render_figure_panel(
            title="Publication Multi-Panel Comparative Overview Figure",
            svg_text=ov_svg,
            filename_stem=f"{stem}_overview_figure",
            key_prefix=f"{K}comp_ov",
            png_scale=3.0,
            fallback_height=880,
        )

        st.divider()
        st.subheader("🔍 Individual Sample Deep Dive (Circular & Host-Gene Maps)")
        sel_sid = st.selectbox(
            "Inspect individual circular & host-gene maps for any sample in this cohort",
            options=comp.sample_order,
            format_func=lambda sid: (
                f"{comp.sample_labels[sid]} · {comp.samples[sid].genome.length:,} bp · "
                f"{len(comp.samples[sid].orfs)} hidden ORFs"
            ),
            key=f"{K}comp_ind_sample",
        )
        ind_res = comp.samples[sel_sid]
        ind_stem = common_files.safe_filename(sel_sid, "smaug")
        ind_map_type = st.radio(
            "Sample Map View",
            options=["⭕ Circular Genome Map", "🧬 Host-Gene Architecture", "📋 Sample ORF Table"],
            horizontal=True,
            key=f"{K}comp_ind_view",
        )
        if ind_map_type.startswith("⭕"):
            ind_circ = _cached(f"ind_circ_{sel_sid}", lambda r=ind_res: render_circular_svg(r))
            _render_figure_panel(
                title=f"Circular Map — {comp.sample_labels[sel_sid]}",
                svg_text=ind_circ,
                filename_stem=f"{ind_stem}_smaug_circular_map",
                key_prefix=f"{K}ind_circ_{ind_stem}",
                png_scale=3.0,
                fallback_height=860,
            )
        elif ind_map_type.startswith("🧬"):
            ind_host = _cached(f"ind_host_{sel_sid}", lambda r=ind_res: render_host_genes_svg(r))
            _render_figure_panel(
                title=f"Host-Gene Architecture — {comp.sample_labels[sel_sid]}",
                svg_text=ind_host,
                filename_stem=f"{ind_stem}_smaug_host_genes_map",
                key_prefix=f"{K}ind_host_{ind_stem}",
                png_scale=3.0,
                fallback_height=820,
            )
        else:
            ind_df = pd.DataFrame(
                [
                    {
                        "ORF ID": o.orf_id,
                        "Cluster": comp.orf_to_cluster.get((sel_sid, o.orf_id), ""),
                        "Host Gene": o.primary_host_gene or "Intergenic",
                        "Host Localization": o.host_summary,
                        "Coords": f"{o.start}..{o.end}",
                        "Strand": o.strand_symbol,
                        "aa": o.aa_length,
                        "Start→Stop": f"{o.start_codon}→{o.stop_codon}",
                        "Score": o.mdp_score,
                    "Chance E": o.chance_evalue,
                        "Curated MDP": o.known_mdp_match or "",
                        "Top BLAST Hit": _blast_cell(o),
                    }
                    for o in ind_res.orfs
                ]
            )
            st.dataframe(ind_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 6: Export & Reports
    # ------------------------------------------------------------------
    with tab_exp:
        st.subheader("Export Comparative Tables, Sequences, Annotated Multi-GBK & HTML Report")
        comp_html = _cached(
            "comp_html",
            lambda: render_comparative_html_report(comp, overview_svg=ov_svg, synteny_svg=syn_svg),
        )
        comp_gbk = _cached("comp_gbk", lambda: export_comparative_multigbk(comp))

        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "📄 Comparative HTML Report (.html)",
            data=comp_html.encode("utf-8"),
            file_name=f"{stem}_report.html",
            mime="text/html",
            key=f"{K}comp_dl_html",
            on_click="ignore",
            use_container_width=True,
        )
        e2.download_button(
            "📊 Per-Sample Summary (.tsv)",
            data=_cached("comp_sum_tsv", lambda: export_comparative_summary_tsv(comp)).encode("utf-8"),
            file_name=f"{stem}_sample_summary.tsv",
            mime="text/tab-separated-values",
            key=f"{K}comp_dl_sum",
            on_click="ignore",
            use_container_width=True,
        )
        e3.download_button(
            "🧬 Conserved ORF Clusters (.tsv)",
            data=_cached("comp_cl_tsv", lambda: export_comparative_clusters_tsv(comp)).encode("utf-8"),
            file_name=f"{stem}_clusters.tsv",
            mime="text/tab-separated-values",
            key=f"{K}comp_dl_cl",
            on_click="ignore",
            use_container_width=True,
        )

        e4, e5, e6 = st.columns(3)
        e4.download_button(
            "📋 All Samples Hidden ORFs (.tsv)",
            data=_cached("comp_all_tsv", lambda: export_comparative_all_orfs_tsv(comp)).encode("utf-8"),
            file_name=f"{stem}_all_orfs.tsv",
            mime="text/tab-separated-values",
            key=f"{K}comp_dl_all",
            on_click="ignore",
            use_container_width=True,
        )
        e5.download_button(
            "🔬 Conserved Peptides FASTA (.faa)",
            data=_cached("comp_faa", lambda: export_comparative_conserved_fasta(comp, min_samples=2)).encode("utf-8"),
            file_name=f"{stem}_conserved_orfs.faa",
            mime="text/plain",
            key=f"{K}comp_dl_faa",
            on_click="ignore",
            use_container_width=True,
        )
        e6.download_button(
            "🧬 Combined Annotated Multi-GBK (.gbk)",
            data=comp_gbk.encode("utf-8"),
            file_name=f"{stem}_annotated.gbk",
            mime="text/plain",
            key=f"{K}comp_dl_gbk",
            on_click="ignore",
            use_container_width=True,
        )

        e7, _, _ = st.columns(3)
        e7.download_button(
            "🧾 Full Comparative JSON (.json)",
            data=_cached("comp_json", lambda: export_comparative_json(comp)).encode("utf-8"),
            file_name=f"{stem}_results.json",
            mime="application/json",
            key=f"{K}comp_dl_json",
            on_click="ignore",
            use_container_width=True,
        )

        st.divider()
        if st.button("➕ Add All SMAUG-Annotated Genomes to MitoSuite Workspace", key=f"{K}comp_add_ws"):
            try:
                added = workspace.add_text(comp_gbk, f"{stem}_annotated.gbk", "SMAUG Comparative")
                st.success(f"Added {len(added)} annotated genome(s) to the MitoSuite Workspace: {', '.join(added[:10])}" + ("…" if len(added) > 10 else ""))
            except Exception as exc:
                st.error(f"Could not add to workspace: {exc}")


# ==============================================================================
# SINGLE-GENOME RESULTS VIEW (unchanged structure for single-genome runs)
# ==============================================================================

def _render_results() -> None:
    if f"{K}result" not in st.session_state:
        return
    if st.session_state.get("bg_loaded_smaug"):
        bg.loaded_caption("smaug")

    result: AnalysisResult = st.session_state[f"{K}result"]
    circ_svg: str = st.session_state[f"{K}circ_svg"]
    host_svg: str = st.session_state[f"{K}host_svg"]
    genome = result.genome
    orfs = result.orfs
    summary = result.summary
    stem = common_files.safe_filename(preferred_genome_stem(genome), "smaug")

    st.divider()
    for w in result.warnings:
        st.warning(w)

    # KPI Summary Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Genome Length", f"{genome.length:,} bp", f"GC {genome.gc_content:.1f}%")
    k2.metric("Canonical Genes", len(genome.features), f"Code Table {result.config.genetic_code}")
    k3.metric(
        "Hidden ORFs",
        len(orfs),
        f"{result.summary.get('distinct_orf_loci', len(orfs))} distinct stop codons · "
        f"{result.config.min_aa}–{result.config.max_aa} aa",
    )
    k4.metric(
        "Inside Host Genes",
        summary["orfs_inside_or_overlapping_genes"],
        f"{summary['orfs_intergenic']} intergenic",
    )
    k5.metric(
        "MDP / BLAST Hits",
        f"{summary['known_mdp_matches']} / {summary['blast_hits']}",
        "curated / NCBI",
    )

    # ------------------------------------------------------------------
    # 4. Results Tabs
    # ------------------------------------------------------------------
    tab_circ, tab_host, tab_table, tab_export = st.tabs(
        [
            "⭕ Circular Genome Map",
            "🧬 Host-Gene Architecture",
            f"📋 Hidden ORFs & Host Genes ({len(orfs)})",
            "💾 Export & Reports",
        ]
    )

    with tab_circ:
        _render_figure_panel(
            title="Circular Mitochondrial Map & Hidden ORFs",
            svg_text=circ_svg,
            filename_stem=f"{stem}_smaug_circular_map",
            key_prefix=f"{K}circ",
            png_scale=3.0,
            fallback_height=900,
        )

    with tab_host:
        _render_figure_panel(
            title="Host-Gene Zoom Architecture (Which Canonical Gene Contains Each Hidden ORF)",
            svg_text=host_svg,
            filename_stem=f"{stem}_smaug_host_genes_map",
            key_prefix=f"{K}host",
            png_scale=3.0,
            fallback_height=840,
        )

    with tab_table:
        st.subheader("Hidden ORFs Table & Host-Gene Localization")
        grouped = summarize_by_host_gene(orfs)
        fc1, fc2, fc3, fc4 = st.columns([2, 2, 1, 1.2])
        host_filter = fc1.selectbox(
            "Filter by Host Gene",
            ["All"] + sorted(grouped.keys(), key=lambda x: (-len(grouped[x]), x)),
            key=f"{K}f_host",
        )
        ctx_filter = fc2.selectbox(
            "Genomic Context",
            ["All"] + sorted({o.genomic_context for o in orfs}),
            key=f"{K}f_ctx",
        )
        strand_filter = fc3.selectbox("Strand", ["Both", "+", "-"], key=f"{K}f_strand")
        only_hits = fc4.checkbox("MDP / BLAST hits only", key=f"{K}f_hits")

        filtered = [
            o
            for o in orfs
            if (host_filter == "All" or (o.primary_host_gene or "Intergenic") == host_filter)
            and (ctx_filter == "All" or o.genomic_context == ctx_filter)
            and (strand_filter == "Both" or o.strand_symbol == strand_filter)
            and (not only_hits or o.known_mdp_match or o.blast_hits)
        ]

        df = pd.DataFrame(
            [
                {
                    "ORF ID": o.orf_id,
                    "Host Gene": o.primary_host_gene or "Intergenic",
                    "Host Localization": o.host_summary,
                    "Coords": f"{o.start}..{o.end}",
                    "Strand": o.strand_symbol,
                    "Frame": f"{o.frame:+d}",
                    "aa": o.aa_length,
                    "Start→Stop": f"{o.start_codon}→{o.stop_codon}",
                    "Score": o.mdp_score,
                    "Chance E": o.chance_evalue,
                    "Curated MDP": o.known_mdp_match or "",
                    "Top BLAST Hit": _blast_cell(o),
                }
                for o in filtered
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

        if filtered:
            st.divider()
            sel_id = st.selectbox(
                "Inspect ORF details",
                options=[o.orf_id for o in filtered],
                format_func=lambda oid: next(
                    f"{o.orf_id} — {o.primary_host_gene or 'Intergenic'} ({o.aa_length} aa, score {o.mdp_score})"
                    for o in filtered
                    if o.orf_id == oid
                ),
                key=f"{K}inspect_sel",
            )
            sel = next(o for o in filtered if o.orf_id == sel_id)
            st.markdown(f"**Host-gene localization:** {sel.host_summary}")
            st.markdown(f"**Annotated product:** {sel.annotation_product}")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Length", f"{sel.aa_length} aa", f"{sel.nt_length} nt")
            m2.metric("Molecular Weight", f"{sel.molecular_weight_da:.1f} Da")
            m3.metric("Theoretical pI", f"{sel.isoelectric_point:.2f}")
            m4.metric("GRAVY", f"{sel.gravy:.3f}")
            m5.metric("Net Charge (pH 7.4)", f"{sel.net_charge_ph74:+.2f}")

            st.code(f">{sel.orf_id} | {sel.host_summary}\n{sel.aa_sequence}", language="text")
            with st.expander("Nucleotide sequence & exact host-gene overlap coordinates"):
                st.code(sel.nt_sequence, language="text")
                if sel.host_overlaps:
                    for ov in sel.host_overlaps:
                        shift_txt = f", frame shift +{ov.frame_shift}" if ov.frame_shift is not None else ""
                        st.write(
                            f"- **{ov.gene_name}** (`{ov.gene_type}`): `{ov.strand_relation}`, `{ov.containment}`, "
                            f"{ov.overlap_bp} bp ({ov.orf_coverage_pct:.1f}% of ORF), "
                            f"gene nt {ov.relative_start_in_gene}..{ov.relative_end_in_gene}{shift_txt}"
                        )
                else:
                    st.write(
                        f"Intergenic — upstream: `{sel.nearest_upstream_gene}` (+{sel.upstream_distance_bp} bp), "
                        f"downstream: `{sel.nearest_downstream_gene}` (-{sel.downstream_distance_bp} bp)."
                    )

            if sel.blast_hits:
                st.markdown("**NCBI BLAST Alignments:**")
                for idx_h, bh in enumerate(sel.blast_hits, start=1):
                    st.markdown(
                        f"**#{idx_h} `{bh.accession}`** — {bh.title} "
                        f"(E={bh.evalue:.2e}, ID={bh.identity_pct:.1f}%, Cov={bh.query_coverage_pct:.1f}%)"
                    )
                    if bh.query_seq:
                        st.code(f"Q: {bh.query_seq}\n   {bh.midline}\nS: {bh.subject_seq}", language="text")

    with tab_export:
        st.subheader("Export Annotations, Sequences & Interactive HTML Report")
        report_html = _cached("report_html", lambda: render_html_report(result, circular_svg=circ_svg, host_svg=host_svg))
        gbk_text = _cached("gbk", lambda: export_genbank(result))

        e1, e2, e3 = st.columns(3)
        e1.download_button(
            "📄 Interactive HTML Report (.html)",
            data=report_html.encode("utf-8"),
            file_name=f"{stem}_smaug_report.html",
            mime="text/html",
            key=f"{K}dl_html",
            on_click="ignore",
            use_container_width=True,
        )
        e2.download_button(
            "🧬 Annotated GenBank (.gbk)",
            data=gbk_text.encode("utf-8"),
            file_name=f"{stem}_smaug_annotated.gbk",
            mime="text/plain",
            key=f"{K}dl_gbk",
            on_click="ignore",
            use_container_width=True,
        )
        e3.download_button(
            "📌 GFF3 Annotations (.gff3)",
            data=_cached("gff3", lambda: export_gff3(result)).encode("utf-8"),
            file_name=f"{stem}_smaug_annotations.gff3",
            mime="text/plain",
            key=f"{K}dl_gff3",
            on_click="ignore",
            use_container_width=True,
        )

        e4, e5, e6 = st.columns(3)
        e4.download_button(
            "📊 Summary Table (.tsv)",
            data=_cached("tsv", lambda: export_tabular(result, "\t")).encode("utf-8"),
            file_name=f"{stem}_smaug_orfs.tsv",
            mime="text/tab-separated-values",
            key=f"{K}dl_tsv",
            on_click="ignore",
            use_container_width=True,
        )
        e5.download_button(
            "🔬 Peptide FASTA (.faa)",
            data=_cached("faa", lambda: export_fasta(result, "aa")).encode("utf-8"),
            file_name=f"{stem}_smaug_orfs.faa",
            mime="text/plain",
            key=f"{K}dl_faa",
            on_click="ignore",
            use_container_width=True,
        )
        e6.download_button(
            "🧾 Full JSON Results (.json)",
            data=_cached("json", lambda: export_json(result)).encode("utf-8"),
            file_name=f"{stem}_smaug_results.json",
            mime="application/json",
            key=f"{K}dl_json",
            on_click="ignore",
            use_container_width=True,
        )

        st.divider()
        if st.button("➕ Add SMAUG-annotated GenBank to MitoSuite Workspace", key=f"{K}add_ws"):
            try:
                added = workspace.add_text(gbk_text, f"{stem}_smaug.gbk", "SMAUG")
                st.success(f"Added {', '.join(added)} to the MitoSuite Workspace.")
            except Exception as exc:
                st.error(f"Could not add to workspace: {exc}")
