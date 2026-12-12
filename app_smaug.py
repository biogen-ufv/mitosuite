"""SMAUG — Simple Mitochondrial ORF Finder (MitoSuite Module).

Discovers hidden/cryptic mitochondrial ORFs and mitochondrial-derived peptides (MDPs),
maps exact host-gene containment/overlap (rRNA, CDS alt-frame, CDS antisense, tRNA, D-loop),
annotates candidates via remote NCBI QBLAST, and renders publication-grade circular and
host-gene architecture maps (SVG & high-DPI PNG) plus an interactive HTML report.
"""
from __future__ import annotations

import hashlib
import os
import zlib
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from common import bg, workspace
from common import files as common_files
from smaug.annotator import (
    export_fasta,
    export_genbank,
    export_gff3,
    export_json,
    export_tabular,
)
from smaug.context import summarize_by_host_gene
from smaug.genetic_codes import list_genetic_codes
from smaug.models import (
    AnalysisConfig,
    AnalysisResult,
    BlastConfig,
    GenomeRecord,
    PRESETS,
)
from smaug.parsers import fetch_ncbi_genbank, load_genomes_from_text
from smaug.pipeline import run_analysis
from smaug.report import render_html_report
from smaug.visualizer import (
    png_backend_available,
    render_circular_svg,
    render_host_genes_svg,
    svg_to_png_bytes,
    svg_viewer_html,
)

K = "smaug_"
# smAUG scans 6 frames of a mitochondrial genome: anything far larger is a wrong input (or abuse)
MAX_UPLOAD_BYTES = int(os.environ.get("SMAUG_MAX_UPLOAD_MB", 64)) * 1024 * 1024
MAX_GENOME_BP = int(os.environ.get("SMAUG_MAX_GENOME_BP", 3_000_000))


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
    """Load one or more mitochondrial genomes from uploaded GenBank/FASTA files."""
    gff_text = _decode_upload(gff_file) if gff_file is not None else None
    records: List[GenomeRecord] = []
    for f in uploaded_files:
        text = _decode_upload(f)
        recs = load_genomes_from_text(text, filename=f.name, gff_text=gff_text)
        records.extend(recs)
    return records


def _store_result(result: AnalysisResult, circ_svg: str, host_svg: str) -> None:
    st.session_state[f"{K}result"] = result
    st.session_state[f"{K}circ_svg"] = circ_svg
    st.session_state[f"{K}host_svg"] = host_svg
    st.session_state[f"{K}result_fp"] = _genome_fingerprint(result.genome)
    st.session_state.pop(f"{K}derived", None)
    st.session_state.pop("bg_loaded_smaug", None)  # common.bg sets it again for a background result


def _apply_bg_result(res: dict) -> None:
    """Load a finished background job (smaug.pipeline.run_job) into the page's session state."""
    if isinstance(res, dict) and isinstance(res.get("result"), AnalysisResult):
        _store_result(res["result"], res.get("circ_svg", ""), res.get("host_svg", ""))


def main() -> None:
    st.title("🐉 smAUG - mito ORFs finder")
    bg.watch("smaug", _apply_bg_result)
    st.markdown(
        "Discover hidden mitochondrial ORFs and mitochondrial-derived peptides (**MDPs** such as *Humanin*, "
        "*MOTS-c*, and *SHLPs*), identify **exactly which canonical gene contains each hidden ORF**, "
        "annotate candidates via **remote NCBI BLAST**, and export publication-grade circular and "
        "host-gene architecture maps (**SVG** & **PNG 300/600 DPI**)."
    )

    # ------------------------------------------------------------------
    # 1. Input Section (standard MitoSuite workspace.uploader + optional GFF3 / NCBI)
    # ------------------------------------------------------------------
    st.markdown("### 1. Input Mitochondrial Genome")
    col_up1, col_up2 = st.columns([3, 2])
    with col_up1:
        uploaded_files = workspace.uploader(
            "📂 Upload GenBank or FASTA file(s) (.gb, .gbk, .gbff, .fa, .fasta)",
            type=["gb", "gbk", "gbff", "genbank", "fa", "fasta", "fna", "fas"],
            accept_multiple_files=True,
            key=f"{K}genome_up",
            annotated_only=False,
        )
    with col_up2:
        gff_file = st.file_uploader(
            "📌 Optional GFF3 annotation (for FASTA files)",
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
        if f"{K}result" in st.session_state:
            # e.g. a background job opened from 📋 My Jobs: its genome travels with the result
            _render_results()
            return
        st.info(
            "Upload a GenBank (`.gb`/`.gbk`/`.gbff`) or FASTA (`.fa`/`.fasta`, optionally paired with `.gff3`) "
            "file above — or select a genome from the **MitoSuite Workspace** in the sidebar — to run SMAUG."
        )
        return

    # If multiple genomes were uploaded / selected from Workspace, allow choosing which one to analyze
    selected_genome: GenomeRecord
    if len(candidate_genomes) == 1:
        selected_genome = candidate_genomes[0]
        st.caption(
            f"Loaded genome: **{selected_genome.name}** (`{selected_genome.accession or selected_genome.record_id}`) · "
            f"{selected_genome.length:,} bp · GC {selected_genome.gc_content:.1f}% · "
            f"{len(selected_genome.features)} canonical features ({selected_genome.source_format})"
        )
    else:
        idx = st.selectbox(
            f"Select genome to analyze ({len(candidate_genomes)} loaded)",
            options=list(range(len(candidate_genomes))),
            format_func=lambda i: (
                f"{candidate_genomes[i].accession or candidate_genomes[i].record_id} · "
                f"{candidate_genomes[i].name[:40]} · {candidate_genomes[i].length:,} bp · "
                f"{len(candidate_genomes[i].features)} features"
            ),
            key=f"{K}genome_select",
        )
        selected_genome = candidate_genomes[idx]

    if selected_genome.length > MAX_GENOME_BP:
        st.error(
            f"{selected_genome.record_id}: {selected_genome.length:,} bp exceeds the smAUG limit of "
            f"{MAX_GENOME_BP:,} bp. smAUG is designed for mitochondrial genomes."
        )
        return
    genome_fp = _genome_fingerprint(selected_genome)
    if st.session_state.get(f"{K}result_fp") not in (None, genome_fp):
        # Another genome is selected now: results of the previous one must not be shown as its own
        for k in ("result", "circ_svg", "host_svg", "result_fp", "derived"):
            st.session_state.pop(f"{K}{k}", None)

    # ------------------------------------------------------------------
    # 2. Detection & BLAST Parameters
    # ------------------------------------------------------------------
    st.markdown("### 2. Hidden ORF Detection & Remote BLAST Settings")
    p1, p2, p3, p4 = st.columns([2, 2.5, 1, 1])

    preset_key = p1.selectbox(
        "Detection Preset",
        options=["mdp", "standard", "strict", "custom"],
        format_func=lambda k: PRESETS[k]["label"] if k in PRESETS else "Custom parameters",
        index=0,
        key=f"{K}preset",
    )

    codes = list_genetic_codes()
    code_ids = [tid for tid, _, _, _ in codes]
    code_labels = {tid: f"Table {tid} — {name}" for tid, name, _, _ in codes}
    default_code = selected_genome.genetic_code if selected_genome.genetic_code in code_ids else 2
    genetic_code = p2.selectbox(
        "Mitochondrial Genetic Code",
        options=code_ids,
        format_func=lambda tid: code_labels[tid],
        index=code_ids.index(default_code),
        key=f"{K}gcode",
    )

    base_cfg = AnalysisConfig.from_preset(
        "mdp" if preset_key == "custom" else preset_key,
        genetic_code=genetic_code,
    )
    min_aa = int(p3.number_input("Min aa", min_value=5, max_value=500, value=base_cfg.min_aa, key=f"{K}min_aa_{preset_key}"))
    max_aa = int(p4.number_input("Max aa", min_value=15, max_value=3000, value=base_cfg.max_aa, key=f"{K}max_aa_{preset_key}"))

    if preset_key in PRESETS:
        st.caption(PRESETS[preset_key]["description"])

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
            value=(selected_genome.topology != "linear"),
            key=f"{K}circular",
        )

    with st.expander("🌐 Remote NCBI BLAST Annotation (HTTP QBLAST — no local DB required)", expanded=False):
        enable_blast = st.checkbox(
            "Run remote NCBI BLAST on top prioritized hidden ORFs",
            value=False,
            key=f"{K}blast_on",
            help="Queries NCBI QBLAST servers directly via HTTP with short-peptide tuning (WORD_SIZE=2, PAM30) and local disk caching.",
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
    if enable_blast:
        choice = bg.controls(
            "smaug",
            default_background=True,
            hint="Remote BLAST follows NCBI's usage rules and takes minutes: in the background the job keeps "
                 "running on the server, is listed in 📋 My Jobs and can e-mail you when it finishes.",
        )
    run_btn = st.button(
        "🚀 Run SMAUG Analysis", type="primary", key=f"{K}run_btn", use_container_width=True,
        disabled=choice is not None and not choice.ok,
    )

    # ------------------------------------------------------------------
    # 3. Execute Pipeline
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

    _render_results()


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
    stem = common_files.safe_filename(genome.accession or genome.record_id or "smaug", "smaug")

    st.divider()
    for w in result.warnings:
        st.warning(w)

    # KPI Summary Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Genome Length", f"{genome.length:,} bp", f"GC {genome.gc_content:.1f}%")
    k2.metric("Canonical Genes", len(genome.features), f"Code Table {result.config.genetic_code}")
    k3.metric("Hidden ORFs", len(orfs), f"{result.config.min_aa}–{result.config.max_aa} aa")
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
                    "Curated MDP": o.known_mdp_match or "",
                    "Top BLAST Hit": (
                        f"{o.top_blast_hit.accession} ({o.top_blast_hit.identity_pct:.0f}%, E={o.top_blast_hit.evalue:.1e})"
                        if o.top_blast_hit
                        else o.blast_status
                    ),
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
