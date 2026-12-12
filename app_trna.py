import base64
import hashlib
import io
import os
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from Bio import SeqIO
from Bio.Seq import Seq

from common import bg, workspace
from common.genes import canonical as canonical_gene, feature_name, infer_leu_ser_anticodons
from common.rna_analysis import (
    build_supplement_html,
    build_trna_supplement_pages,
    detect_rna_tools,
    export_svgs_zip,
    find_ncrna_cm_dir,
    fold_rna_structure,
    prepare_svg_for_display,
    render_simple_structure_svg,
    render_supplement_pdf,
    run_locarna_analysis,
    svg_for_download,
    trna_sort_key,
)

AC_POS_RE = re.compile(r"pos:(?:complement\()?(\d+)\.\.(\d+)")
AC_SEQ_RE = re.compile(r"seq:\s*([ACGTUacgtu]{3})")


# ==============================================================================
# 1. COMPATIBLE FOLDING & FALLBACK WRAPPERS
# ==============================================================================
def generate_python_fallback_svg(sequence: str, dot_bracket: str = "") -> str:
    """Fallback 2D layout generator using pure Python when RNAplot is unavailable."""
    return render_simple_structure_svg(sequence, dot_bracket)


def run_vienna_pipeline(
    sequence: str, rnafold_bin: str | None = None, rnaplot_bin: str | None = None
) -> tuple[str, float, str, str]:
    """Run ViennaRNA MFE folding (RNAfold + RNAplot) and return (dot_bracket, mfe, svg, log_msg)."""
    res = fold_rna_structure(sequence, rna_type="tRNA", method="mfe")
    return res["structure"], res["mfe"], res["svg"], res["log"]


# ==============================================================================
# 2. FILE PARSERS (GENBANK AND GFF3 + FASTA) WITH CANONICAL GENE NAMES
# ==============================================================================
def _extract_anticodon_info(feat, seq: str) -> tuple[str, str | None]:
    """Return (anticodon_3nt, RNAfold_constraint_or_None) from a Biopython tRNA feature."""
    ac_text = " ".join(str(v) for v in feat.qualifiers.get("anticodon", []))
    ac_seq = ""
    m_seq = AC_SEQ_RE.search(ac_text)
    if m_seq:
        ac_seq = m_seq.group(1).upper().replace("T", "U")
    elif feat.qualifiers.get("inferred_anticodon"):
        ac_seq = str(feat.qualifiers["inferred_anticodon"][0]).upper().replace("T", "U")

    constraint = None
    m_pos = AC_POS_RE.search(ac_text)
    if m_pos and seq:
        a, b = int(m_pos.group(1)), int(m_pos.group(2))
        start, end = int(feat.location.start) + 1, int(feat.location.end)
        off = (end - b) if feat.location.strand == -1 else (a - start)
        if 0 <= off < len(seq) - 2:
            if not ac_seq:
                ac_seq = seq[off:off + 3].upper().replace("T", "U")
            lo, hi = max(0, off - 2), min(len(seq), off + 5)
            constraint = "." * lo + "x" * (hi - lo) + "." * (len(seq) - hi)
    return ac_seq, constraint


def parse_genbank(file_bytes: bytes, filename: str = "") -> list[dict]:
    """Parse GenBank files and extract tRNA features with canonical gene names & anticodons."""
    records = []
    text_stream = io.StringIO(file_bytes.decode("utf-8", errors="ignore"))

    for record in SeqIO.parse(text_stream, "genbank"):
        try:
            infer_leu_ser_anticodons(record)
        except Exception:
            pass
        organism = str(record.annotations.get("organism", "") or "").strip()
        if not organism or organism == ".":
            organism = (
                record.id
                if record.id and record.id != "unknown"
                else (os.path.splitext(filename)[0].replace("_", " ").strip() or "Unknown Organism")
            )

        for feature in record.features:
            if "trna" not in feature.type.lower():
                continue
            raw_parts = [
                str(v)
                for k in ["product", "gene", "label", "note"]
                if k in feature.qualifiers
                for v in feature.qualifiers[k]
            ]
            label = " | ".join(raw_parts) if raw_parts else "tRNA"
            canon = feature_name(feature) or canonical_gene(label, "trna") or "tRNA"
            seq = str(feature.extract(record.seq))
            anticodon, constraint = _extract_anticodon_info(feature, seq)
            strand = "+" if (feature.location.strand or 1) >= 0 else "-"

            records.append({
                "species": organism,
                "record_id": record.id,
                "gene": canon,
                "name": label,
                "anticodon": anticodon,
                "constraint": constraint,
                "start": int(feature.location.start) + 1,
                "end": int(feature.location.end),
                "strand": strand,
                "sequence": seq,
            })
    return records


def _gff_canonical_trna(attributes: str) -> str:
    """Extract a canonical tRNA gene name (e.g. trnF) from a GFF3 attributes string."""
    attrs: dict[str, str] = {}
    for pair in attributes.split(";"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            attrs[k.strip().lower()] = v.strip()
    for key in ("gene", "product", "name", "label", "note", "id"):
        val = attrs.get(key, "")
        if val:
            c = canonical_gene(val, "trna")
            if c.startswith("trn"):
                return c
    return attrs.get("name") or attrs.get("gene") or attrs.get("product") or "tRNA"


def parse_gff3_with_fasta(
    gff_bytes: bytes, fasta_bytes: bytes | None = None, filename: str = ""
) -> list[dict]:
    """Parse GFF3 files and extract tRNA features using embedded or external FASTA sequences."""
    records = []
    gff_text = gff_bytes.decode("utf-8", errors="ignore")
    fasta_dict: dict[str, str] = {}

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

    fallback_org = (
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

            organism = fallback_org if fallback_org != "Unknown Organism" else seqid.replace("_", " ").strip()
            canon = _gff_canonical_trna(attributes)
            records.append({
                "species": organism,
                "record_id": seqid,
                "gene": canon,
                "name": attributes[:40] + "..." if len(attributes) > 40 else attributes,
                "anticodon": "",
                "constraint": None,
                "start": start_pos,
                "end": end_pos,
                "strand": strand,
                "sequence": seq,
            })
    return records


# ==============================================================================
# 3. BATCH FOLDING & BACKGROUND JOB ENTRYPOINTS (common.bg)
# ==============================================================================
def fold_trna_batch(
    trna_rows: list[dict],
    method: str = "auto",
    threads: int = 4,
    progress=None,
) -> list[dict]:
    """Fold a list of extracted tRNA records using CM-guided or ViennaRNA MFE folding."""
    step = progress or (lambda _f, _t: None)
    cm_dir = find_ncrna_cm_dir() if method in ("auto", "cm") else None
    n = len(trna_rows)
    if n == 0:
        return []

    def _one(row: dict) -> dict:
        res = fold_rna_structure(
            row.get("sequence", ""),
            gene_name=row.get("gene", ""),
            rna_type="tRNA",
            method=method,
            cm_dir=cm_dir,
            constraint=row.get("constraint"),
        )
        return {
            **row,
            "structure": res["structure"],
            "mfe": res["mfe"],
            "svg": res["svg"],
            "method": res["method"],
            "log": res["log"],
        }

    out: list[dict] = [{}] * n
    with ThreadPoolExecutor(max_workers=max(1, min(threads, n))) as ex:
        futures = {ex.submit(_one, row): idx for idx, row in enumerate(trna_rows)}
        done_count = 0
        for fut, idx in list(futures.items()):
            out[idx] = fut.result()
            done_count += 1
            if done_count % 5 == 0 or done_count == n:
                step(done_count / n, f"Folded {done_count}/{n} tRNAs")
    return out


def fold_trna_job(trna_rows: list[dict], method: str = "auto", progress=None) -> dict:
    """Background worker entrypoint (common.bg) for folding many tRNAs."""
    folded = fold_trna_batch(trna_rows, method=method, progress=progress)
    return {"kind": "fold", "extracted": trna_rows, "folded": folded}


def locarna_trna_batch_job(
    gene_groups: dict[str, list[dict]],
    linkage_method: str = "average",
    show_heatmap: bool = True,
    max_gap_frac: float = 0.5,
    italic_labels: bool = True,
    extracted_all: list[dict] | None = None,
    progress=None,
) -> dict:
    """Background worker entrypoint (common.bg) for batch LocARNA consensus + dendrograms."""
    step = progress or (lambda _f, _t: None)
    results: dict[str, dict] = {}
    genes = list(gene_groups.keys())
    total = max(1, len(genes))
    for i, gene in enumerate(genes):
        step(i / total, f"LocARNA: {gene} ({i + 1}/{total})")
        recs = gene_groups[gene]
        res = run_locarna_analysis(
            recs,
            label_key="label",
            seq_key="sequence",
            title=gene,
            linkage_method=linkage_method,
            show_heatmap=show_heatmap,
            max_gap_frac=max_gap_frac,
            italic_labels=italic_labels,
        )
        res["gene"] = gene
        results[gene] = res
    step(1.0, "Done")
    return {"kind": "locarna", "results": results, "extracted": extracted_all or []}


def _apply_trna_bg_job(result: dict) -> None:
    """Load finished background tRNA job results into session_state."""
    if not isinstance(result, dict):
        return
    if result.get("extracted") and not st.session_state.get("trna_extracted"):
        st.session_state["trna_extracted"] = result["extracted"]
    if result.get("kind") == "fold":
        st.session_state["trna_folded"] = result.get("folded", [])
    elif result.get("kind") == "locarna":
        store = st.session_state.setdefault("trna_locarna_results", {})
        store.update(result.get("results", {}))


# ==============================================================================
# 4. BASE64 SVG RENDERER FOR STREAMLIT
# ==============================================================================
def render_svg_html(svg_str: str, max_width: int = 380):
    """Render an SVG string as Base64 data URI inside Streamlit."""
    if not svg_str:
        st.error("No SVG content available.")
        return
    clean = prepare_svg_for_display(svg_str)
    b64 = base64.b64encode(clean.encode("utf-8")).decode("utf-8")
    html_code = (
        '<div style="display:flex; justify-content:center; align-items:center; '
        'background:#ffffff; border:1px solid #e2e8f0; border-radius:6px; padding:6px;">'
        f'<img src="data:image/svg+xml;base64,{b64}" '
        f'style="width:100%; max-width:{max_width}px; height:auto; object-fit:contain;"/>'
        "</div>"
    )
    st.markdown(html_code, unsafe_allow_html=True)


def _species_display_label(row: dict, multi_acc_species: set[str]) -> str:
    sp = row.get("species", "Unknown")
    rid = row.get("record_id", "")
    if sp in multi_acc_species and rid and rid not in sp:
        return f"{sp} ({rid})"
    return sp


# ==============================================================================
# 5. STREAMLIT INTERFACE (UI)
# ==============================================================================
def render_trna_module():
    st.title("🧬 tRNA Secondary Structure, Consensus & LocARNA Pipeline")
    st.caption(
        "Predict individual cloverleaf structures (Infernal CM-guided or ViennaRNA MFE), "
        "compute LocARNA structural alignments with consensus 2D drawings & dendrograms, "
        "and export publication-ready single-page or per-species supplementary PDF plates."
    )

    tools = detect_rna_tools()
    cm_dir = find_ncrna_cm_dir()

    # Compact Tool Detection Status bar
    c_t1, c_t2, c_t3, c_t4 = st.columns(4)
    c_t1.markdown(
        f"{'🟢' if tools['RNAfold'] else '🔴'} **ViennaRNA** (`RNAfold`/`RNAplot`)"
    )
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

    bg.watch("trna", _apply_trna_bg_job)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        uploaded_annot = workspace.uploader(
            "1. Upload GenBank (.gb, .gbk) or GFF3 (.gff, .gff3)",
            type=["gb", "gbk", "gff", "gff3"],
            accept_multiple_files=True,
            key="trna_annot_up",
        )
    with col2:
        uploaded_fasta = st.file_uploader(
            "2. (Optional for GFF3) Upload Genome FASTA (.fasta, .fa)",
            type=["fasta", "fa", "fna"],
            key="trna_fasta_up",
            help="Upload the matching FASTA file if your GFF3 file lacks an embedded ##FASTA section.",
        )

    fasta_bytes = uploaded_fasta.getvalue() if uploaded_fasta else None

    if uploaded_annot:
        sig_h = hashlib.md5()
        for f in uploaded_annot:
            sig_h.update(f.name.encode("utf-8", "ignore"))
            sig_h.update(str(len(f.getvalue())).encode("ascii"))
        if fasta_bytes:
            sig_h.update(str(len(fasta_bytes)).encode("ascii"))
        upload_sig = sig_h.hexdigest()

        if st.session_state.get("trna_upload_sig") != upload_sig:
            all_trnas: list[dict] = []
            for file in uploaded_annot:
                file_bytes = file.getvalue()
                fname = file.name
                if fname.lower().endswith((".gb", ".gbk")):
                    parsed = parse_genbank(file_bytes, filename=fname)
                else:
                    parsed = parse_gff3_with_fasta(
                        file_bytes, fasta_bytes=fasta_bytes, filename=fname
                    )
                all_trnas.extend(parsed)
            st.session_state["trna_upload_sig"] = upload_sig
            st.session_state["trna_extracted"] = all_trnas
            st.session_state["trna_folded"] = []
            st.session_state["trna_locarna_results"] = {}
            st.session_state.pop("trna_pdf_cache", None)

    all_trnas = st.session_state.get("trna_extracted", [])
    if not all_trnas:
        if uploaded_annot:
            st.error("No tRNA annotations were found in the uploaded files.")
        else:
            st.info(
                "Upload one or more annotated mitochondrial genomes (GenBank / GFF3) "
                "or select genomes from the 📁 Workspace to begin."
            )
        return

    df = pd.DataFrame(all_trnas)
    df["seq_len"] = df["sequence"].apply(len)
    species_list = list(dict.fromkeys(df["species"].tolist()))
    unique_genes = sorted(df["gene"].unique().tolist(), key=lambda g: trna_sort_key(g))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Species / Genomes", len(species_list))
    m2.metric("Extracted tRNAs", len(df))
    m3.metric("Distinct tRNA Genes", len(unique_genes))
    m4.metric("Folded Structures", len(st.session_state.get("trna_folded", [])))

    with st.expander(f"📊 Extracted tRNA Annotations Table ({len(df)} records)", expanded=False):
        show_cols = [c for c in ["species", "record_id", "gene", "anticodon", "start", "end", "strand", "seq_len", "name"] if c in df.columns]
        st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    missing_seqs = df[df["seq_len"] == 0]
    if not missing_seqs.empty:
        st.warning(
            f"⚠️ {len(missing_seqs)} tRNA(s) have sequence length 0. "
            "Please upload the corresponding FASTA file if using GFF3."
        )

    tab_ind, tab_cons, tab_pdf = st.tabs([
        "🧬 1. Individual 2D Structures",
        "🧩 2. Consensus Structures & LocARNA Dendrogram",
        "📄 3. Publication Supplement (PDF Plate)",
    ])

    # ==========================================================================
    # TAB 1: INDIVIDUAL 2D STRUCTURES
    # ==========================================================================
    with tab_ind:
        st.subheader("Predict Individual tRNA Secondary Structures")
        c_m1, c_m2 = st.columns([2, 2])
        has_cm = bool(tools["cmalign"] and cm_dir)
        fold_method_label = c_m1.radio(
            "Folding method:",
            [
                "Infernal CM-guided cloverleaf (MITOS models — recommended)"
                if has_cm
                else "ViennaRNA MFE (RNAfold)",
                "ViennaRNA MFE (RNAfold)",
            ]
            if has_cm
            else ["ViennaRNA MFE (RNAfold)"],
            horizontal=True,
            key="trna_fold_method",
        )
        fold_method = "cm" if "CM-guided" in fold_method_label else "mfe"
        view_mode = c_m2.radio(
            "Display layout:",
            ["Compact grid (4 per row)", "Detailed expanders"],
            horizontal=True,
            key="trna_view_mode",
        )

        valid_rows = [r for r in all_trnas if r.get("sequence")]
        choice = bg.controls(
            "trna",
            default_background=len(valid_rows) > 88,
            hint="Folding takes ~0.2–0.5 s per tRNA (~5–10 s per species).",
        )

        if st.button("🚀 Process & Generate 2D Structures", type="primary", disabled=not choice.ok):
            if choice.background:
                bg.submit(
                    "trna",
                    "app_trna:fold_trna_job",
                    dict(trna_rows=valid_rows, method=fold_method),
                    label=f"{len(valid_rows)} tRNAs ({len(species_list)} species)",
                    email=choice.email,
                )
            bar = st.progress(0.0, "Folding tRNAs…")
            folded = fold_trna_batch(
                valid_rows,
                method=fold_method,
                progress=lambda f, t: bar.progress(min(1.0, f), text=t),
            )
            bar.empty()
            st.session_state["trna_folded"] = folded
            st.session_state.pop("trna_pdf_cache", None)
            st.success(f"Generated {len(folded)} tRNA secondary structures across {len(species_list)} species.")

        folded_items = st.session_state.get("trna_folded", [])
        if folded_items:
            if st.session_state.get("bg_loaded_trna"):
                bg.loaded_caption("trna")

            st.markdown("---")
            f_c1, f_c2 = st.columns(2)
            sel_species = f_c1.selectbox(
                "Filter by species:",
                ["All species"] + species_list,
                key="trna_filter_sp",
            )
            sel_gene = f_c2.selectbox(
                "Filter by tRNA gene:",
                ["All genes"] + unique_genes,
                key="trna_filter_gene",
            )

            shown = [
                it for it in folded_items
                if (sel_species == "All species" or it["species"] == sel_species)
                and (sel_gene == "All genes" or it["gene"] == sel_gene)
            ]
            shown.sort(key=lambda x: (x["species"], trna_sort_key(x["gene"], x["start"])))

            if view_mode.startswith("Compact"):
                per_row = 4
                for k in range(0, len(shown), per_row):
                    cols_ui = st.columns(per_row)
                    for col_i, (col, item) in enumerate(zip(cols_ui, shown[k : k + per_row])):
                        with col:
                            ac_tag = f" ({item['anticodon']})" if item.get("anticodon") else ""
                            st.markdown(f"**{item['gene']}{ac_tag}** · *{item['species']}*")
                            render_svg_html(item["svg"], max_width=320)
                            st.caption(
                                f"{len(item['sequence'])} nt · ΔG `{item['mfe']:.2f}` kcal/mol · "
                                f"{item['start']}–{item['end']} ({item['strand']})"
                            )
                            st.download_button(
                                label="📥 SVG",
                                data=svg_for_download(item["svg"]),
                                file_name=f"{item['species'].replace(' ', '_')}_{item['gene']}_{item['start']}.svg",
                                mime="image/svg+xml",
                                key=f"dl_grid_{k + col_i}_{item['gene']}_{item['start']}",
                                on_click="ignore",
                            )
            else:
                for idx, item in enumerate(shown):
                    ac_tag = f" ({item['anticodon']})" if item.get("anticodon") else ""
                    with st.expander(
                        f"📌 {item['species']} — {item['gene']}{ac_tag} ({item['start']}-{item['end']} | {item['strand']})",
                        expanded=(idx < 6),
                    ):
                        col_img, col_info = st.columns([1, 1])
                        with col_img:
                            render_svg_html(item["svg"], max_width=380)
                        with col_info:
                            st.markdown(f"**Canonical Gene:** `{item['gene']}` ({item['name']})")
                            if item.get("anticodon"):
                                st.markdown(f"**Anticodon:** `{item['anticodon']}`")
                            st.markdown(f"**Length:** {len(item['sequence'])} nt")
                            st.markdown(f"**Free Energy (ΔG):** `{item['mfe']:.2f} kcal/mol`")
                            st.markdown(f"**Method:** {item.get('method', '')}")
                            st.markdown("**Dot-Bracket Structure:**")
                            st.code(item.get("structure") or "N/A", language="text")
                            if item.get("svg"):
                                st.download_button(
                                    label="📥 Download SVG",
                                    data=svg_for_download(item["svg"]),
                                    file_name=f"tRNA_{item['gene']}_{item['start']}_{item['end']}.svg",
                                    mime="image/svg+xml",
                                    key=f"dl_exp_{idx}_{item['start']}",
                                    on_click="ignore",
                                )

    # ==========================================================================
    # TAB 2: CONSENSUS STRUCTURES & LOCARNA DENDROGRAM
    # ==========================================================================
    with tab_cons:
        st.subheader("LocARNA Structural Alignment, Consensus 2D Structure & Dendrogram")
        st.caption(
            "LocARNA (`mlocarna`) simultaneously aligns sequence and secondary structure, "
            "computes the RNAalifold consensus structure with conservation & base-pair covariation, "
            "and constructs a structural similarity dendrogram."
        )

        # Group by canonical gene to find genes shared across >= 2 sequences
        by_gene: dict[str, list[dict]] = {}
        for r in all_trnas:
            if r.get("sequence"):
                by_gene.setdefault(r["gene"], []).append(r)
        shared_genes = sorted(
            [g for g, lst in by_gene.items() if len(lst) >= 2],
            key=lambda g: trna_sort_key(g),
        )

        # Detect species with multiple record_ids so labels stay unique
        sp_rids: dict[str, set[str]] = {}
        for r in all_trnas:
            sp_rids.setdefault(r["species"], set()).add(r.get("record_id", ""))
        multi_acc_sp = {sp for sp, rids in sp_rids.items() if len(rids) > 1}

        mode_opts = []
        if shared_genes:
            mode_opts.append("Single tRNA gene across species (Consensus + Dendrogram)")
            mode_opts.append(f"Batch: ALL shared tRNA genes ({len(shared_genes)} genes -> Consensus Plate)")
        mode_opts.append("Within one species: cluster all tRNAs by structure (LocARNA Dendrogram)")

        loc_mode = st.radio("LocARNA Analysis Scope:", mode_opts, key="trna_loc_scope")

        o1, o2, o3 = st.columns(3)
        linkage_method = o1.selectbox(
            "Dendrogram clustering:",
            ["average", "complete", "single"],
            format_func=lambda m: {"average": "UPGMA (average)", "complete": "Complete linkage", "single": "Single linkage"}[m],
            key="trna_loc_link",
        )
        show_heatmap = o2.checkbox("Show pairwise similarity heatmap", value=True, key="trna_loc_hm")
        max_gap_frac = o3.slider(
            "Consensus max gap fraction per column:",
            min_value=0.1, max_value=0.9, value=0.5, step=0.05,
            key="trna_loc_gap",
            help="Alignment columns with more gaps than this threshold are omitted from the consensus 2D drawing.",
        )

        if loc_mode.startswith("Single tRNA gene"):
            target_gene = st.selectbox(
                "Select tRNA gene:",
                shared_genes,
                format_func=lambda g: f"{g} ({len(by_gene[g])} sequences)",
                key="trna_loc_gene",
            )
            if st.button(f"🧬 Run LocARNA Consensus & Dendrogram ({target_gene})", type="primary", key="trna_run_loc_one"):
                recs = [
                    {
                        "label": _species_display_label(r, multi_acc_sp),
                        "sequence": r["sequence"],
                    }
                    for r in by_gene[target_gene]
                ]
                with st.spinner(f"Running LocARNA structural alignment for {target_gene} ({len(recs)} sequences)…"):
                    res = run_locarna_analysis(
                        recs,
                        title=f"{target_gene} Consensus",
                        linkage_method=linkage_method,
                        show_heatmap=show_heatmap,
                        max_gap_frac=max_gap_frac,
                        italic_labels=True,
                    )
                if res.get("error"):
                    st.error(res["error"])
                else:
                    res["gene"] = target_gene
                    st.session_state.setdefault("trna_locarna_results", {})[target_gene] = res
                    st.session_state["trna_locarna_active"] = target_gene
                    st.session_state.pop("trna_pdf_cache", None)

        elif loc_mode.startswith("Batch:"):
            sel_batch_genes = st.multiselect(
                "Genes to include in batch consensus:",
                shared_genes,
                default=shared_genes,
                key="trna_loc_batch_genes",
            )
            gene_groups = {
                g: [
                    {"label": _species_display_label(r, multi_acc_sp), "sequence": r["sequence"]}
                    for r in by_gene[g]
                ]
                for g in sel_batch_genes
            }
            bg_c = bg.controls(
                "trna",
                default_background=len(sel_batch_genes) * len(species_list) > 250,
                hint="Batch LocARNA runs mlocarna for every selected tRNA gene across all species.",
            )
            if st.button(
                f"🚀 Run Batch LocARNA Consensus ({len(sel_batch_genes)} tRNA genes)",
                type="primary",
                disabled=(not sel_batch_genes or not bg_c.ok),
                key="trna_run_loc_batch",
            ):
                if bg_c.background:
                    bg.submit(
                        "trna",
                        "app_trna:locarna_trna_batch_job",
                        dict(
                            gene_groups=gene_groups,
                            linkage_method=linkage_method,
                            show_heatmap=show_heatmap,
                            max_gap_frac=max_gap_frac,
                            italic_labels=True,
                            extracted_all=all_trnas,
                        ),
                        label=f"Batch LocARNA ({len(sel_batch_genes)} tRNA genes, {len(species_list)} species)",
                        email=bg_c.email,
                    )
                bar = st.progress(0.0, "Starting batch LocARNA…")
                store = st.session_state.setdefault("trna_locarna_results", {})
                for i, g in enumerate(sel_batch_genes):
                    bar.progress(i / max(1, len(sel_batch_genes)), f"LocARNA: {g} ({i + 1}/{len(sel_batch_genes)})")
                    res = run_locarna_analysis(
                        gene_groups[g],
                        title=f"{g} Consensus",
                        linkage_method=linkage_method,
                        show_heatmap=show_heatmap,
                        max_gap_frac=max_gap_frac,
                        italic_labels=True,
                    )
                    if not res.get("error"):
                        res["gene"] = g
                        store[g] = res
                bar.empty()
                if sel_batch_genes and sel_batch_genes[0] in store:
                    st.session_state["trna_locarna_active"] = sel_batch_genes[0]
                st.session_state.pop("trna_pdf_cache", None)
                st.success(f"Computed LocARNA consensus structures & dendrograms for {len(store)} tRNA gene(s).")

        else:
            sp_pick = st.selectbox("Select species:", species_list, key="trna_loc_sp_pick")
            sp_rows = sorted(
                [r for r in all_trnas if r["species"] == sp_pick and r.get("sequence")],
                key=lambda x: trna_sort_key(x["gene"], x["start"]),
            )
            if st.button(
                f"🌳 Cluster all tRNAs of {sp_pick} with LocARNA ({len(sp_rows)} tRNAs)",
                type="primary",
                disabled=len(sp_rows) < 2,
                key="trna_run_loc_within",
            ):
                recs = [
                    {
                        "label": f"{r['gene']} ({r['anticodon']})" if r.get("anticodon") else r["gene"],
                        "sequence": r["sequence"],
                    }
                    for r in sp_rows
                ]
                with st.spinner(f"Running LocARNA across {len(recs)} tRNAs of {sp_pick}…"):
                    res = run_locarna_analysis(
                        recs,
                        title=f"All tRNAs — {sp_pick}",
                        linkage_method=linkage_method,
                        show_heatmap=show_heatmap,
                        max_gap_frac=max_gap_frac,
                        italic_labels=False,
                    )
                if res.get("error"):
                    st.error(res["error"])
                else:
                    key_name = f"All tRNAs ({sp_pick})"
                    res["gene"] = key_name
                    st.session_state.setdefault("trna_locarna_results", {})[key_name] = res
                    st.session_state["trna_locarna_active"] = key_name
                    st.session_state.pop("trna_pdf_cache", None)

        # Display LocARNA / Consensus Results
        loc_store: dict[str, dict] = st.session_state.get("trna_locarna_results", {})
        if loc_store:
            st.markdown("---")
            res_keys = sorted(loc_store.keys(), key=lambda k: trna_sort_key(k))

            # Batch overview table when multiple genes were analyzed
            if len(res_keys) > 1:
                st.markdown(f"### 📋 Consensus Summary ({len(res_keys)} analyses)")
                sum_rows = []
                for k in res_keys:
                    st_d = loc_store[k].get("consensus", {}).get("stats", {})
                    sum_rows.append({
                        "Analysis / Gene": k,
                        "Engine": loc_store[k].get("engine", ""),
                        "N seqs": st_d.get("n_seqs", 0),
                        "Consensus nt": st_d.get("consensus_length", 0),
                        "Mean Conservation (%)": st_d.get("mean_conservation_pct", 0.0),
                        "Base Pairs": st_d.get("total_pairs", 0),
                        "Compensatory": st_d.get("compensatory_pairs", 0),
                        "Consistent": st_d.get("consistent_pairs", 0),
                        "Consensus MFE": st_d.get("consensus_mfe"),
                    })
                st.dataframe(pd.DataFrame(sum_rows), hide_index=True, use_container_width=True)

            active_default = st.session_state.get("trna_locarna_active", res_keys[0])
            if active_default not in res_keys:
                active_default = res_keys[0]
            inspect_key = st.selectbox(
                "Inspect detailed Consensus Structure & LocARNA Dendrogram:",
                res_keys,
                index=res_keys.index(active_default),
                key="trna_loc_inspect",
            )
            res = loc_store[inspect_key]

            for w in res.get("warnings", []):
                st.warning(w)

            st_d = res.get("consensus", {}).get("stats", {})
            st.caption(f"Engine: **{res.get('engine', '')}** · Matrix: {res.get('matrix_kind', '')}")
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Sequences", st_d.get("n_seqs", 0))
            mc2.metric("Consensus Length", f"{st_d.get('consensus_length', 0)} nt")
            mc3.metric("Mean Conservation", f"{st_d.get('mean_conservation_pct', 0):.1f}%")
            mc4.metric(
                "Covarying Pairs",
                f"{st_d.get('compensatory_pairs', 0) + st_d.get('consistent_pairs', 0)} / {st_d.get('total_pairs', 0)}",
            )
            mfe_v = st_d.get("consensus_mfe")
            mc5.metric("Consensus ΔG", f"{mfe_v:.2f} kcal/mol" if mfe_v is not None else "N/A")

            col_cs, col_dn = st.columns([1, 1.15])
            safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", inspect_key).strip("_") or "trna"

            with col_cs:
                st.markdown("#### 🧬 Consensus Secondary Structure")
                render_svg_html(res["consensus_svg"], max_width=560)
                st.download_button(
                    "📥 Download Consensus SVG",
                    data=svg_for_download(res["consensus_svg"]),
                    file_name=f"{safe_stem}_consensus.svg",
                    mime="image/svg+xml",
                    key=f"dl_trna_cons_svg_{safe_stem}",
                    on_click="ignore",
                )
                with st.expander("Consensus sequence & dot-bracket", expanded=False):
                    cons_obj = res["consensus"]
                    st.code(f">{inspect_key}_consensus\n{cons_obj['consensus_seq']}\n{cons_obj['consensus_db']}", language="text")

            with col_dn:
                st.markdown("#### 🌳 LocARNA Structural Dendrogram")
                if res.get("dendrogram_png"):
                    st.image(res["dendrogram_png"], use_container_width=True)
                elif res.get("dendrogram_svg"):
                    render_svg_html(res["dendrogram_svg"], max_width=640)

                dc1, dc2, dc3 = st.columns(3)
                if res.get("dendrogram_svg"):
                    dc1.download_button(
                        "📥 Dendrogram SVG",
                        data=svg_for_download(res["dendrogram_svg"]),
                        file_name=f"{safe_stem}_locarna_dendrogram.svg",
                        mime="image/svg+xml",
                        key=f"dl_trna_dend_svg_{safe_stem}",
                        on_click="ignore",
                    )
                if res.get("dendrogram_png"):
                    dc2.download_button(
                        "📥 Dendrogram PNG",
                        data=res["dendrogram_png"],
                        file_name=f"{safe_stem}_locarna_dendrogram.png",
                        mime="image/png",
                        key=f"dl_trna_dend_png_{safe_stem}",
                        on_click="ignore",
                    )
                if res.get("newick"):
                    dc3.download_button(
                        "📥 Newick (.nwk)",
                        data=res["newick"],
                        file_name=f"{safe_stem}_locarna.nwk",
                        mime="text/plain",
                        key=f"dl_trna_nwk_{safe_stem}",
                        on_click="ignore",
                    )

            with st.expander("📄 Structural Alignment (Clustal / Stockholm) & Score Matrix", expanded=False):
                ea1, ea2, ea3 = st.columns(3)
                ea1.download_button(
                    "📥 Clustal (.aln)",
                    data=res.get("clustal_aln", ""),
                    file_name=f"{safe_stem}_locarna.aln",
                    mime="text/plain",
                    key=f"dl_trna_aln_{safe_stem}",
                    on_click="ignore",
                )
                ea2.download_button(
                    "📥 Stockholm (.stk)",
                    data=res.get("stockholm_stk", ""),
                    file_name=f"{safe_stem}_locarna.stk",
                    mime="text/plain",
                    key=f"dl_trna_stk_{safe_stem}",
                    on_click="ignore",
                )
                mat_df = pd.DataFrame(res["score_matrix"], index=res["labels"], columns=res["labels"])
                ea3.download_button(
                    "📥 Matrix (.tsv)",
                    data=mat_df.to_csv(sep="\t"),
                    file_name=f"{safe_stem}_locarna_matrix.tsv",
                    mime="text/tab-separated-values",
                    key=f"dl_trna_mat_{safe_stem}",
                    on_click="ignore",
                )
                st.code(res.get("clustal_aln", "")[:6000], language="text")
                st.dataframe(mat_df, use_container_width=True)

    # ==========================================================================
    # TAB 3: PUBLICATION SUPPLEMENT (MULTI-PAGE PDF PLATE)
    # ==========================================================================
    with tab_pdf:
        st.subheader("Publication-Ready Supplementary Plates & Multi-Page PDF")
        st.caption(
            "Organize all tRNA structures onto a single publication page, or automatically generate "
            "one page per species with all of its tRNAs (plus optional consensus plate & LocARNA dendrograms) "
            "and download all pages as a single vector PDF."
        )

        folded_items = st.session_state.get("trna_folded", [])
        loc_store = st.session_state.get("trna_locarna_results", {})

        if not folded_items and not loc_store:
            st.info(
                "Generate individual 2D structures in **Tab 1** and/or consensus structures in **Tab 2** "
                "first to build the publication supplementary PDF."
            )
        else:
            p1, p2, p3, p4 = st.columns(4)
            default_mode_idx = 0 if len(species_list) > 1 else 1
            layout_label = p1.selectbox(
                "Page organization:",
                [
                    "One page per species (all tRNAs of each species)",
                    "All structures on one single page",
                    "Consensus & LocARNA plates only",
                ],
                index=default_mode_idx if folded_items else 2,
                key="trna_suppl_layout",
            )
            layout_mode = (
                "per_species"
                if layout_label.startswith("One page")
                else ("single_page" if layout_label.startswith("All structures") else "consensus_only")
            )
            paper_size = p2.selectbox("Paper size:", ["A4", "Letter"], key="trna_suppl_paper")
            orientation = p3.selectbox("Orientation:", ["Portrait", "Landscape"], key="trna_suppl_orient")
            fig_prefix = p4.text_input("Figure label prefix:", value="Supplementary Figure S", key="trna_suppl_prefix")

            g1, g2, g3, g4 = st.columns(4)
            default_cols = 4 if orientation == "Portrait" else 6
            default_rows = 6 if orientation == "Portrait" else 4
            cols_n = g1.number_input("Columns / page:", min_value=2, max_value=8, value=default_cols, key="trna_suppl_cols")
            rows_n = g2.number_input("Rows / page:", min_value=2, max_value=8, value=default_rows, key="trna_suppl_rows")
            inc_cons = g3.checkbox(
                f"Include consensus plate ({len(loc_store)})",
                value=bool(loc_store),
                disabled=not loc_store,
                key="trna_suppl_inc_cons",
            )
            inc_dend = g4.checkbox(
                "Include LocARNA dendrogram(s)",
                value=bool(loc_store),
                disabled=not loc_store,
                key="trna_suppl_inc_dend",
            )

            s1, s2 = st.columns([2, 1])
            sel_sp_pdf = s1.multiselect(
                "Species to include in supplement:",
                species_list,
                default=species_list,
                key="trna_suppl_species",
            )
            show_meta = s2.checkbox("Show length, ΔG & coordinates", value=True, key="trna_suppl_meta")

            filtered_folded = [it for it in folded_items if it["species"] in sel_sp_pdf]
            cons_list = [
                loc_store[k] for k in sorted(loc_store.keys(), key=lambda x: trna_sort_key(x))
                if not k.startswith("All tRNAs (")
            ]
            dend_list = [loc_store[k] for k in sorted(loc_store.keys(), key=lambda x: trna_sort_key(x))]

            pages = build_trna_supplement_pages(
                filtered_folded,
                layout_mode=layout_mode,
                cols=int(cols_n),
                rows=int(rows_n),
                fig_prefix=fig_prefix,
                consensus_items=cons_list,
                locarna_results=dend_list,
                include_consensus_plate=inc_cons,
                include_dendrogram=inc_dend,
                show_metadata=show_meta,
            )

            if not pages:
                st.warning("No pages match the selected options.")
            else:
                doc_title = (
                    f"Mitochondrial tRNA Secondary Structures — {sel_sp_pdf[0]}"
                    if len(sel_sp_pdf) == 1
                    else f"Mitochondrial tRNA Secondary Structures ({len(sel_sp_pdf)} species)"
                )
                suppl_html = build_supplement_html(
                    pages,
                    paper_size=paper_size,
                    orientation=orientation.lower(),
                    doc_title=doc_title,
                )

                st.info(
                    f"📄 Ready: **{len(pages)} publication page(s)** ({paper_size} {orientation}) — "
                    + ", ".join(p["figure_label"] for p in pages[:8])
                    + (" …" if len(pages) > 8 else "")
                )

                b1, b2, b3 = st.columns(3)
                if b1.button(f"📕 Build Multi-Page PDF ({len(pages)} pages)", type="primary", key="trna_build_pdf"):
                    with st.spinner(f"Rendering {len(pages)}-page vector PDF…"):
                        pdf_bytes, pdf_engine = render_supplement_pdf(
                            suppl_html, pages=pages, paper_size=paper_size, orientation=orientation.lower()
                        )
                    st.session_state["trna_pdf_cache"] = {
                        "bytes": pdf_bytes,
                        "engine": pdf_engine,
                        "pages": len(pages),
                    }

                b2.download_button(
                    "🌐 Download Print-Ready HTML",
                    data=suppl_html,
                    file_name="mitosuite_trna_supplement.html",
                    mime="text/html",
                    key="trna_dl_suppl_html",
                    on_click="ignore",
                )
                b3.download_button(
                    "📦 Download All SVGs & LocARNA (.zip)",
                    data=export_svgs_zip(filtered_folded, cons_list, dend_list),
                    file_name="mitosuite_trna_structures_bundle.zip",
                    mime="application/zip",
                    key="trna_dl_suppl_zip",
                    on_click="ignore",
                )

                pdf_cache = st.session_state.get("trna_pdf_cache")
                if pdf_cache:
                    if pdf_cache["bytes"]:
                        st.success(f"PDF generated ({pdf_cache['pages']} pages · {pdf_cache['engine']}).")
                        st.download_button(
                            label=f"⬇️ Download Complete Supplement PDF ({pdf_cache['pages']} pages)",
                            data=pdf_cache["bytes"],
                            file_name="mitosuite_trna_supplement.pdf",
                            mime="application/pdf",
                            key="trna_dl_suppl_pdf",
                            on_click="ignore",
                        )
                    else:
                        st.warning(pdf_cache["engine"])

                with st.expander("👁️ Preview Publication Supplement Pages", expanded=True):
                    components.html(suppl_html, height=900, scrolling=True)


def main():
    render_trna_module()


if __name__ == "__main__":
    st.set_page_config(page_title="tRNA Secondary Structure", layout="wide")
    main()
