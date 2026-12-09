"""Shared dataset loader and batch runner for the Gene Order & Rearrangements hub.

Allows users to upload GenBank/FASTA file(s) (or select genomes from the session workspace)
once at the top of the hub and reuse them across all five tabs:
Gene Order, CREx, qGO, qMGR, and Mauve — with an optional one-click "Run All Analyses".
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from Bio import SeqIO

from common import workspace
from common.files import reset_dir, safe_filename, session_dir

ALL_UPLOAD_TYPES = sorted(workspace.GB_TYPES | workspace.FASTA_TYPES)

_ACTIVE_KEY = "_order_hub_active"
_UP_MOUNTED_KEY = "_order_hub_up_mounted"
_PREV_WIDGET_SIG_KEY = "_order_hub_prev_widget_sig"
_UPLOADED_STATE_KEY = "order_hub_uploaded"
_DATASET_KEY = "_order_hub_current_dataset"
_LAST_FP_KEY = "_order_hub_last_fp"
_RUN_ALL_KEY = "order_hub_run_all"


def set_inactive() -> None:
    """Marks the hub as inactive when rendering any page outside hub_order."""
    st.session_state[_ACTIVE_KEY] = False
    st.session_state[_UP_MOUNTED_KEY] = False


def is_active() -> bool:
    """True while rendering a module inside the Gene Order & Rearrangements hub."""
    return bool(st.session_state.get(_ACTIVE_KEY, False))


def current_dataset() -> dict[str, Any] | None:
    """Returns the currently loaded hub dataset, or None."""
    return st.session_state.get(_DATASET_KEY)


def get_gbk_file() -> workspace.WsFile | None:
    """Returns the shared Multi-GenBank file for annotation-based tabs, if available."""
    ds = current_dataset()
    return ds["gbk_file"] if ds else None


def get_mauve_files() -> tuple[list[workspace.WsFile], list[str]]:
    """Returns (per-genome WsFile list, display names) for Mauve."""
    ds = current_dataset()
    if not ds:
        return [], []
    return ds["mauve_files"], ds["genome_names"]


def render_missing_gbk_notice() -> None:
    """Renders a consistent notice when an annotation-based tab has no GenBank input."""
    ds = current_dataset()
    if ds and ds["total_count"] > 0 and ds["gbk_file"] is None:
        st.warning(
            "This analysis requires annotated GenBank files (`.gb` / `.gbk`). "
            "The currently loaded dataset contains unannotated FASTA sequence(s), "
            "which can be used in **🧩 Mauve Alignment**."
        )
    else:
        st.info(
            "⬆️ Load GenBank file(s) (or select Workspace genomes) in the shared dataset panel above "
            "to run this analysis across all tabs."
        )


def _display_name_for_record(rec, fallback: str) -> str:
    org = (rec.annotations.get("organism") or "").strip()
    if org and org not in (".", "-", "None"):
        return org.replace("_", " ")
    for cand in (rec.id, rec.name, fallback):
        if cand and str(cand).strip() not in ("", ".", "None"):
            return str(cand).strip()
    return fallback


def _unique_names(names: list[str]) -> list[str]:
    out: list[str] = []
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    seen: dict[str, int] = {}
    for name in names:
        if counts[name] == 1:
            out.append(name)
        else:
            seen[name] = seen.get(name, 0) + 1
            out.append(f"{name}_{seen[name]}")
    return out


def _record_to_gb_bytes(rec, fallback_id: str) -> tuple[bytes, str]:
    rec.annotations.setdefault("molecule_type", "DNA")
    rid = safe_filename(rec.id or rec.name or fallback_id, fallback_id)
    rec.id = rid
    rec.name = rid[:16]
    buf = io.StringIO()
    SeqIO.write(rec, buf, "genbank")
    return buf.getvalue().encode("utf-8"), f"{rid}.gb"


def _record_to_fasta_bytes(rec, fallback_id: str) -> tuple[bytes, str]:
    rid = safe_filename(rec.id or rec.name or fallback_id, fallback_id)
    buf = io.StringIO()
    SeqIO.write(rec, buf, "fasta")
    return buf.getvalue().encode("utf-8"), f"{rid}.fasta"


@st.cache_data(show_spinner="Parsing uploaded genome file(s)...")
def parse_uploaded_files(raw_files: tuple[tuple[str, bytes], ...]) -> dict[str, Any]:
    """Parses one or more GenBank/FASTA files into shared Multi-GBK and per-genome Mauve files."""
    gbk_chunks: list[str] = []
    mauve_items: list[tuple[str, bytes]] = []
    raw_names: list[str] = []
    gbk_count = 0
    fasta_count = 0
    errors: list[str] = []

    h = hashlib.md5()
    for fname, data in raw_files:
        h.update(fname.encode("utf-8", "replace"))
        h.update(b"\0")
        h.update(data)
        h.update(b"\0")

        text = data.decode("utf-8", errors="replace")
        stripped = text.lstrip()
        if not stripped:
            errors.append(f"{fname}: empty file.")
            continue

        is_gb = stripped.startswith("LOCUS")
        fmt = "genbank" if is_gb else "fasta"
        try:
            recs = list(SeqIO.parse(io.StringIO(text), fmt))
        except Exception as exc:
            errors.append(f"{fname}: could not parse as {fmt.upper()} ({exc}).")
            continue

        if not recs:
            errors.append(f"{fname}: no valid {fmt.upper()} records found.")
            continue

        stem = os.path.splitext(safe_filename(fname))[0]
        if is_gb:
            gbk_chunks.append(text.rstrip() + "\n")
            gbk_count += len(recs)
            for idx, rec in enumerate(recs, start=1):
                fallback = f"{stem}_{idx}" if len(recs) > 1 else stem
                raw_names.append(_display_name_for_record(rec, fallback))
                if len(recs) == 1:
                    mauve_items.append((safe_filename(fname, f"{fallback}.gb"), data))
                else:
                    rec_bytes, rec_fname = _record_to_gb_bytes(rec, fallback)
                    mauve_items.append((rec_fname, rec_bytes))
        else:
            fasta_count += len(recs)
            for idx, rec in enumerate(recs, start=1):
                fallback = f"{stem}_{idx}" if len(recs) > 1 else stem
                raw_names.append(_display_name_for_record(rec, fallback))
                if len(recs) == 1:
                    mauve_items.append((safe_filename(fname, f"{fallback}.fasta"), data))
                else:
                    rec_bytes, rec_fname = _record_to_fasta_bytes(rec, fallback)
                    mauve_items.append((rec_fname, rec_bytes))

    combined_gbk_bytes = "".join(gbk_chunks).encode("utf-8") if gbk_chunks else None
    gbk_name = (
        raw_files[0][0]
        if len(raw_files) == 1 and combined_gbk_bytes is not None
        else f"combined_{gbk_count}_genomes.gb"
    )
    source_label = (
        raw_files[0][0]
        if len(raw_files) == 1
        else f"{len(raw_files)} files ({', '.join(f for f, _ in raw_files[:3])}"
        + (", ..." if len(raw_files) > 3 else "")
        + ")"
    )

    return {
        "combined_gbk_bytes": combined_gbk_bytes,
        "gbk_name": gbk_name,
        "mauve_items": mauve_items,
        "genome_names": _unique_names(raw_names),
        "gbk_count": gbk_count,
        "fasta_count": fasta_count,
        "total_count": gbk_count + fasta_count,
        "source_label": source_label,
        "fingerprint": h.hexdigest(),
        "errors": errors,
    }


def _dataset_from_parsed(parsed: dict[str, Any], from_workspace: bool = False) -> dict[str, Any]:
    gbk_file = (
        workspace.WsFile(parsed["combined_gbk_bytes"], parsed["gbk_name"])
        if parsed["combined_gbk_bytes"]
        else None
    )
    mauve_files = [workspace.WsFile(b, n) for n, b in parsed["mauve_items"]]
    return {
        "gbk_file": gbk_file,
        "mauve_files": mauve_files,
        "genome_names": list(parsed["genome_names"]),
        "gbk_count": parsed["gbk_count"],
        "fasta_count": parsed["fasta_count"],
        "total_count": parsed["total_count"],
        "source_label": parsed["source_label"],
        "fingerprint": parsed["fingerprint"],
        "errors": list(parsed["errors"]),
        "from_workspace": from_workspace,
    }


def _dataset_from_workspace(sel: list[str]) -> dict[str, Any] | None:
    if not sel:
        return None
    ws = workspace.genomes()
    sel = [i for i in sel if i in ws]
    if not sel:
        return None

    annotated_ids = [i for i in sel if ws[i].get("annotated")]
    gbk_file = None
    if annotated_ids:
        gb_text = workspace.as_text(annotated_ids, "gb")
        gb_name = f"{annotated_ids[0]}.gb" if len(annotated_ids) == 1 else f"workspace_{len(annotated_ids)}.gb"
        gbk_file = workspace.WsFile(gb_text.encode("utf-8"), gb_name)

    mauve_files = []
    raw_names = []
    h = hashlib.md5(b"ws:")
    for i in sel:
        fmt = "gb" if ws[i].get("annotated") else "fasta"
        ext = "gb" if fmt == "gb" else "fasta"
        data = workspace.as_text([i], fmt).encode("utf-8")
        mauve_files.append(workspace.WsFile(data, f"{i}.{ext}"))
        org = (ws[i].get("organism") or "").strip()
        raw_names.append(org if org and org not in (".", "-") else i)
        h.update(i.encode("utf-8", "replace"))
        h.update(data)

    return {
        "gbk_file": gbk_file,
        "mauve_files": mauve_files,
        "genome_names": _unique_names(raw_names),
        "gbk_count": len(annotated_ids),
        "fasta_count": len(sel) - len(annotated_ids),
        "total_count": len(sel),
        "source_label": f"Workspace ({len(sel)} genome(s))",
        "fingerprint": h.hexdigest(),
        "errors": [],
        "from_workspace": True,
    }


def _on_dataset_changed(new_fp: str | None) -> None:
    prev_fp = st.session_state.get(_LAST_FP_KEY)
    if new_fp == prev_fp:
        return
    st.session_state[_LAST_FP_KEY] = new_fp
    st.session_state.pop(_RUN_ALL_KEY, None)
    st.session_state.pop("qmgr_ref_genome", None)
    st.session_state.pop("order_hub_include_mauve", None)
    # Clear stale Mauve outputs from a different dataset
    if prev_fp is not None:
        reset_dir(session_dir("mauve"))
        for i in range(len(st.session_state.get("mauve_genome_names") or [])):
            st.session_state.pop(f"name_{i}", None)
        st.session_state.pop("mauve_genome_names", None)


def _run_all_analyses(dataset: dict[str, Any], include_mauve: bool) -> dict[str, Any]:
    """Runs all applicable Gene Order & Rearrangements analyses and caches results."""
    import app_crexlike
    import app_mauve
    import app_mito_order
    import app_qgo
    import app_qmgr

    summary: dict[str, Any] = {
        "fingerprint": dataset["fingerprint"],
        "results": {},
        "rows": [],
    }
    gbk_file = dataset["gbk_file"]
    gbk_bytes = gbk_file.getvalue() if gbk_file else None
    gbk_text = gbk_bytes.decode("utf-8", errors="replace") if gbk_bytes else None

    with st.status("Running all Gene Order & Rearrangements analyses...", expanded=True) as status:
        # 1. Gene Order Analysis
        if gbk_text:
            st.write("🔀 **1/5 Gene Order Analysis** — extracting features & unique haplotypes...")
            try:
                min_spacer = int(st.session_state.get("mo_min_spacer_len", 10))
                species_data, _ = app_mito_order.extract_species_data(
                    gbk_text, min_spacer_len=min_spacer
                )
                if species_data:
                    deduped, _ = app_mito_order.deduplicate_species(species_data)
                    st.session_state["mo_dedup_active"] = True
                    detail = f"{len(species_data)} genomes · {len(deduped)} unique haplotype(s)"
                    summary["results"]["order"] = {"state": "done", "detail": detail}
                    summary["rows"].append({
                        "Analysis": "Gene Order",
                        "Status": "Completed",
                        "Key Metrics": detail,
                    })
                else:
                    summary["results"]["order"] = {"state": "skipped", "detail": "No valid GenBank records"}
                    summary["rows"].append({
                        "Analysis": "Gene Order",
                        "Status": "Skipped",
                        "Key Metrics": "No valid GenBank records",
                    })
            except Exception as exc:
                summary["results"]["order"] = {"state": "error", "detail": str(exc)}
                summary["rows"].append({"Analysis": "Gene Order", "Status": "Error", "Key Metrics": str(exc)})
        else:
            summary["results"]["order"] = {"state": "skipped", "detail": "Requires GenBank (.gb/.gbk)"}
            summary["rows"].append({"Analysis": "Gene Order", "Status": "Skipped", "Key Metrics": "Requires GenBank annotations"})

        # 2. CREx Analysis
        if gbk_bytes:
            st.write("🔄 **2/5 CREx Analysis** — DCJ rearrangement distance matrix...")
            try:
                sel_feats = tuple(st.session_state.get("crex_selected_features") or ("CDS", "rRNA"))
                enable_circ = bool(st.session_state.get("crex_enable_circular", True))
                raw_orders = app_crexlike.extract_gene_orders_bytes(gbk_bytes, sel_feats)
                gnames = list(raw_orders.keys())
                if len(gnames) < 2:
                    msg = "Needs ≥ 2 annotated genomes"
                    summary["results"]["crexlike"] = {"state": "skipped", "detail": msg}
                    summary["rows"].append({"Analysis": "CREx", "Status": "Skipped", "Key Metrics": msg})
                else:
                    pure_lists = [[g[1:] for g in raw_orders[gn]] for gn in gnames]
                    core = sorted(set(pure_lists[0]).intersection(*(set(p) for p in pure_lists[1:])))
                    if len(core) < 3:
                        msg = f"Only {len(core)} shared core gene(s) (need ≥ 3)"
                        summary["results"]["crexlike"] = {"state": "skipped", "detail": msg}
                        summary["rows"].append({"Analysis": "CREx", "Status": "Skipped", "Key Metrics": msg})
                    else:
                        filtered = {gn: [g for g in raw_orders[gn] if g[1:] in core] for gn in gnames}
                        df_dist = app_crexlike.compute_crex_distance_matrix(filtered, enable_circ)
                        max_d = int(df_dist.values.max()) if not df_dist.empty else 0
                        detail = f"{len(core)} core genes · max DCJ distance {max_d}"
                        summary["results"]["crexlike"] = {"state": "done", "detail": detail}
                        summary["rows"].append({"Analysis": "CREx", "Status": "Completed", "Key Metrics": detail})
            except Exception as exc:
                summary["results"]["crexlike"] = {"state": "error", "detail": str(exc)}
                summary["rows"].append({"Analysis": "CREx", "Status": "Error", "Key Metrics": str(exc)})
        else:
            summary["results"]["crexlike"] = {"state": "skipped", "detail": "Requires GenBank (.gb/.gbk)"}
            summary["rows"].append({"Analysis": "CREx", "Status": "Skipped", "Key Metrics": "Requires GenBank annotations"})

        # 3. qGO Analysis
        if gbk_bytes:
            st.write("🎯 **3/5 qGO Analysis** — qGO pairwise scores (Shi et al. 2024) & gene order type diversity...")
            try:
                qgo_genomes = app_qgo.parse_multi_gbk(gbk_bytes)
                if not qgo_genomes:
                    msg = "No valid annotated genes found"
                    summary["results"]["qgo"] = {"state": "skipped", "detail": msg}
                    summary["rows"].append({"Analysis": "qGO", "Status": "Skipped", "Key Metrics": msg})
                else:
                    metrics, _, _, _, _, _ = app_qgo.calculate_qgo_full(qgo_genomes)
                    df_qd, _, _, df_types = app_qgo.calculate_qgo_shi(
                        qgo_genomes,
                        st.session_state.get("qgo_start_gene") or app_qgo.QGO_DEFAULT_START,
                        tuple(st.session_state.get("qgo_boundaries") or app_qgo.QGO_DEFAULT_BOUNDARIES),
                    )
                    n_q = len(df_qd)
                    mean_q = df_qd.values[np.triu_indices(n_q, 1)].mean() if n_q > 1 else 0.0
                    detail = (
                        f"{len(df_types)} gene order type(s) · mean qGO score = {mean_q:.2f} · "
                        f"H = {metrics['Global Entropy (H)']}"
                    )
                    summary["results"]["qgo"] = {"state": "done", "detail": detail}
                    summary["rows"].append({"Analysis": "qGO", "Status": "Completed", "Key Metrics": detail})
            except Exception as exc:
                summary["results"]["qgo"] = {"state": "error", "detail": str(exc)}
                summary["rows"].append({"Analysis": "qGO", "Status": "Error", "Key Metrics": str(exc)})
        else:
            summary["results"]["qgo"] = {"state": "skipped", "detail": "Requires GenBank (.gb/.gbk)"}
            summary["rows"].append({"Analysis": "qGO", "Status": "Skipped", "Key Metrics": "Requires GenBank annotations"})

        # 4. qMGR Analysis
        if gbk_bytes:
            st.write("📐 **4/5 qMGR Analysis** — computing rearrangement scores, hotspots & breakpoints...")
            try:
                gene_filter = st.session_state.get("qmgr_gene_filter", "All")
                check_strand = bool(st.session_state.get("qmgr_check_strand", False))
                qmgr_genomes = app_qmgr.parse_multi_gbk_advanced(gbk_bytes, gene_filter)
                if not qmgr_genomes:
                    msg = "No valid features for selected filter"
                    summary["results"]["qmgr"] = {"state": "skipped", "detail": msg}
                    summary["rows"].append({"Analysis": "qMGR", "Status": "Skipped", "Key Metrics": msg})
                else:
                    ref_g = app_qmgr.resolve_reference(
                        qmgr_genomes, st.session_state.get("qmgr_ref_genome") or app_qmgr.MOST_FREQUENT
                    )
                    df_qmgr = app_qmgr.calculate_qmgr_full(qmgr_genomes, ref_g, check_strand)
                    app_qmgr.calculate_pairwise_qmgr(qmgr_genomes, check_strand)
                    app_qmgr.calculate_rf_per_gene(qmgr_genomes, ref_g, check_strand)
                    app_qmgr.calculate_breakpoints(qmgr_genomes, ref_g, check_strand)
                    app_qmgr.compare_gene_classes(gbk_bytes, ref_g, check_strand)
                    mean_s = df_qmgr["RS (rearrangement score)"].mean()
                    max_s = df_qmgr["RS (rearrangement score)"].max()
                    detail = f"RS mean = {mean_s:.2f} · max = {max_s} (ref: {ref_g})"
                    summary["results"]["qmgr"] = {"state": "done", "detail": detail}
                    summary["rows"].append({"Analysis": "qMGR", "Status": "Completed", "Key Metrics": detail})
            except Exception as exc:
                summary["results"]["qmgr"] = {"state": "error", "detail": str(exc)}
                summary["rows"].append({"Analysis": "qMGR", "Status": "Error", "Key Metrics": str(exc)})
        else:
            summary["results"]["qmgr"] = {"state": "skipped", "detail": "Requires GenBank (.gb/.gbk)"}
            summary["rows"].append({"Analysis": "qMGR", "Status": "Skipped", "Key Metrics": "Requires GenBank annotations"})

        # 5. Mauve Alignment
        mauve_files = dataset["mauve_files"]
        mauve_exec = app_mauve.get_mauve_executable()
        mauve_available = shutil.which(mauve_exec) is not None or os.path.isfile(mauve_exec)
        if include_mauve and len(mauve_files) >= 2 and mauve_available:
            st.write(f"🧩 **5/5 Mauve Alignment** — aligning {len(mauve_files)} genome(s) with progressiveMauve...")
            ok, info = app_mauve.run_mauve_direct_for_files(
                mauve_files, genome_names=dataset["genome_names"], show_ui_messages=False
            )
            if ok:
                backbone_path = os.path.join(str(session_dir("mauve")), "mauve_alignment.xmfa.backbone")
                lcb_info = f"{len(mauve_files)} genomes aligned"
                if os.path.exists(backbone_path):
                    try:
                        df_bb = pd.read_csv(backbone_path, sep=r"\s+")
                        lcb_info = f"{len(mauve_files)} genomes · {len(df_bb)} backbone segment(s)"
                    except Exception:
                        pass
                summary["results"]["mauve"] = {"state": "done", "detail": lcb_info}
                summary["rows"].append({"Analysis": "Mauve", "Status": "Completed", "Key Metrics": lcb_info})
            else:
                summary["results"]["mauve"] = {"state": "error", "detail": info}
                summary["rows"].append({"Analysis": "Mauve", "Status": "Error", "Key Metrics": info})
        else:
            reason = (
                "Unchecked by user"
                if not include_mauve
                else ("Needs ≥ 2 genomes" if len(mauve_files) < 2 else "progressiveMauve not installed")
            )
            summary["results"]["mauve"] = {"state": "skipped", "detail": reason}
            summary["rows"].append({"Analysis": "Mauve", "Status": "Skipped", "Key Metrics": reason})

        done_n = sum(1 for r in summary["results"].values() if r["state"] == "done")
        err_n = sum(1 for r in summary["results"].values() if r["state"] == "error")
        label = (
            f"✅ Completed {done_n} analysis(es)"
            + (f" ({err_n} error(s))" if err_n else "")
            + " — switch tabs below to explore all plots and downloads."
        )
        status.update(label=label, state="error" if err_n and not done_n else "complete", expanded=False)

    st.session_state[_RUN_ALL_KEY] = summary
    return summary


def render_hub_header() -> dict[str, Any] | None:
    """Renders the shared dataset loader and 'Run All Analyses' controls for hub_order."""
    st.session_state[_ACTIVE_KEY] = True

    ws = workspace.genomes()
    dataset: dict[str, Any] | None = None
    saved_upload: dict[str, Any] | None = st.session_state.get(_UPLOADED_STATE_KEY)

    st.markdown("### 🔀 Gene Order & Rearrangements")

    with st.container(border=True):
        use_workspace = False
        if ws:
            src = st.radio(
                "📂 Shared dataset for all tabs (Gene Order, CREx, qGO, qMGR & Mauve)",
                [f"📁 Workspace ({len(ws)} genome(s))", "⬆ Upload files"],
                horizontal=True,
                key="order_hub_src",
                help="Load once here — every tab below uses the same genomes automatically.",
            )
            use_workspace = not src.startswith("⬆")
        else:
            st.markdown("**📂 Shared dataset for all tabs** *(load once for Gene Order, CREx, qGO, qMGR & Mauve)*")

        if use_workspace:
            st.session_state[_UP_MOUNTED_KEY] = False
            sel = st.multiselect(
                "Workspace genomes",
                list(ws),
                default=list(ws),
                key="order_hub_sel",
                format_func=lambda i: f"{i} · {ws[i]['organism'][:40]} · {ws[i]['length']:,} bp",
            )
            dataset = _dataset_from_workspace(sel)
        else:
            ups = st.file_uploader(
                "Upload Multi-GBK, GenBank (.gb/.gbk), or FASTA (.fasta) file(s)",
                type=ALL_UPLOAD_TYPES,
                accept_multiple_files=True,
                key="order_hub_up",
                label_visibility="collapsed" if ws else "visible",
                help="Accepts a single Multi-GBK file, multiple individual GenBank files, or FASTA files (for Mauve).",
            )
            was_up_mounted = bool(st.session_state.get(_UP_MOUNTED_KEY, False))
            prev_sig = st.session_state.get(_PREV_WIDGET_SIG_KEY)

            if ups:
                sig = tuple((f.name, f.size, f.file_id) for f in ups)
                if sig != prev_sig or saved_upload is None:
                    raw_files = tuple((f.name, f.getvalue()) for f in ups)
                    saved_upload = parse_uploaded_files(raw_files)
                    st.session_state[_UPLOADED_STATE_KEY] = saved_upload
                    st.session_state[_PREV_WIDGET_SIG_KEY] = sig
                dataset = _dataset_from_parsed(saved_upload, from_workspace=False)
            else:
                if prev_sig is not None and was_up_mounted:
                    # User cleared files via the uploader's X button while staying in the hub
                    st.session_state.pop(_UPLOADED_STATE_KEY, None)
                    st.session_state[_PREV_WIDGET_SIG_KEY] = None
                    saved_upload = None
                elif saved_upload is not None:
                    # Restored after navigating away and back to hub_order
                    dataset = _dataset_from_parsed(saved_upload, from_workspace=False)
            st.session_state[_UP_MOUNTED_KEY] = True

        # Propagate dataset change resets
        _on_dataset_changed(dataset["fingerprint"] if dataset else None)
        st.session_state[_DATASET_KEY] = dataset

        if dataset:
            for err in dataset["errors"]:
                st.warning(err)

            if dataset["total_count"] > 0:
                parts = []
                if dataset["gbk_count"]:
                    parts.append(f"**{dataset['gbk_count']}** annotated GenBank genome(s)")
                if dataset["fasta_count"]:
                    parts.append(f"**{dataset['fasta_count']}** FASTA sequence(s)")
                summary_line = " + ".join(parts) + f" · `{dataset['source_label']}`"

                c_info, c_mauve, c_run = st.columns([2.6, 1.2, 1.3], vertical_alignment="center")
                with c_info:
                    st.success(f"✅ {summary_line}")
                with c_mauve:
                    mauve_bin = shutil.which("progressiveMauve") is not None
                    can_mauve = dataset["total_count"] >= 2 and mauve_bin
                    include_mauve = st.checkbox(
                        "Include Mauve",
                        value=can_mauve and dataset["total_count"] <= 20,
                        disabled=not can_mauve,
                        key="order_hub_include_mauve",
                        help=(
                            "Run progressiveMauve alignment together with Gene Order, CREx, qGO and qMGR."
                            if can_mauve
                            else "Requires ≥ 2 genomes and progressiveMauve installed."
                        ),
                    )
                with c_run:
                    run_all_clicked = st.button(
                        "🚀 Run All Analyses",
                        type="primary",
                        use_container_width=True,
                        key="order_hub_run_all_btn",
                        help="Pre-compute Gene Order, CREx, qGO, qMGR (and Mauve) on the loaded dataset.",
                    )

                # Secondary utility row: inspect genomes / save to workspace / clear restored upload
                util_cols = st.columns([3, 1.3, 1.0])
                with util_cols[0]:
                    with st.expander(f"📋 Loaded genomes ({dataset['total_count']})", expanded=False):
                        st.write(", ".join(dataset["genome_names"]))
                if not dataset["from_workspace"]:
                    with util_cols[1]:
                        if st.button(
                            "➕ Save to Workspace",
                            key="order_hub_save_ws",
                            use_container_width=True,
                            help="Also make these genomes available to every other MitoSuite module.",
                        ):
                            added = 0
                            for mf in dataset["mauve_files"]:
                                try:
                                    added += len(
                                        workspace.add_text(
                                            mf.getvalue().decode("utf-8", errors="replace"),
                                            mf.name,
                                            "Gene Order Hub",
                                        )
                                    )
                                except Exception:
                                    pass
                            st.toast(f"{added} genome(s) saved to session workspace.")
                            st.rerun()
                    if not st.session_state.get("order_hub_up"):
                        with util_cols[2]:
                            if st.button("✕ Clear", key="order_hub_clear_saved", use_container_width=True):
                                st.session_state.pop(_UPLOADED_STATE_KEY, None)
                                st.session_state.pop(_PREV_WIDGET_SIG_KEY, None)
                                st.session_state.pop(_DATASET_KEY, None)
                                _on_dataset_changed(None)
                                st.rerun()

                if run_all_clicked:
                    _run_all_analyses(dataset, include_mauve=include_mauve)

                # Display unified summary if Run All has been executed for this dataset
                run_all_data = st.session_state.get(_RUN_ALL_KEY)
                if run_all_data and run_all_data.get("fingerprint") == dataset["fingerprint"]:
                    with st.expander(
                        "📊 All Analyses Summary — select any tab below for full charts & downloads",
                        expanded=True,
                    ):
                        badge_cols = st.columns(5)
                        items = [
                            ("order", "🔀 Gene Order"),
                            ("crexlike", "🔄 CREx"),
                            ("qgo", "🎯 qGO"),
                            ("qmgr", "📐 qMGR"),
                            ("mauve", "🧩 Mauve"),
                        ]
                        icons = {"done": "✅", "skipped": "⏭️", "error": "❌"}
                        for col, (k, lbl) in zip(badge_cols, items):
                            res = run_all_data["results"].get(k, {})
                            ic = icons.get(res.get("state", ""), "•")
                            col.markdown(f"**{ic} {lbl}**")
                            col.caption(res.get("detail", "—"))

                        if run_all_data["rows"]:
                            df_sum = pd.DataFrame(run_all_data["rows"])
                            st.download_button(
                                "📥 Download Summary (CSV)",
                                data=df_sum.to_csv(index=False).encode("utf-8"),
                                file_name="gene_order_rearrangements_summary.csv",
                                mime="text/csv",
                                key="order_hub_dl_summary",
                                on_click="ignore",
                            )
            else:
                st.error("No valid GenBank or FASTA records were found in the uploaded file(s).")

    return dataset
