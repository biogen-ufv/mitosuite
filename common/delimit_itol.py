"""Export Species Delimitation results for iTOL (Interactive Tree Of Life, https://itol.embl.de).

Generates a ready-to-upload bundle (.zip) containing:
- `tree.nwk`: rooted ML tree (ladderized to match the summary figure) with clean Newick-safe leaf IDs
  (plus `tree_mptp_mcmc.nwk` when mPTP/PTP MCMC ran);
- `01_labels.txt` (LABELS): clean species names without underscores;
- `02_label_style_italic.txt` (DATASET_STYLE): italic formatting for species names;
- `03_strip_<method>.txt` (DATASET_COLORSTRIP): one vertical bar column per delimitation method
  (and optional input organism names), with distinct colors per delimited species and legend;
- `09_barcode_gap_k2p.txt` (DATASET_MULTIBAR): max intraspecific vs nearest-neighbour K2P distance (%);
- `10_<method>_support.txt` (DATASET_TEXT): mPTP/PTP Bayesian P(not split) clade support at each species MRCA;
- `11_popup_details.txt` (POPUP_INFO): interactive per-tip detail cards (partitions, distances, support);
- `summary_table.tsv` & `README_iTOL.txt`: full tab-separated summary and upload guide.
"""
from __future__ import annotations

import csv
import html
import io
import math
import os
import re
import zipfile

from common.delimit_plots import METHOD_COLORS, clean_species_label, format_tip_label

# Curated 20-color qualitative palette (high contrast for adjacent species strips)
STRIP_PALETTE = [
    "#2563eb", "#ea580c", "#059669", "#9333ea", "#dc2626",
    "#0891b2", "#ca8a04", "#db2777", "#4f46e5", "#16a34a",
    "#d97706", "#0284c7", "#be123c", "#7c3aed", "#0d9488",
    "#65a30d", "#e11d48", "#1d4ed8", "#b45309", "#6d28d9",
]


def _safe_newick_id(text: str, fallback: str = "seq") -> str:
    """Newick-safe leaf identifier containing only [A-Za-z0-9_.-]."""
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text or "").strip()).strip("_.")
    if not s or not s[0].isalnum():
        s = f"{fallback}_{s}" if s else fallback
    return s


def _one_line(text: str) -> str:
    return re.sub(r"[\t\r\n]+", " ", str(text or "")).strip()


def itol_leaf_ids(order: list[str], labels: dict | None = None,
                  show_labels: bool = True) -> tuple[dict[str, str], dict[str, str]]:
    """Return (name_to_itol_id, itol_id_to_label) for every sequence in `order`.

    `name_to_itol_id` gives unique Newick-safe IDs derived from clean species names;
    `itol_id_to_label` gives clean display labels without underscores for iTOL's LABELS dataset.
    """
    labels = labels or {}
    name_to_id: dict[str, str] = {}
    id_to_label: dict[str, str] = {}
    used: set[str] = set()
    for idx, name in enumerate(order, start=1):
        disp = format_tip_label(name, labels.get(name, ""), show_label=show_labels) or f"seq{idx}"
        base = _safe_newick_id(disp, f"seq{idx}")
        nid = base
        k = 1
        while nid in used:
            k += 1
            nid = f"{base}_{k}"
        used.add(nid)
        name_to_id[name] = nid
        id_to_label[nid] = disp
    return name_to_id, id_to_label


def itol_tree_newick(tree_file: str, idmap: dict[str, str], name_to_itol_id: dict[str, str]) -> str:
    """Read a Newick tree, ladderize it (matching the summary figure), and rename tips to iTOL leaf IDs."""
    from Bio import Phylo

    tree = Phylo.read(tree_file, "newick")
    tree.ladderize(reverse=True)
    for leaf in tree.get_terminals():
        orig = idmap.get(leaf.name, leaf.name)
        leaf.name = name_to_itol_id.get(orig, _safe_newick_id(orig))
    buf = io.StringIO()
    Phylo.write(tree, buf, "newick")
    return buf.getvalue().strip() + "\n"


def itol_labels_dataset(itol_id_to_label: dict[str, str]) -> str:
    """iTOL LABELS dataset replacing Newick leaf IDs with clean underscore-free species names."""
    lines = [
        "LABELS",
        "SEPARATOR TAB",
        "# Clean species names without underscores (MitoSuite Species Delimitation)",
        "DATA",
    ]
    for nid, lab in itol_id_to_label.items():
        lines.append(f"{nid}\t{_one_line(lab)}")
    return "\n".join(lines) + "\n"


def itol_style_dataset(itol_ids: list[str], italic: bool = True, color: str = "#111827") -> str:
    """iTOL DATASET_STYLE applying italic (or normal) style to every species tip label."""
    style = "italic" if italic else "normal"
    label = "Species names (italic)" if italic else "Species names"
    lines = [
        "DATASET_STYLE",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{label}",
        f"COLOR\t{color}",
        "DATA",
    ]
    for nid in itol_ids:
        lines.append(f"{nid}\tlabel\tnode\t{color}\t1\t{style}")
    return "\n".join(lines) + "\n"


def itol_colorstrip_dataset(method: str, part: dict[str, str], order: list[str],
                            name_to_itol_id: dict[str, str], method_color: str = "#1d4ed8",
                            strip_width: int = 24) -> str:
    """iTOL DATASET_COLORSTRIP representing one delimitation method as a vertical bar column."""
    groups_in_order: list[str] = []
    counts: dict[str, int] = {}
    for n in order:
        g = part.get(n)
        if g is None:
            continue
        counts[g] = counts.get(g, 0) + 1
        if g not in groups_in_order:
            groups_in_order.append(g)

    group_color: dict[str, str] = {
        g: STRIP_PALETTE[i % len(STRIP_PALETTE)] for i, g in enumerate(groups_in_order)
    }
    n_spp = len(groups_in_order)
    title = f"{method.replace('Names in input', 'Input names')} ({n_spp} spp.)"
    lines = [
        "DATASET_COLORSTRIP",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{title}",
        f"COLOR\t{method_color}",
        "COLOR_BRANCHES\t0",
        f"STRIP_WIDTH\t{strip_width}",
        "MARGIN\t4",
        "BORDER_WIDTH\t1",
        "BORDER_COLOR\t#ffffff",
        "SHOW_INTERNAL\t0",
        "SHOW_STRIP_LABELS\t0",
    ]
    if 0 < n_spp <= 30:
        lines.append(f"LEGEND_TITLE\t{title}")
        lines.append("LEGEND_SHAPES\t" + "\t".join(["1"] * n_spp))
        lines.append("LEGEND_COLORS\t" + "\t".join(group_color[g] for g in groups_in_order))
        lines.append(
            "LEGEND_LABELS\t"
            + "\t".join(f"{_one_line(clean_species_label(str(g)))} (n={counts[g]})" for g in groups_in_order)
        )
    lines.append("DATA")
    for n in order:
        g = part.get(n)
        if g is None or n not in name_to_itol_id:
            continue
        lines.append(f"{name_to_itol_id[n]}\t{group_color[g]}\t{_one_line(clean_species_label(str(g)))}")
    return "\n".join(lines) + "\n"


def _is_valid_num(val) -> bool:
    try:
        return val is not None and not math.isnan(float(val))
    except (TypeError, ValueError):
        return False


def itol_barcode_gap_dataset(gap_rows: list[dict], name_to_itol_id: dict[str, str],
                             ref_name: str = "Majority") -> str:
    """iTOL DATASET_MULTIBAR plotting max intraspecific and nearest-neighbour K2P distances (%)."""
    label = f"Barcode gap distance % ({ref_name})"
    lines = [
        "DATASET_MULTIBAR",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{label}",
        "COLOR\t#1E3A8A",
        "FIELD_COLORS\t#2563eb\t#f97316",
        "FIELD_LABELS\tMax intraspecific (%)\tNearest neighbour (%)",
        f"LEGEND_TITLE\t{label}",
        "LEGEND_SHAPES\t1\t1",
        "LEGEND_COLORS\t#2563eb\t#f97316",
        "LEGEND_LABELS\tMax intraspecific (%)\tNearest neighbour (%)",
        "WIDTH\t120",
        "MARGIN\t10",
        "BORDER_WIDTH\t0",
        "ALIGN_FIELDS\t0",
        "DATA",
    ]
    for r in gap_rows:
        seq = r.get("sequence")
        nid = name_to_itol_id.get(seq)
        if not nid:
            continue
        mx = float(r["max intraspecific"]) * 100.0 if _is_valid_num(r.get("max intraspecific")) else 0.0
        mn = float(r["nearest-neighbour distance"]) * 100.0 if _is_valid_num(r.get("nearest-neighbour distance")) else 0.0
        lines.append(f"{nid}\t{mx:.3f}\t{mn:.3f}")
    return "\n".join(lines) + "\n"


def itol_mptp_support_dataset(tree_file: str, idmap: dict[str, str], part: dict[str, str],
                              support_rows: list[dict], name_to_itol_id: dict[str, str],
                              method: str = "mPTP") -> str | None:
    """iTOL DATASET_TEXT placing Bayesian P(not split) support on the MRCA of each multi-sequence species."""
    from Bio import Phylo

    tree = Phylo.read(tree_file, "newick")
    tree.ladderize(reverse=True)
    rev = {v: k for k, v in idmap.items()}
    entries = []
    for r in support_rows:
        sp = r.get("species")
        p_ns = r.get("P(not split)")
        if not sp or not _is_valid_num(p_ns):
            continue
        members = [n for n, g in part.items() if g == sp]
        if len(members) < 2:
            continue
        sids = [rev.get(m, m) for m in members]
        try:
            mrca = tree.common_ancestor(sids)
        except Exception:
            continue
        if not mrca or len(mrca.clades) < 2:
            continue
        left_leaf = mrca.clades[0].get_terminals()[0].name
        right_leaf = mrca.clades[-1].get_terminals()[0].name
        left_id = name_to_itol_id.get(idmap.get(left_leaf, left_leaf))
        right_id = name_to_itol_id.get(idmap.get(right_leaf, right_leaf))
        if not left_id or not right_id or left_id == right_id:
            continue
        entries.append(f"{left_id}|{right_id}\t{float(p_ns):.2f}\t0.5\t#b45309\tbold\t0.9\t0")
    if not entries:
        return None
    lines = [
        "DATASET_TEXT",
        "SEPARATOR TAB",
        f"DATASET_LABEL\t{method} P(not split)",
        "COLOR\t#b45309",
        "MARGIN\t0",
        "SHOW_INTERNAL\t1",
        "LABEL_ROTATION\t0",
        "ALIGN_TO_TREE\t0",
        "SIZE_FACTOR\t0.85",
        "DATA",
        *entries,
    ]
    return "\n".join(lines) + "\n"


def itol_popup_dataset(order: list[str], parts: dict[str, dict], name_to_itol_id: dict[str, str],
                       itol_id_to_label: dict[str, str], labels: dict | None = None,
                       gap_rows: list[dict] | None = None,
                       support_by_method: dict[str, dict[str, dict]] | None = None) -> str:
    """iTOL POPUP_INFO attaching rich HTML detail cards (partitions, support, barcode gap) to every leaf."""
    labels = labels or {}
    gap_map = {r["sequence"]: r for r in (gap_rows or []) if "sequence" in r}
    support_by_method = support_by_method or {}
    lines = [
        "POPUP_INFO",
        "SEPARATOR TAB",
        "DATA",
    ]
    for name in order:
        nid = name_to_itol_id.get(name)
        if not nid:
            continue
        disp = itol_id_to_label.get(nid, clean_species_label(name))
        title_html = f"<i>{html.escape(disp)}</i>"
        rows_html = [f"<b>Species:</b> <i>{html.escape(disp)}</i>"]
        inp = clean_species_label(labels.get(name, ""))
        if inp and inp.lower() != disp.lower():
            rows_html.append(f"<b>Input organism:</b> <i>{html.escape(inp)}</i>")
        for m, p in parts.items():
            g = p.get(name)
            if g is None:
                continue
            extra = ""
            sup_row = support_by_method.get(m, {}).get(g)
            if sup_row:
                bits = []
                if _is_valid_num(sup_row.get("P(not split)")):
                    bits.append(f"P(not split)={float(sup_row['P(not split)']):.2f}")
                if _is_valid_num(sup_row.get("P(not merged)")):
                    bits.append(f"P(not merged)={float(sup_row['P(not merged)']):.2f}")
                if bits:
                    extra = " (" + ", ".join(bits) + ")"
            rows_html.append(f"<b>{html.escape(m)}:</b> {html.escape(clean_species_label(str(g)))}{html.escape(extra)}")
        gr = gap_map.get(name)
        if gr:
            if _is_valid_num(gr.get("max intraspecific")):
                rows_html.append(f"<b>Max intraspecific distance:</b> {float(gr['max intraspecific']) * 100:.2f}%")
            if gr.get("nearest neighbour") and _is_valid_num(gr.get("nearest-neighbour distance")):
                nn_disp = clean_species_label(str(gr["nearest neighbour"]))
                rows_html.append(
                    f"<b>Nearest neighbour:</b> <i>{html.escape(nn_disp)}</i> "
                    f"({float(gr['nearest-neighbour distance']) * 100:.2f}%)"
                )
            if _is_valid_num(gr.get("barcode gap")):
                rows_html.append(f"<b>Barcode gap:</b> {float(gr['barcode gap']) * 100:+.2f}%")
        body_html = "<p>" + "<br>".join(rows_html) + "</p>"
        lines.append(f"{nid}\t{_one_line(title_html)}\t{_one_line(body_html)}")
    return "\n".join(lines) + "\n"


def itol_summary_tsv(order: list[str], parts: dict[str, dict], name_to_itol_id: dict[str, str],
                     itol_id_to_label: dict[str, str], labels: dict | None = None,
                     gap_rows: list[dict] | None = None,
                     support_by_method: dict[str, dict[str, dict]] | None = None) -> str:
    """Tab-separated summary matching the exact iTOL leaf IDs."""
    labels = labels or {}
    gap_map = {r["sequence"]: r for r in (gap_rows or []) if "sequence" in r}
    support_by_method = support_by_method or {}
    methods = list(parts)
    sup_methods = [m for m in ("mPTP", "PTP") if m in support_by_method]
    cols = ["itol_id", "species_label", "input_organism"] + methods
    for m in sup_methods:
        cols += [f"{m}_P_not_split", f"{m}_P_not_merged"]
    if gap_map:
        cols += ["max_intraspecific_pct", "nearest_neighbour", "nearest_neighbour_pct", "barcode_gap_pct"]
    lines = ["\t".join(cols)]
    for name in order:
        nid = name_to_itol_id.get(name, "")
        disp = itol_id_to_label.get(nid, clean_species_label(name))
        row = [nid, _one_line(disp), _one_line(clean_species_label(labels.get(name, "")))]
        for m in methods:
            row.append(_one_line(clean_species_label(str(parts[m].get(name, "")))))
        for m in sup_methods:
            g = parts.get(m, {}).get(name)
            sr = support_by_method.get(m, {}).get(g, {})
            row.append(f"{float(sr['P(not split)']):.4f}" if _is_valid_num(sr.get("P(not split)")) else "")
            row.append(f"{float(sr['P(not merged)']):.4f}" if _is_valid_num(sr.get("P(not merged)")) else "")
        if gap_map:
            gr = gap_map.get(name, {})
            row.append(f"{float(gr['max intraspecific']) * 100:.4f}" if _is_valid_num(gr.get("max intraspecific")) else "")
            row.append(_one_line(clean_species_label(str(gr.get("nearest neighbour") or ""))))
            row.append(f"{float(gr['nearest-neighbour distance']) * 100:.4f}" if _is_valid_num(gr.get("nearest-neighbour distance")) else "")
            row.append(f"{float(gr['barcode gap']) * 100:.4f}" if _is_valid_num(gr.get("barcode gap")) else "")
        lines.append("\t".join(row))
    return "\n".join(lines) + "\n"


def _readme_text(filenames: list[str]) -> str:
    ann = [f for f in filenames if f.endswith(".txt") and f != "README_iTOL.txt"]
    listing = "\n".join(f"  - {f}" for f in ann)
    return (
        "MitoSuite Species Delimitation — iTOL Export Bundle\n"
        "===================================================\n\n"
        "How to visualize in iTOL (https://itol.embl.de):\n"
        "1. Open https://itol.embl.de/upload.cgi and upload `tree.nwk`.\n"
        "   (If `tree_mptp_mcmc.nwk` is present, it contains the mPTP/PTP MCMC combined tree\n"
        "   with identical leaf IDs so all annotation files work with either tree.)\n"
        "2. Select the annotation files below and drag-and-drop them onto the tree canvas:\n"
        f"{listing}\n\n"
        "Tips for publication-ready figures in iTOL:\n"
        "- In the Control Panel -> Basic -> Label options, enable 'Aligned' labels so all\n"
        "  species delimitation strips align neatly beside the italic species names.\n"
        "- In Control Panel -> Datasets, you can reorder, hide/show, or recolor individual\n"
        "  method strips and toggle the K2P barcode-gap bars or mPTP support labels.\n"
        "- Click any tip on the tree to open the interactive detail card (from *_popup_details.txt).\n"
    )


def _method_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def build_itol_bundle(res: dict, labels: dict | None = None, methods: list[str] | None = None,
                      show_labels: bool = True, italic: bool = True,
                      include_input_names: bool = True, include_barcode_gap: bool = True,
                      include_popups: bool = True, include_support: bool = True) -> dict[str, str]:
    """Build all files of an iTOL export bundle as `{filename: text}`."""
    tree_file = res.get("tree")
    if not tree_file or not os.path.exists(tree_file):
        raise ValueError("No phylogenetic tree available for iTOL export.")

    from common.delimit import barcode_gap
    from common.delimit_plots import leaf_order

    idmap = res["idmap"]
    order = leaf_order(tree_file, idmap)
    labels = labels or {}
    all_parts = dict(res.get("parts") or {})
    chosen = [m for m in (methods or list(all_parts)) if m in all_parts]
    export_parts = {m: all_parts[m] for m in chosen}
    if include_input_names and labels and len(labels) == len(res.get("alignment", {})):
        export_parts["Names in input"] = labels

    name_to_id, id_to_label = itol_leaf_ids(order, labels=labels, show_labels=show_labels)
    ordered_ids = [name_to_id[n] for n in order]

    files: dict[str, str] = {}
    files["tree.nwk"] = itol_tree_newick(tree_file, idmap, name_to_id)
    if res.get("tree_support") and os.path.exists(res["tree_support"]):
        files["tree_mptp_mcmc.nwk"] = itol_tree_newick(res["tree_support"], idmap, name_to_id)

    files["01_labels.txt"] = itol_labels_dataset(id_to_label)
    files["02_label_style_italic.txt"] = itol_style_dataset(ordered_ids, italic=italic)

    next_idx = 3
    for m, part in export_parts.items():
        slug = _method_slug(m.replace("Names in input", "Input_names"))
        files[f"{next_idx:02d}_strip_{slug}.txt"] = itol_colorstrip_dataset(
            m, part, order, name_to_id, method_color=METHOD_COLORS.get(m, "#374151")
        )
        next_idx += 1

    # Barcode gap relative to Majority (or first available method)
    gap_rows: list[dict] = []
    ref_name = "Majority" if "Majority" in all_parts else (chosen[0] if chosen else "")
    if ref_name and res.get("dist") is not None:
        gap_df = barcode_gap(res["dist"], all_parts[ref_name])
        gap_rows = gap_df.to_dict("records")
        if include_barcode_gap:
            files[f"{next_idx:02d}_barcode_gap_k2p.txt"] = itol_barcode_gap_dataset(
                gap_rows, name_to_id, ref_name=ref_name
            )
            next_idx += 1

    # Support lookup per method
    support_by_method: dict[str, dict[str, dict]] = {}
    for m in ("mPTP", "PTP"):
        sup_df = res.get(m, {}).get("support")
        if sup_df is not None and len(sup_df):
            srows = sup_df.to_dict("records")
            support_by_method[m] = {r["species"]: r for r in srows if "species" in r}
            if include_support and m in all_parts:
                txt = itol_mptp_support_dataset(tree_file, idmap, all_parts[m], srows, name_to_id, method=m)
                if txt:
                    files[f"{next_idx:02d}_{m.lower()}_support.txt"] = txt
                    next_idx += 1

    if include_popups:
        files[f"{next_idx:02d}_popup_details.txt"] = itol_popup_dataset(
            order, export_parts, name_to_id, id_to_label, labels=labels,
            gap_rows=gap_rows, support_by_method=support_by_method,
        )

    files["summary_table.tsv"] = itol_summary_tsv(
        order, export_parts, name_to_id, id_to_label, labels=labels,
        gap_rows=gap_rows, support_by_method=support_by_method,
    )
    files["README_iTOL.txt"] = _readme_text(sorted(files))
    return files


def build_itol_zip(res: dict, labels: dict | None = None, **kwargs) -> bytes:
    """Package `build_itol_bundle(...)` into a ZIP archive ready for download."""
    files = build_itol_bundle(res, labels=labels, **kwargs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fname in sorted(files):
            z.writestr(fname, files[fname])
    return buf.getvalue()


def phylostudio_dataset_csv(order: list[str], parts: dict[str, dict], name_to_itol_id: dict[str, str],
                            labels: dict | None = None, gap_rows: list[dict] | None = None,
                            support_by_method: dict[str, dict[str, dict]] | None = None) -> str:
    """Build a PhyloStudio-compatible CSV table (1st column = Taxon matching tree tip IDs) with
    categorical delimitation columns (Color Strips) and numeric K2P/support columns (Bars/Heatmaps)."""
    labels = labels or {}
    gap_map = {r["sequence"]: r for r in (gap_rows or []) if "sequence" in r}
    support_by_method = support_by_method or {}
    methods = [m for m in parts if m != "Names in input"]
    has_input = "Names in input" in parts or (bool(labels) and len(labels) == len(order))
    sup_methods = [m for m in ("mPTP", "PTP") if m in support_by_method]

    cols = ["Taxon"] + methods
    if has_input:
        cols.append("Input_organism")
    for m in sup_methods:
        cols += [f"{m}_P_not_split", f"{m}_P_not_merged"]
    if gap_map:
        cols += ["Max_intraspecific_K2P_pct", "Nearest_neighbour_K2P_pct", "Barcode_gap_pct"]

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(cols)
    for name in order:
        nid = name_to_itol_id.get(name)
        if not nid:
            continue
        row = [nid]
        for m in methods:
            row.append(_one_line(clean_species_label(str(parts[m].get(name, "")))))
        if has_input:
            raw_inp = parts.get("Names in input", {}).get(name) or labels.get(name, "")
            row.append(_one_line(clean_species_label(str(raw_inp))))
        for m in sup_methods:
            g = parts.get(m, {}).get(name)
            sr = support_by_method.get(m, {}).get(g, {})
            row.append(f"{float(sr['P(not split)']):.4f}" if _is_valid_num(sr.get("P(not split)")) else "")
            row.append(f"{float(sr['P(not merged)']):.4f}" if _is_valid_num(sr.get("P(not merged)")) else "")
        if gap_map:
            gr = gap_map.get(name, {})
            row.append(f"{float(gr['max intraspecific']) * 100:.3f}" if _is_valid_num(gr.get("max intraspecific")) else "")
            row.append(f"{float(gr['nearest-neighbour distance']) * 100:.3f}" if _is_valid_num(gr.get("nearest-neighbour distance")) else "")
            row.append(f"{float(gr['barcode gap']) * 100:.3f}" if _is_valid_num(gr.get("barcode gap")) else "")
        writer.writerow(row)
    return buf.getvalue()


def build_phylostudio_payload(res: dict, labels: dict | None = None, methods: list[str] | None = None,
                              show_labels: bool = True, include_input_names: bool = True,
                              include_barcode_gap: bool = True,
                              title: str = "Species Delimitation (MitoSuite)") -> dict:
    """Build a direct PhyloStudio /api/handoff payload with rooted tree, clean species renames,
    and a CSV dataset containing all delimitation partitions, K2P distances, and mPTP supports."""
    tree_file = res.get("tree")
    if not tree_file or not os.path.exists(tree_file):
        raise ValueError("No phylogenetic tree available for PhyloStudio export.")

    from common.delimit import barcode_gap
    from common.delimit_plots import leaf_order
    from common.phylostudio import build_tree_handoff_payload

    idmap = res["idmap"]
    order = leaf_order(tree_file, idmap)
    labels = labels or {}
    all_parts = dict(res.get("parts") or {})
    chosen = [m for m in (methods or list(all_parts)) if m in all_parts]
    export_parts = {m: all_parts[m] for m in chosen}
    if include_input_names and labels and len(labels) == len(res.get("alignment", {})):
        export_parts["Names in input"] = labels

    name_to_id, id_to_label = itol_leaf_ids(order, labels=labels, show_labels=show_labels)
    tree_text = itol_tree_newick(tree_file, idmap, name_to_id)

    gap_rows: list[dict] = []
    ref_name = "Majority" if "Majority" in all_parts else (chosen[0] if chosen else "")
    if include_barcode_gap and ref_name and res.get("dist") is not None:
        gap_rows = barcode_gap(res["dist"], all_parts[ref_name]).to_dict("records")

    support_by_method: dict[str, dict[str, dict]] = {}
    for m in ("mPTP", "PTP"):
        sup_df = res.get(m, {}).get("support")
        if sup_df is not None and len(sup_df):
            support_by_method[m] = {r["species"]: r for r in sup_df.to_dict("records") if "species" in r}

    dataset_csv = phylostudio_dataset_csv(
        order, export_parts, name_to_id, labels=labels,
        gap_rows=gap_rows, support_by_method=support_by_method,
    )
    return build_tree_handoff_payload(
        tree_text=tree_text,
        title=title,
        filename="species_delimitation_tree",
        source="mitosuite",
        dataset_csv=dataset_csv,
        renames=id_to_label,
    )
