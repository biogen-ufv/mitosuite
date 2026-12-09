import copy
import io
import re
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from Bio import SeqIO
import streamlit as st

from common import gene_order as go_core
from common import order_hub, workspace

from common.genes import DEFAULT_CLASS_COLORS, cds_class_name, feature_name, infer_leu_ser_anticodons, order_label
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes, safe_dpi

# Allows large gene-order figures without disabling PIL's decompression-bomb check
# for the whole process (None turned it off for every module).
Image.MAX_IMAGE_PIXELS = max(Image.MAX_IMAGE_PIXELS or 0, 400_000_000)

LEGEND_ITEMS = [
    ("COX", "COX"),
    ("CYTB", "CYTB"),
    ("ATP", "ATP"),
    ("ND", "ND"),
    ("CDS", "Other CDS"),
    ("RRNA", "rRNA"),
    ("TRNA", "tRNA"),
    ("DLOOP", "Control region"),
    ("SPACER", "Spacer"),
]

_RELEVANT_TYPES = ("gene", "rrna", "trna", "control_region", "spacer")


def feature_color_class(feature):
    """Maps a Gene Order feature dict to the Circular Genome Viewer color class."""
    ftype = (feature.get("type") or "").lower()
    if ftype == "gene":
        return cds_class_name(feature.get("name", ""))
    if ftype == "rrna":
        return "RRNA"
    if ftype == "trna":
        return "TRNA"
    if ftype == "control_region":
        return "DLOOP"
    if ftype == "spacer":
        return "SPACER"
    return "CDS"


def _contrast_text_color(hex_color):
    """Returns pure black or white ink maximizing WCAG 2.1 contrast against hex_color."""
    c = (hex_color or "").lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return "#FFFFFF"
    try:
        rgb = [int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    except ValueError:
        return "#FFFFFF"
    lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    rel_lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    contrast_white = 1.05 / (rel_lum + 0.05)
    contrast_black = (rel_lum + 0.05) / 0.05
    return "#000000" if contrast_black >= contrast_white else "#FFFFFF"


def _estimate_text_width_pt(text, fontsize, bold=True):
    """Conservative width estimate (points) for DejaVu Sans labels."""
    if not text:
        return 0.0
    narrow = set("iIl1|!.,:;'()[]")
    wide = set("WMQGO")
    w = 0.0
    for ch in str(text):
        if ch in narrow:
            w += 0.42
        elif ch in wide:
            w += 0.88
        elif ch.isupper() or ch.isdigit():
            w += 0.74
        else:
            w += 0.62
    return w * fontsize * (1.06 if bold else 1.0)


def _solve_non_overlapping_x(anchors, half_widths, x_left, x_right):
    """Places 1D labels as close as possible to anchors without overlap (exact PAVA).

    Minimizes sum((x_k - anchor_k)^2) subject to:
        x_{k+1} - x_k >= half_widths[k] + half_widths[k+1]
        x_0 - half_widths[0] >= x_left
        x_{m-1} + half_widths[m-1] <= x_right

    Preserves input ordering strictly, so leader lines never cross.
    """
    m = len(anchors)
    if m == 0:
        return []
    if m == 1:
        lo = x_left + half_widths[0]
        hi = x_right - half_widths[0]
        if lo > hi:
            return [(x_left + x_right) / 2.0]
        return [min(hi, max(lo, anchors[0]))]

    offsets = [0.0] * m
    for k in range(1, m):
        offsets[k] = offsets[k - 1] + half_widths[k - 1] + half_widths[k]

    shifted = [anchors[k] - offsets[k] for k in range(m)]

    # Pool Adjacent Violators Algorithm (isotonic non-decreasing regression)
    blocks = []  # [sum_val, count]
    for val in shifted:
        blocks.append([val, 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            s2, n2 = blocks.pop()
            blocks[-1][0] += s2
            blocks[-1][1] += n2

    z = []
    for s_val, cnt in blocks:
        z.extend([s_val / cnt] * cnt)

    z_min = x_left + half_widths[0]
    z_max = x_right - half_widths[-1] - offsets[-1]
    if z_min <= z_max:
        z = [min(z_max, max(z_min, v)) for v in z]
        return [z[k] + offsets[k] for k in range(m)]

    # Extreme density fallback: proportional distribution inside [x_left, x_right]
    total_w = offsets[-1] + half_widths[0] + half_widths[-1]
    scale = (x_right - x_left) / total_w if total_w > 0 else 1.0
    return [x_left + (half_widths[0] + offsets[k]) * scale for k in range(m)]


def _nice_tick_interval(max_length):
    """Selects a clean round tick interval in bp for the genome scale bar."""
    if max_length <= 0:
        return 1
    target = max_length / 9.0
    for step in (100, 200, 500, 1000, 2000, 2500, 5000, 10000, 20000, 50000, 100000):
        if step >= target:
            return step
    return max(1, int(round(target, -4)))


def _build_legend(species_data, colors):
    """Builds legend handles and labels matching the viewer palette (Other CDS only when present)."""
    present_classes = {
        feature_color_class(f)
        for sp in species_data
        for f in sp.get("features", [])
        if f.get("type") in _RELEVANT_TYPES and f.get("name")
    }
    handles, labels = [], []
    for cls, label in LEGEND_ITEMS:
        if cls == "CDS" and "CDS" not in present_classes:
            continue
        handles.append(mpatches.Patch(facecolor=colors[cls], edgecolor="#111111", lw=0.6))
        labels.append(label)
    return handles, labels


def normalize_feature_name(name_raw, feature_type=None):
    """Gene Order labels (COI, 12S, CR, one-letter tRNAs) from the shared normalizer."""
    if not name_raw:
        return ""
    return order_label(name_raw, feature_type)


_OL_TEXT = re.compile(r"light|l[- ]?strand|\bol\b|ori[- ]?l\b|\borl\b", re.I)
_OH_TEXT = re.compile(r"heavy|h[- ]?strand|\boh\b|ori[- ]?h\b|\borh\b", re.I)


def replication_origin_label(feature):
    """OL / OH from the rep_origin qualifiers (light / heavy strand origin); "Ori" if unstated."""
    q = feature.qualifiers
    text = " ".join(str(v) for k in ("note", "gene", "product", "label", "standard_name") for v in q.get(k, []))
    if _OL_TEXT.search(text):
        return "OL"
    if _OH_TEXT.search(text):
        return "OH"
    return "Ori"


@st.cache_data(show_spinner="Extracting gene order...")
def extract_species_data(gbk_text, min_spacer_len=10):
    """Extracts annotations, sequences and spacers in genome order, without duplicates."""
    seq_records = list(SeqIO.parse(io.StringIO(gbk_text), "genbank"))
    species_order_data = []

    for rec in seq_records:
        infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say
        organism = rec.annotations.get("organism")
        accession_list = rec.annotations.get("accessions")
        accession = accession_list[0] if accession_list else rec.id

        if not organism or organism.strip() in ["", "."]:
            species = accession.replace("_", " ")
        else:
            species = organism.replace("_", " ")

        raw_features = []
        for feature in rec.features:
            ftype = feature.type.lower()

            if ftype not in [
                "cds",
                "trna",
                "rrna",
                "d-loop",
                "d_loop",
                "control_region",
                "rep_origin",
            ]:
                continue

            if ftype in ["control_region", "d-loop", "d_loop"]:
                name = "Control region"
                norm_type = "control_region"
            elif ftype == "rep_origin":
                name = replication_origin_label(feature)
                norm_type = "control_region"
            elif ftype == "cds":
                norm_type = "gene"
                name = feature_name(feature) or feature.qualifiers.get("gene", feature.qualifiers.get("product", [None]))[0]
            else:
                norm_type = ftype  # Keeps 'trna' or 'rrna'
                name = feature_name(feature) or feature.qualifiers.get("gene", feature.qualifiers.get("product", [None]))[0]

            norm_name = normalize_feature_name(name, feature_type=norm_type) if name else ""

            if norm_name:
                raw_features.append(
                    {
                        "name": norm_name,
                        "start": int(feature.location.start),
                        "end": int(feature.location.end),
                        "strand": feature.location.strand,
                        "type": norm_type,
                    }
                )

        # Removes duplicates, keeping strand and position
        features_list = []
        for f in raw_features:
            is_dup = False
            for existing in features_list:
                if (
                    f["name"] == existing["name"]
                    and f["strand"] == existing["strand"]
                    and abs(f["start"] - existing["start"]) < 100
                ):
                    is_dup = True
                    existing["start"] = min(existing["start"], f["start"])
                    existing["end"] = max(existing["end"], f["end"])
                    break
            if not is_dup:
                features_list.append(f)

        features_list.sort(key=lambda x: (x["start"], x["end"]))

        # Merges intervals to build the spacers
        raw_intervals = sorted(
            [(f["start"], f["end"]) for f in features_list], key=lambda x: x[0]
        )

        merged_intervals = []
        for start, end in raw_intervals:
            if not merged_intervals:
                merged_intervals.append([start, end])
            else:
                if start < merged_intervals[-1][1]:
                    merged_intervals[-1][1] = max(merged_intervals[-1][1], end)
                else:
                    merged_intervals.append([start, end])

        spacers = []
        for i in range(len(merged_intervals) - 1):
            gap_start = merged_intervals[i][1]
            gap_end = merged_intervals[i + 1][0]
            if (gap_end - gap_start) >= min_spacer_len:
                spacers.append(
                    {
                        "name": "Spacer",
                        "start": gap_start,
                        "end": gap_end,
                        "strand": 1,
                        "type": "spacer",
                    }
                )

        features_list.extend(spacers)
        features_list.sort(key=lambda f: (f["start"], f["end"]))

        species_order_data.append(
            {
                "name": species,
                "features": features_list,
                "sequence": str(rec.seq),
                "length": len(rec.seq),
                "record": rec,
            }
        )

    max_len = max(sp["length"] for sp in species_order_data) if species_order_data else 0
    return species_order_data, max_len


def deduplicate_species(species_data):
    """Groups species with the same gene and spacer order (synteny) and assigns haplotypes."""
    # Circular genomes: compare orders after rotating/flipping each one to start at the same
    # anchor gene on the + strand, so the same arrangement annotated from another start or strand
    # is one haplotype. Spacers are strand-neutral.
    signed = {
        id(sp): [
            (f["name"], 0 if f.get("type") == "spacer" else (-1 if f.get("strand") == -1 else 1))
            for f in sp["features"] if f.get("name")
        ]
        for sp in species_data
    }
    anchor = go_core.choose_anchor(signed.values(), preference=("COI", "COII", "COIII", "CYTB", "ATP6", "ND1"))
    unique_orders = {}
    for sp in species_data:
        norm = go_core.normalize(signed[id(sp)], anchor)
        order = "-".join(f"{name}({strand})" for name, strand in norm)
        if order not in unique_orders:
            unique_orders[order] = [sp]
        else:
            unique_orders[order].append(sp)

    order_list = []
    total_species = len(species_data)
    for order_seq, sps in unique_orders.items():
        species_names = sorted(sp["name"] for sp in sps)
        count = len(sps)
        percent = 100 * count / total_species if total_species > 0 else 0
        order_list.append(
            {
                "Gene_Order": order_seq,
                "Count": count,
                "Percent": percent,
                "Species": ", ".join(species_names),
            }
        )

    order_list = sorted(order_list, key=lambda x: x["Count"], reverse=True)
    for i, entry in enumerate(order_list):
        entry["Haplotype_ID"] = f"Haplotype_{i+1}"

    deduped = []
    for entry in order_list:
        sp = unique_orders[entry["Gene_Order"]][0].copy()
        sp["name"] = entry["Haplotype_ID"]

        rec_copy = copy.copy(sp["record"])
        rec_copy.description = f"{entry['Haplotype_ID']} | Representative of: {entry['Species']}"
        sp["record"] = rec_copy

        deduped.append(sp)

    df_summary = pd.DataFrame(order_list)[
        ["Haplotype_ID", "Count", "Percent", "Species"]
    ]
    return deduped, df_summary


def export_deduplicated_gbk(deduped_species):
    """Returns the GenBank file bytes with the deduplicated records only."""
    records = [sp["record"] for sp in deduped_species if "record" in sp]
    buffer = io.StringIO()
    SeqIO.write(records, buffer, "genbank")
    return buffer.getvalue().encode("utf-8")


def plot_multi_species(species_data, max_length, settings):
    """Draws the proportional linear map with high-contrast, non-overlapping gene labels."""
    n = len(species_data)
    eff_max_len = max(max_length, 1)
    colors = {**DEFAULT_CLASS_COLORS, **(settings.get("colors") or {})}

    species_font_size = settings.get("species_font_size", 14)
    gene_font_size = settings.get("gene_font_size", 10)
    legend_font_size = settings.get("legend_font_size", 11)
    species_font = settings.get("species_font", "DejaVu Sans")
    gene_font = settings.get("gene_font", "DejaVu Sans")
    legend_font = settings.get("legend_font", "DejaVu Sans")

    # Determine physical horizontal dimensions from genome complexity and species names
    max_feats = max(
        (
            sum(1 for f in sp["features"] if f["type"] in _RELEVANT_TYPES and f["type"] != "spacer")
            for sp in species_data
        ),
        default=37,
    )
    max_sp_w_pt = max(
        (_estimate_text_width_pt(sp["name"], species_font_size, bold=True) for sp in species_data),
        default=80.0,
    )
    left_margin_in = max(1.4, min(4.8, (max_sp_w_pt + 28.0) / 72.0))
    right_margin_in = 0.30
    genome_panel_w_in = max(17.5, min(25.0, 17.5 + max(0, max_feats - 42) * 0.22))
    fig_w = left_margin_in + genome_panel_w_in + right_margin_in

    x_min = -eff_max_len * 0.015
    x_max = eff_max_len * 1.025
    pt_per_bp = (genome_panel_w_in * 72.0) / (x_max - x_min)
    avail_genome_pt = (eff_max_len * 1.02) * pt_per_bp

    min_vis_length = eff_max_len * 0.0038
    arrow_gap = 0.04
    arrow_h = 0.38
    leader_h = 0.24
    stub_h = 0.05
    text_pad = 0.03
    in_per_y = 0.65
    pt_per_y = in_per_y * 72.0

    # Pre-classify every labeled feature as inside-arrow or outside-callout
    per_species_layout = []
    max_horiz_outside_pt = 0.0
    max_vert_outside_count = 0
    max_outside_text_w_pt = 0.0

    for sp in species_data:
        features = [f for f in sp["features"] if f["type"] in _RELEVANT_TYPES]
        features.sort(key=lambda x: (x["start"], x["end"]))

        prepared = []
        outside_by_strand = {1: [], -1: []}

        for f in features:
            strand = -1 if f.get("strand") == -1 else 1
            f_start = f["start"]
            raw_len = max(f["end"] - f_start, 0)
            f_len = max(raw_len, min_vis_length) if f["type"] != "spacer" else raw_len
            arrow_head = 0.0 if f["type"] == "spacer" else min(f_len * 0.32, eff_max_len * 0.0045)

            inside_fs = None
            label = f.get("name") or ""
            if label and f["type"] != "spacer":
                body_pt = max(f_len - arrow_head, 0.0) * pt_per_bp
                # Fit horizontally inside the rectangular arrow body if it has clean margins
                for cand_fs in (gene_font_size, max(8.0, gene_font_size - 1.0), max(7.5, gene_font_size - 1.5)):
                    if body_pt >= _estimate_text_width_pt(label, cand_fs, bold=True) + 4.5 and (arrow_h * pt_per_y) >= cand_fs + 4.5:
                        inside_fs = cand_fs
                        break

                if inside_fs is None:
                    anchor_x = f_start + f_len / 2.0
                    outside_by_strand[strand].append(
                        {
                            "label": label,
                            "anchor_x": anchor_x,
                            "start": f_start,
                            "end": f["end"],
                        }
                    )

            prepared.append(
                {
                    "feature": f,
                    "strand": strand,
                    "f_start": f_start,
                    "f_len": f_len,
                    "arrow_head": arrow_head,
                    "inside_fs": inside_fs,
                }
            )

        for strand in (1, -1):
            items = outside_by_strand[strand]
            items.sort(key=lambda d: (d["anchor_x"], d["start"], d["end"]))
            horiz_sum = sum(_estimate_text_width_pt(it["label"], gene_font_size, bold=True) + 4.5 for it in items)
            max_horiz_outside_pt = max(max_horiz_outside_pt, horiz_sum)
            max_vert_outside_count = max(max_vert_outside_count, len(items))
            for it in items:
                max_outside_text_w_pt = max(
                    max_outside_text_w_pt,
                    _estimate_text_width_pt(it["label"], gene_font_size, bold=True),
                )

        per_species_layout.append((sp, prepared, outside_by_strand))

    # Choose upright (0 deg) outside labels whenever they fit cleanly; otherwise switch to 90 deg
    outside_rotation = 0 if max_horiz_outside_pt <= avail_genome_pt * 0.88 else 90
    outside_fs = float(gene_font_size)
    if outside_rotation == 90 and max_vert_outside_count > 0:
        needed_pt = max_vert_outside_count * (outside_fs * 1.15 + 3.5)
        if needed_pt > avail_genome_pt * 0.94:
            scale = (avail_genome_pt * 0.94) / needed_pt
            outside_fs = max(6.5, outside_fs * scale)

    if outside_rotation == 0:
        label_extent_y = (outside_fs * 1.20) / pt_per_y
    else:
        scaled_max_w = max_outside_text_w_pt * (outside_fs / max(gene_font_size, 1e-6))
        label_extent_y = (scaled_max_w + 4.0) / pt_per_y

    half_track = arrow_gap + arrow_h + leader_h + text_pad + label_extent_y
    track_gap = 0.36
    row_pitch = 2.0 * half_track + track_gap

    tick_y = -half_track - 0.32
    y_bottom = tick_y - 0.88
    y_top = (max(n, 1) - 1) * row_pitch + half_track + 0.24
    y_span = y_top - y_bottom

    axes_h_in = max(2.2, y_span * in_per_y)
    top_margin_in = 0.65
    bottom_margin_in = 0.15
    fig_h = axes_h_in + top_margin_in + bottom_margin_in

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=settings.get("dpi", PREVIEW_DPI))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(
        left=left_margin_in / fig_w,
        right=1.0 - right_margin_in / fig_w,
        top=1.0 - top_margin_in / fig_h,
        bottom=bottom_margin_in / fig_h,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_bottom, y_top)
    ax.axis("off")

    halo = [path_effects.withStroke(linewidth=2.2, foreground="white")]

    for i, (sp, prepared, outside_by_strand) in enumerate(per_species_layout):
        base_y = (n - 1 - i) * row_pitch

        # Subtle horizontal divider between consecutive species rows
        if i < n - 1:
            div_y = base_y - row_pitch / 2.0
            ax.plot(
                [0, eff_max_len],
                [div_y, div_y],
                color="#CBD5E1",
                lw=0.65,
                linestyle="--",
                zorder=0,
            )

        ax.text(
            -eff_max_len * 0.018,
            base_y,
            sp["name"],
            ha="right",
            va="center",
            fontsize=species_font_size,
            fontname=species_font,
            fontweight="bold",
            fontstyle="italic" if "Haplotype" not in sp["name"] else "normal",
            color="#111111",
        )

        ax.plot([0, sp["length"]], [base_y, base_y], color="#4B5563", lw=1.6, zorder=1)

        # Draw spacers behind gene arrows so arrows stay crisp
        for item in prepared:
            f = item["feature"]
            strand = item["strand"]
            f_start = item["f_start"]
            f_len = item["f_len"]
            arrow_head = item["arrow_head"]
            color = colors.get(feature_color_class(f), colors["CDS"])

            y_bot_box = base_y + arrow_gap if strand == 1 else base_y - arrow_gap - arrow_h

            if f["type"] == "spacer":
                if f_len > 0:
                    rect = plt.Rectangle(
                        (f_start, y_bot_box),
                        f_len,
                        arrow_h,
                        facecolor=color,
                        edgecolor="none",
                        zorder=1.5,
                    )
                    ax.add_patch(rect)
                continue

            if strand == 1:
                pts = [
                    [f_start, y_bot_box],
                    [f_start + f_len - arrow_head, y_bot_box],
                    [f_start + f_len, y_bot_box + arrow_h / 2.0],
                    [f_start + f_len - arrow_head, y_bot_box + arrow_h],
                    [f_start, y_bot_box + arrow_h],
                ]
                body_center_x = f_start + (f_len - arrow_head) / 2.0
            else:
                pts = [
                    [f_start + f_len, y_bot_box],
                    [f_start + arrow_head, y_bot_box],
                    [f_start, y_bot_box + arrow_h / 2.0],
                    [f_start + arrow_head, y_bot_box + arrow_h],
                    [f_start + f_len, y_bot_box + arrow_h],
                ]
                body_center_x = f_start + arrow_head + (f_len - arrow_head) / 2.0

            poly = mpatches.Polygon(
                pts,
                closed=True,
                facecolor=color,
                edgecolor="#111111",
                lw=0.65,
                zorder=2,
            )
            ax.add_patch(poly)

            if item["inside_fs"] is not None:
                ax.text(
                    body_center_x,
                    y_bot_box + arrow_h / 2.0,
                    f["name"],
                    ha="center",
                    va="center",
                    fontsize=item["inside_fs"],
                    fontname=gene_font,
                    fontweight="bold",
                    color=_contrast_text_color(color),
                    zorder=3,
                )

        # Place outside labels per strand using exact non-overlapping PAVA + leader lines
        for strand in (1, -1):
            items = outside_by_strand[strand]
            if not items:
                continue

            anchors = [it["anchor_x"] for it in items]
            if outside_rotation == 0:
                half_widths = [
                    (_estimate_text_width_pt(it["label"], outside_fs, bold=True) + 4.5) / 2.0 / pt_per_bp
                    for it in items
                ]
            else:
                hw = (outside_fs * 1.15 + 3.5) / 2.0 / pt_per_bp
                half_widths = [hw] * len(items)

            label_xs = _solve_non_overlapping_x(anchors, half_widths, 0.0, eff_max_len * 1.02)

            direction = 1.0 if strand == 1 else -1.0
            y_arrow_edge = base_y + direction * (arrow_gap + arrow_h)
            y_knee1 = y_arrow_edge + direction * stub_h
            y_knee2 = y_arrow_edge + direction * (leader_h - stub_h)
            y_tip = y_arrow_edge + direction * leader_h
            y_text = y_tip + direction * text_pad
            va = "bottom" if strand == 1 else "top"

            for it, lx in zip(items, label_xs):
                ax_pos = it["anchor_x"]
                ax.plot(
                    [ax_pos, ax_pos, lx, lx],
                    [y_arrow_edge, y_knee1, y_knee2, y_tip],
                    color="#475569",
                    lw=0.85,
                    solid_capstyle="round",
                    solid_joinstyle="round",
                    zorder=1.8,
                )
                ax.text(
                    lx,
                    y_text,
                    it["label"],
                    ha="center",
                    va=va,
                    rotation=outside_rotation,
                    fontsize=outside_fs,
                    fontname=gene_font,
                    fontweight="bold",
                    color="#000000",
                    path_effects=halo,
                    zorder=4,
                )

    # Bottom genome scale bar
    ax.plot([0, eff_max_len], [tick_y, tick_y], color="#111111", lw=1.2)
    tick_interval = _nice_tick_interval(eff_max_len)
    for x in range(0, eff_max_len + 1, tick_interval):
        ax.plot([x, x], [tick_y - 0.07, tick_y + 0.07], color="#111111", lw=1.1)
        tick_label = f"{x / 1000:g}k" if eff_max_len >= 2000 else f"{x}"
        ax.text(
            x,
            tick_y - 0.14,
            tick_label,
            ha="center",
            va="top",
            fontsize=legend_font_size,
            fontname=legend_font,
            fontweight="semibold",
            color="#111111",
        )

    ax.text(
        eff_max_len / 2.0,
        tick_y - 0.54,
        "Genome position (bp)",
        ha="center",
        va="top",
        fontsize=legend_font_size,
        fontstyle="italic",
        fontweight="semibold",
        fontname=legend_font,
        color="#111111",
    )

    handles, labels = _build_legend(species_data, colors)
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=max(1, len(handles)),
        bbox_to_anchor=(0.5, 1.0 - 0.12 / fig_h),
        frameon=False,
        prop={
            "family": legend_font,
            "size": legend_font_size,
            "weight": "semibold",
        },
    )
    for txt in leg.get_texts():
        txt.set_color("#111111")

    return fig


def plot_gene_order_blocks(species_data, s):
    """Draws the block diagram of the gene order (Figure 3)."""
    colors = {**DEFAULT_CLASS_COLORS, **(s.get("colors") or {})}

    n = len(species_data)
    block_width = 2.0
    block_height = 1.5
    strand_shift = 0.4
    spacing_between_chains = 0.6

    fig_height = max(4.5, n * 1.1 + 2.0)
    fig_width = 20.0
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=s.get("dpi", PREVIEW_DPI))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    max_blocks = max(
        len(
            [
                f for f in sp["features"]
                if f.get("type") in _RELEVANT_TYPES and f.get("name")
            ]
        )
        for sp in species_data
    ) if species_data else 1

    x_left_lim = -5.0
    x_right_lim = (max_blocks + 1) * block_width
    ax.set_xlim(x_left_lim, x_right_lim)

    y_min_limit = -1.5
    y_max_limit = n * (block_height + spacing_between_chains) + 1.2
    ax.set_ylim(y_min_limit, y_max_limit)
    ax.axis("off")

    feature_font_size = s.get("gene_font_size", 12)
    species_font_size = s.get("species_font_size", 12)
    legend_font_size = s.get("legend_font_size", 12)

    # Physical block size in points to prevent long labels from overflowing their boxes
    block_w_pt = (block_width * 0.9 / max(x_right_lim - x_left_lim, 1e-6)) * (fig_width * 0.92 * 72.0)
    block_h_pt = (block_height / max(y_max_limit - y_min_limit, 1e-6)) * (fig_height * 0.86 * 72.0)

    for i, sp in enumerate(species_data):
        y_base = (n - i - 1) * (block_height + spacing_between_chains)
        features = [
            f for f in sp["features"]
            if f.get("type") in _RELEVANT_TYPES and f.get("name")
        ]

        for j, f in enumerate(features):
            x = j * block_width
            color = colors.get(feature_color_class(f), colors["CDS"])
            y_box_base = y_base - block_height / 2

            if f["strand"] == -1:
                y_box_base -= strand_shift

            rect = plt.Rectangle(
                (x, y_box_base),
                block_width * 0.9,
                block_height,
                facecolor=color,
                edgecolor="#111111",
                linewidth=0.8,
            )
            ax.add_patch(rect)

            label = f["name"]
            y_text = y_box_base + block_height / 2
            # Clamp font size so rotated 90-deg text fits cleanly inside the block
            est_len_pt = _estimate_text_width_pt(label, feature_font_size, bold=True)
            fs_by_h = feature_font_size * (block_h_pt * 0.86) / max(est_len_pt, 1e-6)
            fs_by_w = block_w_pt / 1.30
            box_fs = max(6.0, min(feature_font_size, fs_by_h, fs_by_w))

            ax.text(
                x + (block_width * 0.9) / 2,
                y_text,
                label,
                ha="center",
                va="center",
                fontsize=box_fs,
                fontweight="bold",
                color=_contrast_text_color(color),
                rotation=90,
                fontname=s.get("gene_font", "DejaVu Sans"),
            )

        species_y = y_base
        ax.text(
            -0.5,
            species_y,
            sp["name"],
            ha="right",
            va="center",
            fontsize=species_font_size,
            fontweight="bold",
            color="#111111",
            fontname=s.get("species_font", "DejaVu Sans"),
        )

    handles, labels = _build_legend(species_data, colors)

    leg = ax.legend(
        handles=handles,
        labels=labels,
        loc="lower center",
        ncol=max(1, len(handles)),
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        prop={
            "family": s.get("legend_font", "DejaVu Sans"),
            "size": legend_font_size,
            "weight": "semibold",
        },
    )
    for txt in leg.get_texts():
        txt.set_color("#111111")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


_safe_dpi = safe_dpi


def fig_to_buffer(fig, fmt, dpi=PUBLICATION_DPI):
    """Converts a Matplotlib figure to an in-memory buffer (PNG or SVG) at publication quality."""
    return io.BytesIO(fig_to_bytes(fig, fmt=fmt, dpi=dpi))


def main():
    st.title("🔬 Mito-Order — Mitochondrial Gene Order Comparator")

    if order_hub.is_active():
        uploaded_file = order_hub.get_gbk_file()
        if not uploaded_file:
            order_hub.render_missing_gbk_notice()
            return
    else:
        uploaded_file = workspace.uploader(
            "Upload GenBank (.gbk)", type=["gbk", "gb", "genbank"]
        )

    if uploaded_file:
        gbk_text = uploaded_file.getvalue().decode("utf-8", errors="replace")

        ctrl1, ctrl2 = st.columns([1, 1])
        with ctrl1:
            min_spacer_len = st.number_input(
                "Minimum spacer size (bp):",
                min_value=1,
                value=10,
                step=1,
                key="mo_min_spacer_len",
                help="Spacers smaller than this threshold in base pairs will be ignored.",
            )
        with ctrl2:
            export_dpi = st.select_slider(
                "Publication resolution — PNG (DPI):",
                options=[150, 300, 600, 1200],
                value=PUBLICATION_DPI,
                key="mo_dpi",
                help="Resolution for downloaded PNG figures (600 DPI recommended for publication; SVG is vector).",
            )

        with st.expander("🎨 Color Scheme", expanded=False):
            cc = st.columns(5)
            color_cox = cc[0].color_picker("Cytochrome c oxidase (COX)", DEFAULT_CLASS_COLORS["COX"], key="mo_ccox")
            color_cytb = cc[1].color_picker("Cytochrome b (CYTB)", DEFAULT_CLASS_COLORS["CYTB"], key="mo_ccytb")
            color_atp = cc[2].color_picker("ATP synthase (ATP)", DEFAULT_CLASS_COLORS["ATP"], key="mo_catp")
            color_nd = cc[3].color_picker("NADH dehydrogenase (ND)", DEFAULT_CLASS_COLORS["ND"], key="mo_cnd")
            color_cds_other = cc[4].color_picker("Other CDS", DEFAULT_CLASS_COLORS["CDS"], key="mo_ccds")
            cc2 = st.columns(5)
            color_rrna = cc2[0].color_picker("rRNA", DEFAULT_CLASS_COLORS["RRNA"], key="mo_crrna")
            color_trna = cc2[1].color_picker("tRNA", DEFAULT_CLASS_COLORS["TRNA"], key="mo_ctrna")
            color_dloop = cc2[2].color_picker("D-loop / OL / Control", DEFAULT_CLASS_COLORS["DLOOP"], key="mo_cdloop")
            color_spacer = cc2[3].color_picker("Intergenic spacers", DEFAULT_CLASS_COLORS["SPACER"], key="mo_cspacer")

        class_colors = {
            "COX": color_cox,
            "CYTB": color_cytb,
            "ATP": color_atp,
            "ND": color_nd,
            "CDS": color_cds_other,
            "RRNA": color_rrna,
            "TRNA": color_trna,
            "DLOOP": color_dloop,
            "SPACER": color_spacer,
        }

        species_data, max_len = extract_species_data(
            gbk_text, min_spacer_len=min_spacer_len
        )
        if not species_data:
            st.error("No valid GenBank records were found in the uploaded file.")
            return

        settings = {
            "species_font_size": 14,
            "gene_font_size": 10,
            "legend_font_size": 11,
            "species_font": "DejaVu Sans",
            "gene_font": "DejaVu Sans",
            "legend_font": "DejaVu Sans",
            "colors": class_colors,
        }

        st.subheader("Proportional gene order — all species")
        fig1 = plot_multi_species(species_data, max_len, settings)
        st.pyplot(fig1, use_container_width=True)

        buf_png1 = fig_to_buffer(fig1, "png", dpi=export_dpi)
        buf_svg1 = fig_to_buffer(fig1, "svg")
        plt.close(fig1)

        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                f"📥 Download Figure 1 PNG ({export_dpi} DPI)",
                data=buf_png1,
                file_name="figure1.png",
                mime="image/png", on_click="ignore"
            )
        with col2:
            st.download_button(
                "📥 Download Figure 1 SVG",
                data=buf_svg1,
                file_name="figure1.svg",
                mime="image/svg+xml", on_click="ignore"
            )

        st.divider()

        if "mo_dedup_active" not in st.session_state:
            st.session_state["mo_dedup_active"] = False
        dedup_active = st.checkbox(
            "👉 Deduplicate species by gene order", key="mo_dedup_active"
        )

        if dedup_active:
            deduped_species, summary_df = deduplicate_species(species_data)

            st.subheader("Summary of unique haplotypes")
            st.dataframe(summary_df, use_container_width=True)

            gbk_bytes = export_deduplicated_gbk(deduped_species)
            st.download_button(
                label="📄 Download Deduplicated GenBank (.gbk)",
                data=gbk_bytes,
                file_name="deduplicated_mitogenomes.gbk",
                mime="text/plain",
                help="Downloads a GenBank file with one representative sequence per unique haplotype/syntenic arrangement.", on_click="ignore"
            )

            st.subheader("Proportional gene order — grouped species")
            fig2 = plot_multi_species(deduped_species, max_len, settings)
            st.pyplot(fig2, use_container_width=True)

            buf_png2 = fig_to_buffer(fig2, "png", dpi=export_dpi)
            buf_svg2 = fig_to_buffer(fig2, "svg")
            plt.close(fig2)

            col3, col4 = st.columns(2)
            with col3:
                st.download_button(
                    f"📥 Download Figure 2 PNG ({export_dpi} DPI)",
                    data=buf_png2,
                    file_name="figure2.png",
                    mime="image/png", on_click="ignore"
                )
            with col4:
                st.download_button(
                    "📥 Download Figure 2 SVG",
                    data=buf_svg2,
                    file_name="figure2.svg",
                    mime="image/svg+xml", on_click="ignore"
                )

            MAX_SPECIES_BLOCK = 30
            limited_deduped_species = deduped_species[:MAX_SPECIES_BLOCK]
            s_block = settings.copy()
            s_block["species_font_size"] = max(settings["species_font_size"], 14)
            s_block["gene_font_size"] = 12

            st.subheader("Grouped mitogenomes organization")
            fig3 = plot_gene_order_blocks(limited_deduped_species, s_block)
            st.pyplot(fig3, use_container_width=True)

            buf_png3 = fig_to_buffer(fig3, "png", dpi=export_dpi)
            buf_svg3 = fig_to_buffer(fig3, "svg")
            plt.close(fig3)

            col5, col6 = st.columns(2)
            with col5:
                st.download_button(
                    f"📥 Download Figure 3 PNG ({export_dpi} DPI)",
                    data=buf_png3,
                    file_name="figure3.png",
                    mime="image/png", on_click="ignore"
                )
            with col6:
                st.download_button(
                    "📥 Download Figure 3 SVG",
                    data=buf_svg3,
                    file_name="figure3.svg",
                    mime="image/svg+xml", on_click="ignore"
                )


if __name__ == "__main__":
    main()
