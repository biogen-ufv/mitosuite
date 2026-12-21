import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from common import gene_order as go_core
from common import order_hub, workspace
from rq.job import Job
from scipy.cluster.hierarchy import dendrogram, linkage, to_tree
from scipy.spatial.distance import pdist, squareform
from streamlit_autorefresh import st_autorefresh

from common.files import reset_dir, session_dir, unique_safe_names
from common import notify
from common.queue import get_queue
from common import jobs

# progressiveMauve has no time limit of its own; the background job's limit is 12 h
MAUVE_TIMEOUT = int(os.environ.get("MAUVE_TIMEOUT", 6 * 3600))
from common.plots import PREVIEW_DPI, show_matplotlib, show_plotly

# Global style for static Matplotlib plots
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# ==========================================
# EMAIL NOTIFICATION & WORKER WRAPPER
# ==========================================

def run_mauve_job(
    files_data: list,
    mauve_executable: str = "",
    genome_names: list = None,
    user_email: str = "",
    notification_job_id: str = ""
) -> dict:
    """Wrapper function for running progressiveMauve alignment in background workers.
    `mauve_executable` is ignored (kept for jobs already queued): the installed binary is used.
    The genome names travel with the result, so recovering the job by its ID in another browser
    session labels the figures with the genomes aligned and not with whatever was named last."""
    mauve_executable = get_mauve_executable()
    start_time = datetime.now()
    dataset_name = f"{len(files_data)} genomes alignment" if len(files_data) > 1 else (files_data[0][0] if files_data else "Genome alignment")

    # Send start email notification at job initiation
    if user_email.strip():
        notify.job_started(user_email, "MitoSuite Mauve", "alignment", notification_job_id, dataset_name)

    with tempfile.TemporaryDirectory() as tmp_dir:
        genome_paths = []
        safe = mauve_input_names(files_data)
        for fname, (_, fbytes) in zip(safe, files_data):
            fpath = os.path.join(tmp_dir, fname)
            with open(fpath, "wb") as f:
                f.write(fbytes)
            genome_paths.append(fpath)

        output_xmfa = os.path.join(tmp_dir, "mauve_alignment.xmfa")
        cmd = [mauve_executable, "--output", output_xmfa] + genome_paths

        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=MAUVE_TIMEOUT)

        xmfa_bytes = b""
        backbone_bytes = b""

        if os.path.exists(output_xmfa):
            with open(output_xmfa, "rb") as f:
                xmfa_bytes = f.read()

        backbone_path = output_xmfa + ".backbone"
        if os.path.exists(backbone_path):
            with open(backbone_path, "rb") as f:
                backbone_bytes = f.read()

        end_time = datetime.now()
        duration_seconds = (end_time - start_time).total_seconds()
        duration_str = notify.format_duration(duration_seconds)

        # Send completion email notification with execution time
        if user_email.strip():
            notify.job_finished(user_email, "MitoSuite Mauve", "alignment", notification_job_id, dataset_name, duration_str)

        return {
            "xmfa_bytes": xmfa_bytes,
            "backbone_bytes": backbone_bytes,
            "genome_names": list(genome_names) if genome_names
            else [os.path.splitext(fname)[0] for fname, _ in files_data],
            "elapsed_time": duration_str
        }


# ==========================================
# HELPER AND PROCESSING FUNCTIONS
# ==========================================

def get_mauve_executable():
    """Locates the progressiveMauve binary in the system PATH or fallback local path."""
    return shutil.which("progressiveMauve") or "progressiveMauve"


# progressiveMauve chooses its parser from the file extension and aborts with a C++ exception
# ("failed mapping file") on an extension it does not know, .gbff and .genbank among them.
# Every input is therefore written under a name that says what the file holds.
def mauve_input_names(items) -> list:
    """Safe, unique file names for `(name, bytes)` pairs, extension set from the content."""
    renamed = []
    for fname, data in items:
        stem = os.path.splitext(fname)[0] or "genome"
        is_gb = data.lstrip()[:5].upper() == b"LOCUS"
        renamed.append(f"{stem}{'.gb' if is_gb else '.fasta'}")
    return unique_safe_names(renamed)


# Measured with the installed progressiveMauve on a 17 kb mitogenome carrying a single synthetic
# inversion: 90 bp is absent from the backbone, 100 bp is reported. Short inversions, such as the
# ~70 bp ones between the control regions of some birds, are below what the aligner reports.
MIN_INVERSION_NOTE = (
    "progressiveMauve reports rearrangements down to about **100 bp** with the settings used here "
    "(measured: a 90 bp inversion is absent from the backbone, a 100 bp one is reported). Shorter "
    "inversions, such as the ~70 bp ones often found between the control regions of birds, do not "
    "appear in these figures; use **Repeats** or **The One RingMap** to look for them."
)

def run_progressive_mauve(output_file, input_files, mauve_executable):
    cmd = [mauve_executable, "--output", output_file] + input_files
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=MAUVE_TIMEOUT)
        st.success("Progressive Mauve completed successfully!")
    except FileNotFoundError:
        st.error(f"Mauve executable not found at: `{mauve_executable}`.")
    except subprocess.CalledProcessError as e:
        st.error(f"Error running Mauve:\n{e.stderr}")
    except subprocess.TimeoutExpired:
        st.error(f"Mauve did not finish within {MAUVE_TIMEOUT // 3600} h.")


def _clear_mauve_name_widgets():
    """Forgets the per-genome name boxes. Their widget state outlives the backbone it was typed
    for, so without this a new alignment keeps the names of the previous one."""
    for i in range(st.session_state.pop("mauve_name_slots", 0)):
        st.session_state.pop(f"name_{i}", None)


def _set_mauve_genome_names(genome_names):
    _clear_mauve_name_widgets()
    if genome_names:
        st.session_state["mauve_genome_names"] = list(genome_names)
    else:
        st.session_state.pop("mauve_genome_names", None)


def run_mauve_direct_for_files(files, genome_names=None, show_ui_messages=True):
    """Writes per-genome files to this session's Mauve dir and runs progressiveMauve synchronously."""
    mauve_exec = get_mauve_executable()
    app_tmp_dir = str(reset_dir(session_dir("mauve")))
    genome_paths = []
    for uf, fname in zip(files, mauve_input_names([(u.name, u.getvalue()) for u in files])):
        path = os.path.join(app_tmp_dir, fname)
        with open(path, "wb") as f:
            f.write(uf.getvalue())
        genome_paths.append(path)

    output_xmfa = os.path.join(app_tmp_dir, "mauve_alignment.xmfa")
    cmd = [mauve_exec, "--output", output_xmfa] + genome_paths
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=MAUVE_TIMEOUT)
        _set_mauve_genome_names(genome_names or [os.path.splitext(u.name)[0] for u in files])
        if show_ui_messages:
            st.success("Progressive Mauve completed successfully!")
        return True, output_xmfa
    except FileNotFoundError:
        msg = f"Mauve executable not found at: `{mauve_exec}`."
        if show_ui_messages:
            st.error(msg)
        return False, msg
    except subprocess.CalledProcessError as e:
        msg = f"Error running Mauve:\n{e.stderr}"
        if show_ui_messages:
            st.error(msg)
        return False, msg
    except subprocess.TimeoutExpired:
        msg = f"Mauve did not finish within {MAUVE_TIMEOUT // 3600} h."
        if show_ui_messages:
            st.error(msg)
        return False, msg

def extract_block_order(df, num_genomes):
    genome_orders = {}
    for i in range(num_genomes):
        col_left = f"seq{i}_leftend"
        df[col_left] = pd.to_numeric(df[col_left], errors='coerce').fillna(0).astype(int)
        valid_df = df[df[col_left] != 0].copy()
        valid_df["abs_left"] = valid_df[col_left].abs()
        sorted_df = valid_df.sort_values(by="abs_left")

        block_order = []
        for idx, row in sorted_df.iterrows():
            block_id = idx + 1
            orient = "-" if row[col_left] < 0 else "+"
            block_order.append(f"{orient}Seg_{block_id}")
        genome_orders[f"Genome_{i}"] = block_order
    return genome_orders

DIST_DCJ = "Rearrangement: DCJ distance on shared backbone segments"
DIST_CONTENT = "Content: 1 − shared aligned length / mean genome length"


def _coerce_backbone(df, num_genomes):
    for i in range(num_genomes):
        for side in ("leftend", "rightend"):
            col = f"seq{i}_{side}"
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    return df


def read_backbone(target_file):
    """Reads a progressiveMauve .backbone table. Returns `(DataFrame, error)`; the error is a
    sentence for the user and the DataFrame is None when the file cannot be used. An alignment
    that found nothing writes a header-only or empty file, which is not a crash to report as one."""
    try:
        df = pd.read_csv(target_file, sep=r"\s+")
    except pd.errors.EmptyDataError:
        return None, ("This .backbone file is empty: progressiveMauve wrote no segment. "
                      "It happens when the alignment was interrupted or the genomes given share "
                      "nothing alignable. Run the alignment again and check its messages.")
    except pd.errors.ParserError as exc:
        return None, (f"This file is not a Mauve .backbone table ({exc}). The expected file is the "
                      "one named `*.xmfa.backbone`, with a seq0_leftend / seq0_rightend header.")
    except (UnicodeDecodeError, ValueError) as exc:
        return None, f"This .backbone file could not be read: {exc}"
    if df.empty:
        return None, ("This .backbone file has a header but no segment: the genomes given share no "
                      "region that progressiveMauve could align.")
    return df, ""


def _signed_segment_order(df, rows, i):
    """Signed order of the given backbone segments along genome i (negative coordinates =
    segment on the reverse strand)."""
    col = f"seq{i}_leftend"
    ordered = sorted(rows, key=lambda r: abs(df.at[r, col]))
    return [(str(r), -1 if df.at[r, col] < 0 else 1) for r in ordered]


def backbone_pair_support(df, num_genomes):
    """How much backbone each pair of genomes actually shares: the number of segments present in
    both, and that shared length over the mean of the two genome lengths. A DCJ distance rests on
    these: two genomes sharing one segment are 0 rearrangements apart whatever else differs."""
    df = _coerce_backbone(df, num_genomes)
    seg_len = {
        i: (df[f"seq{i}_rightend"].abs() - df[f"seq{i}_leftend"].abs()).abs() + 1
        for i in range(num_genomes)
    }
    genome_len = {
        i: max(int(df[f"seq{i}_leftend"].abs().max()), int(df[f"seq{i}_rightend"].abs().max()), 1)
        for i in range(num_genomes)
    }
    segments = np.zeros((num_genomes, num_genomes), dtype=int)
    fraction = np.ones((num_genomes, num_genomes))
    for i in range(num_genomes):
        for j in range(i + 1, num_genomes):
            shared = df.index[(df[f"seq{i}_leftend"] != 0) & (df[f"seq{j}_leftend"] != 0)].tolist()
            shared_bp = float(np.minimum(seg_len[i][shared], seg_len[j][shared]).sum()) if shared else 0.0
            f = round(shared_bp / ((genome_len[i] + genome_len[j]) / 2.0), 4)
            segments[i, j] = segments[j, i] = len(shared)
            fraction[i, j] = fraction[j, i] = f
    return segments, fraction


def calculate_distance_matrices(df, num_genomes):
    """Pairwise genome distances from a progressiveMauve backbone table.

    * DCJ: for each pair, the segments present in both genomes are written as a signed circular
      order in each genome and compared with the exact DCJ distance (number of inversions /
      translocations needed). It does not depend on the strand or start the genomes were given in.
      A pair with no segment in common shares no order to compare, so the distance is undefined
      (NaN) rather than 0: nothing in common is not the same as nothing rearranged.
    * Content: 1 - (aligned length shared by the pair) / (mean of the two genome lengths, estimated
      from the largest backbone coordinate)."""
    df = _coerce_backbone(df, num_genomes)
    seg_len = {
        i: (df[f"seq{i}_rightend"].abs() - df[f"seq{i}_leftend"].abs()).abs() + 1
        for i in range(num_genomes)
    }
    genome_len = {
        i: max(int(df[f"seq{i}_leftend"].abs().max()), int(df[f"seq{i}_rightend"].abs().max()), 1)
        for i in range(num_genomes)
    }
    dcj = np.zeros((num_genomes, num_genomes))
    content = np.zeros((num_genomes, num_genomes))
    for i in range(num_genomes):
        for j in range(i + 1, num_genomes):
            shared = df.index[(df[f"seq{i}_leftend"] != 0) & (df[f"seq{j}_leftend"] != 0)].tolist()
            if shared:
                d = go_core.dcj_distance(_signed_segment_order(df, shared, i), _signed_segment_order(df, shared, j))
                shared_bp = float(np.minimum(seg_len[i][shared], seg_len[j][shared]).sum())
            else:
                d, shared_bp = np.nan, 0.0
            c = max(0.0, 1.0 - shared_bp / ((genome_len[i] + genome_len[j]) / 2.0))
            dcj[i, j] = dcj[j, i] = d
            content[i, j] = content[j, i] = round(c, 4)
    return {DIST_DCJ: dcj, DIST_CONTENT: content}


def calculate_distance_matrix(df, num_genomes):
    """DCJ rearrangement distance matrix (see calculate_distance_matrices)."""
    return calculate_distance_matrices(df, num_genomes)[DIST_DCJ]


def _newick_label(label):
    label = str(label)
    if re.search(r"[\s(),:;'\[\]]", label):
        return "'" + label.replace("'", "''") + "'"
    return label


def scipy_to_newick(Z, labels):
    """Rooted ultrametric (UPGMA) Newick tree from a SciPy linkage matrix. Node heights are half the
    linkage distance, so the path between two leaves equals their clustering distance."""
    tree = to_tree(Z, False)

    def get_newick(node, parent_height, is_root):
        height = node.dist / 2.0
        branch = f":{max(0.0, parent_height - height):.6f}"
        if node.is_leaf():
            return f"{_newick_label(labels[node.id])}{branch}"
        inner = f"({get_newick(node.get_left(), height, False)},{get_newick(node.get_right(), height, False)})"
        return inner if is_root else inner + branch

    return get_newick(tree, tree.dist / 2.0, True) + ";"


# ==========================================
# INTERACTIVE VISUALIZATION FUNCTIONS
# ==========================================

def plot_mauve_layered_synteny(df, custom_names, num_genomes):
    """Recreates the classic Mauve GUI view: Linear genome tracks with connecting ribbons."""
    fig = go.Figure()
    # Genome 0 on top, in the order the files were given. The track order and the axis used to be
    # reversed twice over, which put the first genome at the bottom of the figure.
    y_positions = list(range(num_genomes, 0, -1))

    # 1. Draw genome baselines
    for i in range(num_genomes):
        y_pos = y_positions[i]
        col_left = f"seq{i}_leftend"
        col_right = f"seq{i}_rightend"

        max_pos = max(df[col_left].abs().max(), df[col_right].abs().max())

        fig.add_trace(go.Scatter(
            x=[0, max_pos], y=[y_pos, y_pos],
            mode='lines',
            line=dict(color='black', width=3),
            hoverinfo='skip',
            showlegend=False
        ))

    # 2. Draw connecting ribbons/polygons between adjacent genomes
    for i in range(num_genomes - 1):
        y_cur = y_positions[i]
        y_next = y_positions[i+1]

        cur_left, cur_right = f"seq{i}_leftend", f"seq{i}_rightend"
        next_left, next_right = f"seq{i+1}_leftend", f"seq{i+1}_rightend"

        df_pair = df[(df[cur_left] != 0) & (df[next_left] != 0)]

        for idx, row in df_pair.iterrows():
            x1_s, x1_e = abs(row[cur_left]), abs(row[cur_right])
            x2_s, x2_e = abs(row[next_left]), abs(row[next_right])

            inverted = (row[cur_left] * row[next_left] < 0)
            fill_color = "rgba(220, 20, 60, 0.35)" if inverted else "rgba(65, 105, 225, 0.35)"
            line_color = "crimson" if inverted else "royalblue"

            # Polygon coordinates
            x_poly = [x1_s, x1_e, x2_e, x2_s, x1_s]
            y_poly = [y_cur, y_cur, y_next, y_next, y_cur]

            hover_text = (
                f"<b>Backbone segment #{idx+1}</b><br>"
                f"<b>Orientation:</b> {'Inversion (-)' if inverted else 'Collinear (+)'}<br>"
                f"<b>{custom_names[i]}:</b> {x1_s:,} - {x1_e:,} bp<br>"
                f"<b>{custom_names[i+1]}:</b> {x2_s:,} - {x2_e:,} bp"
            )

            fig.add_trace(go.Scatter(
                x=x_poly, y=y_poly,
                fill='toself',
                fillcolor=fill_color,
                line=dict(color=line_color, width=1),
                hoverinfo='text',
                hovertext=hover_text,
                showlegend=False
            ))

    fig.update_layout(
        title=dict(text="<b>Mauve Layered Alignment View</b>", x=0.5),
        xaxis_title="Genomic Position (bp)",
        yaxis=dict(
            tickmode='array',
            tickvals=y_positions,
            ticktext=custom_names,
        ),
        height=max(400, 120 * num_genomes),
        template="plotly_white",
        hovermode="closest"
    )

    return fig


def plot_interactive_dotplot(df, idx_x, idx_y, name_x, name_y):
    """Generates an interactive Dot Plot to compare rearrangements between two genomes."""
    x_left, x_right = f"seq{idx_x}_leftend", f"seq{idx_x}_rightend"
    y_left, y_right = f"seq{idx_y}_leftend", f"seq{idx_y}_rightend"

    df_dot = df[(df[x_left] != 0) & (df[y_left] != 0)].copy()

    if len(df_dot) == 0:
        st.warning("No aligned blocks found between the two selected genomes.")
        return None

    fig = go.Figure()

    max_x = max(df_dot[x_left].abs().max(), df_dot[x_right].abs().max())
    max_y = max(df_dot[y_left].abs().max(), df_dot[y_right].abs().max())

    fig.add_trace(go.Scatter(
        x=[0, max(max_x, max_y)], y=[0, max(max_x, max_y)],
        mode='lines',
        line=dict(color='gray', dash='dash', width=1),
        name='Perfect Synteny',
        hoverinfo='skip'
    ))

    for idx, row in df_dot.iterrows():
        x_start, x_end = abs(row[x_left]), abs(row[x_right])
        y_start, y_end = abs(row[y_left]), abs(row[y_right])
        inverted = (row[x_left] * row[y_left] < 0)

        color = "crimson" if inverted else "royalblue"
        status = "Inversion" if inverted else "Collinear"
        y_coords = [y_end, y_start] if inverted else [y_start, y_end]

        hover_text = (
            f"<b>Backbone segment #{idx+1} ({status})</b><br>"
            f"<b>{name_x}:</b> {x_start:,} - {x_end:,} bp<br>"
            f"<b>{name_y}:</b> {y_start:,} - {y_end:,} bp"
        )

        fig.add_trace(go.Scatter(
            x=[x_start, x_end],
            y=y_coords,
            mode='lines+markers',
            line=dict(color=color, width=3),
            marker=dict(size=4),
            name=status,
            showlegend=False,
            hoverinfo='text',
            hovertext=hover_text
        ))

    fig.update_layout(
        title=dict(text=f"<b>Dot Plot of Rearrangements:</b> {name_x} vs {name_y}", x=0.5),
        xaxis_title=f"Position in {name_x} (bp)",
        yaxis_title=f"Position in {name_y} (bp)",
        width=750,
        height=700,
        template="plotly_white",
        hovermode="closest"
    )

    return fig


def plot_interactive_chord_circos(df, custom_names, num_genomes, all_pairs=True):
    """Interactive Circos Chord Diagram.

    With `all_pairs`, every pair of genomes is linked. Only consecutive genomes used to be linked,
    which made the diagram depend on the order the files happened to be given in: two genomes
    sharing a segment looked unrelated unless they sat next to each other on the circle."""
    fig = go.Figure()

    genome_sizes = []
    for i in range(num_genomes):
        col_left = f"seq{i}_leftend"
        col_right = f"seq{i}_rightend"
        max_coord = max(df[col_left].abs().max(), df[col_right].abs().max())
        genome_sizes.append(max_coord if max_coord > 0 else 10000)

    gap = 0.15
    total_slots = num_genomes * (1.0 + gap)
    slot_angle = (2 * np.pi) / total_slots
    arc_limits = {}
    current_angle = 0.0

    for i in range(num_genomes):
        arc_start = current_angle
        arc_end = arc_start + slot_angle
        arc_limits[i] = (arc_start, arc_end)
        current_angle = arc_end + (slot_angle * gap)

        angles = np.linspace(arc_start, arc_end, 50)
        x_arc = np.cos(angles)
        y_arc = np.sin(angles)

        fig.add_trace(go.Scatter(
            x=x_arc, y=y_arc,
            mode='lines',
            line=dict(color='black', width=6),
            name=custom_names[i],
            hoverinfo='text',
            hovertext=f"<b>Genome:</b> {custom_names[i]}<br><b>Size:</b> {genome_sizes[i]:,} bp"
        ))

        mid_angle = (arc_start + arc_end) / 2
        fig.add_annotation(
            x=1.15 * np.cos(mid_angle),
            y=1.15 * np.sin(mid_angle),
            text=f"<b>{custom_names[i]}</b>",
            showarrow=False,
            font=dict(size=12)
        )

    colors = px.colors.qualitative.Set2

    pairs = ([(i, j) for i in range(num_genomes) for j in range(i + 1, num_genomes)]
             if all_pairs else [(i, i + 1) for i in range(num_genomes - 1)])
    for g1, g2 in pairs:
        g1_start, _ = arc_limits[g1]
        g2_start, _ = arc_limits[g2]

        g1_lleft, g1_lright = f"seq{g1}_leftend", f"seq{g1}_rightend"
        g2_lleft, g2_lright = f"seq{g2}_leftend", f"seq{g2}_rightend"

        align_blocks = df[(df[g1_lleft] != 0) & (df[g2_lleft] != 0)]

        for idx, row in align_blocks.iterrows():
            s1, e1 = abs(row[g1_lleft]), abs(row[g1_lright])
            s2, e2 = abs(row[g2_lleft]), abs(row[g2_lright])

            ang1 = g1_start + (s1 / genome_sizes[g1]) * slot_angle
            ang2 = g2_start + (s2 / genome_sizes[g2]) * slot_angle

            p1 = (np.cos(ang1), np.sin(ang1))
            p2 = (np.cos(ang2), np.sin(ang2))

            t = np.linspace(0, 1, 30)
            bx = (1 - t)**2 * p1[0] + t**2 * p2[0]
            by = (1 - t)**2 * p1[1] + t**2 * p2[1]

            inverted = (row[g1_lleft] * row[g2_lleft] < 0)
            color_choice = "rgba(220, 20, 60, 0.5)" if inverted else colors[idx % len(colors)]

            hover_info = (
                f"<b>Backbone segment #{idx+1}</b><br>"
                f"<b>{custom_names[g1]}:</b> {s1:,} - {e1:,} bp<br>"
                f"<b>{custom_names[g2]}:</b> {s2:,} - {e2:,} bp<br>"
                f"<b>Orientation:</b> {'Inverted' if inverted else 'Collinear'}"
            )

            fig.add_trace(go.Scatter(
                x=bx, y=by,
                mode='lines',
                line=dict(color=color_choice, width=2),
                hoverinfo='text',
                hovertext=hover_info,
                showlegend=False
            ))

    fig.update_layout(
        title=dict(text="<b>Interactive Circos Chord Diagram</b>", x=0.5),
        width=750,
        height=750,
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        template="plotly_white"
    )

    return fig

# ==========================================
# MAIN STREAMLIT APPLICATION
# ==========================================

def main():
    st.title("🧬 MitoSuite: Advanced Synteny and Rearrangement Analysis")

    # --- REDIS CONFIGURATION & CONNECTION ---
    redis_conn, q = get_queue()
    redis_available = q is not None

    # --- RECOVER RESULTS BY JOB ID ---
    with st.expander("🔍 Recover Previous Results by Job ID", expanded=False):
        col_rec1, col_rec2 = st.columns([3, 1])
        with col_rec1:
            input_job_id = st.text_input("Enter your Job ID:", placeholder="e.g., 550e8400-e29b-41d4-a716-446655440000")
        with col_rec2:
            st.write("")
            st.write("")
            if st.button("Fetch Results", use_container_width=True):
                if input_job_id.strip():
                    st.session_state["mauve_job_id"] = input_job_id.strip()
                    st.rerun()

    tab1, tab2 = st.tabs(["🚀 Run Mauve", "📊 Synteny & Tree Visualization"])

    # ------------------------------------------
    # TAB 1: RUN MAUVE
    # ------------------------------------------
    with tab1:
        st.header("1. Automatic Progressive Mauve Execution")

        app_tmp_dir = str(session_dir("mauve"))   # this browser session only

        col_btn_clear, col_null = st.columns([1, 2])
        with col_btn_clear:
            if st.button("🧹 Clear Temp Directory"):
                reset_dir(session_dir("mauve"))
                _set_mauve_genome_names(None)
                st.success("Temporary files successfully removed!")
                st.rerun()

        col_cfg1, col_cfg2 = st.columns(2)
        with col_cfg1:
            mauve_exec = get_mauve_executable()
            st.caption(f"progressiveMauve: `{mauve_exec}`")
        with col_cfg2:
            user_email = st.text_input(
                "📧 Notification Email (Optional):",
                value="",
                placeholder="user@example.com",
                help="Enter your email to receive a start notification with your Job ID and a completion notification with execution time."
            )
            user_email = user_email.strip()
            bad_email = bool(user_email) and not notify.valid_email(user_email)
            if bad_email:
                st.error("Invalid e-mail address (one address only).")

        shared_names = None
        if order_hub.is_active():
            uploaded_files, shared_names = order_hub.get_mauve_files()
            if uploaded_files:
                st.info(
                    f"📂 Using **{len(uploaded_files)}** individual genome file(s) from the shared dataset above."
                )
                if len(uploaded_files) < 2:
                    st.warning("At least 2 genomes are required for Mauve multiple genome alignment.")
            else:
                st.info(
                    "⬆️ Upload GenBank or FASTA file(s) (or select Workspace genomes) "
                    "in the shared dataset panel above to run Mauve."
                )
        else:
            raw_uploaded = workspace.uploader(
                "Upload GenBank / FASTA files (.gb / .gbk / .gbff / .genbank / .fasta / .fa / .fna)",
                type=sorted(workspace.GB_TYPES | workspace.FASTA_TYPES),
                accept_multiple_files=True
            )
            uploaded_files = raw_uploaded
            if raw_uploaded and len(raw_uploaded) == 1:
                parsed = order_hub.parse_uploaded_files(
                    ((raw_uploaded[0].name, raw_uploaded[0].getvalue()),)
                )
                if len(parsed["mauve_items"]) > 1:
                    uploaded_files = [workspace.WsFile(b, n) for n, b in parsed["mauve_items"]]
                    shared_names = parsed["genome_names"]

        can_run_mauve = bool(uploaded_files) and len(uploaded_files) >= 2

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            run_direct = st.button(
                "🚀 Run Direct (Interactive)",
                type="primary",
                use_container_width=True,
                disabled=not can_run_mauve,
                help="Run analysis directly in this interactive session."
            )

        with col_b2:
            run_bg = st.button(
                "⏳ Run in Background (Redis Queue)",
                type="secondary",
                use_container_width=True,
                disabled=not (can_run_mauve and redis_available) or bad_email,
                help="Run analysis in the background queue. You can close the browser and recover results anytime using your Job ID."
            )

        if uploaded_files and not redis_available:
            st.caption("ℹ️ **Note:** Background execution requires an active Redis service connection.")

        # --- DIRECT EXECUTION ---
        if run_direct and can_run_mauve:
            with st.spinner("Aligning genomes with Progressive Mauve..."):
                run_mauve_direct_for_files(
                    uploaded_files, genome_names=shared_names, show_ui_messages=True
                )

        # --- BACKGROUND EXECUTION ---
        RETENTION_HOURS = 24
        RETENTION_SECONDS = RETENTION_HOURS * 3600

        if run_bg and can_run_mauve and redis_available:
            names = list(shared_names or [os.path.splitext(uf.name)[0] for uf in uploaded_files])
            _set_mauve_genome_names(names)
            files_data = [(uf.name, uf.getvalue()) for uf in uploaded_files]
            label = f"{len(files_data)} genomes" if len(files_data) > 1 else files_data[0][0]
            job = jobs.enqueue(q, run_mauve_job, tool="MitoSuite Mauve", what="alignment", label=label,
                               page="mauve", email=user_email, ttl=RETENTION_SECONDS,
                               files_data=files_data, genome_names=names)

            st.session_state["mauve_job_id"] = job.id
            st.success(f"🚀 Job queued! **Job ID:** `{job.id}` (Save this ID to recover results within {RETENTION_HOURS}h)")
            if user_email.strip():
                st.info(f"📧 Notification e-mails will be sent to `{user_email.strip()}` when the job is queued, starts and ends.")
            st.rerun()

        # --- BACKGROUND JOB MONITORING ---
        if "mauve_job_id" in st.session_state and redis_available:
            job_id = st.session_state["mauve_job_id"]
            try:
                job = Job.fetch(job_id, connection=redis_conn)
                status = job.get_status()

                if status in ["queued", "started"]:
                    st_autorefresh(interval=5000, key="mauve_job_status_refresh")
                    st.info(f"⏳ **Job Status ({job_id}):** {status.upper()} — You can close or refresh this page at any time; the job will continue running on the server!")

                elif status == "finished":
                    res = job.result
                    xmfa_bytes = res.get("xmfa_bytes", b"")
                    backbone_bytes = res.get("backbone_bytes", b"")

                    if xmfa_bytes:
                        out_xmfa = os.path.join(app_tmp_dir, "mauve_alignment.xmfa")
                        with open(out_xmfa, "wb") as f:
                            f.write(xmfa_bytes)

                    if backbone_bytes:
                        out_backbone = os.path.join(app_tmp_dir, "mauve_alignment.xmfa.backbone")
                        with open(out_backbone, "wb") as f:
                            f.write(backbone_bytes)

                    # Name the genomes after the ones this job aligned, dropping any name left
                    # over from an earlier run in this browser session.
                    _set_mauve_genome_names(res.get("genome_names") or None)
                    del st.session_state["mauve_job_id"]
                    st.success(f"✅ Background job `{job_id}` completed successfully! Results are loaded below.")
                    st.rerun()

                elif status == "failed":
                    st.error(f"❌ Background job `{job_id}` failed during server execution.")
                    if st.button("Clear error status"):
                        del st.session_state["mauve_job_id"]
                        st.rerun()

            except Exception as e:
                st.warning(f"Could not retrieve active job status for ID `{job_id}`: {e}")

        output_xmfa = os.path.join(app_tmp_dir, "mauve_alignment.xmfa")
        if os.path.exists(output_xmfa):
            st.success(
                f"✅ Mauve alignment ready (`{output_xmfa}`) — open **📊 Synteny & Tree Visualization** to inspect the dendrogram, layered alignment, dot plot, and Circos diagram."
            )
            with open(output_xmfa, "rb") as f:
                st.download_button("📥 Download XMFA Alignment", f.read(), "mauve_alignment.xmfa", on_click="ignore")

    # ------------------------------------------
    # TAB 2: VISUALIZATIONS & TREE
    # ------------------------------------------
    with tab2:
        st.header("2. Graphical Analysis, Synteny and Distance Clustering")

        auto_backbone = os.path.join(app_tmp_dir, "mauve_alignment.xmfa.backbone")
        uploaded_file = st.file_uploader("Upload the .backbone file generated by Mauve", type=["backbone", "txt"])

        target_file = None
        if uploaded_file:
            target_file = uploaded_file
        elif os.path.exists(auto_backbone):
            st.info(f"💡 Automatically using backbone file from previous alignment run: `{auto_backbone}`")
            target_file = auto_backbone

        if target_file:
            df, read_error = read_backbone(target_file)

            left_cols = [col for col in df.columns if col.endswith("_leftend")] if df is not None else []
            num_genomes = len(left_cols)

            if read_error:
                st.error(read_error)
            elif num_genomes == 0:
                st.error("No columns matching the 'seqX_leftend' pattern were found.")
            else:
                # The name boxes keep what was typed for the previous backbone, so they are reset
                # whenever the table on screen comes from a different source.
                source_sig = (
                    (uploaded_file.name, uploaded_file.size) if uploaded_file
                    else (auto_backbone, os.path.getmtime(auto_backbone))
                )
                if st.session_state.get("mauve_backbone_sig") != source_sig:
                    _clear_mauve_name_widgets()
                    if uploaded_file:
                        st.session_state.pop("mauve_genome_names", None)
                    st.session_state["mauve_backbone_sig"] = source_sig
                st.sidebar.header("⚙️ Sample Settings")
                st.sidebar.markdown(f"**Detected Genomes:** {num_genomes}")
                st.sidebar.markdown(f"**Backbone segments:** {len(df)}")
                st.sidebar.caption("Segments conserved among all or some of the genomes (Mauve .backbone); "
                                   "an LCB of the XMFA alignment can span several segments.")

                saved_names = (
                    (st.session_state.get("mauve_genome_names") or [])
                    if not uploaded_file
                    else []
                )
                if len(saved_names) not in (0, num_genomes):
                    st.sidebar.warning(
                        f"The {len(saved_names)} name(s) kept from the previous alignment do not "
                        f"match the {num_genomes} genomes of this backbone and were discarded."
                    )
                    saved_names = []
                st.session_state["mauve_name_slots"] = num_genomes
                custom_names = []
                for i in range(num_genomes):
                    default_name = saved_names[i] if i < len(saved_names) else f"Genome_{i}"
                    name = st.sidebar.text_input(f"Genome {i} Name", default_name, key=f"name_{i}")
                    custom_names.append(name)

                # ----------------------------------------------------
                # HORIZONTAL DENDROGRAM WITH SPECIES ON THE RIGHT
                # ----------------------------------------------------
                st.subheader("1. Genomic Distance Dendrogram (Mauve backbone)")
                df = _coerce_backbone(df, num_genomes)
                dist_kind = st.radio("Distance:", [DIST_DCJ, DIST_CONTENT], key="mauve_dist_kind")
                dist_matrix = calculate_distance_matrices(df, num_genomes)[dist_kind]
                shared_segments, shared_fraction = backbone_pair_support(df, num_genomes)

                # A pair with nothing in common has no distance, not a distance of zero. Such a
                # pair cannot be clustered, so it enters the tree as the largest distance seen and
                # the substitution is stated instead of being hidden in the figure.
                undefined = np.isnan(dist_matrix)
                pairs_undefined = [
                    f"{custom_names[i]} / {custom_names[j]}"
                    for i in range(num_genomes) for j in range(i + 1, num_genomes) if undefined[i, j]
                ]
                clustering_matrix = dist_matrix.copy()
                if pairs_undefined:
                    finite = dist_matrix[~undefined]
                    stand_in = float(np.nanmax(finite)) if finite.size else 1.0
                    clustering_matrix[undefined] = stand_in
                    st.warning(
                        "No backbone segment is shared by: " + "; ".join(pairs_undefined) +
                        f". Their distance is undefined (not 0) and enters the tree as the largest "
                        f"distance seen here ({stand_in:g}); read those branches as 'no comparison', "
                        "not as a measured distance."
                    )

                weak = [
                    f"{custom_names[i]} / {custom_names[j]} ({shared_fraction[i, j]:.0%}, "
                    f"{shared_segments[i, j]} segment{'s' if shared_segments[i, j] != 1 else ''})"
                    for i in range(num_genomes) for j in range(i + 1, num_genomes)
                    if not undefined[i, j] and shared_fraction[i, j] < 0.5
                ]
                if weak and dist_kind == DIST_DCJ:
                    st.warning(
                        "These pairs share less than half of their length, so their DCJ distance "
                        "describes only the part that aligned: " + "; ".join(weak) + ". A low DCJ "
                        "here means the little that is shared is in the same order, not that the "
                        "genomes are alike; the content distance is the one to read."
                    )

                condensed_vector = squareform(clustering_matrix, checks=False)

                if len(condensed_vector) > 0:
                    Z = linkage(condensed_vector, method="average")

                    # Horizontal Dendrogram with labels on the RIGHT
                    fig_dendro, ax_dendro = plt.subplots(figsize=(9, max(3, 0.6 * num_genomes)), dpi=PREVIEW_DPI)
                    dendrogram(
                        Z,
                        labels=custom_names,
                        ax=ax_dendro,
                        orientation='left'  # Root on left, species labels on right
                    )
                    ax_dendro.set_title("UPGMA clustering of the Mauve backbone", fontsize=11, fontweight='bold')
                    ax_dendro.set_xlabel("DCJ distance (rearrangements)" if dist_kind == DIST_DCJ
                                         else "Unshared aligned fraction", fontsize=10)
                    ax_dendro.invert_yaxis()  # Invert axis for clean layout
                    plt.tight_layout()

                    if not pairs_undefined and np.allclose(dist_matrix, 0):
                        st.info("All pairwise distances are 0: no rearrangement (or content difference) "
                                "among these genomes, so the dendrogram collapses to a single node.")
                    with st.expander("Distance matrix and how much backbone each pair shares"):
                        st.caption("Distance (blank where undefined):")
                        st.dataframe(pd.DataFrame(dist_matrix, index=custom_names, columns=custom_names),
                                     use_container_width=True)
                        st.caption("Backbone segments shared by the pair:")
                        st.dataframe(pd.DataFrame(shared_segments, index=custom_names, columns=custom_names),
                                     use_container_width=True)
                        st.caption("Shared aligned length over the mean length of the two genomes:")
                        st.dataframe(pd.DataFrame(shared_fraction, index=custom_names, columns=custom_names),
                                     use_container_width=True)
                        st.caption("A DCJ distance is only as good as the backbone it rests on: with "
                                   "one shared segment any pair of genomes is 0 rearrangements apart.")
                    st.caption(MIN_INVERSION_NOTE)
                    col_dendro1, col_dendro2 = st.columns([3, 1])
                    with col_dendro1:
                        show_matplotlib(fig_dendro, "mauve_dendrogram", key="mauve_dendro")

                    # Newick tree generation and download
                    newick_tree = scipy_to_newick(Z, custom_names)
                    with col_dendro2:
                        st.markdown("### 📥 Export Dendrogram")
                        st.caption("Newick format, to open in FigTree, iTOL or MEGA. This is a UPGMA clustering of genome distances, not a phylogeny: it carries no model of evolution and no support values.")
                        st.download_button(
                            label="💾 Download Dendrogram (.tree / Newick)",
                            data=newick_tree,
                            file_name="mauve_dendrogram.tree",
                            mime="text/x-nh", on_click="ignore"
                        )
                        from common import phylostudio
                        phylostudio.render_phylostudio_handoff_widget(
                            phylostudio.build_tree_handoff_payload(
                                newick_tree, title="Mauve Dendrogram (MitoSuite)",
                                filename="mauve_dendrogram", source="mitosuite",
                            ),
                            key="mauve_ps",
                            button_label="🎨 Send to PhyloStudio",
                            open_label="🚀 Open in PhyloStudio",
                            fallback_filename="mauve_dendrogram.phylocrex.json",
                        )
                        with st.expander("View Newick String"):
                            st.code(newick_tree, language="text")

                st.markdown("---")

                # ----------------------------------------------------
                # MAUVE LAYERED ALIGNMENT VIEW
                # ----------------------------------------------------
                st.subheader("2. Mauve Layered Alignment View")
                st.caption("💡 *Classic Mauve GUI band visualization. Red connectors represent strand inversions.*")
                st.caption(MIN_INVERSION_NOTE)
                fig_layered = plot_mauve_layered_synteny(df, custom_names, num_genomes)
                show_plotly(fig_layered, "mauve_layered_synteny", use_container_width=True)

                st.markdown("---")

                # ----------------------------------------------------
                # INTERACTIVE DOT PLOT & CIRCOS
                # ----------------------------------------------------
                st.subheader("3. Specific Rearrangements: Dot Plot and Circos Diagram")

                col_dot_cfg, col_null = st.columns([1, 2])
                with col_dot_cfg:
                    st.markdown("**Select genome pair for Dot Plot:**")
                    # Chosen by position, not by name: two genomes may carry the same name, and
                    # looking the name up returned the first of them for both axes.
                    def _genome_label(i):
                        return f"{custom_names[i]} (genome {i})" if custom_names.count(custom_names[i]) > 1 \
                            else custom_names[i]
                    idx_x = st.selectbox("Genome X", range(num_genomes), index=0,
                                         format_func=_genome_label, key="mauve_dot_x")
                    idx_y = st.selectbox("Genome Y", range(num_genomes), index=min(1, num_genomes - 1),
                                         format_func=_genome_label, key="mauve_dot_y")
                    g_x, g_y = _genome_label(idx_x), _genome_label(idx_y)

                col_vis1, col_vis2 = st.columns(2)
                with col_vis1:
                    fig_dot = plot_interactive_dotplot(df, idx_x, idx_y, g_x, g_y)
                    if fig_dot:
                        show_plotly(fig_dot, "mauve_dotplot", use_container_width=True)

                with col_vis2:
                    all_pairs = st.checkbox(
                        "Circos: link every pair of genomes", num_genomes <= 6,
                        key="mauve_circos_all",
                        help="Off, only genomes next to each other on the circle are linked, which "
                             "depends on the order the files were given in. On, every pair is "
                             "linked; with many genomes the diagram gets dense."
                    )
                    fig_circos = plot_interactive_chord_circos(df, custom_names, num_genomes,
                                                               all_pairs=all_pairs)
                    show_plotly(fig_circos, "mauve_circos", use_container_width=True)

                st.markdown("---")

                # ----------------------------------------------------
                # BACKBONE SEGMENT ANALYSIS (CORE VS ACCESSORY)
                # ----------------------------------------------------
                st.subheader("4. Backbone Segment Occupancy and Size")

                lcb_presence = []
                lcb_sizes = []
                for idx, row in df.iterrows():
                    present_count = 0
                    sizes = []
                    for i in range(num_genomes):
                        col_l = f"seq{i}_leftend"
                        col_r = f"seq{i}_rightend"
                        if row[col_l] != 0:
                            present_count += 1
                            sizes.append(abs(abs(row[col_r]) - abs(row[col_l])) + 1)
                    lcb_presence.append(present_count)
                    lcb_sizes.append(np.mean(sizes) if sizes else 0)

                df_lcb_stats = pd.DataFrame({
                    "Segment_ID": [f"Segment_{i+1}" for i in range(len(df))],
                    "Genomes_Present": lcb_presence,
                    "Average_Size_bp": lcb_sizes
                })

                col_stat1, col_stat2 = st.columns(2)
                with col_stat1:
                    fig_occ = px.histogram(
                        df_lcb_stats,
                        x="Genomes_Present",
                        nbins=num_genomes,
                        title="<b>Segment Occupancy (Core vs. Accessory)</b>",
                        labels={"Genomes_Present": "Number of Genomes Sharing the Segment"},
                        color_discrete_sequence=["mediumseagreen"]
                    )
                    fig_occ.update_layout(template="plotly_white", yaxis_title="Number of Segments")
                    show_plotly(fig_occ, "mauve_lcb_occurrence", use_container_width=True)

                with col_stat2:
                    fig_size = px.histogram(
                        df_lcb_stats,
                        x="Average_Size_bp",
                        nbins=20,
                        title="<b>Segment Size Distribution</b>",
                        labels={"Average_Size_bp": "Average Block Size (bp)"},
                        color_discrete_sequence=["orchid"]
                    )
                    fig_size.update_layout(template="plotly_white", yaxis_title="Frequency")
                    show_plotly(fig_size, "mauve_lcb_sizes", use_container_width=True)

                with st.expander("📌 View Relative Segment Order in Text"):
                    orders = extract_block_order(df, num_genomes)
                    for idx, (genome, blocks) in enumerate(orders.items()):
                        real_name = custom_names[idx]
                        if len(blocks) == 0:
                            st.write(f"**{real_name}:** No blocks mapped.")
                        else:
                            display_text = ", ".join(blocks[:20]) + ("..." if len(blocks) > 20 else "")
                            st.write(f"**{real_name}:** {display_text}")


if __name__ == "__main__":
    st.set_page_config(
        page_title="MitoSuite: Synteny & Rearrangements",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    main()
