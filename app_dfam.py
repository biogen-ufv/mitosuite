import io
import os
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime

import altair as alt
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

from common import workspace
from rq.job import Job
from streamlit_autorefresh import st_autorefresh

from common import notify
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes, show_matplotlib
from common.queue import get_queue
from common import jobs

# nhmmscan/nhmmer have no time limit of their own; the background job's limit is 12 h
DFAM_TIMEOUT = int(os.environ.get("DFAM_TIMEOUT", 6 * 3600))


def run_dfam_job(
    fasta_bytes: bytes,
    hmm_db_path: str = "dfam/Dfam.hmm",
    e_value: float = 1e-5,
    cpu_cores: int = 2,
    user_email: str = "",
    notification_job_id: str = ""
) -> dict:
    """Wrapper function for running nhmmer Dfam search in background workers."""
    start_time = datetime.now()
    dataset_name = "Dfam Repeat Search Analysis"

    # Send start email notification at job initiation
    if user_email.strip():
        notify.job_started(user_email, "MitoSuite Dfam Search", "Dfam repeat search", notification_job_id, dataset_name)

    df_hits, align_preview = run_nhmmer_dfam(
        fasta_bytes=fasta_bytes,
        hmm_db_path=hmm_db_path,
        e_value=e_value,
        cpu_cores=cpu_cores
    )
    end_time = datetime.now()
    duration_seconds = (end_time - start_time).total_seconds()
    duration_str = notify.format_duration(duration_seconds)

    # Send completion email notification with execution time
    if user_email.strip():
        notify.job_finished(user_email, "MitoSuite Dfam Search", "Dfam repeat search", notification_job_id, dataset_name, duration_str)

    return {
        "df_hits": df_hits,
        "align_preview": align_preview,
        "elapsed_time": duration_str
    }


def run_nhmmer_dfam(
    fasta_bytes: bytes,
    hmm_db_path: str = "dfam/Dfam.hmm",
    e_value: float = 1e-5,
    cpu_cores: int = 2,
):
    """Executes local nhmmer against the Dfam.hmm database using a FASTA formatted byte string."""
    if not os.path.exists(hmm_db_path):
        raise FileNotFoundError(
            f"The HMM database was not found at path: '{hmm_db_path}'. "
            "Please ensure the 'Dfam.hmm' file is decompressed inside the 'dfam' directory."
        )

    # 1. Input temp FASTA
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".fasta"
    ) as tmp_fasta:
        tmp_fasta.write(fasta_bytes)
        tmp_fasta_path = tmp_fasta.name

    # 2. Output temp files
    with tempfile.NamedTemporaryFile(
        delete=False, suffix=".tbl"
    ) as tmp_tblout:
        tmp_tblout_path = tmp_tblout.name

    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tmp_align:
        tmp_align_path = tmp_align.name

    try:
        # Pressed database (hmmpress dfam/Dfam.hmm -> .h3f/.h3i/.h3m/.h3p): nhmmscan, ~18x faster
        # than re-reading the 11 GB text with nhmmer, and E-values corrected for the number of
        # models searched (as in Dfam's dfamscan). Without the index: nhmmer, as before.
        pressed = all(os.path.exists(f"{hmm_db_path}.{x}") for x in ("h3f", "h3i", "h3m", "h3p"))
        program = "nhmmscan" if pressed else "nhmmer"
        targets = [hmm_db_path, tmp_fasta_path]
        cmd = [program, "--cpu", str(cpu_cores), "-E", str(e_value),
               "--tblout", tmp_tblout_path, "-o", tmp_align_path] + targets

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=DFAM_TIMEOUT)
        if proc.returncode != 0:
            # What nhmmer itself says about the input ("Parse failed", a bad character, a sequence
            # of length 0) is the only useful part; reporting the exit status alone sent people
            # looking for a server problem that was not there.
            detail = (proc.stderr or b"").decode("utf-8", "replace").strip()
            detail = detail or (proc.stdout or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(
                f"{program} rejected the search (exit status {proc.returncode})."
                + (f"\n\n{detail}" if detail else " It printed no message.")
            )

        seq_len = {}
        for line in fasta_bytes.decode("utf-8", "replace").splitlines():
            if line.startswith(">"):
                cur = line[1:].split()[0] if line[1:].split() else ""
                seq_len[cur] = 0
            elif seq_len:
                seq_len[cur] += len(line.strip())

        hits = []
        with open(tmp_tblout_path, "r") as tbl_file:
            for line in tbl_file:
                if line.startswith("#"):
                    continue

                parts = line.strip().split()
                if len(parts) >= 15:
                    if pressed:   # nhmmscan: target = Dfam model, query = user sequence
                        dfam_model_name, dfam_model_acc, user_seq_name = parts[0], parts[1], parts[2]
                        sq_len = seq_len.get(user_seq_name, 0)
                    else:         # nhmmer: target = user sequence, query = Dfam model
                        user_seq_name, dfam_model_name, dfam_model_acc = parts[0], parts[2], parts[3]
                        sq_len = int(parts[10])

                    hits.append(
                        {
                            "Hit_ID": f"{dfam_model_name} ({dfam_model_acc}) | Pos: {parts[6]}-{parts[7]} [{parts[11]}]",
                            "Dfam_Family": dfam_model_name,
                            "Dfam_Accession": dfam_model_acc,
                            "User_Sequence": user_seq_name,
                            "HMM_From": int(parts[4]),
                            "HMM_To": int(parts[5]),
                            "Ali_From": int(parts[6]),
                            "Ali_To": int(parts[7]),
                            "Env_From": int(parts[8]),
                            "Env_To": int(parts[9]),
                            "Sq_Len": sq_len,
                            "Strand": parts[11],
                            "E_Value": float(parts[12]),
                            "Score": float(parts[13]),
                            "Bias": float(parts[14]),
                        }
                    )

        # Read raw alignment preview text
        align_preview = ""
        if os.path.exists(tmp_align_path):
            with open(tmp_align_path, "r") as align_file:
                align_preview = align_file.read(100000)  # Safe limit of 100kb

        return pd.DataFrame(hits), align_preview

    finally:
        for path in [tmp_fasta_path, tmp_tblout_path, tmp_align_path]:
            if os.path.exists(path):
                os.remove(path)


def hit_spans(row, length=0):
    """The stretch(es) of the query a hit covers, as 1-based inclusive ranges. One for an ordinary
    hit; two for one that crosses the start of a circular sequence, which is written start > end."""
    lo, hi = int(row["Ali_From"]), int(row["Ali_To"])
    seq_len = int(length or row.get("Sq_Len") or 0)
    if row.get("Wraps_Origin") and seq_len and lo > hi:
        return [(lo, seq_len), (1, hi)]
    return [tuple(sorted((lo, hi)))]


def _models_follow_one_another(a_hmm, b_hmm, tolerance: int) -> bool:
    """True when two hits match different, consecutive parts of the same model rather than the
    same part twice over: the test that tells one broken element from two copies of it."""
    overlap = min(a_hmm[1], b_hmm[1]) - max(a_hmm[0], b_hmm[0]) + 1
    shorter = min(a_hmm[1] - a_hmm[0] + 1, b_hmm[1] - b_hmm[0] + 1)
    return overlap <= max(tolerance, 0.25 * shorter)


def merge_fragment_hits(df: pd.DataFrame, max_gap: int = 50, tolerance: int = 10) -> pd.DataFrame:
    """Joins neighbouring hits that are pieces of one element.

    nhmmer breaks a diverged element into several partial hits, and the non-redundant filter keeps
    each piece that does not sit on top of another, so one element was listed as two or three short
    repeats. Pieces of the same family and strand, within `max_gap` bases of one another and
    matching consecutive parts of the model, become one hit covering the whole stretch."""
    if df.empty or not {"Dfam_Family", "Strand", "Ali_From", "Ali_To"} <= set(df.columns):
        return df

    out = df.copy()
    if "Wraps_Origin" not in out.columns:
        out["Wraps_Origin"] = False
    out["Merged_Fragments"] = 1

    merged_any = True
    while merged_any:
        merged_any = False
        for _key, g in out.groupby(["User_Sequence", "Dfam_Family", "Strand"], sort=False):
            rows = [i for i in g.index if not out.at[i, "Wraps_Origin"]]
            rows.sort(key=lambda i: min(out.at[i, "Ali_From"], out.at[i, "Ali_To"]))
            for i, j in zip(rows, rows[1:]):
                a0, a1 = sorted((int(out.at[i, "Ali_From"]), int(out.at[i, "Ali_To"])))
                b0, b1 = sorted((int(out.at[j, "Ali_From"]), int(out.at[j, "Ali_To"])))
                if b0 - a1 - 1 > max_gap:
                    continue
                a_hmm = (int(out.at[i, "HMM_From"]), int(out.at[i, "HMM_To"]))
                b_hmm = (int(out.at[j, "HMM_From"]), int(out.at[j, "HMM_To"]))
                if not _models_follow_one_another(a_hmm, b_hmm, tolerance):
                    continue
                reverse = int(out.at[i, "Ali_From"]) > int(out.at[i, "Ali_To"])
                lo, hi = min(a0, b0), max(a1, b1)
                out.at[i, "Ali_From"], out.at[i, "Ali_To"] = (hi, lo) if reverse else (lo, hi)
                out.at[i, "HMM_From"] = min(a_hmm[0], b_hmm[0])
                out.at[i, "HMM_To"] = max(a_hmm[1], b_hmm[1])
                out.at[i, "Score"] = float(out.at[i, "Score"]) + float(out.at[j, "Score"])
                out.at[i, "E_Value"] = min(float(out.at[i, "E_Value"]), float(out.at[j, "E_Value"]))
                out.at[i, "Merged_Fragments"] = int(out.at[i, "Merged_Fragments"]) + \
                    int(out.at[j, "Merged_Fragments"])
                out.at[i, "Hit_ID"] = (
                    f"{out.at[i, 'Dfam_Family']} ({out.at[i, 'Dfam_Accession']}) | "
                    f"Pos: {int(out.at[i, 'Ali_From'])}-{int(out.at[i, 'Ali_To'])} "
                    f"({int(out.at[i, 'Merged_Fragments'])} fragments) [{out.at[i, 'Strand']}]"
                )
                out = out.drop(index=j)
                merged_any = True
                break
            if merged_any:
                break
    return out


def extract_alignment_section(preview: str, family: str, accession: str = "") -> str:
    """The part of nhmmer's own output that belongs to one family.

    The viewer used to show the first 100 kB of the whole run whatever hit was selected, so the
    alignment on screen was almost never the one asked for. Returns "" when the section is not in
    the text (the preview is truncated), and the caller then says so."""
    if not preview or not family:
        return ""
    lines = preview.splitlines()
    starts = [i for i, ln in enumerate(lines) if ln.startswith(">> ")]
    for n, i in enumerate(starts):
        head = lines[i][3:].strip()
        name = head.split()[0] if head.split() else ""
        if name == str(family) or (accession and accession in head):
            end = starts[n + 1] if n + 1 < len(starts) else len(lines)
            return "\n".join(lines[i:end]).rstrip()
    return ""


def merge_origin_hits(df: pd.DataFrame, tolerance: int = 10) -> pd.DataFrame:
    """Joins the two halves of a repeat that crosses position 1 of a circular sequence.

    nhmmer knows nothing of circularity: an element lying across the start of the sequence is
    reported as two hits, one ending at the last base and one beginning at the first, each a
    partial match to the same family. They are joined here into a single hit written start > end,
    as origin-crossing features are written elsewhere in MitoSuite, so that the element is counted
    once and its length is its real length.

    Two hits are joined when they belong to the same family and strand, one reaches the end of the
    sequence and the other its beginning (within `tolerance` bases), and the parts of the model
    they match follow one another instead of repeating the same part."""
    if df.empty or "Sq_Len" not in df.columns:
        return df

    out = df.copy()
    out["Wraps_Origin"] = False
    drop = []
    for (_seq, _fam, _strand), g in out.groupby(["User_Sequence", "Dfam_Family", "Strand"], sort=False):
        seq_len = int(g["Sq_Len"].iloc[0])
        if seq_len <= 0:
            continue
        at_end = [i for i, r in g.iterrows()
                  if max(r["Ali_From"], r["Ali_To"]) >= seq_len - tolerance]
        at_start = [i for i, r in g.iterrows()
                    if min(r["Ali_From"], r["Ali_To"]) <= 1 + tolerance]
        for i in at_end:
            for j in at_start:
                if i == j or i in drop or j in drop:
                    continue
                hi_i, hi_j = (int(out.at[i, "HMM_From"]), int(out.at[i, "HMM_To"])), \
                             (int(out.at[j, "HMM_From"]), int(out.at[j, "HMM_To"]))
                if not _models_follow_one_another(hi_i, hi_j, tolerance):
                    continue        # the two match the same part of the model: a real duplicate
                start = min(out.at[i, "Ali_From"], out.at[i, "Ali_To"])
                end = max(out.at[j, "Ali_From"], out.at[j, "Ali_To"])
                out.at[i, "Ali_From"], out.at[i, "Ali_To"] = int(start), int(end)
                out.at[i, "Wraps_Origin"] = True
                out.at[i, "HMM_From"] = min(hi_i[0], hi_j[0])
                out.at[i, "HMM_To"] = max(hi_i[1], hi_j[1])
                out.at[i, "Score"] = float(out.at[i, "Score"]) + float(out.at[j, "Score"])
                out.at[i, "E_Value"] = min(float(out.at[i, "E_Value"]), float(out.at[j, "E_Value"]))
                out.at[i, "Hit_ID"] = (
                    f"{out.at[i, 'Dfam_Family']} ({out.at[i, 'Dfam_Accession']}) | "
                    f"Pos: {int(start)}-{int(end)} (crosses origin) [{out.at[i, 'Strand']}]"
                )
                drop.append(j)
                break
    return out.drop(index=drop) if drop else out


# Dfam holds families for the mitochondrial rRNA and tRNA genes themselves. A mitogenome searched
# against it therefore "hits" its own rRNA and tRNA, which are genes, not interspersed repeats.
_RNA_GENE_FAMILY = re.compile(
    r"(^|[^A-Za-z])(LSU|SSU)[-_]?rRNA|rRNA[-_]|(^|[^A-Za-z])tRNA([-_]|$)|^MT-T[A-Z]|"
    r"(^|[^A-Za-z])(5S|5\.8S|16S|12S|18S|28S)([-_]|$)|U[0-9]+[-_]?snRNA|snRNA|snoRNA|RNase[-_]?[PM]",
    re.IGNORECASE,
)


# Many SINEs descend from a tRNA and are named after it. Those are interspersed repeats and stay.
_TRANSPOSON_MARK = re.compile(r"SINE|LINE|LTR|ERV|Alu|MIR[0-9]?|DNA[0-9]?[-_]|Harbinger|hAT|"
                              r"Tigger|Mariner|Helitron|Charlie|Gypsy|Copia", re.IGNORECASE)


def is_rna_gene_family(name: str) -> bool:
    """True for a Dfam family that is a structural RNA gene (rRNA, tRNA, snRNA...) rather than an
    interspersed repeat. In a mitogenome these match the genome's own rRNA and tRNA genes."""
    text = str(name or "")
    return bool(_RNA_GENE_FAMILY.search(text)) and not _TRANSPOSON_MARK.search(text)


def resolve_overlaps(df: pd.DataFrame, max_overlap: float = 0.5) -> pd.DataFrame:
    """Non-redundant hits, as dfamscan.pl does by default: per user sequence, hits sorted by
    score; a hit overlapping an already kept one by more than max_overlap of its own length
    (same or other strand) is dropped. Related Dfam families otherwise all hit the same place."""
    keep = []
    for _, g in df.sort_values("Score", ascending=False).groupby("User_Sequence", sort=False):
        kept = []
        for idx, r in g.iterrows():
            spans = hit_spans(r)          # two ranges when the hit crosses the origin
            own = sum(b - a + 1 for a, b in spans)
            shared = sum(max(0, min(b, y) - max(a, x) + 1) for a, b in spans for x, y in kept)
            if shared <= max_overlap * own:
                kept.extend(spans)
                keep.append(idx)
    return df.loc[keep].sort_values(["User_Sequence", "Ali_From"]) if keep else df.iloc[0:0]


# What a nucleotide line may hold: IUPAC codes and gaps. Everything else is either a position
# number (sequences pasted from GenBank or from a viewer come numbered) or a typo.
_NT_ALLOWED = set("ACGTUNRYKMSWBDHVacgtunrykmswbdhv-.*")


def prepare_fasta_bytes(raw_input: str):
    """FASTA bytes from pasted text, with the position numbers and spacing that a sequence copied
    from GenBank or from a viewer carries removed. Returns `(bytes, note, error)`: the note says
    what was cleaned away, the error is a sentence to show instead of running nhmmer. Digits used
    to reach nhmmer untouched, which failed with 'Parse failed' and no explanation."""
    clean_text = raw_input.strip()
    if not clean_text:
        return b"", "", ""

    lines = clean_text.splitlines()
    if not clean_text.startswith(">"):
        lines = [">User_Input_Sequence"] + lines

    out, digits, spaces, bad = [], 0, 0, {}
    for line in lines:
        if line.startswith(">"):
            out.append(line.rstrip())
            continue
        kept = []
        for ch in line:
            if ch in _NT_ALLOWED:
                kept.append(ch)
            elif ch.isdigit():
                digits += 1
            elif ch.isspace():
                spaces += 1
            else:
                bad[ch] = bad.get(ch, 0) + 1
        if kept:
            out.append("".join(kept))

    if bad:
        shown = ", ".join(f"'{c}' ({n}x)" for c, n in sorted(bad.items(), key=lambda kv: -kv[1])[:5])
        return b"", "", (
            "The pasted sequence holds characters that are not nucleotides: " + shown +
            ". Remove them, or paste the sequence in FASTA format (a '>' header followed by the "
            "bases). Position numbers and spacing are removed on their own."
        )

    if len(out) < 2 or not any(len(line) for line in out[1:]):
        return b"", "", "The pasted text has a header but no sequence."

    note = ""
    if digits or spaces:
        parts = []
        if digits:
            parts.append(f"{digits} digit(s) of position numbering")
        if spaces:
            parts.append(f"{spaces} space(s) or tab(s)")
        note = "Removed from the pasted sequence: " + " and ".join(parts) + "."

    return ("\n".join(out) + "\n").encode("utf-8"), note, ""


@st.cache_data(ttl=3600)
def fetch_dfam_summary(accession_or_name: str):
    """Fetches the family summary from the Dfam REST API."""
    match = re.search(r"(DF\d+|DR\d+)", accession_or_name)
    accession = match.group(1) if match else accession_or_name

    url = f"https://www.dfam.org/api/families/{accession}"
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        pass
    return None


def plot_sequence_repeat_map(
    df_hits_seq: pd.DataFrame, query_name: str, query_length: int
):
    """Generates a non-overlapping Dfam/RepeatMasker style track diagram for a sequence."""
    if df_hits_seq.empty:
        fig, ax = plt.subplots(figsize=(10, 2), dpi=PREVIEW_DPI)
        ax.text(0.5, 0.5, "No hits found for this sequence", ha="center", va="center")
        return fig

    df = df_hits_seq.copy()
    # A hit that crosses the start of the sequence is drawn as its two pieces, at the end and at
    # the beginning, and takes a lane of its own because it touches both ends of the line.
    df["spans"] = df.apply(lambda r: hit_spans(r, query_length), axis=1)
    df["start_pos"] = df["spans"].apply(lambda s: min(a for a, _ in s))
    df["end_pos"] = df["spans"].apply(lambda s: max(b for _, b in s))

    # Separate Forward (+) and Reverse (-) strands
    fwd_df = df[df["Strand"].isin(["+", "top"])].copy()
    rev_df = df[~df["Strand"].isin(["+", "top"])].copy()

    # Dynamic interval packing function to allocate non-overlapping tracks (lanes)
    def assign_lanes(sub_df):
        if sub_df.empty:
            return sub_df, 0
        sub_df = sub_df.sort_values(by="start_pos")
        lanes = []
        lane_assignments = []
        min_gap = max(15, int(query_length * 0.01))

        for _, row in sub_df.iterrows():
            start = row["start_pos"]
            end = row["end_pos"]
            placed = False
            for i, lane_end in enumerate(lanes):
                if start >= lane_end + min_gap:
                    lanes[i] = end
                    lane_assignments.append(i)
                    placed = True
                    break
            if not placed:
                lanes.append(end)
                lane_assignments.append(len(lanes) - 1)
        sub_df["lane"] = lane_assignments
        return sub_df, len(lanes)

    fwd_df, n_fwd_lanes = assign_lanes(fwd_df)
    rev_df, n_rev_lanes = assign_lanes(rev_df)

    n_fwd_lanes_eff = max(n_fwd_lanes, 1)
    n_rev_lanes_eff = max(n_rev_lanes, 1)

    track_height = 0.175
    track_gap = 0.05
    label_fontsize = 6

    total_lanes = n_fwd_lanes_eff + n_rev_lanes_eff
    fig_height = max(2.5, total_lanes * 0.3 + 1.0)
    fig, ax = plt.subplots(figsize=(11, fig_height), dpi=PREVIEW_DPI)

    # Center sequence backbone line
    ax.axhline(y=0, color="#555555", linestyle="-", linewidth=2.0, zorder=1)

    colors = [
        "#2b5c8f", "#d95f02", "#7570b3", "#e7298a",
        "#66a61e", "#e6ab02", "#a6761d", "#1b9e77"
    ]
    family_colors = {}

    def render(sub_df, symbol, lane_y):
        for _, row in sub_df.iterrows():
            name = row["Dfam_Family"]
            if name not in family_colors:
                family_colors[name] = colors[len(family_colors) % len(colors)]
            color = family_colors[name]
            y_pos = lane_y(row["lane"])
            spans = row["spans"]
            label_piece = max(spans, key=lambda s: s[1] - s[0])
            for start, end in spans:
                width = max(end - start, 1)
                ax.add_patch(patches.Rectangle(
                    (start, y_pos), width, track_height,
                    facecolor=color, edgecolor="black", linewidth=0.5, alpha=0.9, zorder=2
                ))
                if (start, end) == label_piece and width > (query_length * 0.035):
                    text = f"{name} ({symbol})" + (" ↻" if len(spans) > 1 else "")
                    ax.text(
                        start + width / 2, y_pos + track_height / 2,
                        text, ha="center", va="center",
                        color="white", fontsize=label_fontsize, fontweight="bold",
                        clip_on=True
                    )

    render(fwd_df, "+", lambda lane: 0.05 + lane * (track_height + track_gap))
    render(rev_df, "-", lambda lane: -0.05 - track_height - lane * (track_height + track_gap))

    # Set boundaries and formatting
    top_y = 0.05 + n_fwd_lanes_eff * (track_height + track_gap) + 0.05
    bottom_y = -0.05 - n_rev_lanes_eff * (track_height + track_gap) - 0.05

    ax.set_xlim(-query_length * 0.02, query_length * 1.02)
    ax.set_ylim(bottom_y, top_y)
    ax.set_xlabel("Sequence Position (bp)", fontsize=10, fontweight="bold")
    ax.set_yticks([])
    ax.set_title(
        f"Repeat Element Map: {query_name} ({query_length:,} bp)",
        fontsize=11, fontweight="bold", pad=10
    )

    legend_elements = [
        patches.Patch(facecolor=c, edgecolor="black", label=n)
        for n, c in family_colors.items()
    ]
    if legend_elements:
        ax.legend(
            handles=legend_elements,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.,
            fontsize=8,
            title="Dfam Families",
            title_fontsize=9
        )

    plt.tight_layout()
    return fig


def generate_all_plots_zip(df_hits: pd.DataFrame) -> bytes:
    """Draws the chart of every sequence and packs them into a ZIP file."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for seq_name in df_hits["User_Sequence"].unique():
            df_seq_hits = df_hits[df_hits["User_Sequence"] == seq_name]
            seq_length = int(df_seq_hits["Sq_Len"].iloc[0])

            fig = plot_sequence_repeat_map(df_seq_hits, seq_name, seq_length)
            png_bytes = fig_to_bytes(fig, "png", dpi=PUBLICATION_DPI)
            plt.close(fig)

            safe_name = re.sub(r'[^\w\-_\. ]', '_', str(seq_name))
            zip_file.writestr(f"plot_{safe_name}.png", png_bytes)

    return zip_buffer.getvalue()


@st.cache_data(show_spinner="Drawing the map of every sequence...")
def _plots_zip_cached(df_hits: pd.DataFrame) -> bytes:
    """generate_all_plots_zip, drawn once per set of hits instead of once per click."""
    return generate_all_plots_zip(df_hits)


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Exports the DataFrame to an in-memory Excel file."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Dfam_Hits")
    return output.getvalue()


def main():
    st.title("🧬 Dfam Search — Repeat Element Detection")
    st.markdown(
        "Identify repeat element families registered in the **Dfam** database via **HMMER** (nhmmscan on the pressed Dfam index)."
    )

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
                    st.session_state["dfam_job_id"] = input_job_id.strip()
                    st.rerun()

    input_method = st.radio(
        "Data Input Method:",
        options=["📁 Upload FASTA File", "✍️ Type / Paste DNA Sequence"],
        horizontal=True,
    )

    fasta_bytes = b""

    if input_method == "📁 Upload FASTA File":
        uploaded_fasta = workspace.uploader(
            "Upload FASTA file (.fasta / .fa / .fna)",
            type=["fasta", "fa", "fna"],
        )
        if uploaded_fasta:
            fasta_bytes = uploaded_fasta.getvalue()
    else:
        text_sequence = st.text_area(
            "Paste DNA sequence (with or without FASTA header):",
            height=200,
            placeholder=">my_sequence\nATGCGATCGATCGATCG...",
        )
        if text_sequence:
            fasta_bytes, clean_note, clean_error = prepare_fasta_bytes(text_sequence)
            if clean_error:
                st.error(clean_error)
            elif clean_note:
                st.caption(f"ℹ️ {clean_note}")

    col1, col2, col3 = st.columns(3)
    with col1:
        e_value = st.number_input(
            "E-value Cutoff", value=1e-5, format="%.1e"
        )
    with col2:
        cpu_cores = st.slider("Threads (CPU Cores)", 1, 8, 2)
    with col3:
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

    # EXECUTION BUTTONS
    col_btn1, col_btn2 = st.columns(2)

    with col_btn1:
        run_direct = st.button(
            "🚀 Run Direct (Interactive)",
            type="primary",
            use_container_width=True,
            disabled=not fasta_bytes,
            help="Run analysis directly in this interactive session."
        )

    with col_btn2:
        run_bg = st.button(
            "⏳ Run in Background (Redis Queue)",
            type="secondary",
            use_container_width=True,
            disabled=not (fasta_bytes and redis_available) or bad_email,
            help="Run analysis in the background queue. You can close the browser and recover results anytime using your Job ID."
        )

    if fasta_bytes and not redis_available:
        st.caption("ℹ️ **Note:** Background execution requires an active Redis service connection.")

    # --- DIRECT EXECUTION ---
    if run_direct and fasta_bytes:
        try:
            with st.spinner("Searching repeat elements in the Dfam database..."):
                df_hits, align_preview = run_nhmmer_dfam(
                    fasta_bytes=fasta_bytes,
                    hmm_db_path="dfam/Dfam.hmm",
                    e_value=e_value,
                    cpu_cores=cpu_cores,
                )
                st.session_state["df_hits"] = df_hits
                st.session_state["align_preview"] = align_preview
                st.rerun()
        except Exception as e:
            st.error(f"Error executing nhmmer: {e}")
            st.caption("A sequence pasted with position numbers, or holding characters that are "
                       "not nucleotides, is the usual cause.")

    # --- BACKGROUND EXECUTION ---
    RETENTION_HOURS = 24
    RETENTION_SECONDS = RETENTION_HOURS * 3600

    if run_bg and fasta_bytes and redis_available:
        n_seq = fasta_bytes.count(b">") or 1
        job = jobs.enqueue(q, run_dfam_job, tool="MitoSuite Dfam Search", what="Dfam repeat search",
                           label=f"{n_seq} sequence(s)", page="dfam", email=user_email, ttl=RETENTION_SECONDS,
                           fasta_bytes=fasta_bytes, hmm_db_path="dfam/Dfam.hmm", e_value=e_value,
                           cpu_cores=cpu_cores)

        st.session_state["dfam_job_id"] = job.id
        st.success(f"🚀 Job queued! **Job ID:** `{job.id}` (Save this ID to recover results within {RETENTION_HOURS}h)")
        if user_email.strip():
            st.info(f"📧 Notification e-mails will be sent to `{user_email.strip()}` when the job is queued, starts and ends.")
        st.rerun()

    # --- BACKGROUND JOB MONITORING ---
    if "dfam_job_id" in st.session_state and redis_available:
        job_id = st.session_state["dfam_job_id"]
        try:
            job = Job.fetch(job_id, connection=redis_conn)
            status = job.get_status()

            if status in ["queued", "started"]:
                st_autorefresh(interval=5000, key="dfam_job_status_refresh")
                st.info(f"⏳ **Job Status ({job_id}):** {status.upper()} — You can close or refresh this page at any time; the job will continue running on the server!")

            elif status == "finished":
                result = job.result
                st.session_state["df_hits"] = result["df_hits"]
                st.session_state["align_preview"] = result["align_preview"]
                del st.session_state["dfam_job_id"]
                st.success(f"✅ Background job `{job_id}` completed successfully! Results loaded below.")
                st.rerun()

            elif status == "failed":
                st.error(f"❌ Background job `{job_id}` failed during server execution.")
                if st.button("Clear error status"):
                    del st.session_state["dfam_job_id"]
                    st.rerun()

        except Exception as e:
            st.warning(f"Could not retrieve active job status for ID `{job_id}`: {e}")

    # Render results
    if "df_hits" in st.session_state and not st.session_state["df_hits"].empty:
        df_hits = st.session_state["df_hits"]
        n_all = len(df_hits)

        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            circular = st.checkbox(
                "Circular sequence (mitogenome)", True, key="dfam_circular",
                help="nhmmer knows nothing of circularity: an element lying across position 1 is "
                     "reported as two partial hits, one at the end of the sequence and one at its "
                     "beginning. With this on they are joined into a single element, written "
                     "start > end."
            )
        with col_f2:
            hide_rna = st.checkbox(
                "Hide rRNA / tRNA gene families", True, key="dfam_hide_rna",
                help="Dfam holds families built from the rRNA and tRNA genes themselves. On a "
                     "mitogenome these match the genome's own rRNA and tRNA: real sequence, but "
                     "its own genes, not interspersed repeats."
            )
        with col_f3:
            join_fragments = st.checkbox(
                "Join fragments of one element", True, key="dfam_join",
                help="nhmmer breaks a diverged element into several partial hits. Neighbouring "
                     "hits of the same family that match consecutive parts of the model are "
                     "counted as the single element they came from."
            )
            non_redundant = st.checkbox(
                "Non-redundant hits (best score per region, as dfamscan)", True, key="dfam_nr",
                help="Overlapping hits of related families to the same stretch are reduced to the "
                     "highest-scoring one."
            )

        if circular:
            df_hits = merge_origin_hits(df_hits)
            n_wrapped = int(df_hits.get("Wraps_Origin", pd.Series(dtype=bool)).sum())
            if n_wrapped:
                st.info(
                    f"🔄 **{n_wrapped}** element(s) cross position 1 of the sequence and were joined "
                    "from the two partial hits nhmmer reported. They are written start > end "
                    "(`Wraps_Origin`)."
                )

        if join_fragments and not df_hits.empty:
            before = len(df_hits)
            df_hits = merge_fragment_hits(df_hits)
            if len(df_hits) < before:
                st.info(
                    f"🧩 **{before - len(df_hits)}** partial hit(s) were joined to the element they "
                    "came from (`Merged_Fragments` says how many pieces each row holds)."
                )

        # Non-redundancy first, RNA families after: the stretch keeps whichever family explains it
        # best, and is then dropped if that family is one of the genome's own genes. The other way
        # round, hiding the rRNA left a repeat family sitting on the very same rRNA.
        if non_redundant and not df_hits.empty:
            df_hits = resolve_overlaps(df_hits)

        rna_hidden = []
        if hide_rna and not df_hits.empty:
            is_rna = df_hits["Dfam_Family"].map(is_rna_gene_family)
            rna_hidden = sorted(set(df_hits.loc[is_rna, "Dfam_Family"]))
            df_hits = df_hits[~is_rna]
        if rna_hidden:
            st.caption(
                f"🧬 Hidden as the genome's own genes rather than repeats: **{len(rna_hidden)}** "
                f"RNA gene famil{'ies' if len(rna_hidden) > 1 else 'y'} "
                f"({', '.join(rna_hidden[:6])}{'…' if len(rna_hidden) > 6 else ''}). "
                "Uncheck the box above to see them."
            )

        st.success(f"Search completed! Found **{n_all}** hits" +
                   (f", **{len(df_hits)}** after the filters above." if len(df_hits) != n_all else "."))

        if df_hits.empty:
            st.warning(
                "Every hit was filtered out. On a mitogenome it is common for all Dfam hits to be "
                "the genome's own rRNA and tRNA genes: uncheck **Hide rRNA / tRNA gene families** "
                "to see them."
            )
            return

        # --- Results Table ---
        st.subheader("📊 Results Table")
        st.dataframe(df_hits, use_container_width=True)

        col_exp1, col_exp2 = st.columns(2)
        with col_exp1:
            st.download_button(
                label="📥 Download Results (CSV)",
                data=df_hits.to_csv(index=False).encode("utf-8"),
                file_name="dfam_results.csv",
                mime="text/csv", on_click="ignore"
            )
        with col_exp2:
            st.download_button(
                label="📊 Download Results (Excel)",
                data=to_excel_bytes(df_hits),
                file_name="dfam_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore"
            )

        st.divider()

        # --- Plot Section ---
        st.subheader("📈 Graphical Sequence Annotation (Dfam Style)")

        unique_user_seqs = df_hits["User_Sequence"].unique()

        c_plot1, c_plot2 = st.columns([2, 1])
        with c_plot1:
            selected_seq_map = st.selectbox(
                "Select Sequence to generate Map:", options=unique_user_seqs
            )
        with c_plot2:
            st.write("")
            st.write("")
            # Drawing every sequence took as long as the search on a large run and used to happen
            # again on every click, even on one that does not change the hits.
            if st.button("📦 Prepare all plots (ZIP)", use_container_width=True, key="dfam_zip_btn"):
                st.session_state["dfam_zip"] = _plots_zip_cached(df_hits)
            if st.session_state.get("dfam_zip"):
                st.download_button(
                    label="📥 Download All Plots (ZIP)",
                    data=st.session_state["dfam_zip"],
                    file_name="dfam_plots.zip",
                    mime="application/zip", on_click="ignore",
                    use_container_width=True,
                )

        if selected_seq_map:
            df_seq_hits = df_hits[df_hits["User_Sequence"] == selected_seq_map]
            seq_length = int(df_seq_hits["Sq_Len"].iloc[0])

            fig_map = plot_sequence_repeat_map(
                df_seq_hits, selected_seq_map, seq_length
            )
            safe_map_name = re.sub(r'[^\w\-_.]', '_', str(selected_seq_map))
            show_matplotlib(fig_map, f"dfam_map_{safe_map_name}", key="dfam_seq_map")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown("**Most Abundant Families**")
            counts = df_hits["Dfam_Family"].value_counts().reset_index()
            counts.columns = ["Family", "Occurrences"]

            bar_chart = (
                alt.Chart(counts.head(10))
                .mark_bar(color="#2b5c8f")
                .encode(
                    x=alt.X("Occurrences:Q", title="Number of Hits"),
                    y=alt.Y("Family:N", sort="-x", title="Dfam Family"),
                    tooltip=["Family", "Occurrences"],
                )
            )
            st.altair_chart(bar_chart, use_container_width=True)

        with col_g2:
            st.markdown("**E-value vs Score Distribution**")
            scatter_chart = (
                alt.Chart(df_hits)
                .mark_circle(size=60, color="#d95f02")
                .encode(
                    x=alt.X("Score:Q", title="Bit Score"),
                    y=alt.Y(
                        "E_Value:Q",
                        scale=alt.Scale(type="log"),
                        title="E-value (log scale)",
                    ),
                    tooltip=[
                        "Dfam_Family",
                        "Dfam_Accession",
                        "User_Sequence",
                        "E_Value",
                        "Score",
                    ],
                )
            )
            st.altair_chart(scatter_chart, use_container_width=True)

        st.divider()

        # --- Hit Inspection & Dfam Summary ---
        st.subheader("🔍 Hit Details & Dfam Summary")

        filtered_hits = df_hits[df_hits["User_Sequence"] == selected_seq_map]
        selected_hit_id = st.selectbox(
            "Select Specific Hit:",
            options=filtered_hits["Hit_ID"].tolist(),
        )

        if selected_hit_id:
            hit_data = filtered_hits[
                filtered_hits["Hit_ID"] == selected_hit_id
            ].iloc[0]

            dfam_family = hit_data["Dfam_Family"]
            dfam_acc = hit_data["Dfam_Accession"]

            # Metric Cards
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("E-value", f"{hit_data['E_Value']:.2e}")
            col_b.metric("Score", f"{hit_data['Score']}")
            col_c.metric("Strand", hit_data["Strand"])
            col_d.metric(
                "Sequence Region",
                f"{hit_data['Ali_From']} - {hit_data['Ali_To']}",
                help="Crosses position 1 of the circular sequence: it runs to the last base and "
                     "continues from the first." if hit_data.get("Wraps_Origin") else None,
            )
            if hit_data.get("Wraps_Origin"):
                st.caption("🔄 This element crosses the start of the sequence; the two partial hits "
                           "nhmmer reported were joined.")

            # Fetch Summary from Dfam API
            with st.spinner("Fetching family details from Dfam API..."):
                summary_data = fetch_dfam_summary(dfam_acc)

            if summary_data:
                st.markdown(f"### 📖 Dfam Summary: **{summary_data.get('title', dfam_family)}**")

                sum_col1, sum_col2 = st.columns(2)
                with sum_col1:
                    st.write(f"**Accession:** {summary_data.get('accession', dfam_acc)}")
                    st.write(f"**Classification:** {summary_data.get('classification', 'N/A')}")
                with sum_col2:
                    st.write(f"**Repeat Type:** {summary_data.get('repeat_type', 'N/A')}")
                    st.write(f"**Repeat Subtype:** {summary_data.get('repeat_subtype', 'N/A')}")

                desc = summary_data.get("description")
                if desc:
                    st.info(f"**Description:** {desc}")
            else:
                st.warning("Could not fetch summary data directly from Dfam API.")

            match = re.search(r"(DF\d+|DR\d+)", dfam_acc)
            if match:
                dfam_entry_url = f"https://www.dfam.org/entry/{match.group(1)}"
            else:
                dfam_entry_url = (
                    f"https://www.dfam.org/browse?keywords={dfam_family}"
                )

            st.link_button(
                label=f"🌐 Open '{dfam_family}' ({dfam_acc}) family on Dfam Portal",
                url=dfam_entry_url,
            )

            with st.expander(
                f"📄 Raw alignment of {dfam_family}", expanded=False
            ):
                preview = st.session_state.get("align_preview", "")
                section = extract_alignment_section(preview, dfam_family, dfam_acc)
                if section:
                    st.caption(f"The part of nhmmer's output for **{dfam_family}** ({dfam_acc}).")
                    st.text_area("Alignment", value=section, height=250, disabled=True)
                else:
                    st.caption(
                        f"nhmmer's output holds no section for **{dfam_family}**: the saved preview "
                        "is cut at 100 kB, or the hit came from a run whose output is no longer "
                        "here. The whole preview is shown below."
                    )
                    st.text_area("Alignment", value=preview, height=250, disabled=True)

    elif "df_hits" in st.session_state and st.session_state["df_hits"].empty:
        st.warning(
            "No repeat elements were detected for the provided sequence and E-value cutoff."
        )


if __name__ == "__main__":
    main()
