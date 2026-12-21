import io
import os
import re
import shutil
import subprocess
import tempfile
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from common import bg, crmotifs, workspace
from common import repeats as rp
from common.plots import PREVIEW_DPI, PUBLICATION_DPI, fig_to_bytes
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


# Helper class to create sequence objects for RNAfold
class CustomSeqRecord:
    def __init__(self, record_id, sequence):
        self.id = record_id
        self.seq = sequence


# ==============================================================================
# 1. DYNAMIC GENETIC CODES LOADING
# ==============================================================================
GENETIC_CODES_DICT = {}

try:
    import genetic_codes

    if hasattr(genetic_codes, "GENETIC_CODES"):
        raw_codes = genetic_codes.GENETIC_CODES
    elif hasattr(genetic_codes, "CODES"):
        raw_codes = genetic_codes.CODES
    elif hasattr(genetic_codes, "genetic_codes"):
        raw_codes = genetic_codes.genetic_codes
    else:
        raw_codes = None

    if raw_codes is not None:
        if isinstance(raw_codes, dict):
            for code_id, code_val in raw_codes.items():
                if hasattr(code_val, "name"):
                    GENETIC_CODES_DICT[code_id] = code_val.name
                elif isinstance(code_val, dict) and "name" in code_val:
                    GENETIC_CODES_DICT[code_id] = code_val["name"]
                else:
                    GENETIC_CODES_DICT[code_id] = str(code_val)
        elif isinstance(raw_codes, (list, tuple)):
            for item in raw_codes:
                item_id = getattr(item, "id", None) or (
                    item.get("id") if isinstance(item, dict) else None
                )
                item_name = getattr(item, "name", None) or (
                    item.get("name") if isinstance(item, dict) else None
                )
                if item_id is not None and item_name is not None:
                    GENETIC_CODES_DICT[item_id] = item_name

except ImportError:
    pass

# Fallback NCBI Mitochondrial Genetic Codes
if not GENETIC_CODES_DICT:
    GENETIC_CODES_DICT = {
        2: "Vertebrate Mitochondrial",
        5: "Invertebrate Mitochondrial",
        9: "Echinoderm and Flatworm Mitochondrial",
        13: "Ascidian Mitochondrial",
        14: "Alternative Flatworm Mitochondrial",
        21: "Trematode Mitochondrial",
        22: "Scenedesmus obliquus Mitochondrial",
        23: "Thraustochytrium Mitochondrial",
        1: "Standard Code",
    }

# ==============================================================================
# 2. CONSTANTS & PRESETS
# ==============================================================================
IUPAC_MAP = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "R": "[AG]",
    "Y": "[CT]",
    "S": "[GC]",
    "W": "[AT]",
    "K": "[GT]",
    "M": "[AC]",
    "B": "[CGT]",
    "D": "[AGT]",
    "H": "[ACT]",
    "V": "[ACG]",
    "N": "[ATCG]",
}

MOTIF_PRESETS = {
    "Mammals": {
        "ETAS-1": "TATACAYR",
        "ETAS-2": "CATAAA",
        "CSB-1": "GACATA",
        "CSB-2": "CCCCCCCC",
        "CSB-3": "GCCAAA",
    },
    "Fish": {
        "ETAS-1": "TATACAT",
        "ETAS-2": "CATAAA",
        "CSB-1": "AGTRC",
        "CSB-2": "CAAACCCCC",
        "CSB-3": "TGTCAAACCCA",
    },
    "Birds": {
        "ETAS-1": "TATACAT",
        "CSB-1": "GACATA",
        "CSB-2": "CCCC",
        "CSB-3": "GCCAAA",
    },
}


# ==============================================================================
# 3. EXTERNAL TOOL LOCATORS (TRF, RNAfold & RNAplot)
# ==============================================================================
def get_trf_executable_path():
    # only tools installed in the image (never a path typed by the user)

    sys_trf = shutil.which("trf")
    if sys_trf:
        return sys_trf

    base_dir = os.getcwd()
    candidates = [
        os.path.join(base_dir, "trf", "trf"),
        os.path.join(base_dir, "trf"),
        "/trf/trf",
        "/trf",
    ]

    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    trf_dir = os.path.join(base_dir, "trf")
    if os.path.isdir(trf_dir):
        for fname in os.listdir(trf_dir):
            fpath = os.path.join(trf_dir, fname)
            if os.path.isfile(fpath) and "trf" in fname.lower():
                return os.path.abspath(fpath)

    return None


def get_rnafold_executable_path():
    # only tools installed in the image (never a path typed by the user)

    sys_rnafold = shutil.which("RNAfold") or shutil.which("rnafold")
    if sys_rnafold:
        return sys_rnafold

    base_dir = os.getcwd()
    candidates = [
        os.path.join(base_dir, "rnafold", "RNAfold"),
        os.path.join(base_dir, "rnafold"),
        "/rnafold/RNAfold",
        "/rnafold",
    ]

    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    return None


def get_rnaplot_executable_path():
    # only tools installed in the image (never a path typed by the user)

    sys_rnaplot = shutil.which("RNAplot") or shutil.which("rnaplot")
    if sys_rnaplot:
        return sys_rnaplot

    base_dir = os.getcwd()
    candidates = [
        os.path.join(base_dir, "rnafold", "RNAplot"),
        os.path.join(base_dir, "rnafold", "rnaplot"),
        os.path.join(base_dir, "RNAplot"),
        "/rnafold/RNAplot",
        "/usr/bin/RNAplot",
        "/usr/local/bin/RNAplot",
    ]

    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)

    return None


# ==============================================================================
# 4. ANALYSIS PIPELINE FUNCTIONS
# ==============================================================================
def run_trf_executable(fasta_bytes, trf_exe_path):
    if not trf_exe_path or not os.path.exists(trf_exe_path):
        return [], "TRF executable not found."


    results = []

    with tempfile.TemporaryDirectory() as tmpdir:
        infile_path = os.path.join(tmpdir, "input.fasta")
        with open(infile_path, "wb") as f:
            f.write(fasta_bytes)

        cmd = [
            trf_exe_path,
            infile_path,
            "2",
            "7",
            "7",
            "80",
            "10",
            "50",
            "500",
            "-h",
        ]

        try:
            res = subprocess.run(
                cmd, cwd=tmpdir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=1800
            )
        except subprocess.TimeoutExpired:
            return [], "TRF did not finish within 30 min and was stopped."

        dat_files = [
            os.path.join(tmpdir, f)
            for f in os.listdir(tmpdir)
            if f.endswith(".dat")
        ]

        if dat_files:
            for dat_file in dat_files:
                with open(dat_file, "r") as f:
                    current_seq = ""
                    for line in f:
                        if line.startswith("Sequence:"):
                            current_seq = line.split()[1]
                        elif line and line[0].isdigit():
                            parts = line.split()
                            if len(parts) < 15:
                                continue
                            results.append({
                                "Species/Sequence": current_seq,
                                "Element Type": "Tandem Repeat (TRF)",
                                "Length (bp)": int(parts[1]) - int(parts[0]) + 1,
                                "Start": int(parts[0]),
                                "End": int(parts[1]),
                                "Sequence": parts[14],          # the repeat itself
                                "Unit": parts[13],              # consensus unit
                                "Copies": float(parts[3]),
                            })
            trf_status = (
                f"TRF executed successfully. Found {len(results)} repeat(s)."
            )
        else:
            err = res.stderr.decode("utf-8", "ignore").strip().splitlines()
            trf_status = ("TRF failed: " + err[-1]) if res.returncode not in (0, 1) and err else \
                "TRF ran, but no tandem repeats were detected."

    return results, trf_status


def run_rnafold_dna(records, rnafold_exe_path):
    if not rnafold_exe_path or not os.path.exists(rnafold_exe_path):
        return [], "RNAfold executable not found."


    fold_results = []
    errors = []

    for rec in records:
        seq_str = str(rec.seq).upper().replace("-", "")
        fasta_input = f">{rec.id}\n{seq_str}\n"

        # DNA energies (Mathews 2004, shipped with ViennaRNA); never the RNA ones in silence
        cmd = [rnafold_exe_path, "--paramFile=DNA", "--noPS"]
        res = subprocess.run(
            cmd, input=fasta_input, text=True, capture_output=True
        )

        if res.returncode == 0 and res.stdout:
            match = re.search(r"([.()]+)\s+\(\s*(-?\d+\.\d+)\)", res.stdout)
            if match:
                fold_results.append({
                    "Species/Sequence": rec.id,
                    "Sequence Length (bp)": len(seq_str),
                    "Dot-Bracket Structure": match.group(1),
                    "MFE (kcal/mol)": float(match.group(2)),
                    "Sequence": seq_str,
                })
        else:
            if res.stderr:
                errors.append(res.stderr.strip())

    if fold_results:
        status_msg = f"RNAfold predicted secondary structure for {len(fold_results)} sequence(s)."
    else:
        err_detail = (
            " | ".join(errors[:1]) if errors else "No stdout output returned."
        )
        status_msg = (
            f"RNAfold ran but returned no results. Details: {err_detail}"
        )

    return fold_results, status_msg


@st.cache_data(show_spinner=False, max_entries=2000)
def generate_rna_2d_svg(seq_id, sequence, dot_bracket, rnaplot_exe_path):
    if not rnaplot_exe_path or not os.path.exists(rnaplot_exe_path):
        return None


    clean_id = re.sub(r"[^\w\-]", "_", seq_id)
    plot_input = f">{clean_id}\n{sequence}\n{dot_bracket}\n"

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            subprocess.run(
                [rnaplot_exe_path, "--output-format=svg"],   # ViennaRNA 2.x ("-o svg" is not an option)
                cwd=tmpdir,
                input=plot_input,
                text=True,
                capture_output=True,
            )

            possible_paths = [
                os.path.join(tmpdir, f"{clean_id}_ss.svg"),
                os.path.join(tmpdir, "rna.svg"),
                os.path.join(tmpdir, "unnamed_ss.svg"),
            ]

            for p in possible_paths:
                if os.path.exists(p):
                    with open(p, "r", encoding="utf-8") as f:
                        return f.read()

            for fname in os.listdir(tmpdir):
                if fname.endswith(".svg"):
                    with open(
                        os.path.join(tmpdir, fname), "r", encoding="utf-8"
                    ) as f:
                        return f.read()

        except Exception:
            return None

    return None


def extract_inter_feature_sequences(
    df,
    records_dict,
    mode="adjacent",
    feature_a=None,
    feature_b=None,
    include_boundaries=False,
    target_species=None,
):
    if df is None or df.empty or not records_dict:
        return pd.DataFrame()

    extracted = []

    for seq_id, full_seq in records_dict.items():
        if target_species and seq_id != target_species:
            continue

        sub_df = df[df["Species/Sequence"] == seq_id].sort_values(by="Start")
        if sub_df.empty:
            continue

        rows = sub_df.to_dict("records")

        if mode == "adjacent":
            if len(rows) < 2:
                continue
            for i in range(len(rows) - 1):
                f1 = rows[i]
                f2 = rows[i + 1]

                if include_boundaries:
                    start_pos = f1["Start"]
                    end_pos = f2["End"]
                else:
                    start_pos = f1["End"] + 1
                    end_pos = f2["Start"] - 1

                if start_pos <= end_pos and end_pos <= len(full_seq):
                    sub_seq = full_seq[start_pos - 1 : end_pos]
                    bound_tag = "with_flanks" if include_boundaries else "spacer"
                    lbl = f"{seq_id}_[{f1['Element Type']}]_to_[{f2['Element Type']}]_({bound_tag})"
                    extracted.append({
                        "Species/Sequence": seq_id,
                        "From Feature": f1["Element Type"],
                        "To Feature": f2["Element Type"],
                        "Start Pos": start_pos,
                        "End Pos": end_pos,
                        "Length (bp)": len(sub_seq),
                        "Extracted Sequence": sub_seq,
                        "Label": lbl,
                    })

        elif mode == "pair" and feature_a and feature_b:
            fa_list = [r for r in rows if r["Element Type"] == feature_a]
            fb_list = [r for r in rows if r["Element Type"] == feature_b]

            for fa in fa_list:
                for fb in fb_list:
                    if fa["Start"] < fb["End"]:
                        if include_boundaries:
                            start_pos = fa["Start"]
                            end_pos = fb["End"]
                        else:
                            start_pos = fa["End"] + 1
                            end_pos = fb["Start"] - 1

                        if start_pos <= end_pos and end_pos <= len(full_seq):
                            sub_seq = full_seq[start_pos - 1 : end_pos]
                            bound_tag = (
                                "with_flanks" if include_boundaries else "spacer"
                            )
                            lbl = f"{seq_id}_[{fa['Element Type']}]_to_[{fb['Element Type']}]_({bound_tag})"
                            extracted.append({
                                "Species/Sequence": seq_id,
                                "From Feature": fa["Element Type"],
                                "To Feature": fb["Element Type"],
                                "Start Pos": start_pos,
                                "End Pos": end_pos,
                                "Length (bp)": len(sub_seq),
                                "Extracted Sequence": sub_seq,
                                "Label": lbl,
                            })

    return pd.DataFrame(extracted)


def run_muscle_alignment(fasta_bytes):
    """Multiple alignment of the input (MAFFT; MUSCLE as fallback). MUSCLE 5 alone cannot align
    whole mitogenomes ("Memory object >4Gb")."""
    string_io = io.StringIO(fasta_bytes.decode("utf-8"))
    parsed_records = list(SeqIO.parse(string_io, "fasta"))

    if len(parsed_records) <= 1:
        return parsed_records

    from common.diversity import align_nt
    aln = align_nt({r.id: str(r.seq).upper() for r in parsed_records})
    if not aln:
        raise RuntimeError("the aligner returned no alignment")
    return [SeqRecord(Seq(aln[r.id]), id=r.id, description=r.description) for r in parsed_records]


# thresholds of the finders (set from the page before a run)
SSR_MIN = {1: 10, 2: 5, 3: 4, 4: 3, 5: 3, 6: 3}       # organelle setting common in MISA studies
PAL_MIN, STEM_MIN, LOOP_MAX = 10, 8, 20
CIRCULAR = True          # whole mitogenomes: repeats may cross the origin


def find_microsatellites(seq_str, seq_id):
    """MISA-like SSRs: smallest unit, minimum copies per unit size, mononucleotide runs included."""
    return [{"Species/Sequence": seq_id, "Element Type": f"Microsatellite (SSR, {h['SSR type']})",
             "Length (bp)": h["End"] - h["Start"] + 1, "Start": h["Start"], "End": h["End"],
             "Sequence": h["Sequence"], "Unit": h["Unit"], "Copies": h["Copies"], "Motif class": h["Motif class"]}
            for h in rp.ssrs(seq_str, SSR_MIN, circular=CIRCULAR)]


def find_sirs_and_palindromes(seq_str, seq_id):
    """Maximal reverse-complement palindromes and maximal perfect hairpins (loop 3..LOOP_MAX nt),
    each reported once (the old scan listed every nested sub-palindrome and took ~80 s per genome)."""
    out = [{"Species/Sequence": seq_id, "Element Type": "Palindrome", "Length (bp)": h["Length (bp)"],
            "Start": h["Start"], "End": h["End"], "Sequence": h["Sequence"]}
           for h in rp.palindromes(seq_str, PAL_MIN, circular=CIRCULAR)]
    out += [{"Species/Sequence": seq_id, "Element Type": "SIR (Inverted Repeat)", "Length (bp)": h["Length (bp)"],
             "Start": h["Start"], "End": h["End"], "Sequence": h["Sequence"],
             "Stem (bp)": h["Stem (bp)"], "Loop (nt)": h["Loop (nt)"]}
            for h in rp.hairpins(seq_str, STEM_MIN, LOOP_MAX, circular=CIRCULAR)]
    return out


def search_motifs_and_elements(
    records, fasta_bytes, selected_motifs, trf_path, cr_map=None, cr_only=False, max_mm=0, both=True
):
    """TRF + motifs (IUPAC, mismatches, both strands) + SSRs + palindromes/SIRs.
    cr_map: {id: [(start0, end0)]} control regions; cr_only restricts motifs, SSRs and SIRs to them."""
    cr_map = cr_map or {}
    # TRF on the ungapped sequences: with a pre-aligned FASTA its positions were alignment columns
    gapless = "".join(f">{r.id}\n{str(r.seq).upper().replace('-', '')}\n" for r in records).encode()
    trf_results, trf_msg = run_trf_executable(gapless, trf_path)
    data = list(trf_results)

    for record in records:
        seq_str = str(record.seq).upper().replace("-", "")
        seq_id = record.id
        ranges = cr_map.get(seq_id) if cr_only else None
        if cr_only and not ranges:
            continue                                   # no annotated control region for this sequence

        for name, pattern in selected_motifs.items():
            if not pattern.strip():
                continue
            for h in crmotifs.find_motif(seq_str, pattern, max_mm, both, ranges):
                data.append({"Species/Sequence": seq_id, "Element Type": name,
                             "Length (bp)": h["End"] - h["Start"] + 1, **h})

        if ranges:
            for a, b in ranges:
                sub = seq_str[a:b]
                for fn in (find_microsatellites, find_sirs_and_palindromes):
                    for r in fn(sub, seq_id):
                        r["Start"] += a
                        r["End"] += a
                        data.append(r)
        else:
            data.extend(find_microsatellites(seq_str, seq_id))
            data.extend(find_sirs_and_palindromes(seq_str, seq_id))

    df = pd.DataFrame(data)
    if not df.empty:
        df = df.drop_duplicates(
            subset=["Species/Sequence", "Element Type", "Start", "End"]
        )
        def in_cr(r):
            return any(a < r["End"] and r["Start"] - 1 < b for a, b in cr_map.get(r["Species/Sequence"], []))
        if cr_map:
            df["In control region"] = df.apply(in_cr, axis=1)
    return df, trf_msg


def plot_genomic_map(df, records):
    if df is None or df.empty:
        return None

    seq_lengths = {
        rec.id: len(str(rec.seq).replace("-", "")) for rec in records
    }

    high_contrast_colors = [
        "#E6194B",
        "#3CB44B",
        "#4363D8",
        "#F58231",
        "#911EB4",
        "#46F0F0",
        "#F032E6",
        "#BCF60C",
        "#008080",
        "#9A6324",
    ]

    all_elements = df["Element Type"].unique()
    non_dloop_elements = [e for e in all_elements if "D-loop" not in e]

    color_map = {}
    for i, elem in enumerate(non_dloop_elements):
        color_map[elem] = high_contrast_colors[i % len(high_contrast_colors)]

    for elem in all_elements:
        if "D-loop" in elem:
            color_map[elem] = "#FFFFFF"

    fig, ax = plt.subplots(figsize=(14, len(seq_lengths) * 1.2 + 2), dpi=PREVIEW_DPI)
    y_labels = list(seq_lengths.keys())

    for y_idx, seq_id in enumerate(y_labels):
        seq_len = seq_lengths[seq_id]
        ax.plot([1, seq_len], [y_idx, y_idx], color="black", lw=1.5, zorder=1)
        seq_df = df[df["Species/Sequence"] == seq_id]

        for _, row in seq_df.iterrows():
            elem_type = row["Element Type"]
            is_dloop = "D-loop" in elem_type

            rect = patches.Rectangle(
                (row["Start"], y_idx - 0.25),
                row["Length (bp)"],
                0.5,
                linewidth=1.2 if is_dloop else 0.8,
                edgecolor="black",
                facecolor="#FFFFFF"
                if is_dloop
                else color_map.get(elem_type, "#CCCCCC"),
                alpha=1.0,
                hatch="//" if is_dloop else None,
                zorder=2,
            )
            ax.add_patch(rect)

    ax.set_yticks(range(range_len := len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold")
    ax.set_xlabel("Sequence Position (bp)", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.8, range_len - 0.2)
    ax.set_title(
        "Mitochondrial Structural Elements Map", fontsize=14, fontweight="bold"
    )

    patches_list = [
        patches.Patch(
            facecolor=color_map[elem],
            edgecolor="black",
            label=elem,
            hatch="//" if "D-loop" in elem else None,
        )
        for elem in all_elements
    ]
    ax.legend(
        handles=patches_list,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0,
    )

    plt.tight_layout()
    return fig


# ==============================================================================
# 5. STREAMLIT USER INTERFACE MAIN FUNCTION
# ==============================================================================
def fold_job(items: list, rnafold_path: str = "") -> dict:
    """Background RNAfold of whole sequences (common.bg)."""
    exe = rnafold_path if rnafold_path and os.path.exists(rnafold_path) else get_rnafold_executable_path()
    res, msg = run_rnafold_dna([CustomSeqRecord(i, s) for i, s in items], exe)
    return {"items": [tuple(x) for x in items], "res": res, "msg": msg}


def _apply_fold_job(out: dict) -> None:
    st.session_state.setdefault("rep_fold_store", {})[tuple(out["items"])] = (out["res"], out["msg"])
    st.session_state["rep_fold_jobview"] = out


def _folding(target_records, rnafold_path, whole: bool):
    """RNAfold results kept per set of sequences: the page is drawn again after every click, and folding whole
    mitogenomes takes minutes, so they are folded once, on request, on the page or in the background."""
    items = tuple((r.id, str(r.seq)) for r in target_records)
    store = st.session_state.setdefault("rep_fold_store", {})
    if items in store:
        if st.session_state.get("bg_loaded_repeats"):
            bg.loaded_caption("repeats")
        return store[items]
    if not whole:                                   # short inter-repeat sequences: seconds
        store[items] = run_rnafold_dna(target_records, rnafold_path)
        return store[items]
    total = sum(len(x) for _, x in items)
    st.caption(f"{len(items)} complete sequence(s), {total:,} nt: RNAfold takes minutes per mitogenome.")
    choice = bg.controls("repeats", default_background=total > 20000,
                         hint="Folding whole sequences grows with the cube of their length.")
    if st.button(f"🧬 Fold {len(items)} complete sequence(s)", key="rep_fold_go", disabled=not choice.ok):
        if choice.background:
            bg.submit("repeats", "app_repeats:fold_job", dict(items=list(items), rnafold_path=rnafold_path),
                      label=f"RNAfold of {len(items)} sequence(s), {total:,} nt", email=choice.email)
        with st.spinner("RNAfold…"):
            store[items] = run_rnafold_dna(target_records, rnafold_path)
        st.session_state.pop("bg_loaded_repeats", None)
        return store[items]
    return [], ""


def _fold_jobview() -> None:
    """A background folding opened without the analysis (new session): its table."""
    out = st.session_state.get("rep_fold_jobview")
    if not out or not out.get("res"):
        return
    st.subheader("🧬 RNAfold results of a background job")
    st.caption("Run the analysis again with the same sequences to see the 2D diagrams: this folding is reused.")
    df = pd.DataFrame(out["res"])[["Species/Sequence", "Sequence Length (bp)", "Dot-Bracket Structure",
                                   "MFE (kcal/mol)"]]
    st.dataframe(df, use_container_width=True)
    st.download_button("📥 Download Folding Table (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "rnafold_results.csv", "text/csv", key="rep_jv_csv", on_click="ignore")


def main():
    st.set_page_config(
        page_title="Mitogenome & Control Region Analyzer", layout="wide"
    )

    bg.watch("repeats", _apply_fold_job)
    if not st.session_state.get("analysis_done"):
        _fold_jobview()

    # Session State Initialization
    if "analysis_done" not in st.session_state:
        st.session_state["analysis_done"] = False
    if "records" not in st.session_state:
        st.session_state["records"] = []
    if "records_dict" not in st.session_state:
        st.session_state["records_dict"] = {}
    if "df_results" not in st.session_state:
        st.session_state["df_results"] = None
    if "trf_msg" not in st.session_state:
        st.session_state["trf_msg"] = ""

    st.title("🧬 Control Region & Mitogenome Analyzer")

    # --- MAIN PAGE INPUT PANELS (EXPANDABLE SECTIONS) ---
    with st.expander("📂 1. Input, Alignment & Genetic Code", expanded=True):
        col_inp1, col_inp2 = st.columns(2)
        with col_inp1:
            uploaded_file = workspace.uploader(
                "Upload FASTA / Multi-FASTA File", type=["fasta", "fa", "fas"]
            )
            file_type = st.radio(
                "FASTA File Status:",
                ("Unaligned FASTA (align with MAFFT)", "Pre-aligned FASTA"),
            )
        with col_inp2:
            st.markdown("**Repeat finders**")
            ss = st.text_input("SSR minimum copies, unit 1/2/3/4/5/6 bp", "10/5/4/3/3/3", key="rep_ssr_min",
                               help="MISA thresholds. 10/5/4/3/3/3 is the setting common in organelle genome "
                                    "studies; MISA-web's default (nuclear genomes) is 10/6/5/5/5/5.")
            pc1, pc2, pc3 = st.columns(3)
            pal_min = pc1.number_input("Palindrome min (bp)", 6, 60, 10, 2, key="rep_pal_min",
                                       help="Perfect reverse-complement palindromes, maximal. 6-8 bp ones occur "
                                            "by chance every few hundred bp.")
            stem_min = pc2.number_input("Hairpin stem min (bp)", 5, 40, 8, key="rep_stem_min")
            loop_max = pc3.number_input("Hairpin loop max (nt)", 3, 50, 20, key="rep_loop_max")
            disp_min = st.number_input("Dispersed repeats: min length (bp)", 10, 200, 20, key="rep_disp_min",
                                       help="REPuter-like maximal exact repeats, direct (F) and inverted (P).")

    with st.expander("🔍 2. Motif Search Settings", expanded=False):
        taxon_group = st.selectbox(
            "Taxonomic Group Presets:",
            ("Mammals", "Fish", "Birds", "Custom Motifs"),
        )

        if taxon_group in MOTIF_PRESETS:
            active_motifs = MOTIF_PRESETS[taxon_group].copy()
        else:
            active_motifs = {"CSB-1": "", "CSB-2": "", "CSB-3": "", "ETAS-1": ""}

        custom_motifs = {}
        cols_m = st.columns(len(active_motifs))
        for idx, (k, v) in enumerate(active_motifs.items()):
            with cols_m[idx % len(cols_m)]:
                custom_motifs[k] = st.text_input(f"{k} Motif Pattern", value=v)
        st.caption("IUPAC codes allowed. Short presets (e.g. CCCC) match by chance anywhere: restrict the "
                   "search to the control region and use the conserved blocks below to find the real elements.")
        cm1, cm2, cm3 = st.columns(3)
        cr_only = cm1.checkbox("Search only in the control region(s)", value=True, key="rep_cr_only",
                               help="Coordinates from the annotation (workspace genomes or the GenBank below).")
        max_mm = cm2.number_input("Max mismatches per motif", 0, 3, 0, key="rep_mm")
        both = cm3.checkbox("Both strands", value=True, key="rep_both")
        cb1, cb2 = st.columns(2)
        blk_len = cb1.number_input("Conserved block: min length (bp)", 6, 60, 12, key="rep_blk_len")
        blk_id = cb2.slider("Conserved block: min mean identity", 0.6, 1.0, 0.85, 0.01, key="rep_blk_id")
        gb_extra = st.file_uploader("GenBank with the control-region annotation (only for uploaded FASTA "
                                    "not in the workspace)", type=["gb", "gbk", "gbff"], key="rep_gb_cr")

    with st.expander("🛠️ 3. External Tools (TRF & ViennaRNA)", expanded=False):
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            trf_path = get_trf_executable_path()
            if trf_path:
                st.success(f"✅ TRF detected:\n`{trf_path}`")
            else:
                st.warning("⚠️ TRF executable not found on the server.")

        with col_t2:
            rnafold_path = get_rnafold_executable_path()
            rnaplot_path = get_rnaplot_executable_path()
            st.caption(f"RNAfold: `{rnafold_path or 'not found'}` · RNAplot: `{rnaplot_path or 'not found'}`")

            run_fold = st.checkbox(
                "Predict DNA Secondary Structure (RNAfold, DNA energy parameters)", value=True
            )

            if rnafold_path:
                st.success(f"✅ RNAfold detected:\n`{rnafold_path}`")
            else:
                st.warning("⚠️ RNAfold executable not found in `./rnafold` or PATH.")

            if rnaplot_path:
                st.success(f"✅ RNAplot detected:\n`{rnaplot_path}`")
            else:
                st.warning("⚠️ RNAplot executable not found in PATH.")

    circ_in = st.checkbox(
        "Circular genomes (repeats may cross the origin)", value=True, key="rep_circular",
        help="Untick for partial or linear sequences (e.g. control-region fragments).")

    # --- EXECUTION BUTTON ---
    run_btn = st.button("🚀 Run Analysis", type="primary")

    # Execution Logic and State Caching
    if run_btn:
        if uploaded_file is not None:
            with st.spinner("Processing sequence data..."):
                bytes_data = uploaded_file.getvalue()

                if file_type == "Unaligned FASTA (align with MAFFT)":
                    try:
                        string_io = io.StringIO(bytes_data.decode("utf-8"))
                        parsed_records = list(SeqIO.parse(string_io, "fasta"))

                        if len(parsed_records) <= 1:
                            st.info("ℹ️ Only one sequence found, so no alignment was made.")
                            records = parsed_records
                        else:
                            records = run_muscle_alignment(bytes_data)
                    except Exception as e:
                        st.error(f"Error running MUSCLE: {e}")
                        st.stop()
                else:
                    string_io = io.StringIO(bytes_data.decode("utf-8"))
                    records = list(SeqIO.parse(string_io, "fasta"))

                records_dict = {
                    rec.id: str(rec.seq).upper().replace("-", "") for rec in records
                }

                global SSR_MIN, PAL_MIN, STEM_MIN, LOOP_MAX, CIRCULAR
                # aligned input (gaps removed) and extracted regions are not whole circles
                CIRCULAR = bool(circ_in)
                try:
                    SSR_MIN = {k + 1: int(v) for k, v in enumerate(ss.replace(",", "/").split("/")[:6])}
                except ValueError:
                    st.warning("SSR thresholds not understood; using 10/5/4/3/3/3.")
                PAL_MIN, STEM_MIN, LOOP_MAX = int(pal_min), int(stem_min), int(loop_max)
                st.session_state["rep_dispersed"] = pd.DataFrame(
                    [{"Species/Sequence": rid, **h} for rid, sq in
                     {r.id: str(r.seq).upper().replace("-", "") for r in records}.items()
                     for h in rp.dispersed_repeats(sq, int(disp_min), circular=CIRCULAR)])
                cr_map = crmotifs.cr_ranges_from_gb(workspace.as_text([r.id for r in records]))
                if gb_extra is not None:
                    cr_map.update(crmotifs.cr_ranges_from_gb(gb_extra.getvalue().decode("utf-8", "replace")))
                if cr_only and not cr_map:
                    st.warning("No control-region annotation found for these sequences: searching the "
                               "whole sequences.")
                df_results, trf_msg = search_motifs_and_elements(
                    records, bytes_data, custom_motifs, trf_path, cr_map, cr_only and bool(cr_map),
                    int(max_mm), both
                )
                blocks = None
                cr_seqs, cr_off = crmotifs.main_cr(records_dict, cr_map)
                if len(cr_seqs) >= 2:
                    blocks = crmotifs.conserved_blocks(cr_seqs, int(blk_len), float(blk_id), custom_motifs,
                                                       cr_off, {k: len(v) for k, v in records_dict.items()})
                st.session_state["rep_blocks"] = blocks

                # Store in Session State to preserve interactive sessions
                st.session_state["records"] = records
                st.session_state["records_dict"] = records_dict
                st.session_state["df_results"] = df_results
                st.session_state["trf_msg"] = trf_msg
                st.session_state["analysis_done"] = True
        else:
            st.error("Please upload a FASTA file before running the analysis.")

    # --- RESULTS DISPLAY ---
    if st.session_state.get("analysis_done", False):
        records = st.session_state["records"]
        records_dict = st.session_state["records_dict"]
        df_results = st.session_state["df_results"]
        trf_msg = st.session_state["trf_msg"]

        st.info(f"ℹ️ TRF Status: {trf_msg}")

        # --- TABLE 1: IDENTIFIED ELEMENTS ---
        st.subheader("📊 1. Identified Structural Elements")

        if df_results is not None and not df_results.empty:
            st.dataframe(df_results, use_container_width=True)
            st.download_button(
                "📥 Download Table 1 (CSV)",
                df_results.to_csv(index=False).encode("utf-8"),
                "mitochondrial_elements.csv",
                "text/csv", on_click="ignore"
            )
        else:
            st.warning("No elements were found with the configured criteria.")

        disp = st.session_state.get("rep_dispersed")
        if disp is not None:
            st.subheader("🔁 Dispersed repeats (REPuter-like)")
            st.caption("Maximal exact repeats between two places of the whole sequence: F = direct copy, "
                       "P = inverted (reverse-complement) copy, with the distance between the copies (Kurtz et al. "
                       "2001). Tandem copies are left to TRF and the SSR finder.")
            if disp.empty:
                st.info("No dispersed repeat reached the minimum length.")
            else:
                st.dataframe(disp, hide_index=True, use_container_width=True)
                st.download_button("📥 Dispersed repeats (CSV)", disp.to_csv(index=False).encode("utf-8"),
                                   "dispersed_repeats.csv", "text/csv", on_click="ignore", key="rep_disp_dl")

        blocks = st.session_state.get("rep_blocks")
        if blocks is not None:
            bdf, prof = blocks
            st.subheader("🧱 Conserved sequence blocks in the control region")
            st.caption("Longest control region of each genome aligned with MAFFT; windows whose mean identity across all genomes "
                       "reaches the threshold (no gaps). Candidates for CSBs / ETAS / TAS; 'matches preset' "
                       "when the block contains a preset motif (≤ 1 mismatch).")
            import plotly.graph_objects as go
            from common.plots import show_plotly
            fig = go.Figure(go.Scatter(x=prof["column"], y=prof["identity"].rolling(int(st.session_state.get("rep_blk_len", 12)), center=True, min_periods=1).mean(),
                                       mode="lines", line=dict(color="#1E3A8A")))
            for _, b in bdf.iterrows():
                a0, b0 = map(int, b["alignment columns"].split("-"))
                fig.add_vrect(x0=a0, x1=b0, fillcolor="#fde68a", opacity=0.6, line_width=0,
                              annotation_text=b["block"] + (f" {b['matches preset']}" if b["matches preset"] else ""),
                              annotation_position="top left")
            fig.update_layout(title="Identity along the control-region alignment", xaxis_title="Alignment column",
                              yaxis_title="Identity (smoothed)", height=380, margin=dict(t=90))
            show_plotly(fig, "control_region_conserved_blocks", key="rep_blk_fig")
            if bdf.empty:
                st.info("No block reached the thresholds: lower the identity or the length.")
            else:
                st.dataframe(bdf, hide_index=True, use_container_width=True)
                st.download_button("📥 Conserved blocks (TSV)", bdf.to_csv(sep="\t", index=False),
                                   "control_region_blocks.tsv", "text/tab-separated-values", on_click="ignore")

        # --- TABLE 2: INTER-FEATURE SEQUENCE EXTRACTION ---
        st.subheader("✂️ 2. Extraction of Sequences Between Repeats / Features")

        if df_results is not None and not df_results.empty:
            st.markdown(
                "Automatic extraction of regions located between identified elements from Table 1."
            )

            col_ext1, col_ext2, col_ext3 = st.columns(3)

            with col_ext1:
                extract_mode = st.selectbox(
                    "Extraction Mode:",
                    (
                        "Between Adjacent Features",
                        "Between Specific Feature Pair",
                    ),
                    help="Choose whether to extract sequences between adjacent neighboring features or between specific pairs of repeats/CSBs.",
                )

            with col_ext2:
                include_bounds = st.checkbox(
                    "Include Flanking Features",
                    value=False,
                    help="If checked, includes the sequence of the boundary features/repeats themselves in the extracted region.",
                )

            feature_a, feature_b = None, None
            if extract_mode == "Between Specific Feature Pair":
                available_types = list(df_results["Element Type"].unique())
                with col_ext3:
                    feature_a = st.selectbox(
                        "Start Feature (From):", available_types
                    )
                    feature_b = st.selectbox(
                        "End Feature (To):", available_types
                    )

            df_extracted = extract_inter_feature_sequences(
                df=df_results,
                records_dict=records_dict,
                mode="adjacent"
                if extract_mode == "Between Adjacent Features"
                else "pair",
                feature_a=feature_a,
                feature_b=feature_b,
                include_boundaries=include_bounds,
            )

            if not df_extracted.empty:
                st.dataframe(df_extracted, use_container_width=True)

                fasta_extracted_lines = []
                for _, row in df_extracted.iterrows():
                    hdr = f">{row['Label']} (Pos:{row['Start Pos']}-{row['End Pos']}, Len:{row['Length (bp)']}bp)"
                    fasta_extracted_lines.append(
                        f"{hdr}\n{row['Extracted Sequence']}"
                    )
                fasta_extracted_str = "\n".join(fasta_extracted_lines)

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    st.download_button(
                        "📥 Download Extracted Sequences Table (CSV)",
                        df_extracted.to_csv(index=False).encode("utf-8"),
                        "inter_feature_sequences.csv",
                        "text/csv", on_click="ignore"
                    )
                with col_dl2:
                    st.download_button(
                        "📥 Download Extracted Sequences (FASTA)",
                        fasta_extracted_str.encode("utf-8"),
                        "inter_feature_sequences.fasta",
                        "text/plain", on_click="ignore"
                    )
            else:
                st.info(
                    "No sequences found matching the selected extraction criteria."
                )
        else:
            st.info(
                "Awaiting identification of repeats/features to enable extraction."
            )

        # --- GENOMIC MAP ---
        st.subheader("🗺️ 3. Genomic Element Map")
        fig = plot_genomic_map(df_results, records)
        if fig:
            st.pyplot(fig)

            # Export buffers for PNG and SVG
            buf_png = fig_to_bytes(fig, "png", dpi=PUBLICATION_DPI)
            buf_svg = fig_to_bytes(fig, "svg")

            plt.close(fig)

            col_map_dl1, col_map_dl2 = st.columns(2)
            with col_map_dl1:
                st.download_button(
                    label=f"📥 Download Map (PNG, {PUBLICATION_DPI} DPI)",
                    data=buf_png,
                    file_name="genomic_element_map.png",
                    mime="image/png",
                    use_container_width=True, on_click="ignore"
                )
            with col_map_dl2:
                st.download_button(
                    label="📥 Download Map (SVG)",
                    data=buf_svg,
                    file_name="genomic_element_map.svg",
                    mime="image/svg+xml",
                    use_container_width=True, on_click="ignore"
                )
        else:
            st.info("Insufficient data to render genomic map.")

        # --- SECONDARY STRUCTURE (2D) - RNAfold & RNAplot ---
        if run_fold:
            st.subheader("🧬 4. Secondary Structure Analysis (ViennaRNA)")

            if rnafold_path:
                species_list = list(records_dict.keys())
                if species_list:
                    col_sp1, col_sp2, col_sp3 = st.columns([1.2, 2, 1])

                    with col_sp1:
                        selected_species = st.selectbox(
                            "Select Species/Sequence for 2D Analysis:",
                            options=species_list,
                            help="Choose which species to analyze for secondary structure prediction.",
                        )

                    with col_sp2:
                        fold_scope = st.radio(
                            "Folding Target (2D Structure):",
                            (
                                "All Sequences Between Repeats of Species (Spacer Region Only)",
                                "All Sequences Between Repeats of Species (INCLUDING Flanking Repeats)",
                                "Complete Sequence of Selected Species",
                                "All Complete Sequences of All Species",
                            ),
                        )

                    with col_sp3:
                        num_cols_layout = st.slider(
                            "Diagram Layout Columns:",
                            min_value=1,
                            max_value=4,
                            value=2,
                            step=1,
                            help="Choose how many columns to use for displaying the 2D secondary structures.",
                        )

                    target_records = []

                    if "Between Repeats" in fold_scope:
                        include_flanks = "INCLUDING" in fold_scope
                        df_target_ext = extract_inter_feature_sequences(
                            df=df_results,
                            records_dict=records_dict,
                            mode="adjacent",
                            include_boundaries=include_flanks,
                            target_species=selected_species,
                        )

                        if not df_target_ext.empty:
                            for _, row in df_target_ext.iterrows():
                                target_records.append(
                                    CustomSeqRecord(
                                        row["Label"], row["Extracted Sequence"]
                                    )
                                )
                        else:
                            st.warning(
                                f"No inter-repeat sequence found for {selected_species}. Folding complete sequence."
                            )
                            target_records.append(
                                CustomSeqRecord(
                                    selected_species, records_dict[selected_species]
                                )
                            )

                    elif fold_scope == "Complete Sequence of Selected Species":
                        target_records.append(
                            CustomSeqRecord(
                                selected_species, records_dict[selected_species]
                            )
                        )

                    else:  # All complete sequences of all species
                        for sp_id, sp_seq in records_dict.items():
                            target_records.append(CustomSeqRecord(sp_id, sp_seq))

                    if target_records:
                        fold_results, fold_msg = _folding(target_records, rnafold_path, "Complete" in fold_scope)
                        if fold_msg:
                            st.info(f"ℹ️ RNAfold Status: {fold_msg}")

                        if fold_results:
                            df_fold = pd.DataFrame(fold_results)[
                                [
                                    "Species/Sequence",
                                    "Sequence Length (bp)",
                                    "Dot-Bracket Structure",
                                    "MFE (kcal/mol)",
                                ]
                            ]
                            st.dataframe(df_fold, use_container_width=True)

                            st.download_button(
                                "📥 Download Folding Table (CSV)",
                                df_fold.to_csv(index=False).encode("utf-8"),
                                "rnafold_results.csv",
                                "text/csv", on_click="ignore"
                            )

                            st.markdown("### 🎨 2D Secondary Structure Visualization")

                            # Drawing hundreds of structures at once makes the page unusable
                            n_total = len(fold_results)
                            n_show = n_total
                            if n_total > 24:
                                n_show = int(st.number_input(
                                    f"Structures to display (of {n_total})", 1, n_total, 24, step=12,
                                    key="rep_n_show"))
                            # Dynamic column layout without page resets
                            grid_cols = st.columns(num_cols_layout)

                            for idx, item in enumerate(fold_results[:n_show]):
                                target_col = grid_cols[idx % num_cols_layout]

                                with target_col:
                                    seq_id = item["Species/Sequence"]
                                    dot_bracket = item["Dot-Bracket Structure"]
                                    mfe = item["MFE (kcal/mol)"]
                                    sequence = item["Sequence"]

                                    with st.expander(
                                        f"📌 {seq_id} | MFE: {mfe} kcal/mol", expanded=True
                                    ):
                                        st.markdown(f"**ID:** `{seq_id}`")
                                        st.markdown(f"**MFE:** `{mfe}` kcal/mol")
                                        st.markdown("**Dot-Bracket:**")
                                        st.code(dot_bracket, language="text")

                                        if rnaplot_path:
                                            svg_content = generate_rna_2d_svg(
                                                seq_id, sequence, dot_bracket, rnaplot_path
                                            )
                                            if svg_content:
                                                st.image(
                                                    svg_content, use_container_width=True
                                                )

                                                st.download_button(
                                                    label="📥 Download SVG",
                                                    data=svg_content,
                                                    file_name=f"{seq_id}_2D_structure.svg",
                                                    mime="image/svg+xml",
                                                    key=f"dl_svg_{idx}_{seq_id}", on_click="ignore"
                                                )
                                            else:
                                                st.warning(
                                                    "⚠️ Could not generate SVG diagram for this sequence."
                                                )
                                        else:
                                            st.info(
                                                "ℹ️ 'RNAplot' not detected. Install the ViennaRNA package."
                                            )
                    else:
                        st.warning("No valid sequences found for the selected scope.")
            else:
                st.warning(
                    "RNAfold executable is not installed or detected. Secondary structure prediction skipped."
                )


if __name__ == "__main__":
    main()
