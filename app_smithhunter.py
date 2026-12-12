"""SmithHunter: smithRNAs (small mitochondrial highly-transcribed RNAs) in small RNA-seq libraries and their
nuclear targets, in the seven steps of SmithHunterPy. The long steps run in the background as a job (like
The One RingMap annotations) and can be run again with other parameters; the analyses of tabs 4–7 run on the page."""
import gzip
import io
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from common import workspace
from smithhunter import jobs, pipeline
from smithhunter.config import detect_tools, has_tool
from smithhunter.pipeline import ADAPTERS, Params

K = "sh_"
TRIM_TOOLS = ["auto", "cutadapt", "fastp", "python"]
DISTS = {"calibrate": "Calibrated on your 3'UTRs (RNAcalibrate)", "3utr_human": "Built-in: human 3'UTRs",
         "3utr_fly": "Built-in: fly 3'UTRs", "3utr_worm": "Built-in: worm 3'UTRs"}
UTR_MODES = {"utr": "3'/5' UTRs (use as they are)", "mrna": "Full mRNAs / transcripts (UTR beyond the longest ORF)",
             "bed": "Transcripts + BED of the UTRs (SmithHunter format)", "gff": "Genome + GFF3 (UTR features, or exons + CDS)"}


# ---------------------------------------------------------------------- helpers ---- #
def _my_jobs() -> list:
    return st.session_state.setdefault("sh_my_jobs", [])


def _remember(jid: str) -> None:
    if jid not in _my_jobs():
        _my_jobs().append(jid)


MAX_GUNZIP_BYTES = int(float(os.environ.get("SMITH_MAX_UPLOAD_GUNZIP_GB", 4)) * 1e9)


def _gunzip(data: bytes) -> bytes:
    """Decompresses a gzip upload, refusing archives that expand past MAX_GUNZIP_BYTES (gzip bombs)."""
    if data[:2] != b"\x1f\x8b":
        return data
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            out = gz.read(MAX_GUNZIP_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise ValueError(f"Damaged gzip file: {exc}") from None
    if len(out) > MAX_GUNZIP_BYTES:
        raise ValueError(f"A compressed upload expands past {MAX_GUNZIP_BYTES / 1e9:.0f} GB; give a smaller file "
                         "or an NCBI accession / link instead.")
    return out


def _preview(png: Path) -> Path:
    """A 1400 px copy for the page; the 600 DPI file is only sent when downloaded."""
    prev = png.parent / "_preview" / png.name
    if not prev.exists() or prev.stat().st_mtime < png.stat().st_mtime:
        from PIL import Image
        prev.parent.mkdir(exist_ok=True)
        with Image.open(png) as im:
            im.thumbnail((1400, 1400 * 4))
            im.save(prev, optimize=True)
    return prev


def _file(p: Path):
    return lambda: p.read_bytes()


def _figure(f: dict, key: str) -> None:
    if not Path(f.get("png", "")).exists():
        return
    st.markdown(f"**{f['title']}**")
    try:
        st.image(str(_preview(Path(f["png"]))), use_container_width=True)
    except OSError:
        st.image(f["png"], use_container_width=True)
    cols = st.columns([1, 1, 1, 4])
    for c, ext, mime, lab in zip(cols, ("png", "svg", "pdf"), ("image/png", "image/svg+xml", "application/pdf"),
                                 ("🖼 PNG (600 DPI)", "📐 SVG", "📄 PDF")):
        p = Path(f.get(ext, ""))
        if p.exists():
            c.download_button(lab, _file(p), p.name, mime, key=f"{key}_{ext}", on_click="ignore")


def _figs(sm: dict, stage: str, key: str, only: tuple = ()) -> None:
    for i, f in enumerate(x for x in sm.get("figures", []) if x.get("stage") == stage and
                          (not only or x.get("key") in only)):
        _figure(f, f"{key}{i}")


def _read(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _table(path: Path, key: str, label: str, head: int | None = None) -> pd.DataFrame | None:
    df = _read(path)
    if df is None:
        return None
    if df.empty:
        st.caption(f"{label}: none.")
        return df
    st.dataframe(df.head(head) if head else df, hide_index=True, use_container_width=True)
    if head and len(df) > head:
        st.caption(f"First {head} of {len(df)} rows; the CSV has all of them.")
    _dl(path, f"⬇ {label} (CSV)", key)
    return df


def _dl(path: Path, label: str, key: str, mime: str = "text/csv", col=None) -> None:
    if path.exists() and path.stat().st_size:
        (col or st).download_button(label, _file(path), path.name, mime, key=key, on_click="ignore")


def _inline(jid: str, what: str, fn, *a, **kw):
    """Runs an analysis of tabs 4–7 on the page, then refreshes the zip."""
    d = jobs.job_dir(jid)
    try:
        with st.spinner(f"{what}…"):
            out = fn(d, *a, **kw)
            jobs.make_zip(d)
        return out
    except Exception as e:
        st.error(f"{what} failed: {e}")
        return None


# ------------------------------------------------------- parameter widgets ---- #
def _w_trim(p: Params, k: str) -> dict:
    c1, c2, c3 = st.columns(3)
    names = list(ADAPTERS) + ["Custom"]
    cur = next((n for n, s in ADAPTERS.items() if s == p.adapter), "Custom")
    preset = c1.selectbox("3' adapter preset", names, index=names.index(cur), key=f"{k}adp")
    adapter = c1.text_input("3' adapter sequence (editable)", value=ADAPTERS.get(preset, p.adapter),
                            key=f"{k}ads_{preset}").strip().upper()
    mn = c2.number_input("Minimum length (nt)", 12, 40, int(p.min_len), key=f"{k}mnl")
    mx = c2.number_input("Maximum length (nt)", 18, 60, int(p.max_len), key=f"{k}mxl")
    q = c3.number_input("Minimum 3' Phred quality", 0, 40, int(p.min_qual), key=f"{k}q")
    tool = c3.selectbox("Trimming engine", TRIM_TOOLS, index=TRIM_TOOLS.index(p.trim_tool), key=f"{k}tt",
                        help="auto: Cutadapt, else fastp, else the built-in Python trimmer.")
    disc = c3.checkbox("Discard untrimmed reads", p.discard_untrimmed, key=f"{k}du",
                       help="Reads without the adapter are dropped (cutadapt --trimmed-only). fastp has no such "
                            "option: with fastp chosen, cutadapt (or the built-in trimmer) is used instead.")
    return {"adapter": adapter, "min_len": int(mn), "max_len": int(mx), "min_qual": int(q), "trim_tool": tool,
            "discard_untrimmed": disc}


def _w_align(p: Params, k: str) -> dict:
    c1, c2 = st.columns(2)
    mode = c1.selectbox("Bowtie2 mode", ["end-to-end", "local"], index=["end-to-end", "local"].index(p.align_mode),
                        key=f"{k}am")
    mm = c2.selectbox("Seed mismatches (-N)", [0, 1], index=int(p.mismatches), key=f"{k}mm")
    opts = [-1, 0, 1, 2, 3]
    mx = c2.selectbox("Max mismatches per read", opts, index=opts.index(p.max_mismatches) if p.max_mismatches in opts
                      else 0, key=f"{k}mx", format_func=lambda v: "no limit" if v < 0 else str(v),
                      help="Bowtie2 -N limits only the seed; alignments with more mismatches in the whole read "
                           "(XM / NM tag) are left out. Also applied to uploaded BAM files that carry these tags.")
    return {"align_mode": mode, "mismatches": int(mm), "max_mismatches": int(mx)}


def _w_filters(p: Params, k: str, n_libs: int | None = None) -> dict:
    c1, c2, c3 = st.columns(3)
    mt = c1.number_input("Min total abundance (reads)", 1, 100000, int(p.min_total_reads), key=f"{k}mt")
    mr = c1.number_input("Min reads per replicate", 1, 10000, int(p.min_reads_per_rep), key=f"{k}mr")
    reps = c1.number_input("Min replicates present", 1, max(1, n_libs or 50),
                           min(int(p.min_replicates), max(1, n_libs or 50)), key=f"{k}rep")
    c5 = c2.slider("Min 5' boundary conservation", 0.0, 1.0, float(p.min_5p_conservation), 0.05, key=f"{k}c5")
    c3_ = c2.slider("Min 3' boundary conservation", 0.0, 1.0, float(p.min_3p_conservation), 0.05, key=f"{k}c3")
    tol = c2.number_input("5'/3' boundary tolerance (±nt)", 0, 5, int(p.boundary_tol), key=f"{k}tol")
    sl = c3.number_input("Min smithRNA length (nt)", 12, 40, int(p.smith_min_len), key=f"{k}sl")
    sx = c3.number_input("Max smithRNA length (nt)", 18, 60, int(p.smith_max_len), key=f"{k}sx")
    ef = c3.slider("Min mismatch (editing / SNV) frequency", 0.01, 0.50, float(p.min_edit_freq), 0.01, key=f"{k}ef")
    cd = c3.checkbox("Collapse near-identical smithRNAs (CD-HIT-EST, 90%) before target prediction", p.cdhit,
                     key=f"{k}cd", disabled=not has_tool("cd-hit-est"))
    return {"min_total_reads": int(mt), "min_reads_per_rep": int(mr), "min_replicates": int(reps),
            "min_5p_conservation": float(c5), "min_3p_conservation": float(c3_), "boundary_tol": int(tol),
            "smith_min_len": int(sl), "smith_max_len": int(sx), "min_edit_freq": float(ef), "cdhit": cd}


def _w_precursors(p: Params, k: str) -> dict:
    c1, c2, c3, c4 = st.columns(4)
    return {"flank_up": int(c1.number_input("Upstream flank (nt)", 10, 150, int(p.flank_up), key=f"{k}fu")),
            "flank_down": int(c2.number_input("Downstream flank (nt)", 10, 150, int(p.flank_down), key=f"{k}fd")),
            "hairpin_max_mfe": float(c3.number_input("Max hairpin MFE (kcal/mol)", -60.0, 0.0,
                                                     float(p.hairpin_max_mfe), 1.0, key=f"{k}hm")),
            "hairpin_min_paired": float(c4.slider("Min paired fraction in mature region", 0.0, 1.0,
                                                  float(p.hairpin_min_paired), 0.05, key=f"{k}hp"))}


def _w_targets(p: Params, k: str) -> dict:
    avail = ["RNAhybrid", "miRanda"] + (["PITA"] if has_tool("pita_prediction.pl") else [])
    c1, c2 = st.columns(2)
    tools = c1.multiselect("Target predictor(s) (2+ = consensus mode)", avail,
                           [t for t in p.target_tools if t in avail], key=f"{k}tools",
                           help="Consensus: the same site (within 20 nt of the same transcript) found by several "
                                "predictors." + ("" if "PITA" in avail else " PITA is not installed on this server."))
    mfe = c2.number_input("Max duplex MFE (kcal/mol)", -60.0, -5.0, float(p.max_mfe), 1.0, key=f"{k}mfe")
    seed = c2.checkbox("Enforce seed region pairing (nt 2–8)", p.seed_2_8, key=f"{k}seed")
    cons = c1.number_input("Min agreeing tools (consensus)", 1, max(1, len(tools)),
                           min(int(p.consensus_min_tools), max(1, len(tools))), key=f"{k}cons",
                           disabled=len(tools) < 2)
    out = {"target_tools": tools, "max_mfe": float(mfe), "seed_2_8": seed, "consensus_min_tools": int(cons)}
    cols = st.columns(3)
    if "RNAhybrid" in tools:
        with cols[0]:
            out["rnahybrid_distribution"] = st.selectbox("RNAhybrid p-values", list(DISTS),
                                                         index=list(DISTS).index(p.rnahybrid_distribution),
                                                         format_func=DISTS.get, key=f"{k}dist")
            if out["rnahybrid_distribution"] == "calibrate":
                out["rnahybrid_fallback"] = st.selectbox(
                    "…if a smithRNA cannot be calibrated", ["3utr_fly", "3utr_worm", "3utr_human"],
                    index=["3utr_fly", "3utr_worm", "3utr_human"].index(p.rnahybrid_fallback), key=f"{k}fb")
            out["rnahybrid_max_p"] = float(st.number_input("RNAhybrid max p-value (-p)", 0.0001, 1.0,
                                                           float(p.rnahybrid_max_p), 0.01, format="%.4f",
                                                           key=f"{k}pv"))
            out["rnahybrid_hits"] = int(st.number_input("RNAhybrid hits/target (-b)", 1, 10, int(p.rnahybrid_hits),
                                                        key=f"{k}hits"))
    if "miRanda" in tools:
        out["miranda_min_score"] = float(cols[1].number_input("miRanda min score (-sc)", 50.0, 300.0,
                                                              float(p.miranda_min_score), 5.0, key=f"{k}ms"))
    if "PITA" in tools:
        out["pita_max_ddg"] = float(cols[2].number_input("PITA max ΔΔG (kcal/mol)", -40.0, 0.0, float(p.pita_max_ddg),
                                                         1.0, key=f"{k}ddg"))
    return out


def _w_targets_input(k: str, assembly: bool = False) -> tuple:
    """Nuclear sequences for target prediction: file, NCBI accessions of mRNAs or (assembly=True, in a new job)
    an NCBI genome assembly whose genome and GFF3 the job downloads; and what they are."""
    c1, c2 = st.columns(2)
    up = c1.file_uploader("Nuclear transcriptome / 3'UTRs / genome (FASTA)", type=["fasta", "fa", "fas", "fna", "gz"],
                          key=f"{k}tgt")
    accs = c1.text_input("…or NCBI accessions of mRNAs (comma-separated)", key=f"{k}tacc",
                         placeholder="e.g. NM_000518.5, NM_001101.5")
    asm = ""
    if assembly:
        asm = c1.text_input("…or NCBI genome assembly (genome + GFF3 downloaded by the job)", key=f"{k}tasm",
                            placeholder="e.g. GCF_000001405.40",
                            help="For genomes too large to upload. The 3'/5' UTRs of every coding transcript are "
                                 "taken from the annotation (the longest per gene). The genome is kept in a cache "
                                 "and reused by later jobs.").strip()
    if asm:
        mode = "gff"
        c2.caption(f"**{asm}**: genome + GFF3 from NCBI; UTRs from the annotation.")
    else:
        mode = c2.selectbox("These sequences are", list(UTR_MODES), format_func=UTR_MODES.get, key=f"{k}tmode")
    extra = None
    if mode == "bed" and not asm:
        extra = c2.file_uploader("BED with the UTR intervals (e.g. SmithHunter test_UTR.bed)", type=["bed", "txt", "gz"],
                                 key=f"{k}tbed")
    elif mode == "gff" and not asm:
        extra = c2.file_uploader("GFF3 (three_prime_UTR / five_prime_UTR features, or exons + CDS)", type=["gff", "gff3", "gz"],
                                 key=f"{k}tgff")
    u1, u2, u3 = c2.columns(3)
    kind = u1.selectbox("UTR region", ["3utr", "5utr"], key=f"{k}tkind", disabled=mode in ("utr", "bed"))
    min_utr = u2.number_input("Min UTR length (nt)", 15, 500, 30, key=f"{k}tmin", disabled=mode == "utr")
    min_orf = u3.number_input("Min ORF length (nt)", 60, 1000, 150, key=f"{k}torf", disabled=mode != "mrna")
    return (up, [a.strip() for a in accs.split(",") if a.strip()], mode, extra, kind, int(min_utr), int(min_orf),
            asm)


# ---------------------------------------------------------------------- submit ----- #
def _submit_form():
    st.markdown("#### 1 · Mitochondrial genome")
    c1, c2 = st.columns([3, 1])
    with c1:
        gb = workspace.uploader("Annotated mitochondrial genome (GenBank recommended; FASTA also accepted)",
                                type=["gb", "gbk", "gbff", "fasta", "fa", "fas"], key=f"{K}mito", fmt="gb")
    mito_acc = c2.text_input("…or NCBI accession", key=f"{K}macc", placeholder="e.g. NC_000857.1",
                             help="The GenBank record (sequence and annotation) is downloaded by the job.")
    ann = None
    if gb is not None and not gb.getvalue().lstrip().upper().startswith(b"LOCUS"):
        ann = st.file_uploader("Annotation of that FASTA (GenBank or GFF3; recommended: classifies tRF/rRF/PCG/D-loop)",
                               type=["gb", "gbk", "gff", "gff3"], key=f"{K}ann")

    st.markdown("#### 2 · Small RNA-seq libraries (replicates)")
    src = st.radio("Libraries", ["FASTQ files", "ENA / SRA runs", "BAM alignments (already mapped to this genome)"],
                   horizontal=True, key=f"{K}libsrc", label_visibility="collapsed")
    fq, accs, bams = [], [], []
    if src == "FASTQ files":
        fq = st.file_uploader("FASTQ (.fastq / .fastq.gz), one per library", type=["fastq", "fq", "gz"],
                              accept_multiple_files=True, key=f"{K}fq") or []
    elif src.startswith("ENA"):
        accs = st.text_area("Run accessions (one per line or comma-separated; downloaded by the job)", key=f"{K}acc",
                            placeholder="SRR3662624\nSRR3662625", height=100).replace(",", " ").split()
    else:
        bams = st.file_uploader("BAM files, one per library", type=["bam"], accept_multiple_files=True,
                                key=f"{K}bam") or []
        st.caption("Reads on the reference with the ID or the length of the genome above are used; trimming, the "
                   "NUMT filter and mapping are skipped.")
    nuc, nuc_src = None, ""
    if src != "BAM alignments (already mapped to this genome)":
        st.markdown("**Nuclear genome (optional)**: removes NUMT / nuclear reads before mapping; its Bowtie2 index is "
                    "built once and cached.")
        how = st.radio("Nuclear genome", ["None", "FASTA file (up to 200 MB)", "NCBI genome assembly",
                                          "Link to a FASTA (.fa / .fa.gz)"], horizontal=True, key=f"{K}nucsrc",
                       label_visibility="collapsed")
        if how.startswith("FASTA"):
            nuc = st.file_uploader("Nuclear genome (FASTA)", type=["fasta", "fa", "fna", "gz"], key=f"{K}nuc")
        elif how.startswith("NCBI"):
            nuc_src = st.text_input("Assembly accession (downloaded by the job)", key=f"{K}nucacc",
                                    placeholder="e.g. GCF_000001405.40 (human GRCh38)",
                                    help="RefSeq (GCF_) or GenBank (GCA_). Without a version, the latest one. The "
                                         "genome is kept in a cache: later jobs with the same assembly reuse it and "
                                         "its index.").strip()
        elif how.startswith("Link"):
            nuc_src = st.text_input("Link (http, https or ftp; gzip or plain FASTA)", key=f"{K}nucurl",
                                    placeholder="e.g. https://ftp.ensembl.org/pub/…/dna/…dna.toplevel.fa.gz").strip()
        if nuc_src:
            from smithhunter.genomes import check_source
            if check_source(nuc_src):
                st.error(check_source(nuc_src))
            else:
                st.caption("Downloaded when the job starts (a human genome takes some minutes; the first index "
                           "about an hour), then cached for later jobs.")

    st.markdown("#### 3 · Nuclear sequences for target prediction (optional)")
    tgt, tacc, tmode, textra, tkind, tmin, torf, tasm = _w_targets_input(K, assembly=True)

    p = Params()
    if src != "BAM alignments (already mapped to this genome)":
        with st.expander("✂️ Trimming", expanded=False):
            trim = _w_trim(p, f"{K}n_")
    else:
        trim = {}
    with st.expander("⚙️ Alignment & SmithHunter filters", expanded=False):
        al = _w_align(p, f"{K}n_") if not src.startswith("BAM") else {}
        n_libs = len(fq) + len(accs) + len(bams)
        flt = _w_filters(p, f"{K}n_", n_libs or None)
    with st.expander("🔁 Precursors and 🎯 targets", expanded=False):
        pre = _w_precursors(p, f"{K}n_")
        tg = _w_targets(p, f"{K}n_")
    p = Params.from_dict({**p.__dict__, **trim, **al, **flt, **pre, **tg})

    e1, e2 = st.columns(2)
    label = e1.text_input("Job name", key=f"{K}label", placeholder="e.g. Ruditapes gonads")
    email = e2.text_input("E-mail for notices (optional)", key=f"{K}email")
    n_lib = len(fq) + len(accs) + len(bams)
    ready = (gb is not None or mito_acc.strip()) and n_lib > 0
    if st.button(f"▶ Submit ({n_lib} librar{'y' if n_lib == 1 else 'ies'})", type="primary", key=f"{K}go",
                 disabled=not ready):
        if p.min_len > p.max_len:
            st.error("Minimum length cannot exceed maximum length.")
            return
        if tmode in ("bed", "gff") and not tasm and (tgt is None or textra is None):
            st.error("This kind of nuclear input needs both the FASTA and the BED / GFF3 file.")
            return
        if not re.fullmatch(r"[ACGTUNRYKMSWBDHV]{0,200}", (p.adapter or "").strip().upper()):
            st.error("The 3' adapter must be a DNA sequence (A, C, G, T or IUPAC letters).")
            return
        try:
            files = {}
            if gb is not None:
                files["mito.gb" if gb.getvalue().lstrip().upper().startswith(b"LOCUS") else "mito.fasta"] = gb.getvalue()
            if ann is not None:
                files["annotation.gff3" if ann.name.lower().endswith(("gff", "gff3")) else "annotation.gb"] = ann.getvalue()
            if tgt is not None:
                files["targets_source.fasta"] = _gunzip(tgt.getvalue())
            if textra is not None:
                files["targets_source.bed" if tmode == "bed" else "targets_source.gff3"] = _gunzip(textra.getvalue())
            if nuc is not None:
                files["nuclear.fasta"] = _gunzip(nuc.getvalue())
            jid = jobs.create(files, {f.name: f for f in fq}, accs, p,                 # streamed to disk
                              label=label or (fq[0].name if fq else accs[0] if accs else bams[0].name if bams else ""),
                              email=email, bams={f.name: f for f in bams},
                              mito_accession="" if gb is not None else mito_acc, transcript_accessions=tacc,
                              targets={"mode": tmode, "utr_kind": tkind, "min_utr": tmin, "min_orf": torf},
                              nuclear_source=nuc_src, targets_assembly=tasm)
        except (ValueError, OSError, EOFError) as e:     # also a corrupt .gz
            st.error(str(e))
            return
        _remember(jid)
        st.query_params["shjob"] = jid
        st.rerun()


# ---------------------------------------------------------------------- results ---- #
@st.fragment(run_every=5)
def _status(jid: str):
    s = jobs.read_status(jid) or {}
    state = s.get("state")
    if state in ("queued", "running"):
        st.progress(float(s.get("progress") or 0.0), f"{'⏳ queued' if state == 'queued' else '⚙️ running'} · "
                                                     f"{s.get('message', '')}")
        log = jobs.job_dir(jid) / "pipeline.log"
        if log.exists():
            with st.expander("Log", expanded=False):
                st.code("\n".join(log.read_text(errors="replace").splitlines()[-25:]), language=None)
    seen = st.session_state.get(f"{K}seen_{jid}")
    if seen is not None and seen != state:
        st.session_state[f"{K}seen_{jid}"] = state
        st.rerun()                                                 # state changed: draw the results again
    st.session_state[f"{K}seen_{jid}"] = state


def _draw(d: Path, kind: str, row: dict, flank_up: int):
    """2D hairpin or seed duplex of one smithRNA, drawn on request into the job's figures."""
    from smithhunter import plotting, targets
    from smithhunter.io_utils import read_fasta_dict, sanitize_filename
    out = d / "results" / "figures"
    if kind == "hairpin":
        m_len = max(1, int(row["mature_end"]) - int(row["mature_start"]))
        return plotting.plot_precursor_hairpin_2d(str(row["precursor_seq"]), str(row["structure"]),
                                                  str(row["cluster_id"]), float(row["mfe_kcal_mol"]), flank_up,
                                                  flank_up + m_len, out,
                                                  name=f"hairpin_2d_{sanitize_filename(str(row['cluster_id']))}")
    q = read_fasta_dict(pipeline.query_fasta(d), use_short_id=True)
    t = read_fasta_dict(d / "inputs" / "targets.fasta", use_short_id=True)
    s_seq, t_seq = q.get(str(row["cluster_id"]), ""), t.get(str(row["target_id"]), "")
    if not s_seq or not t_seq:
        return None
    aln = targets.build_seed_duplex_alignment(s_seq, t_seq, int(float(row.get("position") or 1)))
    num = lambda v: None if v is None or pd.isna(v) else float(v)
    return plotting.plot_seed_duplex(aln, str(row["cluster_id"]), str(row["target_id"]), num(row.get("energy")),
                                     num(row.get("pvalue")), num(row.get("ddg")), out,
                                     name=f"duplex_{sanitize_filename(str(row['cluster_id']))}_"
                                          f"{sanitize_filename(str(row['target_id']))[:40]}")


def _bundle_fig(b, title: str, key: str):
    if b:
        _figure({"title": title, **{k: str(v) for k, v in b.to_dict().items()}}, key)


def _rerun_button(jid: str, label: str, stage: str, ov: dict, busy: bool, key: str, help_: str = "",
                  disabled: bool = False):
    if st.button(label, key=key, disabled=busy or disabled, help=help_):
        try:
            jobs.launch_stages(jid, stage, ov)
            st.rerun()
        except Exception as e:
            st.error(str(e))


def _tab_qc(jid, d, sm, p, busy, k):
    r = d / "results" / "preprocess"
    if sm.get("input_mode") == "bam":
        st.info("The libraries were given as BAM alignments: trimming and QC were skipped.")
        return
    st.info("Mature smithRNAs typically span **18–30 nt**. Raw reads (e.g. 50–151 nt) keep the 3' sequencing "
            "adapter and must be trimmed before alignment.")
    st.markdown("**Raw read length QC**")
    _table(r / "qc_raw_summary.csv", f"{k}qcraw", "Raw QC")
    if sm.get("adapter_warning"):
        st.warning("Many reads exceed 35 nt before trimming — check that the 3' adapter is the right one.")
    st.markdown("**Preprocessing summary**")
    _table(r / "preprocessing_stats.csv", f"{k}trim", "Preprocessing")
    _figs(sm, "preprocess", f"{k}f1")
    with st.expander("✂️ Trim again with other settings (runs every step again)", expanded=False):
        ov = _w_trim(p, f"{k}t_")
        ok = jobs.can_retrim(jid)
        if not ok:
            st.caption("The uploaded raw reads are removed when a job finishes (the trimmed reads are kept): "
                       "submit a new job to trim them differently. Jobs with ENA runs download them again.")
        _rerun_button(jid, "▶ Trim and run every step again", "preprocess", ov, busy, f"{k}retrim", disabled=not ok)


def _tab_discovery(jid, d, sm, p, busy, k):
    r = d / "results"
    st.markdown("**Alignment summary**")
    _table(r / "map" / "mapping_stats.csv", f"{k}map", "Mapping")
    _figs(sm, "map", f"{k}fm")
    di = sm.get("stages", {}).get("discovery", {})
    if di:
        msg = f"{di.get('n_clusters', 0)} clusters → **{di.get('n_smithrnas', 0)} presumptive smithRNAs**"
        if di.get("n_nonredundant") is not None:
            msg += f" ({di['n_nonredundant']} non-redundant after CD-HIT-EST)"
        st.success(msg + f" · {di.get('n_mismatch_sites', 0)} recurrent mismatch site(s).")
    _figs(sm, "discovery", f"{k}fd")
    only = st.toggle("Only the smithRNAs (clusters passing the filters)", True, key=f"{k}only")
    _table(r / "discovery" / ("smithrnas.csv" if only else "clusters_all.csv"), f"{k}cl",
           "Presumptive smithRNAs" if only else "All clusters")
    with st.expander("🔬 isomiR / NTA and mismatch (possible editing) tables", expanded=False):
        st.markdown("**isomiRs & 3' non-templated additions**")
        _table(r / "discovery" / "isomirs_and_nta.csv", f"{k}iso", "isomiRs / NTA")
        st.markdown("**Recurrent mismatches to the reference**")
        st.caption("Listed as possible editing only: sequencing errors, heteroplasmy and NUMT reads look the same.")
        _table(r / "discovery" / "mismatches.csv", f"{k}mis", "Mismatches")
    cols = st.columns(5)
    for c, (name, lab, mime) in zip(cols, (("smithrnas.fasta", "⬇ FASTA", "text/plain"),
                                           ("smithrnas.nr.fasta", "⬇ Non-redundant FASTA", "text/plain"),
                                           ("smithrnas.bed", "⬇ BED (IGV)", "text/plain"),
                                           ("smithrnas.gff3", "⬇ GFF3 (IGV)", "text/plain"),
                                           ("clusters_all.csv", "⬇ All clusters CSV", "text/csv"))):
        _dl(r / "discovery" / name, lab, f"{k}dl_{name}", mime, c)
    with st.expander("⚙️ Change the alignment or the SmithHunter filters", expanded=False):
        n = len(sm.get("samples", []))
        ov_f = _w_filters(p, f"{k}f_", n or None)
        st.caption("Filters only: seconds, the alignments are reused. Precursors, targets and counts follow.")
        _rerun_button(jid, "▶ Apply the filters", "discovery", ov_f, busy, f"{k}refilter")
        if sm.get("input_mode") != "bam":
            st.markdown("**Alignment**")
            ov_a = _w_align(p, f"{k}a_")
            _rerun_button(jid, "▶ Align again and filter", "map", {**ov_a, **ov_f}, busy, f"{k}realign")


def _tab_targets(jid, d, sm, p, busy, k):
    r = d / "results"
    st.subheader("🔁 3A. Precursor secondary structure (RNAfold + 2D hairpin)")
    pre_st = sm.get("stages", {}).get("precursors", {})
    if pre_st:
        st.success(f"RNAfold: {pre_st.get('n_hairpins', 0)}/{pre_st.get('n_folded', 0)} precursors fold as hairpins.")
    _figs(sm, "precursors", f"{k}fp")
    df_pre = _table(r / "precursors" / "precursor_folding.csv", f"{k}pre", "Precursor folding")
    if df_pre is not None and not df_pre.empty:
        st.markdown("**🎨 2D precursor hairpin (mature smithRNA highlighted)**")
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("Precursor", df_pre["cluster_id"].tolist(), key=f"{k}hp")
        c2.write("")
        if c2.button("🖼 Draw 2D structure", key=f"{k}hpgo", use_container_width=True):
            st.session_state[f"{k}hpfig"] = _draw(d, "hairpin", df_pre[df_pre["cluster_id"] == pick].iloc[0].to_dict(),
                                                  int(pre_st.get("params", {}).get("flank_up", p.flank_up)))
        _bundle_fig(st.session_state.get(f"{k}hpfig"), "Precursor 2D secondary structure", f"{k}hpf")
    with st.expander("⚙️ Fold again with other flanks / thresholds", expanded=False):
        ov = _w_precursors(p, f"{k}p_")
        _rerun_button(jid, "▶ Fold precursors again", "precursors", ov, busy, f"{k}refold")

    st.divider()
    st.subheader("🎯 3B. Nuclear target prediction (RNAhybrid / miRanda" +
                 (" / PITA ΔΔG" if has_tool("pita_prediction.pl") else "") + " + consensus)")
    info = d / "inputs" / "targets_info.json"
    if info.exists():
        st.caption("Nuclear sequences: " + json.loads(info.read_text()).get("message", ""))
    with st.expander("✂️ 3' UTR / 5' UTR extractor — replace the nuclear sequences", expanded=False):
        st.caption("SmithHunter searches 3' UTRs (or 5' UTRs). Full mRNAs are converted through the longest "
                   "canonical ORF (non-model organisms), or UTRs are taken from a BED of transcripts or the GFF3 "
                   "of a genome.")
        up, accs, mode, extra, kind, mnu, mno, _ = _w_targets_input(f"{k}x_")
        src = d / "inputs" / "targets_source.fasta"
        if st.button("✂️ Extract UTRs", key=f"{k}xgo", disabled=busy or (up is None and not accs and not src.exists())):
            try:
                inp = d / "inputs"
                for f in inp.glob("targets_source.*"):     # links to a cached genome: never write through them
                    if f.is_symlink() and (up is not None or accs or extra is not None):
                        f.unlink()
                if up is not None:
                    src.write_bytes(_gunzip(up.getvalue()))
                elif accs:
                    from smithhunter.io_utils import download_ncbi_fasta
                    parts = []
                    for a in accs:
                        ok, msg, path = download_ncbi_fasta(a, inp / "_ncbi")
                        if not ok:
                            raise RuntimeError(msg)
                        parts.append(Path(path).read_text())
                    src.write_text("".join(x if x.endswith("\n") else x + "\n" for x in parts))
                if extra is not None:
                    (inp / ("targets_source.bed" if mode == "bed" else "targets_source.gff3")).write_bytes(
                        _gunzip(extra.getvalue()))
                st.success(jobs.prepare_targets(d, mode, kind, mnu, mno) + ". Predict the targets again below.")
            except Exception as e:
                st.error(f"UTR extraction failed: {e}")
    has_t = (d / "inputs" / "targets.fasta").exists()
    with st.expander("⚙️ Predict targets again with other predictors / thresholds", expanded=not
                     sm.get("stages", {}).get("targets") or not has_t):
        ov = _w_targets(p, f"{k}g_")
        _rerun_button(jid, "🎯 Predict nuclear targets & analyze network topology", "targets", ov, busy, f"{k}retarget",
                      disabled=not has_t or not ov["target_tools"],
                      help_="Needs nuclear 3'UTRs (extractor above)." if not has_t else "")
    tg = sm.get("stages", {}).get("targets", {})
    if not tg or tg.get("skipped"):
        st.info("No target prediction yet: give the nuclear 3'UTRs (extractor above) and run it.")
        return
    for e in tg.get("errors", []):
        st.warning(e)
    st.success(f"**{tg.get('n_interactions', 0)} interactions**, **{tg.get('n_candidates', 0)} candidate smithRNAs** "
               f"and **{tg.get('n_convergent', 0)} convergent nuclear targets** (≥2 smithRNAs) · sites per tool: "
               + ", ".join(f"{t} {n}" for t, n in tg.get("n_sites", {}).items()))
    if "RNAhybrid" in tg.get("n_sites", {}):
        st.caption("RNAhybrid p-values: see the pvalue_model column (calibrated on your 3'UTRs with RNAcalibrate, or "
                   "the built-in distribution used for that smithRNA).")
    _figs(sm, "targets", f"{k}ft")
    df_p = _table(r / "targets" / "target_predictions.csv", f"{k}pred", "Predicted nuclear targets", head=200)
    _dl(r / "targets" / "target_predictions_all_tools.csv", "⬇ Every site of every predictor (CSV)", f"{k}predall")
    with st.expander("🕸️ Network hub centrality & convergent target tables", expanded=False):
        st.markdown("**smithRNA hub centrality (degree & betweenness)**")
        _table(r / "targets" / "network_hub_centrality.csv", f"{k}hubs", "Hub centrality")
        st.markdown("**Convergent nuclear targets (co-regulated by ≥2 smithRNAs)**")
        _table(r / "targets" / "convergent_nuclear_targets.csv", f"{k}conv", "Convergent targets")
    _dl(r / "targets" / "candidate_smithrnas.fasta", "⬇ Candidate smithRNAs (FASTA)", f"{k}cand", "text/plain")
    if df_p is not None and not df_p.empty:
        st.markdown("**🔗 Base-by-base duplex (seed region 2–8)**")
        top = df_p.head(100)
        labels = [f"{i}: {a} → {b} (MFE={e})" for i, (a, b, e) in
                  enumerate(zip(top["cluster_id"], top["target_id"], top.get("energy", [""] * len(top))))]
        c1, c2 = st.columns([3, 1])
        i = c1.selectbox("Interaction", range(len(labels)), format_func=lambda j: labels[j], key=f"{k}dx")
        c2.write("")
        if c2.button("🧬 Draw seed duplex", key=f"{k}dxgo", use_container_width=True):
            st.session_state[f"{k}dxfig"] = _draw(d, "duplex", top.iloc[i].to_dict(), 0)
            if st.session_state[f"{k}dxfig"] is None:
                st.warning("Sequence not found in the job's FASTA files.")
        _bundle_fig(st.session_state.get(f"{k}dxfig"), "Base-by-base smithRNA–target duplex", f"{k}dxf")


def _tab_quant(jid, d, sm, p, busy, k):
    samples = sm.get("samples", [])
    q = sm.get("stages", {}).get("quant", {})
    qp = Params.from_dict({**p.__dict__, **q.get("params", {})})
    c1, c2, c3 = st.columns(3)
    scope = c1.radio("Quantification scope", ["candidates", "all"], index=["candidates", "all"].index(qp.quant_scope)
                     if qp.quant_scope in ("candidates", "all") else 1, key=f"{k}scope",
                     format_func={"candidates": "Candidate smithRNAs with targets (Module B)",
                                  "all": "All presumptive smithRNAs (Module A)"}.get)
    basis = c2.radio("RPM normalization denominator", ["mito", "library"], index=["mito", "library"].index(qp.rpm_basis),
                     key=f"{k}basis", format_func={"mito": "mtDNA-mapped reads",
                                                   "library": "Total library reads (after trimming)"}.get)
    eng = c3.radio("Differential expression engine", ["pydeseq2", "welch"], index=["pydeseq2", "welch"].index(
        qp.de_engine), key=f"{k}eng", format_func={"pydeseq2": "PyDESeq2 (negative binomial — recommended)",
                                                   "welch": "Welch's t-test on log2(RPM+1)"}.get)
    g1d = [s for s in qp.group1 if s in samples] or samples[:1]
    g2d = [s for s in qp.group2 if s in samples] or (samples[1:] if len(samples) > 1 else samples[:1])
    c4, c5 = st.columns(2)
    g1 = c4.multiselect("Group 1 (e.g. control)", samples, g1d, key=f"{k}g1")
    g2 = c5.multiselect("Group 2 (e.g. treatment)", samples, g2d, key=f"{k}g2")
    c6, c7 = st.columns(2)
    fc = c6.number_input("|log2FC| threshold (MA / volcano)", 0.25, 5.0, float(qp.fc_cut), 0.25, key=f"{k}fc")
    edges = c7.slider("Max edges in the interactive network", 10, 300, int(qp.max_net_edges), 10, key=f"{k}edges")
    if eng == "pydeseq2" and (len(set(g1) - set(g2)) < 2 or len(set(g2) - set(g1)) < 2):
        st.caption("PyDESeq2 needs ≥ 2 different libraries per group; otherwise Welch / fold change is used.")
    if st.button("📊 Run quantification & generate figures", type="primary", key=f"{k}qgo", disabled=busy):
        ov = {"quant_scope": scope, "rpm_basis": basis, "de_engine": eng, "group1": g1, "group2": g2,
              "fc_cut": float(fc), "max_net_edges": int(edges)}
        cfg = jobs.job_config(jid)
        cfg["params"] = {**cfg.get("params", {}), **ov}
        (d / "job.json").write_text(json.dumps(cfg, indent=1))
        if _inline(jid, "Quantifying", lambda dd: pipeline.stage_quant(dd, Params.from_dict(cfg["params"]),
                                                                        lambda m: None) or True):
            st.rerun()
    if not q:
        return
    st.info(q.get("status", ""))
    r = d / "results" / "quant"
    _table(r / "differential_abundance.csv", f"{k}diff", "Differential abundance")
    cc = st.columns(2)
    _dl(r / "rpm_per_smithrna.csv", "⬇ RPM matrix (CSV)", f"{k}rpm", col=cc[0])
    _dl(r / "counts_per_smithrna.csv", "⬇ Raw counts (CSV)", f"{k}cnt", col=cc[1])
    _figs(sm, "quant", f"{k}fq4", only=("mavolcano",))
    a, b = st.columns(2)
    with a:
        _figs(sm, "quant", f"{k}fq4h", only=("heatmap",))
    with b:
        _figs(sm, "quant", f"{k}fq4c", only=("circular",))
    _figs(sm, "quant", f"{k}fq4r", only=("correlation",))
    net = r / "network.html"
    if net.exists():
        st.subheader("🕸️ Interactive smithRNA → nuclear target network")
        components.html(net.read_text(encoding="utf-8"), height=580, scrolling=True)
        _dl(net, "⬇ Interactive network (HTML)", f"{k}net", "text/html")


def _id_inputs(k: str) -> tuple[list, dict | None]:
    c1, c2 = st.columns(2)
    custom = c1.text_area("Optional: override with custom gene symbols / model orthologs (one per line or "
                          "comma-separated)", height=90, key=f"{k}custom")
    mp = c2.file_uploader("Optional: ID map (2 columns: your transcript ID, gene symbol of a model organism) — applied "
                          "to the targets and to the background", type=["csv", "tsv", "txt"], key=f"{k}idmap")
    ids = [t.strip() for t in custom.replace(",", "\n").splitlines() if t.strip()]
    id_map = None
    if mp is not None:
        txt = _gunzip(mp.getvalue()).decode("utf-8", "replace")
        id_map = {}
        for line in txt.splitlines():
            parts = [x.strip() for x in line.replace(",", "\t").split("\t") if x.strip()]
            if len(parts) >= 2:
                id_map[parts[0]] = parts[1]
                id_map[parts[0].split(".")[0]] = parts[1]
        c2.caption(f"{len({v for v in id_map.values()})} gene symbols for {len(id_map) // 2} IDs.")
    return ids, id_map


def _tab_functional(jid, d, sm, busy, k):
    tg = sm.get("stages", {}).get("targets", {})
    if not tg or tg.get("skipped") or not tg.get("n_interactions"):
        st.warning("Needs predicted nuclear targets (tab 3).")
        return
    from smithhunter.quantification import clean_target_ids_for_go
    ids, id_map = _id_inputs(k)
    query, universe = pipeline.target_names(d, id_map)
    clean = clean_target_ids_for_go(query)
    st.markdown(f"**{len(clean)} unique target IDs** from the predicted nuclear targets (universe: "
                f"{len(clean_target_ids_for_go(universe))} sequences searched):")
    if clean:
        st.code(", ".join(clean[:30]) + (" …" if len(clean) > 30 else ""), language=None)

    st.subheader("🔬 5A. GO / KEGG / Reactome enrichment (g:Profiler)")
    c1, c2, c3 = st.columns([2, 2, 1])
    org = c1.text_input("g:Profiler organism code", "hsapiens", key=f"{k}org",
                        help="e.g. hsapiens, mmusculus, dmelanogaster, celegans, drerio")
    srcs = c2.multiselect("Annotation sources", ["GO:BP", "GO:MF", "GO:CC", "KEGG", "REAC"],
                          ["GO:BP", "GO:MF", "GO:CC", "KEGG"], key=f"{k}srcs")
    top = c3.number_input("Top terms in dotplot", 5, 40, 20, key=f"{k}top")
    uni = st.checkbox("Background = the nuclear sequences searched (instead of the whole genome)", True,
                      key=f"{k}uni", help="The statistically correct universe when targets were searched in a "
                                          "subset of genes; needs IDs that g:Profiler recognises.")
    if st.button("🔬 Run GO / KEGG enrichment", type="primary", key=f"{k}gogo", disabled=busy):
        msg = _inline(jid, "Querying g:Profiler", pipeline.stage_go, org.strip(), srcs, int(top), ids, id_map, uni)
        if msg:
            st.session_state[f"{k}gomsg"] = msg
            st.rerun()
    if st.session_state.get(f"{k}gomsg"):
        st.info(st.session_state[f"{k}gomsg"])
    go = sm.get("stages", {}).get("go")
    if go:
        if go.get("message") not in (None, "OK"):
            st.warning(go["message"])
        _figs(sm, "go", f"{k}fgo")
        _table(d / "results" / "go" / "go_enrichment.csv", f"{k}gotab", "GO enrichment")

    st.divider()
    st.subheader("⚡ 5B. Retrograde mito–nuclear signaling enrichment (OXPHOS / MitoCarta)")
    from smithhunter.advanced import CORE_MITOCARTA_GENES
    st.caption("One-sided Fisher's exact test: are the predicted targets enriched in nuclear-encoded mitochondrial "
               f"genes? Built-in panel of {len(CORE_MITOCARTA_GENES)} conserved OXPHOS / mito-ribosome / dynamics "
               "genes, or your own MitoCarta list. The background is the set of sequences searched (better than an "
               "assumed genome size), when their IDs are gene symbols.")
    c1, c2 = st.columns(2)
    panel_up = c1.file_uploader("Optional: MitoCarta gene list (.txt / .csv, 1 gene per line)",
                                type=["txt", "csv", "tsv"], key=f"{k}panel")
    bg = c2.number_input("Assumed nuclear background size (when the searched IDs are not gene symbols)", 1000, 100000,
                         20000, 1000, key=f"{k}bg")
    runi = c2.checkbox("Background = the nuclear sequences searched", True, key=f"{k}runi")
    if st.button("⚡ Run retrograde signaling enrichment test", type="primary", key=f"{k}rgo", disabled=busy):
        panel = None
        if panel_up is not None:
            txt = _gunzip(panel_up.getvalue()).decode("utf-8", "replace")
            panel = {t.strip().split(",")[0].split("\t")[0].upper() for t in txt.splitlines() if t.strip()}
        if _inline(jid, "Testing", pipeline.stage_retro, panel, int(bg), ids, id_map, runi) is not None:
            st.rerun()
    rt = sm.get("stages", {}).get("retro")
    if rt:
        rs = rt["stats"]
        m = st.columns(4)
        m[0].metric("Retrograde hits", f"{rs['n_retrograde_hits']} / {rs['n_predicted_targets']}")
        m[1].metric("Observed vs expected", f"{rs['observed_pct']}% vs {rs['expected_pct']}%")
        m[2].metric("Odds ratio", f"{rs['odds_ratio']:.2f}")
        m[3].metric("Fisher p-value", f"{rs['fisher_pvalue']:.4g}")
        st.caption(f"Background: {rs['background_size']} genes "
                   f"({'the sequences searched' if rt['params'].get('universe') else 'assumed size'}).")
        if rs.get("matched_genes"):
            st.markdown(f"**Matched mitochondrial-targeted nuclear genes:** `{', '.join(rs['matched_genes'])}`")
        _figs(sm, "retro", f"{k}frt")
        _dl(d / "results" / "retro" / "retrograde_enrichment_summary.csv", "⬇ Retrograde enrichment (CSV)", f"{k}rtd")


def _tab_comparative(jid, d, sm, busy, k):
    st.subheader("📉 6A. Nuclear RNA-seq integration (inverse correlation)")
    st.caption("A differential expression table of nuclear mRNAs from the same conditions highlights anti-correlated "
               "pairs (smithRNA ↑ → target mRNA ↓). Needs targets (tab 3) and a two-group comparison (tab 4).")
    up = st.file_uploader("Nuclear RNA-seq DE table (CSV / TSV)", type=["csv", "tsv", "txt"], key=f"{k}rna")
    if up is not None:
        sep = "\t" if up.name.lower().endswith((".tsv", ".txt")) else ","
        try:
            tab = pd.read_csv(up, sep=sep)
        except Exception as e:
            st.error(f"Could not read the table: {e}")
            tab = None
        if tab is not None:
            cols = tab.columns.tolist()
            c1, c2, c3, c4 = st.columns(4)
            gcol = c1.selectbox("Target / gene ID column", cols, key=f"{k}gcol")
            lfc_i = next((i for i, c in enumerate(cols) if "fc" in c.lower()), min(1, len(cols) - 1))
            lcol = c2.selectbox("mRNA log2FC column", cols, index=lfc_i, key=f"{k}lcol")
            pcol = c3.selectbox("padj / FDR column (optional)", ["<none>"] + cols, key=f"{k}pcol")
            th = c4.number_input("Quadrant |log2FC| cutoff", 0.1, 4.0, 0.5, 0.1, key=f"{k}th")
            if st.button("🔀 Integrate smithRNAs × nuclear RNA-seq", type="primary", key=f"{k}rnago", disabled=busy):
                stt = _inline(jid, "Integrating", pipeline.stage_rnaseq, tab, gcol, lcol,
                              None if pcol == "<none>" else pcol, float(th))
                if stt is not None:
                    st.rerun()
    rq = sm.get("stages", {}).get("rnaseq")
    if rq:
        s = rq["stats"]
        st.success(f"Integrated **{s['n_pairs']} pairs**: **{s['n_anticorrelated']}** anti-correlated "
                   f"(Pearson r = {s['pearson_r']}, Spearman ρ = {s['spearman_rho']}).")
        _figs(sm, "rnaseq", f"{k}frq")
        _table(d / "results" / "rnaseq" / "rnaseq_inverse_correlation.csv", f"{k}rqt", "Anti-correlated pairs")

    st.divider()
    st.subheader("🌍 6B. miRBase seed similarity & cross-species conservation")
    has_c = (d / "results" / "targets" / "candidate_smithrnas.fasta").exists()
    srcs = ["candidates", "all"] if has_c else ["all"]
    fmt = {"candidates": "Candidate smithRNAs (with targets)", "all": "All presumptive smithRNAs"}.get
    a, b = st.columns(2)
    with a:
        st.markdown("**1. miRBase / MirGeneDB seed similarity**")
        db = st.radio("Mature miRNA database", ["miRBase (current release, downloaded by the server)",
                                                "Upload a FASTA (e.g. MirGeneDB)"], key=f"{k}mdb")
        mup = st.file_uploader("Mature miRNA FASTA", type=["fa", "fasta", "gz"], key=f"{k}mup") \
            if db.startswith("Upload") else None
        mm = st.selectbox("Max mismatches in seed (nt 2–8)", [0, 1, 2], index=1, key=f"{k}mm")
        msrc = st.radio("smithRNAs", srcs, format_func=fmt, key=f"{k}msrc")
        if st.button("🔎 Search miRBase seed similarity", key=f"{k}mgo", disabled=busy or (db.startswith("Upload") and
                                                                                         mup is None)):
            try:
                if mup is not None:
                    fa = d / "inputs" / "comparative" / "mature_mirnas.fa"
                    fa.parent.mkdir(parents=True, exist_ok=True)
                    fa.write_bytes(_gunzip(mup.getvalue()))
                else:
                    with st.spinner("Downloading miRBase mature.fa (once for the server)…"):
                        fa = pipeline.mirbase_mature()
                n = _inline(jid, "Scanning seed regions (nt 2–8) and full sequences", pipeline.stage_mirbase, fa,
                            int(mm), msrc)
                if n is not None:
                    st.rerun()
            except Exception as e:
                st.error(f"miRBase: {e}")
        mb = sm.get("stages", {}).get("mirbase")
        if mb:
            st.success(f"{mb['n_hits']} seed / sequence similarity hits ({mb['params']['database']}).")
            _table(d / "results" / "mirbase" / "mirbase_seed_similarity.csv", f"{k}mbt", "miRBase hits", head=100)
    with b:
        st.markdown("**2. Cross-species sequence, gene synteny & precursor folding conservation**")
        sp_dir = d / "inputs" / "comparative" / "species"
        ups = st.file_uploader("Mitochondrial genomes of other species (FASTA, + optional .gb/.gff3 with the same "
                               "name; or GenBank alone)", type=["fa", "fasta", "gb", "gbk", "gff3", "gz"],
                               accept_multiple_files=True, key=f"{k}sp")
        accs = st.text_input("…or NCBI accessions (comma-separated; GenBank downloaded)", key=f"{k}spacc",
                             placeholder="e.g. NC_012920.1, NC_005089.1")
        have = sorted(p.stem for p in sp_dir.glob("*.fasta")) if sp_dir.exists() else []
        if have:
            st.caption("Already in this job: " + ", ".join(have))
        cmm = st.number_input("Max mismatches for sequence conservation", 0, 8, 3, key=f"{k}cmm")
        fold = st.checkbox("Also fold the conserved orthologous precursors (RNAfold)", has_tool("RNAfold"), key=f"{k}fold")
        csrc = st.radio("smithRNAs", srcs, format_func=fmt, key=f"{k}csrc")
        if st.button("🧬 Evaluate cross-species conservation & synteny", key=f"{k}cgo",
                     disabled=busy or not (ups or accs.strip() or have)):
            try:
                species = _save_species(sp_dir, ups or [], [a.strip() for a in accs.split(",") if a.strip()])
                n = _inline(jid, "Evaluating conservation, synteny and ortholog folding", pipeline.stage_cross,
                            species, int(cmm), fold, csrc)
                if n is not None:
                    st.rerun()
            except Exception as e:
                st.error(f"Cross-species: {e}")
        cr = sm.get("stages", {}).get("cross")
        if cr:
            st.success(f"Conservation evaluated across {len(cr['params']['species'])} species.")
            _figs(sm, "cross", f"{k}fcr")
            _table(d / "results" / "cross" / "cross_species_conservation.csv", f"{k}crt", "Conservation & synteny",
                   head=100)


def _save_species(sp_dir: Path, ups: list, accs: list) -> list:
    """Stores the comparative genomes as <name>.fasta (+ <name>.gb / .gff3) and returns [(fasta, annotation)]."""
    from Bio import SeqIO
    from smithhunter.io_utils import download_ncbi_genbank
    sp_dir.mkdir(parents=True, exist_ok=True)
    for f in ups:
        data = _gunzip(f.getvalue())
        name = Path(f.name[:-3] if f.name.endswith(".gz") else f.name)
        stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in name.stem)
        ext = name.suffix.lower()
        if ext in (".gb", ".gbk"):
            (sp_dir / f"{stem}.gb").write_bytes(data)
        elif ext == ".gff3":
            (sp_dir / f"{stem}.gff3").write_bytes(data)
        else:
            (sp_dir / f"{stem}.fasta").write_bytes(data)
    for a in accs:
        ok, msg, path = download_ncbi_genbank(a, sp_dir / "_ncbi")
        if not ok:
            raise RuntimeError(msg)
        stem = "".join(c if c.isalnum() or c in "._-" else "_" for c in a)
        Path(path).replace(sp_dir / f"{stem}.gb")
    for gb in sp_dir.glob("*.gb"):                      # GenBank alone: write its FASTA
        fa = gb.with_suffix(".fasta")
        if not fa.exists():
            rec = next(SeqIO.parse(str(gb), "genbank"))
            fa.write_text(f">{rec.id}\n{str(rec.seq).upper()}\n")
    out = []
    for fa in sorted(sp_dir.glob("*.fasta")):
        ann = next((fa.with_suffix(e) for e in (".gb", ".gff3") if fa.with_suffix(e).exists()), None)
        out.append((fa, ann))
    return out


def _tab_primers(jid, d, sm, busy, k):
    st.subheader("🧪 7A. Stem-loop RT-qPCR primers & Northern / ISH probes")
    st.caption("Chen et al. (2005) stem-loop RT primers, Tm-tuned specific forward primers (~60 °C), the universal "
               "reverse primer and full-length reverse-complement Northern blot / ISH probes for bench validation.")
    has_c = (d / "results" / "targets" / "candidate_smithrnas.fasta").exists()
    pr = sm.get("stages", {}).get("primers", {})
    srcs = ["candidates", "all"] if has_c else ["all"]
    src = st.radio("smithRNA FASTA source", srcs, horizontal=True, key=f"{k}psrc",
                   format_func={"candidates": "Candidate smithRNAs with nuclear targets (Module B)",
                                "all": "All presumptive smithRNAs (Module A)"}.get)
    tm = st.slider("Target forward primer Tm (°C)", 55.0, 65.0, float(pr.get("params", {}).get("target_tm", 60.0)), 0.5,
                   key=f"{k}tm")
    if st.button("🧪 Design stem-loop RT-qPCR primers & probes", type="primary", key=f"{k}prgo", disabled=busy):
        if _inline(jid, "Designing", pipeline.stage_primers, src, float(tm)) is not None:
            st.rerun()
    if pr:
        st.success(f"{pr.get('n_sets', 0)} stem-loop RT-qPCR & Northern/ISH oligo sets "
                   f"({'candidates' if pr.get('params', {}).get('source') == 'candidates' else 'all smithRNAs'}, "
                   f"Tm {pr.get('params', {}).get('target_tm', 60)} °C).")
        _table(d / "results" / "primers" / "stem_loop_rt_qpcr_primers.csv", f"{k}prt", "Primers & probes")

    st.divider()
    st.subheader("📄 7B. Reproducibility report (HTML + Markdown)")
    st.caption("Every metric, the parameters of each step, a draft Materials and Methods, the software found and the "
               "list of outputs. Written at the end of each job run; regenerate it after the analyses of tabs 4–7.")
    if st.button("📝 Generate the report again", key=f"{k}repgo", disabled=busy):
        if _inline(jid, "Writing the report", lambda dd: pipeline.stage_report(dd) or True):
            st.rerun()
    rep = d / "results" / "report"
    c1, c2 = st.columns(2)
    _dl(rep / "SmithHunter_Report.html", "⬇ Report (HTML)", f"{k}rh", "text/html", c1)
    _dl(rep / "SmithHunter_Report.md", "⬇ Report (Markdown)", f"{k}rm", "text/markdown", c2)
    if (rep / "SmithHunter_Report.html").exists():
        with st.expander("👁 Preview the HTML report", expanded=False):
            components.html((rep / "SmithHunter_Report.html").read_text(encoding="utf-8"), height=620, scrolling=True)


def _results(jid: str):
    d = jobs.job_dir(jid)
    s = jobs.read_status(jid)
    if not s:
        st.error(f"Job {jid} not found.")
        return
    st.markdown(f"### {s.get('label') or jid}")
    st.caption(f"Job `{jid}` · submitted {time.strftime('%Y-%m-%d %H:%M', time.localtime(s.get('created', 0)))}")
    busy = jobs.busy(jid)                 # a job whose worker died is marked failed here
    s = jobs.read_status(jid) or s
    _status(jid)
    if s.get("state") == "failed":
        st.error(f"The last run failed: {s.get('message', '')}")
        log = d / "pipeline.log"
        if log.exists():
            with st.expander("Log", expanded=True):
                st.code("\n".join(log.read_text(errors="replace").splitlines()[-40:]), language=None)
    sm = pipeline.load_summary(d)
    if not sm.get("stages"):
        if sm.get("n_clusters") is not None:                      # made before the seven-step version
            st.info("This job was made by an earlier version of SmithHunter: its results are in the .zip; submit "
                    "it again to use the seven steps.")
            _dl(d / "results.zip", "📦 All results (.zip)", f"{K}oldzip_{jid}", "application/zip")
        return
    p = Params.from_dict(jobs.job_config(jid).get("params", {}))
    m = st.columns(6)
    m[0].metric("Libraries", len(sm.get("samples", [])))
    m[1].metric("Clusters", sm.get("n_clusters", "–"))
    m[2].metric("smithRNAs", sm.get("n_smithrnas", "–"))
    m[3].metric("Hairpin-like precursors", sm.get("n_hairpins", "–"))
    m[4].metric("Target interactions", sm.get("n_interactions") if sm.get("n_interactions") is not None else "–")
    m[5].metric("Convergent targets", sm.get("n_convergent") if sm.get("n_convergent") is not None else "–")
    for w in sm.get("warnings", []):
        st.warning(w)
    if (s or {}).get("inputs_removed"):
        st.info(f"This job failed more than {jobs.FAILED_KEEP_DAYS:g} days ago: its raw reads, BAM files and nuclear "
                "genome were removed to free disk space. Jobs with ENA runs download them again; otherwise "
                "submit a new job.")
    if busy:
        st.info("The job is running: the results below are from the previous run and the actions are disabled "
                "until it finishes.")
    if (d / "results.zip").exists():
        st.download_button("📦 All results (.zip: tables, FASTA, BED/GFF3, 600 DPI PNG + SVG + PDF figures, report)",
                           _file(d / "results.zip"), f"smithhunter_{jid}.zip", "application/zip",
                           key=f"{K}zip_{jid}", on_click="ignore")
    k = f"{K}{jid[-6:]}_"
    tabs = st.tabs(["1. Preprocessing & QC", "2. Discovery (Module A)", "3. Precursors & Targets (Module B)",
                    "4. Quantification & Maps", "5. Functional & Retrograde", "6. Comparative & RNA-seq",
                    "7. Primers & Report"])
    with tabs[0]:
        _tab_qc(jid, d, sm, p, busy, k + "1")
    with tabs[1]:
        _tab_discovery(jid, d, sm, p, busy, k + "2")
    with tabs[2]:
        _tab_targets(jid, d, sm, p, busy, k + "3")
    with tabs[3]:
        _tab_quant(jid, d, sm, p, busy, k + "4")
    with tabs[4]:
        _tab_functional(jid, d, sm, busy, k + "5")
    with tabs[5]:
        _tab_comparative(jid, d, sm, busy, k + "6")
    with tabs[6]:
        _tab_primers(jid, d, sm, busy, k + "7")
    log = d / "pipeline.log"
    if log.exists():
        with st.expander("📋 Execution log", expanded=False):
            st.code("\n".join(log.read_text(errors="replace").splitlines()[-200:]), language=None)
    st.caption("SmithHunter workflow: Marturano et al. (2024) BMC Bioinformatics · Bowtie2: Langmead & Salzberg (2012) "
               "· Cutadapt: Martin (2011) · RNAhybrid: Rehmsmeier et al. (2004) · miRanda: Enright et al. (2003) · "
               "RNAfold: Lorenz et al. (2011) · PyDESeq2: Muzellec et al. (2023) · g:Profiler: Kolberg et al. (2023) "
               "· stem-loop RT-qPCR: Chen et al. (2005).")


def main():
    st.title("🧬 SmithHunter — mitochondrial small RNAs")
    st.caption("smithRNA (small mitochondrial highly-transcribed RNA) discovery, isoform / mismatch profiling, tRF "
               "subtyping, 2D hairpin folding, multi-tool target prediction, differential expression, retrograde "
               "signaling, evolutionary conservation and primer design — every figure at 600 DPI PNG, SVG and PDF. "
               "The long steps run on the server: you can close the page.")
    with st.expander("🛠 Installed tools & packages", expanded=False):
        for t in detect_tools():
            st.markdown(f"{'✅' if t.path else ('❌' if t.required else '⚪')} **{t.name}**"
                        f"{' *(required)*' if t.required else ''} — {t.purpose}")
        from smithhunter.quantification import PYDESEQ2_AVAILABLE
        st.markdown(f"{'✅' if PYDESEQ2_AVAILABLE else '⚪'} **PyDESeq2** — negative binomial differential expression")
    miss = [t.name for t in detect_tools() if t.required and not t.path]
    if miss:
        st.error(f"Not installed on this server: {', '.join(miss)}.")
    jid = st.query_params.get("shjob")
    if jid:
        _remember(jid)
    mine = [j for j in _my_jobs() if jobs.read_status(j)]
    names = ["➕ New analysis", f"📂 Results ({len(mine)})"]
    if jid:                                                     # opened from a link / My Jobs: results first
        t_res, t_new = st.tabs(names[::-1])
    else:
        t_new, t_res = st.tabs(names)
    with t_new:
        _submit_form()
    with t_res:
        c1, c2 = st.columns([3, 1])
        manual = c1.text_input("Open a job by ID", key=f"{K}manual").strip()
        c2.write("")
        if c2.button("Open", key=f"{K}open", use_container_width=True) and manual:
            if jobs.read_status(manual):
                _remember(manual)
                st.query_params["shjob"] = manual
                st.rerun()
            else:
                st.error("No SmithHunter job with this ID.")
        if not mine:
            st.info("Jobs submitted in this session appear here.")
            return
        sel = st.selectbox("Job", mine[::-1], index=mine[::-1].index(jid) if jid in mine else 0, key=f"{K}sel",
                           format_func=lambda j: f"{(jobs.read_status(j) or {}).get('label', '')} · "
                                                 f"{(jobs.read_status(j) or {}).get('state', '')} · {j}")
        _results(sel)
