"""SmithHunter on one job folder, as stages that can be run again with other parameters (the seven tabs
of SmithHunterPy):

  preprocess   read length QC and 3' adapter trimming
  map          nuclear (NUMT) filter, mapping on the circular mtDNA, collapsed alignments
  discovery    clusters + SmithHunter filters, annotation, tRF/rRF classes, isomiRs, mismatches
  precursors   RNAfold of the precursors
  targets      RNAhybrid / miRanda (/ PITA) on nuclear 3'UTRs, consensus, candidates, network topology
  quant        counts, RPM, differential expression, maps, interactive network
  go, retro    functional enrichment (g:Profiler) and retrograde (mitochondrial genes) test
  rnaseq, mirbase, cross   nuclear RNA-seq integration, miRBase seed similarity, other species
  primers      stem-loop RT-qPCR primers and probes
  report       reproducibility report

Job folder:
  inputs/reads/*.fastq[.gz] or inputs/bams/*.bam      libraries (one per replicate / sample)
  inputs/mito.gb | mito.fasta (+ annotation.gb|.gff3)  mitochondrial genome
  inputs/targets.fasta                                  nuclear 3'UTRs (optional)
  inputs/nuclear.fasta                                  nuclear genome for the NUMT filter (optional)
  results/<stage>/..., results/figures/, summary.json (state of every stage, read by the page)
"""
from __future__ import annotations

import contextlib
import fcntl
import gzip
import hashlib
import io
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable

import pandas as pd

from . import advanced, alignment, annotation, clustering, downstream, plotting, preprocessing, quantification, targets
from .alignment import MappedRead
from .config import has_tool
from .io_utils import fasta_id_from_header, read_fasta, read_fasta_dict, sample_id_from_path, write_fasta

DATA_DIR = Path(os.environ.get("SMITH_DATA_DIR", Path(__file__).resolve().parent.parent / "data" / "smithhunter"))
INDEX_DIR = DATA_DIR / "indexes"
REF_DIR = DATA_DIR / "refs"
ADAPTERS = preprocessing.COMMON_SRNA_ADAPTERS

# what a stage makes out of date when it runs again (those results are removed)
DOWNSTREAM = {
    "preprocess": ["map", "discovery", "precursors", "targets", "quant", "go", "retro", "rnaseq", "mirbase",
                   "cross", "primers"],
    "map": ["discovery", "precursors", "targets", "quant", "go", "retro", "rnaseq", "mirbase", "cross", "primers"],
    "discovery": ["precursors", "targets", "quant", "go", "retro", "rnaseq", "mirbase", "cross", "primers"],
    "targets": ["quant", "go", "retro", "rnaseq"],
    "quant": ["rnaseq"],
}
# what runs again, in order, when the parameters of a stage change
CASCADE = {
    "preprocess": ["preprocess", "map", "discovery", "precursors", "targets", "quant", "primers", "report"],
    "map": ["map", "discovery", "precursors", "targets", "quant", "primers", "report"],
    "discovery": ["discovery", "precursors", "targets", "quant", "primers", "report"],
    "precursors": ["precursors", "report"],
    "targets": ["targets", "quant", "primers", "report"],
}
FIRST_RUN = ["preprocess", "map", "discovery", "precursors", "targets", "quant", "primers", "report"]


@dataclass
class Params:
    # trimming (tab 1)
    adapter: str = "TGGAATTCTCGGGTGCCAAGG"
    min_len: int = 18
    max_len: int = 30
    min_qual: int = 20
    trim_tool: str = "auto"                 # auto | cutadapt | fastp | python
    discard_untrimmed: bool = False
    # mapping and SmithHunter filters (tab 2)
    align_mode: str = "end-to-end"          # end-to-end | local
    mismatches: int = 1                     # seed mismatches (bowtie2 -N)
    max_mismatches: int = -1                # mismatches allowed in the whole read (XM/NM tag); -1 = no limit
    seed_len: int = 16
    min_total_reads: int = 20
    min_reads_per_rep: int = 5
    min_replicates: int = 2
    min_5p_conservation: float = 0.70
    min_3p_conservation: float = 0.40
    boundary_tol: int = 2
    smith_min_len: int = 18
    smith_max_len: int = 30
    min_edit_freq: float = 0.05
    cdhit: bool = False                     # collapse near-identical smithRNAs (CD-HIT-EST 90%) before targets
    # precursors (tab 3A)
    flank_up: int = 50
    flank_down: int = 50
    hairpin_max_mfe: float = -15.0
    hairpin_min_paired: float = 0.50
    # targets (tab 3B)
    target_tools: list = field(default_factory=lambda: ["RNAhybrid", "miRanda"])
    max_mfe: float = -20.0                  # duplex energy cut for every predictor
    seed_2_8: bool = True
    rnahybrid_distribution: str = "calibrate"   # calibrate | 3utr_human | 3utr_fly | 3utr_worm
    rnahybrid_fallback: str = "3utr_fly"
    rnahybrid_max_p: float = 0.05
    rnahybrid_hits: int = 1
    miranda_min_score: float = 140.0
    pita_max_ddg: float = -10.0
    consensus_min_tools: int = 2
    # quantification (tab 4)
    quant_scope: str = "all"                # all | candidates (smithRNAs with targets)
    rpm_basis: str = "mito"                 # mito (reads mapped to mtDNA) | library (reads after trimming)
    de_engine: str = "pydeseq2"             # pydeseq2 | welch
    group1: list = field(default_factory=list)
    group2: list = field(default_factory=list)
    fc_cut: float = 1.0
    max_net_edges: int = 80
    threads: int = 4

    @classmethod
    def from_dict(cls, d: dict) -> "Params":
        names = {f.name for f in fields(cls)}
        d = dict(d or {})
        # names used by the first MitoSuite version
        if "rnahybrid_max_mfe" in d:
            d.setdefault("max_mfe", d["rnahybrid_max_mfe"])
        if "flank" in d:
            d.setdefault("flank_up", d["flank"])
            d.setdefault("flank_down", d["flank"])
        return cls(**{k: v for k, v in d.items() if k in names})

    def filters(self) -> clustering.FilterParams:
        return clustering.FilterParams(
            min_total_reads=self.min_total_reads, min_reads_per_rep=self.min_reads_per_rep,
            min_replicates=self.min_replicates, min_5p_conservation=self.min_5p_conservation,
            min_3p_conservation=self.min_3p_conservation, boundary_tol=self.boundary_tol,
            min_len=self.smith_min_len, max_len=self.smith_max_len)


# ------------------------------------------------------------------ job state ---- #
@contextlib.contextmanager
def _locked(d: Path):
    with open(Path(d) / ".summary.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def load_summary(d: Path) -> dict:
    p = Path(d) / "summary.json"
    for _ in range(3):
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except json.JSONDecodeError:
            time.sleep(0.1)
    return {}


def update_summary(d: Path, fn: Callable[[dict], None]) -> dict:
    d = Path(d)
    with _locked(d):
        s = load_summary(d)
        s.setdefault("figures", [])
        s.setdefault("stages", {})
        s.setdefault("warnings", [])
        fn(s)
        tmp = d / f"summary.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(s, indent=1, default=str))
        tmp.replace(d / "summary.json")
    return s


def _finish(d: Path, stage: str, figs: list, params: dict | None = None, **metrics) -> None:
    """Records a finished stage; its figures replace the old ones."""
    def fn(s):
        s["figures"] = [f for f in s["figures"] if f.get("stage") != stage] + figs
        s["stages"][stage] = {"done": time.time(), "params": params or {}, **metrics}
    update_summary(d, fn)


def invalidate(d: Path, stage: str) -> None:
    """Removes the results of every stage that depends on `stage` (they would be out of date)."""
    gone = set(DOWNSTREAM.get(stage, []))
    for st in gone:
        p = Path(d) / "results" / st
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    def fn(s):
        s["figures"] = [f for f in s["figures"] if f.get("stage") not in gone]
        for st in gone:
            s["stages"].pop(st, None)
    if gone:
        update_summary(d, fn)


def _fig(stage: str, bundle, key: str, title: str) -> list:
    if bundle is None:
        return []
    return [{"stage": stage, "key": key, "title": title, **{k: str(v) for k, v in bundle.to_dict().items()}}]


def _res(d: Path, stage: str) -> Path:
    p = Path(d) / "results" / stage
    p.mkdir(parents=True, exist_ok=True)
    return p


def _figdir(d: Path) -> Path:
    p = Path(d) / "results" / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# ------------------------------------------------------------------ inputs ------- #
def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def nuclear_index(fasta: Path, threads: int, log: Callable) -> Path:
    """Bowtie2 index of a nuclear genome, built once per distinct FASTA and shared by all jobs. Organelle
    sequences in the FASTA (assemblies usually carry the mitochondrial genome) are left out: the filter would
    otherwise remove every mitochondrial read."""
    from .genomes import organelle_ids, without
    d = INDEX_DIR / (_sha(fasta) + "-nuclear")
    d.mkdir(parents=True, exist_ok=True)
    prefix = d / "nuc"
    with open(d / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                  # one build at a time; others wait and reuse it
        if not (d / "done").exists():
            src = Path(fasta).resolve()
            drop = organelle_ids(src)
            if drop:
                log(f"Organelle sequence(s) left out of the nuclear genome: {', '.join(sorted(drop))}")
                src = without(src, drop, d / "nuclear_only.fa")
            log(f"Building the Bowtie2 index of the nuclear genome ({src.stat().st_size / 1e6:.0f} MB); "
                "it is cached for later jobs")
            alignment.build_bowtie2_index(src, prefix, threads=threads, log_fn=log)
            if drop:
                src.unlink(missing_ok=True)
            (d / "done").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + (f"\nwithout {sorted(drop)}" if drop else ""))
        else:
            log("Nuclear genome index found in the cache")
        (d / "used").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))   # kept while used (genomes.cleanup)
    return prefix


def mito_context(d: Path) -> tuple[Path, list, str, int]:
    """(FASTA of the mitochondrial genome, its features, ID, length)."""
    from Bio import SeqIO
    inp = Path(d) / "inputs"
    gb = next((p for p in (inp / "mito.gb", inp / "mito.gbk") if p.exists()), None)
    if gb:
        rec = next(SeqIO.parse(str(gb), "genbank"))
        fasta = _res(d, "mito") / "mito.fasta"
        if not fasta.exists():
            write_fasta([(rec.id, str(rec.seq).upper())], fasta)
        return fasta, annotation.parse_genbank_features(gb, rec.id), rec.id, len(rec.seq)
    fasta = inp / "mito.fasta"
    recs = read_fasta(fasta) if fasta.exists() else []
    if not recs:
        raise ValueError("No mitochondrial genome in the job (GenBank or FASTA).")
    sid = recs[0][0].split()[0]
    feats = []
    for ann in (inp / "annotation.gb", inp / "annotation.gff3"):
        if ann.exists():
            feats = [annotation.MitoFeature(sid, f.feature_type, f.name, f.start, f.end, f.strand)
                     for f in annotation.load_mito_annotation(ann)]
    return fasta, feats, sid, len(recs[0][1])


def libraries(d: Path) -> tuple[str, list[Path]]:
    inp = Path(d) / "inputs"
    fq = sorted(p for p in (inp / "reads").glob("*") if p.name.endswith((".fastq", ".fq", ".fastq.gz", ".fq.gz")))
    bams = sorted((inp / "bams").glob("*.bam")) if (inp / "bams").exists() else []
    if fq:
        return "fastq", fq
    if bams:
        return "bam", bams
    raise ValueError("No libraries in the job (FASTQ files, ENA runs or BAM alignments).")


def load_collapsed(d: Path) -> list[tuple[MappedRead, int]]:
    p = Path(d) / "results" / "map" / "collapsed_alignments.csv.gz"
    df = pd.read_csv(p, dtype={"seq": str, "sample": str, "chrom": str})
    return [(MappedRead(r.chrom, int(r.start), int(r.end), r.strand, r.seq, "", r.sample), int(r.count))
            for r in df.itertuples(index=False)]


def query_fasta(d: Path, source: str = "all") -> Path:
    """smithRNA FASTA: candidates (with targets) or all (non-redundant set when CD-HIT was used)."""
    c = Path(d) / "results" / "targets" / "candidate_smithrnas.fasta"
    if source == "candidates" and c.exists() and c.stat().st_size:
        return c
    nr = Path(d) / "results" / "discovery" / "smithrnas.nr.fasta"
    return nr if nr.exists() else Path(d) / "results" / "discovery" / "smithrnas.fasta"


# ------------------------------------------------------------------ stages ------- #
def stage_preprocess(d: Path, p: Params, log: Callable) -> None:
    mode, libs = libraries(d)
    res, fd = _res(d, "preprocess"), _figdir(d)
    if mode == "bam":                           # aligned libraries: nothing to trim
        samples = [sample_id_from_path(x) for x in libs]
        update_summary(d, lambda s: s.update(samples=samples, input_mode="bam"))
        _finish(d, "preprocess", [], {"input_mode": "bam"})
        return
    qc_raw, qc_trim, raw_rows, trim_rows = [], [], [], []
    for fq in libs:
        qc = preprocessing.inspect_fastq_lengths(fq)
        qc_raw.append(qc)
        raw_rows.append({"Sample": qc.sample, "Sampled Reads": qc.sampled_reads, "Min (nt)": qc.min_len,
                         "Median (nt)": qc.median_len, "Max (nt)": qc.max_len, "% > 35 nt": qc.pct_above_35,
                         "Adapter Warning": "⚠️ Yes" if qc.adapter_warning else "✅ OK"})
        stt = preprocessing.trim_and_filter_reads(fq, res / "trimmed", adapter_3p=p.adapter, min_len=p.min_len,
                                                  max_len=p.max_len, min_qual=p.min_qual, threads=p.threads,
                                                  tool=p.trim_tool, discard_untrimmed=p.discard_untrimmed, log_fn=log)
        qc_trim.append(preprocessing.inspect_fastq_lengths(stt.output_path))
        trim_rows.append({"Sample": stt.sample, "Tool": stt.tool_used, "Input Reads": stt.reads_in,
                          "Retained Reads": stt.reads_out, "Retained (%)": stt.pct_kept,
                          "Median Before (nt)": stt.median_len_before, "Median After (nt)": stt.median_len_after,
                          "Output File": stt.output_path.name})
    pd.DataFrame(raw_rows).to_csv(res / "qc_raw_summary.csv", index=False)
    df_trim = pd.DataFrame(trim_rows)
    df_trim.to_csv(res / "preprocessing_stats.csv", index=False)
    figs = _fig("preprocess", plotting.plot_length_distribution(
        qc_raw, fd, title="Quality Control — Raw Read Length Distribution", name="qc_raw_lengths"),
        "qc_raw", "Raw read length distribution")
    figs += _fig("preprocess", plotting.plot_length_distribution(
        qc_trim, fd, min_smith_len=p.min_len, max_smith_len=p.max_len,
        title="Quality Control — Post-Trimming Read Length Distribution", name="qc_trimmed_lengths"),
        "qc_trim", "Post-trimming read length distribution")
    figs += _fig("preprocess", plotting.plot_trimming_retention(df_trim, fd, name="trimming_retention"),
                 "trim", "Read retention per library")
    samples = list(df_trim["Sample"])
    warn = any(q.adapter_warning for q in qc_raw)
    update_summary(d, lambda s: s.update(samples=samples, input_mode="fastq", adapter_warning=warn))
    _finish(d, "preprocess", figs, {k: getattr(p, k) for k in ("adapter", "min_len", "max_len", "min_qual",
                                                               "trim_tool", "discard_untrimmed")})


def _bam_reads_to_mito(bams: list[Path], samples: list[str], mito_id: str, mito_len: int, log: Callable,
                       max_mismatches: int = -1, dropped: dict | None = None):
    """External BAMs: the reads on the reference of the mitochondrial genome (same ID or length, or the
    only reference) are taken, under the ID of the genome given."""
    import pysam
    from collections import Counter
    c, mapped, found = Counter(), {}, False
    for bam, sname in zip(bams, samples):
        with pysam.AlignmentFile(str(bam), "rb") as bf:
            ok = {n for n, L in zip(bf.references, bf.lengths) if n == mito_id or L == mito_len}
            if not ok and len(bf.references) == 1:
                ok = set(bf.references)
        found |= bool(ok)
        n, over = 0, []
        for r in alignment.iter_bam_alignments(bam, sample_name=sname, log_fn=log, max_mismatches=max_mismatches,
                                               dropped=over, only_chroms=ok):
            if r.chrom in ok:
                c[MappedRead(mito_id, r.start, r.end, r.strand, r.seq_rna, "", sname)] += 1
                n += 1
        mapped[sname] = n
        if dropped is not None:
            dropped[sname] = over[0] if over else 0
    if not found:
        raise ValueError(f"No reference in the BAM files matches the mitochondrial genome ({mito_id}, "
                         f"{mito_len} bp).")
    return list(c.items()), mapped


def stage_map(d: Path, p: Params, log: Callable) -> None:
    mode, libs = libraries(d)
    samples = load_summary(d).get("samples") or [sample_id_from_path(x) for x in libs]
    res, fd = _res(d, "map"), _figdir(d)
    mito_fa, feats, mito_id, mito_len = mito_context(d)

    def meta(s):
        s.update(mito_id=mito_id, mito_length=mito_len, n_features=len(feats))
        msg = ("No annotation of the mitochondrial genome: clusters are not classified (tRNA/rRNA/PCG/control "
               "region).")
        if not feats and msg not in s["warnings"]:
            s["warnings"].append(msg)
    update_summary(d, meta)
    nuc = Path(d) / "inputs" / "nuclear.fasta"
    over: dict = {}
    if mode == "bam":
        collapsed, mapped = _bam_reads_to_mito(libs, samples, mito_id, mito_len, log, p.max_mismatches, over)
        df_map = pd.DataFrame([{"sample": k, "total_reads": None, "nuclear_filtered": None, "reads_to_mito": None,
                                "mito_mapped": v, "mito_rate_pct": None} for k, v in mapped.items()])
    else:
        trimmed = sorted((Path(d) / "results" / "preprocess" / "trimmed").glob("*.fastq*"))
        nuc_prefix = nuclear_index(nuc, p.threads, log) if nuc.exists() else None
        circ_fa = res / "mito_circular.fasta"
        lengths = alignment.circularized_reference(mito_fa, circ_fa)
        idx = alignment.build_bowtie2_index(circ_fa, res / "mito_idx", threads=p.threads, log_fn=log)
        rows, bams = [], []
        for fq in trimmed:
            sname = next((k for k in samples if fq.name.startswith(k + ".")), fq.name.split(".")[0])
            ms = alignment.map_reads_to_mito(fq, idx, res / f"{sname}.mito.bam", threads=p.threads,
                                             mode=p.align_mode, mismatches=p.mismatches, seed_len=p.seed_len,
                                             nuclear_index_prefix=nuc_prefix, log_fn=log)
            bams.append(ms.bam_path)
            rows.append({"sample": sname, "total_reads": ms.total_reads, "nuclear_filtered": ms.nuclear_filtered_reads,
                         "reads_to_mito": ms.reads_to_mito, "mito_mapped": ms.mito_mapped_reads,
                         "mito_rate_pct": ms.mito_mapping_rate_pct})
        df_map = pd.DataFrame(rows)
        collapsed, _ = alignment.collapse_bams(bams, lengths, list(df_map["sample"]), log_fn=log,
                                               max_mismatches=p.max_mismatches, dropped=over)
    if p.max_mismatches >= 0:
        df_map["over_max_mismatches"] = df_map["sample"].map(over).fillna(0).astype(int)
        log(f"Alignments with more than {p.max_mismatches} mismatch(es) left out: "
            + ", ".join(f"{k} {v}" for k, v in over.items()))
    df_map.to_csv(res / "mapping_stats.csv", index=False)
    pd.DataFrame([{"sample": r.sample, "chrom": r.chrom, "start": r.start, "end": r.end, "strand": r.strand,
                   "seq": r.seq_rna, "count": w} for r, w in collapsed],
                 columns=["sample", "chrom", "start", "end", "strand", "seq", "count"]).to_csv(
        res / "collapsed_alignments.csv.gz", index=False)
    figs = _fig("map", plotting.plot_mapping_summary(df_map.fillna(0), fd, name="mapping_summary"),
                "mapping", "Alignment summary per library")
    _finish(d, "map", figs, {k: getattr(p, k) for k in ("align_mode", "mismatches", "max_mismatches", "seed_len")},
            nuclear_filter=nuc.exists(), n_alignments=len(collapsed), input_mode=mode)
    if not collapsed:
        raise ValueError("No reads mapped to the mitochondrial genome: check the species, the adapter and the "
                         "trimming lengths.")


def stage_discovery(d: Path, p: Params, log: Callable) -> None:
    samples = load_summary(d)["samples"]
    res, fd = _res(d, "discovery"), _figdir(d)
    mito_fa, feats, mito_id, mito_len = mito_context(d)
    collapsed = load_collapsed(d)
    clusters = clustering.cluster_mapped_reads(collapsed, samples, p.filters(), {mito_id: mito_len})
    rows = [c.to_row(samples) for c in clusters]
    if feats:
        rows = annotation.annotate_clusters_with_features(rows, feats, mito_len)
        rows = advanced.classify_trf_subtypes(rows, feats, mito_len)
    df_all = pd.DataFrame(rows)
    df_all.to_csv(res / "clusters_all.csv", index=False)
    df_pass = df_all[df_all["pass_filter"]].copy() if not df_all.empty else df_all
    df_pass.to_csv(res / "smithrnas.csv", index=False)
    pres_fa = res / "smithrnas.fasta"
    clustering.export_presumptive_fasta(clusters, pres_fa, only_passing=True)
    annotation.export_clusters_bed(df_pass.to_dict("records"), res / "smithrnas.bed")
    annotation.export_clusters_gff3(df_pass.to_dict("records"), res / "smithrnas.gff3")
    n_nr = None
    nr = res / "smithrnas.nr.fasta"
    nr.unlink(missing_ok=True)
    if p.cdhit and len(df_pass) > 1 and has_tool("cd-hit-est"):
        _, _, clstr = clustering.run_cd_hit_est(pres_fa, nr, identity=0.90, threads=p.threads, log_fn=log)
        n_nr = len(clstr)
    iso, edit = advanced.analyze_isomirs_and_editing(collapsed, df_pass.to_dict("records"),
                                                     read_fasta_dict(mito_fa), min_edit_freq=p.min_edit_freq)
    pd.DataFrame(iso).to_csv(res / "isomirs_and_nta.csv", index=False)
    pd.DataFrame(edit).to_csv(res / "mismatches.csv", index=False)
    cov = clustering.compute_strand_coverage(collapsed, {mito_id: mito_len}, bin_size=max(10, mito_len // 600))
    figs = _fig("discovery", plotting.plot_mito_coverage(cov, df_all, fd, mito_features=feats or None,
                                                         name="mito_coverage"),
                "coverage", "Strand-specific mitochondrial coverage (+/−)")
    figs += _fig("discovery", plotting.plot_cluster_filter_diagnostics(df_all, fd, p.min_5p_conservation,
                                                                       p.min_3p_conservation,
                                                                       name="cluster_filter_diagnostics"),
                 "filters", "SmithHunter filter diagnostics (5′ × 3′ conservation)")
    if not df_pass.empty:
        figs += _fig("discovery", plotting.plot_smithrna_composition(df_pass, fd, name="smithrna_composition"),
                     "composition", "smithRNA length & 5′ nucleotide bias")
        if feats:
            figs += _fig("discovery", plotting.plot_mito_feature_distribution(df_pass, fd,
                                                                              name="mito_feature_distribution"),
                         "features", "Mitochondrial genomic origin (GenBank / GFF3)")
            figs += _fig("discovery", plotting.plot_trf_classification(df_pass, fd, name="trf_subtype_classification"),
                         "trf", "tRF / rRF / PCG subtype classification")
    if iso:
        figs += _fig("discovery", plotting.plot_isomir_and_nta_profile(pd.DataFrame(iso), fd,
                                                                       name="isomir_nta_profile"),
                     "isomirs", "isomiR heterogeneity (5′ shifts, 3′ variation, non-templated additions)")
    if edit:
        figs += _fig("discovery", plotting.plot_rna_editing_profile(pd.DataFrame(edit), fd,
                                                                    name="rna_editing_seed_profile"),
                     "mismatches", "Recurrent mismatches to the reference (possible editing) along the smithRNAs")
    update_summary(d, lambda s: s.update(n_clusters=len(df_all), n_smithrnas=len(df_pass)))
    _finish(d, "discovery", figs, {k: getattr(p, k) for k in (
        "min_total_reads", "min_reads_per_rep", "min_replicates", "min_5p_conservation", "min_3p_conservation",
        "boundary_tol", "smith_min_len", "smith_max_len", "min_edit_freq", "cdhit")},
        n_clusters=len(df_all), n_smithrnas=len(df_pass), n_nonredundant=n_nr, n_mismatch_sites=len(edit))


def stage_precursors(d: Path, p: Params, log: Callable) -> None:
    res, fd = _res(d, "precursors"), _figdir(d)
    df_pass = _csv(Path(d) / "results" / "discovery" / "smithrnas.csv")
    prm = {k: getattr(p, k) for k in ("flank_up", "flank_down", "hairpin_max_mfe", "hairpin_min_paired")}
    if df_pass.empty:
        _finish(d, "precursors", [], prm, n_folded=0, n_hairpins=0)
        return
    mito_fa, *_ = mito_context(d)
    pre = targets.evaluate_precursor_hairpins(df_pass.to_dict("records"), mito_fa, res, flank_up=p.flank_up,
                                              flank_down=p.flank_down, max_mfe=p.hairpin_max_mfe,
                                              min_mature_paired=p.hairpin_min_paired, log_fn=log)
    df_pre = pd.DataFrame([r.to_row() for r in pre])
    df_pre.to_csv(res / "precursor_folding.csv", index=False)
    n_hp = int(df_pre["hairpin_like"].sum()) if not df_pre.empty else 0
    figs = _fig("precursors", plotting.plot_precursor_diagnostics(df_pre, fd, p.hairpin_max_mfe, p.hairpin_min_paired,
                                                                  name="precursor_rnafold_diagnostics"),
                "precursors", "Precursor folding diagnostics (RNAfold)")
    update_summary(d, lambda s: s.update(n_hairpins=n_hp))
    _finish(d, "precursors", figs, prm, n_folded=len(df_pre), n_hairpins=n_hp)


def stage_targets(d: Path, p: Params, log: Callable) -> None:
    res, fd = _res(d, "targets"), _figdir(d)
    tfa = Path(d) / "inputs" / "targets.fasta"
    q = query_fasta(d)
    for f in res.glob("*"):
        if f.is_file():
            f.unlink()
    prm = {k: getattr(p, k) for k in ("target_tools", "max_mfe", "seed_2_8", "rnahybrid_distribution",
                                      "rnahybrid_fallback", "rnahybrid_max_p", "rnahybrid_hits", "miranda_min_score",
                                      "pita_max_ddg", "consensus_min_tools")}
    if not tfa.exists() or not q.exists() or not read_fasta(q) or not p.target_tools:
        update_summary(d, lambda s: s.update(n_target_sites=None, n_interactions=None, n_candidates=None,
                                             n_convergent=None))
        _finish(d, "targets", [], prm, skipped=True)
        return
    by_tool, errors = {}, []
    for tool in p.target_tools:
        try:
            if tool == "RNAhybrid":
                by_tool[tool] = targets.predict_targets_rnahybrid(
                    q, tfa, res, distribution=p.rnahybrid_distribution, fallback=p.rnahybrid_fallback,
                    max_mfe=p.max_mfe, max_pvalue=p.rnahybrid_max_p, hits_per_target=p.rnahybrid_hits,
                    enforce_seed=p.seed_2_8, log_fn=log)
            elif tool == "miRanda":
                by_tool[tool] = targets.predict_targets_miranda(q, tfa, res, min_score=p.miranda_min_score,
                                                                max_mfe=p.max_mfe, strict_seed=p.seed_2_8, log_fn=log)
            elif tool == "PITA":
                by_tool[tool] = targets.predict_targets_pita(q, tfa, res, max_ddg=p.pita_max_ddg, max_mfe=p.max_mfe,
                                                             log_fn=log)
        except Exception as e:
            errors.append(f"{tool} failed: {e}")
            log(f"{tool} failed: {e}")
    pd.DataFrame([r for v in by_tool.values() for r in v]).to_csv(res / "target_predictions_all_tools.csv",
                                                                   index=False)
    figs = []
    if len(by_tool) >= 2:
        combined = targets.compute_target_consensus(by_tool, min_tools=p.consensus_min_tools)
        figs += _fig("targets", plotting.plot_tool_consensus(by_tool, fd, name="target_tool_consensus"),
                     "consensus", "Multi-predictor target concordance")
    else:
        combined = next(iter(by_tool.values()), [])
    only_rh = list(by_tool) == ["RNAhybrid"]
    _, kept, n_cand = targets.filter_candidate_smithrnas(q, combined, res / "candidate_smithrnas.fasta",
                                                         max_mfe=p.max_mfe,
                                                         max_pvalue=p.rnahybrid_max_p if only_rh else None)
    df_preds = pd.DataFrame(kept)
    df_preds.to_csv(res / "target_predictions.csv", index=False)
    hubs, conv = advanced.analyze_network_topology(kept, min_convergent_regulators=2)
    df_hubs, df_conv = pd.DataFrame(hubs), pd.DataFrame(conv)
    df_hubs.to_csv(res / "network_hub_centrality.csv", index=False)
    df_conv.to_csv(res / "convergent_nuclear_targets.csv", index=False)
    if not df_preds.empty:
        figs += _fig("targets", plotting.plot_target_energy_and_pvalue(df_preds, fd, name="target_energy_pvalue"),
                     "energy", "Thermodynamic stability (MFE) & significance")
        figs += _fig("targets", plotting.plot_target_hubs(df_preds, fd, top_n=15, name="target_hubs_ranking"),
                     "hubs", "Top regulatory smithRNA hubs")
        figs += _fig("targets", plotting.plot_network_centrality_and_convergent(df_hubs, df_conv, fd,
                                                                                name="network_centrality_convergent"),
                     "topology", "Network centrality (Brandes) & convergent nuclear targets")
    n_sites = {t: len(v) for t, v in by_tool.items()}
    update_summary(d, lambda s: s.update(n_target_sites=n_sites, n_interactions=len(df_preds),
                                         n_candidates=n_cand, n_convergent=len(df_conv)))
    _finish(d, "targets", figs, prm, n_sites=n_sites, n_interactions=len(df_preds), n_candidates=n_cand,
            n_convergent=len(df_conv), errors=errors)


def stage_quant(d: Path, p: Params, log: Callable) -> None:
    res, fd = _res(d, "quant"), _figdir(d)
    samples = load_summary(d)["samples"]
    prm = {k: getattr(p, k) for k in ("quant_scope", "rpm_basis", "de_engine", "group1", "group2", "fc_cut",
                                      "max_net_edges")}
    for f in res.glob("*"):
        if f.is_file():
            f.unlink()
    df_pass = _csv(Path(d) / "results" / "discovery" / "smithrnas.csv")
    preds = _csv(Path(d) / "results" / "targets" / "target_predictions.csv")
    if p.quant_scope == "candidates" and not preds.empty and not df_pass.empty:
        df_pass = df_pass[df_pass["cluster_id"].astype(str).isin(set(preds["cluster_id"].astype(str)))]
    if df_pass.empty:
        _finish(d, "quant", [], prm, status="No smithRNAs in the selected scope.", has_de=False)
        return
    mito_fa, feats, mito_id, mito_len = mito_context(d)
    counts = quantification.count_collapsed_for_clusters(load_collapsed(d), df_pass.to_dict("records"), samples,
                                                         {mito_id: mito_len})
    df_map = _csv(Path(d) / "results" / "map" / "mapping_stats.csv")
    df_trim = _csv(Path(d) / "results" / "preprocess" / "preprocessing_stats.csv")
    if p.rpm_basis == "library" and not df_trim.empty:
        libs = dict(zip(df_trim["Sample"], df_trim["Retained Reads"]))
    else:
        libs = dict(zip(df_map["sample"], df_map["mito_mapped"]))
    rpm = quantification.compute_rpm(counts, samples, libs)
    g1 = [x for x in p.group1 if x in samples]
    g2 = [x for x in p.group2 if x in samples]
    if g1 and g2 and set(g1) != set(g2):
        if p.de_engine == "pydeseq2":
            rows, status = quantification.compute_pydeseq2_differential(counts, rpm, g1, g2, log_fn=log)
        else:
            rows = quantification.compute_differential_expression(rpm, g1, g2)
            status = "Welch's t-test on log2(RPM+1) with Benjamini-Hochberg FDR."
        status += f" Group 2 ({', '.join(g2)}) vs Group 1 ({', '.join(g1)})."
    else:
        rows = [{"cluster_id": c, "meanRPM": round(sum(v.values()) / max(1, len(v)), 3)} for c, v in rpm.items()]
        status = "No differential expression yet: choose two different groups of libraries to compare."
    df_c = pd.DataFrame.from_dict(counts, orient="index")[samples]
    df_r = pd.DataFrame.from_dict(rpm, orient="index")[samples]
    df_c.to_csv(res / "counts_per_smithrna.csv", index_label="cluster_id")
    df_r.round(3).to_csv(res / "rpm_per_smithrna.csv", index_label="cluster_id")
    meta = [c for c in ("cluster_id", "chrom", "start", "end", "strand", "peak_5p", "rep_len", "rep_seq",
                        "total_reads", "mito_gene", "mito_feature_type", "sncrna_subtype") if c in df_pass.columns]
    df_sum = pd.DataFrame(rows).merge(df_pass[meta], on="cluster_id", how="left")
    df_sum.to_csv(res / "differential_abundance.csv", index=False)
    has_de = "log2FC" in df_sum.columns
    basis = "reads after trimming" if p.rpm_basis == "library" else "reads mapped to the mtDNA"
    figs = _fig("quant", plotting.plot_heatmap(df_r, fd, name="smithrna_heatmap"), "heatmap",
                f"Expression heatmap (log2 RPM per million {basis})")
    if has_de and df_sum["log2FC"].notna().any():
        figs += _fig("quant", plotting.plot_differential_ma_volcano(df_sum.dropna(subset=["log2FC"]), fd,
                                                                    fc_thresh=p.fc_cut, name="differential_ma_volcano"),
                     "mavolcano", "Differential expression — MA & Volcano plots")
    if len(samples) > 1:
        figs += _fig("quant", plotting.plot_sample_correlation(df_r, fd, name="sample_correlation"),
                     "correlation", "Library reproducibility correlation matrix")
    circ = df_sum.assign(log2FC=df_sum["log2FC"].fillna(0.0)) if has_de else df_sum
    figs += _fig("quant", plotting.plot_mito_circular_map(circ, mito_len, fd, color_col="log2FC" if has_de else
                                                          "total_reads", mito_features=feats or None,
                                                          name="mito_circular_map"),
                 "circular", "Mitochondrial circular map (+ outer / − inner; colour: "
                             f"{'log2FC' if has_de else 'abundance'})")
    net = plotting.create_network_graph(preds, res / "network.html", max_edges=p.max_net_edges) \
        if not preds.empty else None
    _finish(d, "quant", figs, prm, status=status, has_de=has_de, network=bool(net))


# ---- tabs 5–7: run from the page with their own inputs ----------------------------- #
def target_names(d: Path, id_map: dict | None = None) -> tuple[list[str], list[str]]:
    """(identifiers of the predicted targets, of every sequence searched), through an optional ID map."""
    preds = _csv(Path(d) / "results" / "targets" / "target_predictions.csv")
    col = "target_description" if "target_description" in preds.columns else "target_id"
    raw = preds[col].dropna().astype(str).tolist() if not preds.empty else []
    tfa = Path(d) / "inputs" / "targets.fasta"
    universe = [h for h, _ in read_fasta(tfa)] if tfa.exists() else []

    def m(x):
        if not id_map:
            return x
        k = quantification.clean_target_id(x)
        return id_map.get(k, id_map.get(fasta_id_from_header(x), x))
    return [m(x) for x in raw], [m(x) for x in universe]


def stage_go(d: Path, organism: str, sources: list, top_n: int, custom_ids: list, id_map: dict | None,
             use_universe: bool = True) -> str:
    res, fd = _res(d, "go"), _figdir(d)
    (res / "go_enrichment.csv").unlink(missing_ok=True)
    query, universe = target_names(d, id_map)
    query = custom_ids or query
    bg = universe if use_universe and not custom_ids else None
    df, msg, used = quantification.perform_go_enrichment(query, species=organism, sources=sources, background=bg)
    prm = {"organism": organism, "sources": sources, "universe": bool(bg), "custom_ids": bool(custom_ids),
           "id_map": bool(id_map)}
    if df is None:
        _finish(d, "go", [], prm, message=msg, n_terms=0, n_genes=len(used))
        return msg
    df.to_csv(res / "go_enrichment.csv", index=False)
    figs = _fig("go", plotting.plot_go_enrichment(df, fd, top_n=int(top_n), name="go_enrichment_dotplot"), "go",
                "Functional enrichment dotplot (GO / KEGG / REAC)")
    _finish(d, "go", figs, prm, message="OK", n_terms=len(df), n_genes=len(used))
    return f"Enrichment completed ({len(df)} terms for {len(used)} genes)."


def stage_retro(d: Path, panel: set | None, bg_size: int, custom_ids: list, id_map: dict | None,
                use_universe: bool = True) -> dict:
    res, fd = _res(d, "retro"), _figdir(d)
    query, universe = target_names(d, id_map)
    query = custom_ids or query
    bg = universe if use_universe and not custom_ids and universe else None
    r = advanced.test_retrograde_enrichment(predicted_targets=query, mitocarta_genes=panel, background_genes=bg,
                                            default_background_size=int(bg_size))
    pd.DataFrame([{k: (", ".join(v) if isinstance(v, list) else v) for k, v in r.items()}]).to_csv(
        res / "retrograde_enrichment_summary.csv", index=False)
    figs = _fig("retro", plotting.plot_retrograde_enrichment(r, fd, name="retrograde_mitocarta_enrichment"), "retro",
                "Retrograde mito–nuclear signaling enrichment (Fisher exact test)")
    _finish(d, "retro", figs, {"custom_panel": bool(panel), "universe": bool(bg), "background_size": bg_size,
                               "custom_ids": bool(custom_ids), "id_map": bool(id_map)}, stats=r)
    return r


def stage_rnaseq(d: Path, table: pd.DataFrame, gene_col: str, lfc_col: str, padj_col: str | None,
                 thresh: float) -> dict:
    res, fd = _res(d, "rnaseq"), _figdir(d)
    preds = _csv(Path(d) / "results" / "targets" / "target_predictions.csv")
    summ = _csv(Path(d) / "results" / "quant" / "differential_abundance.csv")
    if preds.empty or "log2FC" not in summ.columns:
        raise ValueError("Needs predicted targets (tab 3) and a differential expression between two groups (tab 4).")
    rows, stats = downstream.integrate_nuclear_rnaseq(preds.to_dict("records"), summ.to_dict("records"),
                                                      table.to_dict("records"), gene_col, lfc_col, padj_col,
                                                      float(thresh), float(thresh))
    df = pd.DataFrame(rows)
    df.to_csv(res / "rnaseq_inverse_correlation.csv", index=False)
    figs = _fig("rnaseq", plotting.plot_inverse_correlation_quadrant(df, stats, fd, smith_thresh=float(thresh),
                                                                     mrna_thresh=float(thresh)),
                "rnaseq", "sRNA-seq × nuclear RNA-seq 4-quadrant correlation")
    _finish(d, "rnaseq", figs, {"gene_col": gene_col, "lfc_col": lfc_col, "padj_col": padj_col, "thresh": thresh},
            stats=stats)
    return stats


def mirbase_mature() -> Path:
    """miRBase mature.fa, downloaded once to the shared reference folder."""
    import urllib.request
    REF_DIR.mkdir(parents=True, exist_ok=True)
    out = REF_DIR / "mirbase_mature.fa"
    if out.exists() and out.stat().st_size > 1_000_000:
        return out
    req = urllib.request.Request("https://mirbase.org/download/mature.fa", headers={"User-Agent": "MitoSuite"})
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read(200 << 20)                         # mature.fa is ~4 MB
    if data[:2] == b"\x1f\x8b":
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            data = gz.read(500 << 20)
    if not data.lstrip().startswith(b">"):
        raise ValueError("miRBase did not return a FASTA file.")
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def stage_mirbase(d: Path, mir_fasta: Path, max_mm: int, source: str) -> int:
    res = _res(d, "mirbase")
    hits = downstream.compare_with_mirbase(query_fasta(d, source), mir_fasta, max_seed_mismatches=int(max_mm))
    pd.DataFrame(hits).to_csv(res / "mirbase_seed_similarity.csv", index=False)
    _finish(d, "mirbase", [], {"database": mir_fasta.name, "max_seed_mismatches": max_mm, "source": source},
            n_hits=len(hits))
    return len(hits)


def stage_cross(d: Path, species: list[tuple[Path, Path | None]], max_mm: int, fold: bool, source: str,
                log: Callable = print) -> int:
    res, fd = _res(d, "cross"), _figdir(d)
    q = query_fasta(d, source)
    rows, mat = downstream.compare_cross_species_mtdna(q, [fa for fa, _ in species], max_mismatches=int(max_mm))
    fa_map = {sample_id_from_path(fa): fa for fa, _ in species}
    ann_map = {sample_id_from_path(fa): an for fa, an in species if an}
    ref_rows = _csv(Path(d) / "results" / "discovery" / "smithrnas.csv").to_dict("records")
    rows = advanced.enrich_conservation_with_synteny_and_structure(rows, ref_rows, fa_map, ann_map, res / "folding",
                                                                   run_rnafold=fold and has_tool("RNAfold"),
                                                                   log_fn=log)
    pd.DataFrame(rows).to_csv(res / "cross_species_conservation.csv", index=False)
    df_mat = pd.DataFrame.from_dict(mat, orient="index")
    figs = _fig("cross", plotting.plot_cross_species_conservation(df_mat, fd, name="cross_species_conservation"),
                "cross", "Cross-species mitochondrial smithRNA conservation (%)")
    _finish(d, "cross", figs, {"species": sorted(fa_map), "max_mismatches": max_mm, "fold": fold,
                               "source": source}, n_rows=len(rows))
    return len(rows)


def stage_primers(d: Path, source: str = "all", tm: float = 60.0) -> int:
    res = _res(d, "primers")
    q = query_fasta(d, source)
    rows = advanced.design_stem_loop_primers(read_fasta(q), target_tm=float(tm)) if q.exists() else []
    pd.DataFrame(rows).to_csv(res / "stem_loop_rt_qpcr_primers.csv", index=False)
    _finish(d, "primers", [], {"source": source, "target_tm": tm}, n_sets=len(rows))
    return len(rows)


def stage_report(d: Path) -> None:
    from .reporting import write_report
    write_report(Path(d))
    _finish(d, "report", [])


STAGE_FUNCS = {"preprocess": stage_preprocess, "map": stage_map, "discovery": stage_discovery,
               "precursors": stage_precursors, "targets": stage_targets, "quant": stage_quant}
STAGE_LABEL = {"preprocess": "Trimming adapters", "map": "Mapping on the mitochondrial genome",
               "discovery": "Clustering and filters", "precursors": "Folding precursors (RNAfold)",
               "targets": "Predicting nuclear targets", "quant": "Counting and comparing libraries",
               "primers": "Designing primers", "report": "Writing the report"}


def run_stages(d: Path, params: Params, stages: list[str], log: Callable[[str], None] = print,
               progress: Callable[[float, str], None] | None = None) -> dict:
    """Runs the stages in order; the results that depend on the first one are removed first."""
    d = Path(d)
    step = progress or (lambda f, m: None)
    t0 = time.time()
    update_summary(d, lambda s: s.update(params=asdict(params)))
    pp = load_summary(d).get("stages", {}).get("primers", {}).get("params", {})   # kept across invalidation
    if stages:
        invalidate(d, stages[0])
    for i, st in enumerate(stages):
        step(i / len(stages), STAGE_LABEL.get(st, st))
        if st == "primers":                  # the source and Tm last chosen on the page
            stage_primers(d, pp.get("source", "all"), pp.get("target_tm", 60.0))
        elif st == "report":
            stage_report(d)
        else:
            STAGE_FUNCS[st](d, params, log)
    update_summary(d, lambda s: s.update(time_s=round(time.time() - t0, 1)))
    step(1.0, "Done")
    return load_summary(d)


def run(job_dir: Path, params: Params, log: Callable[[str], None] = print,
        progress: Callable[[float, str], None] | None = None) -> dict:
    return run_stages(Path(job_dir), params, FIRST_RUN, log, progress)
