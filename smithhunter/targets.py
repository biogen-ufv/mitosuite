"""Dobramento de precursores mitocondriais (RNAfold) e predição de alvos nucleares (RNAhybrid / miRanda)."""
from __future__ import annotations

from collections import defaultdict

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import has_tool, run_command
from .io_utils import (
    dna_to_rna,
    ensure_dir,
    extract_circular_subseq,
    fasta_id_from_header,
    read_fasta,
    read_fasta_dict,
    write_fasta,
)

_RNAFOLD_MFE_RE = re.compile(r"^([.()]+)\s+\(\s*([-+]?\d+(?:\.\d+)?)\s*\)\s*$")


# -------------------------
# 1. Precursores Mitocondriais & RNAfold
# -------------------------
@dataclass
class PrecursorResult:
    cluster_id: str
    chrom: str
    strand: str
    mature_start: int
    mature_end: int
    precursor_start: int
    precursor_end: int
    precursor_len: int
    precursor_seq: str
    structure: str
    mfe: float
    paired_fraction_total: float
    paired_fraction_mature: float
    hairpin_like: bool

    def to_row(self) -> dict:
        return {
            "cluster_id": self.cluster_id,
            "chrom": self.chrom,
            "strand": self.strand,
            "mature_start": self.mature_start,
            "mature_end": self.mature_end,
            "precursor_start": self.precursor_start,
            "precursor_end": self.precursor_end,
            "precursor_len": self.precursor_len,
            "mfe_kcal_mol": round(self.mfe, 2),
            "paired_frac_total": round(self.paired_fraction_total, 3),
            "paired_frac_mature": round(self.paired_fraction_mature, 3),
            "hairpin_like": self.hairpin_like,
            "structure": self.structure,
            "precursor_seq": self.precursor_seq,
        }


def parse_rnafold_output(stdout_text: str) -> list[tuple[str, str, str, float]]:
    """
    Faz parsing da saída padrão do `RNAfold --noPS`.
    Retorna lista de (header_id, rna_seq, dot_bracket_structure, mfe).
    """
    results: list[tuple[str, str, str, float]] = []
    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            header = lines[i][1:].strip()
            if i + 2 < len(lines):
                seq = lines[i + 1]
                struct_line = lines[i + 2]
                m = _RNAFOLD_MFE_RE.match(struct_line)
                if m:
                    structure = m.group(1)
                    mfe = float(m.group(2))
                    results.append((header, seq, structure, mfe))
                    i += 3
                    continue
        i += 1
    return results


def evaluate_precursor_hairpins(
    clusters_rows: list[dict],
    mito_fasta: Path,
    out_dir: Path,
    flank_up: int = 50,
    flank_down: int = 50,
    max_mfe: float = -15.0,
    min_mature_paired: float = 0.50,
    log_fn: Callable[[str], None] | None = None,
) -> list[PrecursorResult]:
    """
    Extrai sequências precursoras flanqueadoras no mtDNA (suportando genoma circular e fita +/-)
    e executa `RNAfold --noPS` para avaliar potencial estrutura em grampo (hairpin).
    """
    if not has_tool("RNAfold"):
        raise RuntimeError(
            "RNAfold (ViennaRNA) not found in PATH. "
            "Install via conda (`conda install -c bioconda viennarna`) for precursor folding."
        )

    ensure_dir(out_dir)
    mito_seqs = read_fasta_dict(mito_fasta, use_short_id=True)
    if not mito_seqs:
        raise ValueError(f"No sequences found in {mito_fasta}.")

    default_chrom = next(iter(mito_seqs.keys()))
    fasta_records: list[tuple[str, str]] = []
    meta_by_id: dict[str, dict] = {}

    for row in clusters_rows:
        cid = str(row["cluster_id"])
        chrom = str(row.get("chrom", default_chrom))
        strand = str(row.get("strand", "+"))
        start = int(row["start"])
        end = int(row["end"])
        # the mature smithRNA is the representative sequence at the peak 5' end, not the whole
        # cluster span (which includes every isoform)
        if row.get("peak_5p") not in (None, "") and row.get("rep_len") not in (None, ""):
            p5, rl = int(row["peak_5p"]), int(row["rep_len"])
            start, end = (p5, p5 + rl) if strand == "+" else (p5 - rl + 1, p5 + 1)
        ref_seq = mito_seqs.get(chrom) or mito_seqs[default_chrom]

        if strand == "+":
            p_start = start - int(flank_up)
            p_end = end + int(flank_down)
            mature_offset = int(flank_up)
        else:
            # Na fita reversa, upstream biológico fica em coordenadas maiores
            p_start = start - int(flank_down)
            p_end = end + int(flank_up)
            mature_offset = int(flank_up)

        pre_dna = extract_circular_subseq(ref_seq, p_start, p_end, strand=strand)
        if not pre_dna:
            continue
        pre_rna = dna_to_rna(pre_dna)
        mature_len = max(1, end - start)
        fasta_records.append((cid, pre_rna))
        meta_by_id[cid] = {
            "chrom": chrom,
            "strand": strand,
            "mature_start": start,
            "mature_end": end,
            "precursor_start": p_start,
            "precursor_end": p_end,
            "mature_offset": mature_offset,
            "mature_len": mature_len,
        }

    if not fasta_records:
        return []

    pre_fa = out_dir / "precursors.fasta"
    write_fasta(fasta_records, pre_fa, line_width=0)
    stdin_payload = pre_fa.read_text(encoding="utf-8")

    proc = run_command(["RNAfold", "--noPS"], stdin_text=stdin_payload, log_fn=log_fn, check=True)
    parsed = parse_rnafold_output(proc.stdout or "")

    results: list[PrecursorResult] = []
    for cid, seq, structure, mfe in parsed:
        meta = meta_by_id.get(cid)
        if not meta:
            continue
        total_paired = sum(1 for ch in structure if ch in "()") / max(1, len(structure))
        m_off = meta["mature_offset"]
        m_len = meta["mature_len"]
        mature_struct = structure[m_off : m_off + m_len]
        mature_paired = sum(1 for ch in mature_struct if ch in "()") / max(1, len(mature_struct))
        has_stem = "(" in structure and ")" in structure
        hairpin_like = bool(has_stem and mfe <= max_mfe and mature_paired >= min_mature_paired)

        results.append(
            PrecursorResult(
                cluster_id=cid,
                chrom=meta["chrom"],
                strand=meta["strand"],
                mature_start=meta["mature_start"],
                mature_end=meta["mature_end"],
                precursor_start=meta["precursor_start"],
                precursor_end=meta["precursor_end"],
                precursor_len=len(seq),
                precursor_seq=seq,
                structure=structure,
                mfe=mfe,
                paired_fraction_total=total_paired,
                paired_fraction_mature=mature_paired,
                hairpin_like=hairpin_like,
            )
        )

    return results


# -------------------------
# 2. Predição de Alvos Nucleares (RNAhybrid & miRanda) — SEM fallback falso
# -------------------------
def _write_sanitized_fasta(
    src_fasta: Path,
    out_fasta: Path,
    prefix: str,
) -> tuple[Path, dict[str, tuple[str, str]]]:
    """
    Reescreve um FASTA com IDs curtos sem espaços nem ':' (ex: T000001)
    para evitar quebra de parsing no RNAhybrid/miRanda, retornando o mapa
    {safe_id: (short_original_id, full_original_header)}.
    """
    recs = read_fasta(src_fasta)
    id_map: dict[str, tuple[str, str]] = {}
    clean_recs: list[tuple[str, str]] = []
    for idx, (header, seq) in enumerate(recs, start=1):
        if not seq:
            continue
        safe_id = f"{prefix}{idx:06d}"
        id_map[safe_id] = (fasta_id_from_header(header), header)
        clean_recs.append((safe_id, seq))
    write_fasta(clean_recs, out_fasta, line_width=80)
    return out_fasta, id_map


def parse_rnahybrid_compact(
    compact_text: str,
    target_map: dict[str, tuple[str, str]],
    query_map: dict[str, tuple[str, str]],
) -> list[dict]:
    """
    Faz parsing seguro da saída `-c` do RNAhybrid:
    target:target_len:query:query_len:mfe:pvalue:position:target_5p:target_3p:query_3p:query_5p
    """
    rows: list[dict] = []
    for raw in compact_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(":")
        if len(parts) < 7:
            continue
        t_safe, t_len_s, q_safe, q_len_s, mfe_s, pval_s, pos_s = parts[:7]
        if t_safe not in target_map or q_safe not in query_map:
            continue
        try:
            mfe = float(mfe_s)
            pval = float(pval_s)
            t_len = int(t_len_s)
            q_len = int(q_len_s)
            pos = int(pos_s)
        except ValueError:
            continue
        t_short, t_full = target_map[t_safe]
        q_short, _ = query_map[q_safe]
        rows.append(
            {
                "cluster_id": q_short,
                "target_id": t_short,
                "target_description": t_full,
                "energy": mfe,
                "pvalue": pval,
                "position": pos,
                "query_len": q_len,
                "target_len": t_len,
                "tool": "RNAhybrid",
            }
        )
    return rows


def calibrate_rnahybrid(query_fasta: Path, target_fasta: Path, out_dir: Path, sample_size: int = 5000,
                        seed: str | None = "2,8", log_fn=None) -> dict[str, tuple[float, float]]:
    """Extreme-value parameters (xi, theta) of RNAhybrid energies for each query against the user's
    own targets (RNAcalibrate, Rehmsmeier et al. 2004), so p-values do not assume human 3'UTRs.
    Returns {query_id: (xi, theta)}; empty when RNAcalibrate is missing or fails."""
    if not has_tool("RNAcalibrate"):
        return {}
    ensure_dir(out_dir)
    from .io_utils import read_fasta as _rf
    lens = [len(x) for _, x in _rf(target_fasta)] or [2000]
    cmd = ["RNAcalibrate", "-k", str(int(sample_size)), "-m", str(max(5000, max(lens) + 100)),
           "-n", "100", "-t", str(target_fasta), "-q", str(query_fasta)]
    if seed:
        cmd[1:1] = ["-f", seed]
    try:
        proc = run_command(cmd, log_fn=log_fn, check=True)
    except Exception as e:
        if log_fn:
            log_fn(f"RNAcalibrate failed ({e}); RNAhybrid falls back to a built-in distribution.")
        return {}
    return parse_rnacalibrate(proc.stdout or "")


def parse_rnacalibrate(text: str) -> dict[str, tuple[float, float]]:
    """RNAcalibrate prints `query  n  xi  theta`; a failed fit is `-1 0 0` or `nan`: those are left out."""
    import math
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            n, xi, theta = int(parts[-3]), float(parts[-2]), float(parts[-1])
        except ValueError:
            continue
        if n > 0 and math.isfinite(xi) and math.isfinite(theta) and theta > 0:
            out[parts[0]] = (xi, theta)
    return out


def predict_targets_rnahybrid(
    query_fasta: Path,
    target_fasta: Path,
    out_dir: Path,
    distribution: str = "calibrate",
    fallback: str = "3utr_fly",
    max_mfe: float = -20.0,
    max_pvalue: float = 0.05,
    hits_per_target: int = 1,
    enforce_seed: bool = True,
    seed_start: int = 2,
    seed_end: int = 8,
    max_loop: int = 2,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    """
    Executa RNAhybrid com parâmetros rigorosos (-s, -e, -p, -b, -f seed opcional).
    NUNCA gera predições sintéticas falsas em caso de ausência da ferramenta ou zero resultados.
    """
    if not has_tool("RNAhybrid"):
        raise RuntimeError(
            "RNAhybrid not found in PATH. "
            "Install via conda (`conda install -c bioconda rnahybrid`) before running target prediction."
        )
    if not query_fasta.exists() or not target_fasta.exists():
        raise FileNotFoundError("Presumptive smithRNA FASTA and/or nuclear transcriptome FASTA not found.")

    ensure_dir(out_dir)
    clean_q, q_map = _write_sanitized_fasta(query_fasta, out_dir / "_tmp_queries.fa", "Q")
    clean_t, t_map = _write_sanitized_fasta(target_fasta, out_dir / "_tmp_targets.fa", "T")

    if not q_map:
        raise ValueError("Presumptive smithRNA FASTA is empty.")
    if not t_map:
        raise ValueError("Nuclear transcriptome / UTR FASTA is empty.")

    # Dynamically set -m (max target length) and -n (max query length) so RNAhybrid never skips long UTRs (>2000 nt)
    max_t_len = max((len(s) for _, s in read_fasta(clean_t)), default=2000)
    max_q_len = max((len(s) for _, s in read_fasta(clean_q)), default=30)

    raw_out = out_dir / "rnahybrid_raw.txt"
    # "calibrate": xi/theta of each query from RNAcalibrate on these targets (one RNAhybrid run per
    # query); otherwise a built-in distribution name (3utr_human, 3utr_fly, 3utr_worm)
    # a query without a valid fit (too few hits with the seed) is calibrated again without the seed
    # constraint, then falls back to the built-in distribution `fallback`
    calib, model = {}, {}
    if distribution == "calibrate":
        seed_arg = f"{int(seed_start)},{int(seed_end)}" if enforce_seed else None
        calib = calibrate_rnahybrid(clean_q, clean_t, out_dir, seed=seed_arg, log_fn=log_fn)
        model = {q: "calibrated (RNAcalibrate" + (", seed)" if seed_arg else ")") for q in calib}
        qs_all = [(fasta_id_from_header(h), s) for h, s in read_fasta(clean_q)]
        miss = [(q, s) for q, s in qs_all if q not in calib]
        if miss and seed_arg:
            sub = out_dir / "_calib_retry.fa"
            write_fasta(miss, sub)
            more = calibrate_rnahybrid(sub, clean_t, out_dir, seed=None, log_fn=log_fn)
            sub.unlink(missing_ok=True)
            calib.update(more)
            model.update({q: "calibrated (RNAcalibrate, no seed)" for q in more})
        left = [q for q, _ in qs_all if q not in calib]
        if left and log_fn:
            log_fn(f"RNAhybrid p-values: no calibration for {len(left)} smithRNA(s); "
                   f"using the built-in {fallback} distribution for them.")
    base = [
        "RNAhybrid",
        "-c",
        "-m",
        str(max(5000, max_t_len + 100)),
        "-n",
        str(max(50, max_q_len + 10)),
        "-e",
        str(float(max_mfe)),
        "-p",
        str(float(max_pvalue)),
        "-b",
        str(max(1, int(hits_per_target))),
        "-u",
        str(max(0, int(max_loop))),
        "-v",
        str(max(0, int(max_loop))),
    ]
    if enforce_seed:
        base += ["-f", f"{int(seed_start)},{int(seed_end)}"]

    try:
        text = ""
        if calib:
            qs = read_fasta(clean_q)
            for qid, qseq in qs:
                qid = fasta_id_from_header(qid)
                one = out_dir / f"_q_{qid}.fa"
                write_fasta([(qid, qseq)], one)
                xi, theta = calib.get(qid, (None, None))
                dist = ["-d", f"{xi},{theta}"] if xi is not None else ["-s", fallback]
                model.setdefault(qid, fallback)
                part = out_dir / f"_rh_{qid}.txt"
                run_command(base + dist + ["-q", str(one), "-t", str(clean_t)], stdout_path=part,
                            log_fn=log_fn, check=True)
                text += part.read_text(encoding="utf-8", errors="replace") + "\n"
                one.unlink(missing_ok=True)
                part.unlink(missing_ok=True)
            raw_out.write_text(text)
        else:
            dist = fallback if distribution == "calibrate" else distribution
            run_command(base + ["-s", dist, "-q", str(clean_q), "-t", str(clean_t)], stdout_path=raw_out,
                        log_fn=log_fn, check=True)
            text = raw_out.read_text(encoding="utf-8", errors="replace") if raw_out.exists() else ""
        rows = parse_rnahybrid_compact(text, t_map, q_map)
        back = {v[0]: k for k, v in q_map.items()}            # original id -> Q000001
        for r in rows:
            r["pvalue_model"] = model.get(back.get(r.get("cluster_id"), ""),
                                          fallback if distribution == "calibrate" else distribution)
    finally:
        clean_q.unlink(missing_ok=True)
        clean_t.unlink(missing_ok=True)

    rows.sort(key=lambda r: (r["energy"], r["pvalue"]))
    return rows


def parse_miranda_output(
    miranda_text: str,
    target_map: dict[str, tuple[str, str]],
    query_map: dict[str, tuple[str, str]],
) -> list[dict]:
    """
    Faz parsing das linhas de resultado `>query\ttarget\tscore\tenergy\t...` do miRanda.
    """
    rows: list[dict] = []
    for raw in miranda_text.splitlines():
        line = raw.strip()
        if not line.startswith(">") or line.startswith(">>"):
            continue
        parts = line[1:].split("\t")
        if len(parts) < 6:
            continue
        q_safe, t_safe = parts[0].strip(), parts[1].strip()
        if q_safe not in query_map or t_safe not in target_map:
            continue
        try:
            score = float(parts[2])
            energy = float(parts[3])
            pos_str = parts[5].strip().split()[0]
            pos = int(pos_str) if pos_str.isdigit() else 0
        except ValueError:
            continue
        t_short, t_full = target_map[t_safe]
        q_short, _ = query_map[q_safe]
        rows.append(
            {
                "cluster_id": q_short,
                "target_id": t_short,
                "target_description": t_full,
                "energy": energy,
                "score": score,
                "pvalue": None,
                "position": pos,
                "tool": "miRanda",
            }
        )
    return rows


def predict_targets_miranda(
    query_fasta: Path,
    target_fasta: Path,
    out_dir: Path,
    min_score: float = 140.0,
    max_mfe: float = -20.0,
    strict_seed: bool = True,
    log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    """Executa miRanda para predição de alvos nucleares (alternativa ao RNAhybrid)."""
    if not has_tool("miranda"):
        raise RuntimeError(
            "miRanda not found in PATH. "
            "Install via conda (`conda install -c bioconda miranda`) or choose RNAhybrid / PITA."
        )

    ensure_dir(out_dir)
    clean_q, q_map = _write_sanitized_fasta(query_fasta, out_dir / "_tmp_queries.fa", "Q")
    clean_t, t_map = _write_sanitized_fasta(target_fasta, out_dir / "_tmp_targets.fa", "T")
    raw_out = out_dir / "miranda_raw.txt"

    cmd = [
        "miranda",
        str(clean_q),
        str(clean_t),
        "-sc",
        str(float(min_score)),
        "-en",
        str(float(max_mfe)),
        "-out",
        str(raw_out),
    ]
    if strict_seed:
        cmd.append("-strict")

    try:
        run_command(cmd, log_fn=log_fn, check=True)
        text = raw_out.read_text(encoding="utf-8", errors="replace") if raw_out.exists() else ""
        rows = parse_miranda_output(text, t_map, q_map)
    finally:
        clean_q.unlink(missing_ok=True)
        clean_t.unlink(missing_ok=True)

    rows.sort(key=lambda r: (r["energy"], -(r.get("score") or 0.0)))
    return rows


# -------------------------
# 3. Predição via PITA (ΔΔG — SmithHunter oficial) & Consenso Multi-Ferramentas
# -------------------------
def parse_pita_output(
    pita_text: str,
    target_map: dict[str, tuple[str, str]],
    query_map: dict[str, tuple[str, str]],
    max_ddg: float | None = None,
    max_mfe: float | None = None,
) -> list[dict]:
    """
    Faz parsing da tabela `_pita_results.tab` gerada pelo PITA:
    UTR | microRNA | Start | End | Seed | dGduplex | dGopen | ddG
    """
    rows: list[dict] = []
    for line_idx, raw in enumerate(pita_text.splitlines()):
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if line_idx == 0 and parts[0].upper() == "UTR":
            continue
        if len(parts) < 8:
            continue
        t_safe, q_safe = parts[0].strip(), parts[1].strip()
        if t_safe not in target_map or q_safe not in query_map:
            continue
        try:
            start_pos = int(float(parts[2]))
            seed_type = parts[4].strip()
            dg_duplex = float(parts[5])
            dg_open = float(parts[6])
            ddg = float(parts[7])
        except ValueError:
            continue
        if max_ddg is not None and ddg > max_ddg:
            continue
        if max_mfe is not None and dg_duplex > max_mfe:
            continue
        t_short, t_full = target_map[t_safe]
        q_short, _ = query_map[q_safe]
        rows.append(
            {
                "cluster_id": q_short,
                "target_id": t_short,
                "target_description": t_full,
                "energy": dg_duplex,
                "dg_open": dg_open,
                "ddg": ddg,
                "seed_type": seed_type,
                "pvalue": None,
                "position": start_pos,
                "tool": "PITA",
            }
        )
    rows.sort(key=lambda r: (r["ddg"], r["energy"]))
    return rows


def predict_targets_pita(
    query_fasta: Path,
    target_fasta: Path,
    out_dir: Path,
    max_ddg: float = -10.0,
    max_mfe: float = -15.0,
    flank_up: int = 3,
    flank_down: int = 15,
    seed_lengths: str = "6-8",
    log_fn: Callable[[str], None] | None = None,
) -> list[dict]:
    """
    Executa PITA (`pita_prediction.pl`) avaliando estabilidade do duplex (ΔGduplex)
    e energia de abertura da estrutura secundária do mRNA alvo (ΔΔG = ΔGduplex - ΔGopen).
    """
    pita_bin = "pita_prediction.pl" if has_tool("pita_prediction.pl") else ("pita" if has_tool("pita") else None)
    if pita_bin is None:
        raise RuntimeError(
            "PITA (`pita_prediction.pl`) not found in PATH. "
            "Install PITA (Segal Lab / SmithHunter env) or select RNAhybrid / miRanda."
        )
    if not query_fasta.exists() or not target_fasta.exists():
        raise FileNotFoundError("Presumptive smithRNA FASTA and/or nuclear UTR FASTA not found.")

    ensure_dir(out_dir)
    clean_q, q_map = _write_sanitized_fasta(query_fasta, out_dir / "_tmp_pita_q.fa", "Q")
    clean_t, t_map = _write_sanitized_fasta(target_fasta, out_dir / "_tmp_pita_t.fa", "T")
    prefix = out_dir / "pita_run"

    cmd = [
        pita_bin,
        "-utr",
        str(clean_t),
        "-mir",
        str(clean_q),
        "-prefix",
        str(prefix),
        "-flank_up",
        str(int(flank_up)),
        "-flank_down",
        str(int(flank_down)),
        "-l",
        str(seed_lengths),
    ]
    try:
        run_command(cmd, cwd=out_dir, log_fn=log_fn, check=True)
        res_tab = out_dir / "pita_run_pita_results.tab"
        if not res_tab.exists():
            # Algumas versões salvam em prefix + "_pita_results_targets.tab"
            alt = out_dir / "pita_run_pita_results_targets.tab"
            res_tab = alt if alt.exists() else res_tab
        text = res_tab.read_text(encoding="utf-8", errors="replace") if res_tab.exists() else ""
        rows = parse_pita_output(text, t_map, q_map, max_ddg=max_ddg, max_mfe=max_mfe)
    finally:
        clean_q.unlink(missing_ok=True)
        clean_t.unlink(missing_ok=True)

    return rows


def compute_target_consensus(
    preds_by_tool: dict[str, list[dict]],
    min_tools: int = 2,
    window: int = 20,
) -> list[dict]:
    """
    Sites predicted by at least `min_tools` tools for the same smithRNA and target, at positions
    within `window` nt of each other (the same site, not just the same gene).
    """
    sites: dict[tuple[str, str], list[tuple[int, str, dict]]] = defaultdict(list)
    for tool_name, rows in preds_by_tool.items():
        for r in rows:
            cid, tid = str(r.get("cluster_id", "")), str(r.get("target_id", ""))
            if not cid or not tid or r.get("position") in (None, ""):
                continue
            sites[(cid, tid)].append((int(r["position"]), tool_name, r))

    out: list[dict] = []
    for (cid, tid), lst in sites.items():
        lst.sort(key=lambda x: x[0])
        groups, cur = [], [lst[0]]
        for item in lst[1:]:
            if item[0] - cur[-1][0] <= window:
                cur.append(item)
            else:
                groups.append(cur)
                cur = [item]
        groups.append(cur)
        for g in groups:
            tools = sorted({t for _, t, _ in g})
            if len(tools) < max(1, int(min_tools)):
                continue
            rows = [r for _, _, r in g]
            num = lambda k, f: (f(float(r[k]) for r in rows if r.get(k) not in (None, "")) if
                                any(r.get(k) not in (None, "") for r in rows) else None)
            best = min(rows, key=lambda r: float(r["energy"]) if r.get("energy") not in (None, "") else 0.0)
            out.append({"cluster_id": cid, "target_id": tid,
                        "target_description": best.get("target_description", tid),
                        "position": best.get("position"), "positions": ";".join(f"{t}:{p}" for p, t, _ in g),
                        "energy": num("energy", min), "ddg": num("ddg", min), "pvalue": num("pvalue", min),
                        "score": num("score", max), "n_tools": len(tools), "tool": "+".join(tools)})
    out.sort(key=lambda r: (-r["n_tools"], r["energy"] if r["energy"] is not None else 0.0))
    return out


# -------------------------
# 4. Alinhamento Base-a-Base do Duplex (Região Seed 2-8)
# -------------------------
_WC_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G")}
_WOBBLE_PAIRS = {("G", "U"), ("U", "G")}


def build_seed_duplex_alignment(
    smith_seq: str,
    target_seq: str,
    position_1based: int,
    seed_start: int = 2,
    seed_end: int = 8,
) -> dict:
    """
    Constrói o alinhamento visual base-a-base entre o alvo nuclear (5'->3') e o smithRNA (3'<-5')
    na janela em torno de `position_1based`, priorizando o pareamento da região seed (nt 2-8).
    """
    mir = dna_to_rna(smith_seq.strip())
    tgt = dna_to_rna(target_seq.strip())
    L = len(mir)
    if L == 0 or not tgt:
        return {}

    mir_3to5 = mir[::-1]
    # Posições 1-based do smithRNA na ordem 3'->5': o índice i corresponde à posição (L - i) do smithRNA (5'->3')
    approx_start = max(0, int(position_1based) - 1)
    lo = max(0, approx_start - 12)
    hi = min(max(0, len(tgt) - L), approx_start + 12)

    best_score = -1e9
    best_offset = min(approx_start, max(0, len(tgt) - L))
    for off in range(lo, hi + 1):
        sub = tgt[off : off + L]
        if len(sub) < L:
            continue
        score = 0.0
        for i in range(L):
            mir_pos_5p = L - i  # 1 = 5' end do smithRNA
            in_seed = seed_start <= mir_pos_5p <= seed_end
            w = 3.0 if in_seed else 1.0
            pair = (sub[i], mir_3to5[i])
            if pair in _WC_PAIRS:
                score += 2.0 * w
            elif pair in _WOBBLE_PAIRS:
                score += 1.0 * w
            else:
                score -= 0.5 * w
        if score > best_score:
            best_score = score
            best_offset = off

    # Extrai janela com 3 nt de contexto em cada extremidade do alvo
    pad_l = min(3, best_offset)
    win_start = best_offset - pad_l
    win_end = min(len(tgt), best_offset + L + 3)
    target_win = tgt[win_start:win_end]

    aligned_mir = (" " * pad_l) + mir_3to5 + (" " * max(0, (win_end - (best_offset + L))))
    bonds: list[str] = []
    seed_flags: list[bool] = []
    seed_matches = 0
    total_matches = 0

    for idx_col in range(len(target_win)):
        mir_idx = idx_col - pad_l
        if 0 <= mir_idx < L:
            mir_pos_5p = L - mir_idx
            in_seed = seed_start <= mir_pos_5p <= seed_end
            seed_flags.append(in_seed)
            pair = (target_win[idx_col], mir_3to5[mir_idx])
            if pair in _WC_PAIRS:
                bonds.append("|")
                total_matches += 1
                if in_seed:
                    seed_matches += 1
            elif pair in _WOBBLE_PAIRS:
                bonds.append(":")
                total_matches += 1
                if in_seed:
                    seed_matches += 1
            else:
                bonds.append(" ")
        else:
            seed_flags.append(False)
            bonds.append(" ")

    return {
        "target_window": target_win,
        "mir_3to5_aligned": aligned_mir,
        "bonds": "".join(bonds),
        "seed_flags": seed_flags,
        "target_start_1based": win_start + 1,
        "target_end_1based": win_end,
        "seed_matches": seed_matches,
        "seed_len": seed_end - seed_start + 1,
        "total_matches": total_matches,
        "mir_len": L,
    }


def filter_candidate_smithrnas(
    presumptive_fasta: Path,
    predictions: list[dict],
    out_fasta: Path,
    max_mfe: float | None = None,
    max_pvalue: float | None = None,
) -> tuple[Path, list[dict], int]:
    """
    Filtra predições por energia livre (MFE) e p-value, e grava apenas os
    smithRNAs candidatos que possuem ao menos 1 alvo nuclear válido.
    """
    filtered_preds: list[dict] = []
    valid_ids: set[str] = set()

    for row in predictions:
        tid = row.get("target_id")
        if not tid:
            continue
        energy = row.get("energy")
        pval = row.get("pvalue")
        if max_mfe is not None and energy is not None and float(energy) > max_mfe:
            continue
        if max_pvalue is not None and pval is not None and float(pval) > max_pvalue:
            continue
        filtered_preds.append(row)
        valid_ids.add(str(row["cluster_id"]))

    recs = read_fasta(presumptive_fasta)
    kept = [(h, s) for h, s in recs if fasta_id_from_header(h) in valid_ids]
    write_fasta(kept, out_fasta)
    return out_fasta, filtered_preds, len(kept)
