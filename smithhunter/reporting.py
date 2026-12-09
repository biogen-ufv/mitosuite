"""Reproducibility report of a SmithHunter job (Markdown + HTML): what was run, with which parameters and
results, a draft Materials and Methods, the software found and every output file."""
from __future__ import annotations

import csv
import html
import time
from pathlib import Path

from . import __version__
from .config import detect_tools


def _rows(path: Path, n: int = 15) -> tuple[list[str], list[list[str]]]:
    if not path.exists() or path.stat().st_size == 0:
        return [], []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        r = csv.reader(fh)
        head = next(r, [])
        body = [row for _, row in zip(range(n), r)]
    keep = [i for i, h in enumerate(head) if h not in ("precursor_seq", "structure", "seq_counts")][:12]
    return [head[i] for i in keep], [[row[i] if i < len(row) else "" for i in keep] for row in body]


def _count(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8", errors="replace") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def methods_text(s: dict) -> str:
    st = s.get("stages", {})
    p = s.get("params", {})
    pre, mp, di = st.get("preprocess", {}).get("params", {}), st.get("map", {}), st.get("discovery", {})
    n = len(s.get("samples", []))
    parts = [
        f"Mitochondrial small RNAs (smithRNAs) were identified with the SmithHunter workflow (Marturano et al. 2024, "
        f"BMC Bioinformatics) as implemented in MitoSuite (SmithHunter module v{__version__}). "]
    if s.get("input_mode") == "bam":
        parts.append(f"Pre-aligned small RNA-seq libraries ({n}) were used. ")
    else:
        parts.append(
            f"The 3' adapter ({pre.get('adapter', p.get('adapter'))}) was removed from {n} small RNA-seq libraries "
            f"with {pre.get('trim_tool', 'cutadapt')} (Martin 2011), trimming 3' bases below Phred "
            f"{pre.get('min_qual', 20)} and keeping reads of {pre.get('min_len', 18)}–{pre.get('max_len', 30)} nt. ")
        mpp = mp.get("params", {})
        parts.append(
            ("Reads aligning to the nuclear genome were discarded (NUMT filter) and the remaining reads " if
             mp.get("nuclear_filter") else "Reads ")
            + f"were aligned with Bowtie2 (Langmead & Salzberg 2012; {mpp.get('align_mode', 'end-to-end')} mode, "
              f"seed length {mpp.get('seed_len', 16)}, {mpp.get('mismatches', 1)} seed mismatch(es), best "
              f"alignment per read) to the mitochondrial genome ({s.get('mito_id', '')}, {s.get('mito_length', '')} "
              f"bp) extended by 100 bp of its start, so that reads across the origin of the circular molecule were "
              f"kept; alignments were then folded back onto genome coordinates. ")
    dp = di.get("params", {})
    parts.append(
        f"Strand-specific clusters were built around the most frequent 5' end, and a cluster was kept as a "
        f"smithRNA when it had at least {dp.get('min_total_reads', 20)} reads, at least "
        f"{dp.get('min_reads_per_rep', 5)} reads in at least {dp.get('min_replicates', 2)} libraries, at least "
        f"{dp.get('min_5p_conservation', 0.7):.0%} of the reads sharing the 5' end and "
        f"{dp.get('min_3p_conservation', 0.4):.0%} sharing the 3' end (±{dp.get('boundary_tol', 2)} nt), and a "
        f"representative length of {dp.get('smith_min_len', 18)}–{dp.get('smith_max_len', 30)} nt"
        f" ({di.get('n_smithrnas', '?')} of {di.get('n_clusters', '?')} clusters). ")
    if st.get("precursors"):
        pp = st["precursors"].get("params", {})
        parts.append(f"Precursors ({pp.get('flank_up', 50)} nt upstream and {pp.get('flank_down', 50)} nt downstream, "
                     f"circular) were folded with RNAfold (ViennaRNA; Lorenz et al. 2011); hairpin-like precursors "
                     f"had MFE ≤ {pp.get('hairpin_max_mfe', -15)} kcal/mol and ≥ "
                     f"{pp.get('hairpin_min_paired', 0.5):.0%} of the mature region paired. ")
    tg = st.get("targets", {})
    if tg and not tg.get("skipped"):
        tp = tg.get("params", {})
        tools = tp.get("target_tools", [])
        txt = f"Nuclear target sites were predicted on the 3'UTRs supplied with {', '.join(tools)}"
        if "RNAhybrid" in tools:
            txt += (" (RNAhybrid, Rehmsmeier et al. 2004: p-values from extreme-value parameters fitted by "
                    "RNAcalibrate on the same 3'UTRs" if tp.get("rnahybrid_distribution") == "calibrate" else
                    f" (RNAhybrid: {tp.get('rnahybrid_distribution')} distribution") + \
                   f", p ≤ {tp.get('rnahybrid_max_p')})"
        if "miRanda" in tools:
            txt += f"; miRanda (Enright et al. 2003; score ≥ {tp.get('miranda_min_score')})"
        txt += f", with duplex energy ≤ {tp.get('max_mfe')} kcal/mol"
        txt += " and Watson–Crick pairing of seed nucleotides 2–8" if tp.get("seed_2_8") else ""
        if len(tools) > 1:
            txt += (f"; a site was retained when at least {tp.get('consensus_min_tools', 2)} predictors placed it "
                    "within 20 nt on the same transcript")
        parts.append(txt + ". ")
    q = st.get("quant", {})
    if q:
        qp = q.get("params", {})
        parts.append("Reads were counted per smithRNA (at least half of the read inside the cluster, same strand) "
                     f"and normalised to reads per million {'trimmed reads' if qp.get('rpm_basis') == 'library' else 'reads mapped to the mitochondrial genome'}. ")
        if q.get("has_de"):
            parts.append(("Differential abundance was tested with PyDESeq2 (negative binomial Wald test)" if
                          qp.get("de_engine") == "pydeseq2" else "Differential abundance was tested with Welch's "
                          "t-test on log2(RPM+1)") + " with Benjamini–Hochberg correction. ")
    return "".join(parts)


def write_report(d: Path) -> tuple[Path, Path]:
    from .pipeline import load_summary
    d = Path(d)
    s = load_summary(d)
    out = d / "results" / "report"
    out.mkdir(parents=True, exist_ok=True)
    r = d / "results"
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    counts = [
        ("Mitochondrial clusters", _count(r / "discovery" / "clusters_all.csv")),
        ("smithRNAs passing the SmithHunter filters", _count(r / "discovery" / "smithrnas.csv")),
        ("Precursors folded (RNAfold)", _count(r / "precursors" / "precursor_folding.csv")),
        ("Hairpin-like precursors", s.get("n_hairpins")),
        ("smithRNA → nuclear target interactions", _count(r / "targets" / "target_predictions.csv")),
        ("Candidate smithRNAs (with targets)", s.get("n_candidates")),
        ("Convergent nuclear targets (≥2 smithRNAs)", _count(r / "targets" / "convergent_nuclear_targets.csv")),
        ("Recurrent mismatch sites (possible editing)", _count(r / "discovery" / "mismatches.csv")),
        ("Enriched GO / KEGG / Reactome terms", _count(r / "go" / "go_enrichment.csv")),
        ("miRBase seed similarity hits", _count(r / "mirbase" / "mirbase_seed_similarity.csv")),
        ("Nuclear RNA-seq pairs", _count(r / "rnaseq" / "rnaseq_inverse_correlation.csv")),
        ("Cross-species comparisons", _count(r / "cross" / "cross_species_conservation.csv")),
        ("Stem-loop RT-qPCR primer sets", _count(r / "primers" / "stem_loop_rt_qpcr_primers.csv")),
    ]
    tools = detect_tools()
    files = sorted(str(p.relative_to(r)) for p in r.rglob("*") if p.is_file() and "report" not in p.parts
                   and not p.name.endswith((".bt2", ".bai", ".sam")) and "trimmed" not in p.parts)
    methods = methods_text(s)
    stages = s.get("stages", {})
    samples = s.get("samples", [])

    md = [f"# SmithHunter reproducibility report — {d.name}", "",
          f"- Generated: {now}", f"- Mitochondrial genome: {s.get('mito_id', '')} ({s.get('mito_length', '')} bp)",
          f"- Libraries ({len(samples)}): {', '.join(samples)}", "", "## 1. Summary", "", "| Stage | Count |",
          "|---|---|"]
    md += [f"| {k} | {'—' if v is None else v} |" for k, v in counts]
    md += ["", "## 2. Draft Materials and Methods", "", methods, "", "## 3. Parameters of each stage", ""]
    for name, info in stages.items():
        if info.get("params"):
            md.append(f"- **{name}**: " + "; ".join(f"{k} = {v}" for k, v in info["params"].items()))
    md += ["", "## 4. Software", "", "| Tool | Status | Path |", "|---|---|---|"]
    md += [f"| {t.name} | {'available' if t.path else 'missing'} | `{t.path or '-'}` |" for t in tools]
    md += ["", "## 5. Output files (paths inside the results zip)", ""] + [f"- `{f}`" for f in files]
    md_path = out / "SmithHunter_Report.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    def table(head, rows):
        if not head:
            return "<p><em>Not run.</em></p>"
        th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
        return "<table><thead><tr>" + th + "</tr></thead><tbody>" + "".join(
            "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows) + "</tbody></table>"

    figs = "".join(f"<li>{html.escape(f['title'])} — <code>figures/{html.escape(Path(f['png']).name)}</code> "
                   f"(also .svg, .pdf)</li>" for f in s.get("figures", []))
    prm = "".join(f"<li><b>{html.escape(n)}</b>: " + html.escape("; ".join(f"{k} = {v}" for k, v in
                                                                         i["params"].items())) + "</li>"
                  for n, i in stages.items() if i.get("params"))
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SmithHunter report — {html.escape(d.name)}</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", Roboto, sans-serif; color: #0f172a; max-width: 1100px; margin: 28px auto;
       padding: 0 20px; line-height: 1.55; }}
h1 {{ color: #1e3a8a; border-bottom: 2px solid #cbd5e1; padding-bottom: 8px; }}
h2 {{ margin-top: 28px; border-left: 4px solid #2563eb; padding-left: 10px; }}
.meta {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 18px; }}
.methods {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 14px 18px; border-radius: 6px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: .88rem; }}
th, td {{ border: 1px solid #cbd5e1; padding: 6px 9px; text-align: left; }} th {{ background: #f1f5f9; }}
code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }}
</style></head><body>
<h1>SmithHunter reproducibility report</h1>
<div class="meta"><b>Job:</b> <code>{html.escape(d.name)}</code> · <b>Generated:</b> {now}<br>
<b>Mitochondrial genome:</b> {html.escape(str(s.get('mito_id', '')))} ({s.get('mito_length', '')} bp)<br>
<b>Libraries ({len(samples)}):</b> {html.escape(', '.join(samples))}</div>
<h2>1. Summary</h2>
<table><thead><tr><th>Stage</th><th>Count</th></tr></thead><tbody>
{''.join(f'<tr><td>{html.escape(k)}</td><td>{"—" if v is None else v}</td></tr>' for k, v in counts)}
</tbody></table>
<h2>2. Draft Materials and Methods</h2><div class="methods">{html.escape(methods)}</div>
<h2>3. Parameters of each stage</h2><ul>{prm}</ul>
<h2>4. smithRNAs (first rows)</h2>{table(*_rows(r / 'discovery' / 'smithrnas.csv'))}
<h2>5. Predicted nuclear targets (first rows)</h2>{table(*_rows(r / 'targets' / 'target_predictions.csv'))}
<h2>6. Figures (600 DPI PNG, SVG, PDF)</h2><ul>{figs or '<li>None.</li>'}</ul>
<h2>7. Software</h2>
<table><thead><tr><th>Tool</th><th>Status</th><th>Path</th></tr></thead><tbody>
{''.join(f'<tr><td>{html.escape(t.name)}</td><td>{"available" if t.path else "missing"}</td><td><code>{html.escape(t.path or "-")}</code></td></tr>' for t in tools)}
</tbody></table>
<h2>8. Output files</h2><ul>{''.join(f'<li><code>{html.escape(f)}</code></li>' for f in files)}</ul>
</body></html>
"""
    html_path = out / "SmithHunter_Report.html"
    html_path.write_text(page, encoding="utf-8")
    return md_path, html_path
