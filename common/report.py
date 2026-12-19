"""Consolidated mitogenome report (HTML, PDF and Excel) for a set of annotated GenBank records.

Sections: summary per genome, nucleotide composition per region, gene order, then per genome the
circular map, the gene table (codons, anticodons, spacers/overlaps) and, optionally, the tRNA and
rRNA secondary structures; RSCU table and methods/versions at the end. Everything is computed
from the GenBank records, so it works for The One RingMap results, NCBI downloads and uploads alike.
"""
from __future__ import annotations

import base64
import glob
import html
import io
import os
import subprocess
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from Bio.Data import CodonTable

from common.genes import feature_name, infer_leu_ser_anticodons
from common.version import __version__

STANDARD_37 = (["ND1", "ND2", "ND3", "ND4", "ND4L", "ND5", "ND6", "COX1", "COX2", "COX3",
                "ATP6", "ATP8", "CYTB", "rrnS", "rrnL"] +
               ["trn" + a for a in "ACDEFGHIKMNPQRVWY"] + ["trnL1", "trnL2", "trnS1", "trnS2"])


# ------------------------------------------------------------- helpers ---- #
def _span(f, L: int) -> tuple[int, int, int]:
    """(start 1-based, end 1-based, strand) along the gene's 5'->3' extent; joins across the
    origin give start > end."""
    parts = list(f.location.parts)
    if f.location.strand == -1:
        parts = parts[::-1]
    if len(parts) > 1 and f.location.strand == -1:
        return int(parts[-1].start) + 1, int(parts[0].end), -1
    return int(parts[0].start) + 1, int(parts[-1].end), f.location.strand or 1


def _comp(seq: str) -> dict:
    s = seq.upper()
    n = {b: s.count(b) for b in "ACGT"}
    tot = sum(n.values()) or 1
    a, t, g, c = n["A"], n["T"], n["G"], n["C"]
    return {"length": len(seq), "A%": 100 * a / tot, "T%": 100 * t / tot, "G%": 100 * g / tot,
            "C%": 100 * c / tot, "AT%": 100 * (a + t) / tot,
            "AT-skew": (a - t) / (a + t) if a + t else 0.0, "GC-skew": (g - c) / (g + c) if g + c else 0.0}


def gcode_of(rec, default: int = 2) -> int:
    for f in rec.features:
        if f.type == "CDS" and "transl_table" in f.qualifiers:
            return int(f.qualifiers["transl_table"][0])
    return default


def genes(rec) -> list[dict]:
    """Gene rows (CDS, tRNA, rRNA, control region) sorted by position, with spacers/overlaps."""
    L = len(rec.seq)
    rows = []
    infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say
    for f in rec.features:
        if f.type not in ("CDS", "tRNA", "rRNA", "D-loop", "misc_feature", "rep_origin"):
            continue
        name = feature_name(f)
        if f.type in ("misc_feature", "rep_origin") and name != "CR":
            continue
        typ = "CR" if name == "CR" or f.type == "D-loop" else f.type
        s, e, strand = _span(f, L)
        seq = str(f.extract(rec.seq)).upper()
        r = {"gene": name if typ != "CR" else "control region", "type": typ, "start": s, "end": e,
             "strand": "+" if strand == 1 else "-", "length": len(seq), "_seq": seq}
        if typ == "CDS":
            r["start codon"] = seq[:3]
            tail = len(seq) % 3
            r["stop codon"] = seq[-3:] if tail == 0 else seq[-tail:] + "-" * (3 - tail)
        if typ == "tRNA":
            ac = f.qualifiers.get("anticodon", [""])[0]
            r["anticodon"] = ac.split("seq:")[-1].rstrip(")").upper().replace("U", "T") if "seq:" in ac else ""
            if name in ("trnL", "trnS") and r["anticodon"]:
                # Leu: L1 reads CUN (anticodon NAG), L2 reads UUR (YAA); Ser: S1 reads AGN (NCU), S2 reads UCN (NGA)
                a = r["anticodon"]
                if name == "trnL":
                    r["gene"] = "trnL1" if a.endswith("AG") else "trnL2" if a.endswith("AA") else name
                else:
                    r["gene"] = "trnS1" if a.endswith("CT") else "trnS2" if a.endswith("GA") else name
        rows.append(r)
    rows.sort(key=lambda r: (r["start"], -r["length"]))
    coding = [r for r in rows if r["type"] != "CR"]
    for i, r in enumerate(coding):
        nxt = coding[(i + 1) % len(coding)]
        end = r["end"] if r["start"] <= r["end"] else r["end"] + L
        start_next = nxt["start"] + (L if i == len(coding) - 1 else 0)
        r["spacer(+)/overlap(-)"] = start_next - end - 1
    return rows


def gene_table(rec) -> pd.DataFrame:
    cols = ["gene", "type", "start", "end", "strand", "length", "start codon", "stop codon", "anticodon",
            "spacer(+)/overlap(-)"]
    df = pd.DataFrame(genes(rec))
    df = df[[c for c in cols if c in df]]
    if "spacer(+)/overlap(-)" in df:
        df["spacer(+)/overlap(-)"] = [("" if pd.isna(v) else int(v)) for v in df["spacer(+)/overlap(-)"]]
    return df.fillna("")


def composition(rec) -> pd.DataFrame:
    """Composition of the whole genome and of each region class (the classic mitogenome table)."""
    gl = genes(rec)
    out = [{"region": "whole genome", **_comp(str(rec.seq))}]
    pcg = [g for g in gl if g["type"] == "CDS"]
    if pcg:
        cat = "".join(g["_seq"] for g in pcg)
        out.append({"region": "PCGs", **_comp(cat)})
        for k in range(3):
            out.append({"region": f"PCGs codon position {k + 1}",
                        **_comp("".join(g["_seq"][k::3] for g in pcg))})
        for strand in "+-":
            sub = [g for g in pcg if g["strand"] == strand]
            if sub:
                out.append({"region": f"PCGs on the {strand} strand", **_comp("".join(g["_seq"] for g in sub))})
    for typ, lab in (("rRNA", "rRNAs"), ("tRNA", "tRNAs"), ("CR", "control region(s)")):
        sub = [g for g in gl if g["type"] == typ]
        if sub:
            out.append({"region": lab, **_comp("".join(g["_seq"] for g in sub))})
    return pd.DataFrame(out)


def rscu(rec, gcode: int) -> pd.Series:
    table = CodonTable.unambiguous_dna_by_id[gcode]
    syn = {}
    for cod, aa in table.forward_table.items():
        syn.setdefault(aa, []).append(cod)
    cnt = Counter()
    for g in genes(rec):
        if g["type"] == "CDS":
            s = g["_seq"]
            for i in range(0, len(s) - len(s) % 3 - 3, 3):        # without the stop codon
                cnt[s[i:i + 3]] += 1
    out = {}
    for aa, cods in syn.items():
        tot = sum(cnt[c] for c in cods)
        for c in cods:
            out[(aa, c)] = (cnt[c] * len(cods) / tot) if tot else 0.0
    return pd.Series(out).sort_index()


def _present(gl) -> set[str]:
    """Gene names present; unnumbered trnL/trnS (no anticodon) fill L1/L2, S1/S2 by count."""
    names = Counter(g["gene"] for g in gl)
    have = set(names)
    for aa in "LS":
        free = names.get(f"trn{aa}", 0)
        for k in (f"trn{aa}1", f"trn{aa}2"):
            if k not in have and free:
                have.add(k)
                free -= 1
    return have


def summary_row(rec) -> dict:
    gl = genes(rec)
    names = _present(gl)
    c = _comp(str(rec.seq))
    crs = [g["length"] for g in gl if g["type"] == "CR"]
    return {"ID": rec.id, "organism": rec.annotations.get("organism", ""), "length (bp)": len(rec.seq),
            "AT%": round(c["AT%"], 2), "AT-skew": round(c["AT-skew"], 3), "GC-skew": round(c["GC-skew"], 3),
            "PCGs": sum(g["type"] == "CDS" for g in gl), "tRNAs": sum(g["type"] == "tRNA" for g in gl),
            "rRNAs": sum(g["type"] == "rRNA" for g in gl),
            "control region (bp)": "; ".join(map(str, crs)) or "-",
            "missing (of 37)": ", ".join(g for g in STANDARD_37 if g not in names) or "-"}


# ----------------------------------------------------------- figures ------ #
def _fig_b64(fig, fmt="png", dpi=300) -> str:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=dpi, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def circular_map_b64(rec) -> str | None:
    """PNG (base64) of The One RingMap-style circular map drawn from a GenBank record."""
    try:
        from ringmap import mapplot
        from ringmap.features import Feature
    except ImportError:
        return None
    if not mapplot.available():
        return None
    L = len(rec.seq)
    feats = []
    for g in genes(rec):
        kind = "D-loop" if g["type"] == "CR" else g["type"]
        start0 = g["start"] - 1
        length = (g["end"] - g["start"] + 1) if g["start"] <= g["end"] else (L - g["start"] + 1 + g["end"])
        feats.append(Feature(kind, "control region" if kind == "D-loop" else g["gene"], start0, length,
                             1 if g["strand"] == "+" else -1))
    ann = SimpleNamespace(seq=str(rec.seq), seq_id=rec.id, features=feats,
                          params=SimpleNamespace(organism=rec.annotations.get("organism", "")))
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "m.png"
        try:
            mapplot.circular_map(ann, png=png, dpi=300, size=9)
        except Exception:
            return None
        return base64.b64encode(png.read_bytes()).decode() if png.exists() else None


def gene_order_b64(records) -> str | None:
    try:
        from app_mito_order import extract_species_data, plot_multi_species
        from Bio import SeqIO
        buf = io.StringIO()
        SeqIO.write(records, buf, "genbank")
        data, max_len = extract_species_data(buf.getvalue(), min_spacer_len=10)
        settings = {"species_font_size": 12, "gene_font_size": 9.5, "legend_font_size": 10.5,
                    "species_font": "DejaVu Sans", "gene_font": "DejaVu Sans", "legend_font": "DejaVu Sans"}
        return _fig_b64(plot_multi_species(data, max_len, settings), dpi=300)
    except Exception:
        return None


# ------------------------------------------------------------- output ----- #
CSS = """
body{font-family:'DejaVu Sans',Arial,sans-serif;color:#1f2937;max-width:1100px;margin:24px auto;padding:0 16px;font-size:13px}
h1{color:#1E3A8A;margin-bottom:0}h2{color:#1E3A8A;border-bottom:2px solid #c7d2fe;padding-bottom:4px;margin-top:36px}
h3{margin-top:28px}.sub{color:#6b7280;margin-top:4px}
table{border-collapse:collapse;width:100%;margin:8px 0 16px;font-size:11.5px}
th,td{border:1px solid #e5e7eb;padding:3px 6px;text-align:right}th{background:#eef2ff}
td:first-child,th:first-child{text-align:left}tr:nth-child(even) td{background:#fafafa}
img{max-width:100%}.map{display:block;margin:auto;max-width:620px}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}.grid div{text-align:center;font-size:11px;border:1px solid #e5e7eb;border-radius:6px;padding:4px}
.grid img{height:190px;object-fit:contain}.rrna img{max-height:620px;display:block;margin:auto}
.genome{page-break-before:always}.note{color:#6b7280;font-size:11.5px}
@media print{body{margin:0;max-width:none}h2{page-break-after:avoid}table{page-break-inside:auto}tr{page-break-inside:avoid}}
"""


def _table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    return df.to_html(index=False, border=0, escape=True, na_rep="",
                      float_format=lambda x: floatfmt.format(x))


def build(records, title: str = "Mitogenome report", structures: dict | None = None,
          sources: str = "", progress=None) -> dict:
    """Returns {"html": str, "tables": {sheet: DataFrame}}. structures: {record id: items from
    common.structures} to include the tRNA/rRNA drawings."""
    import ringmap
    structures = structures or {}
    tables = {}
    summ = pd.DataFrame([summary_row(r) for r in records])
    tables["summary"] = summ
    comp = pd.concat([composition(r).assign(ID=r.id) for r in records], ignore_index=True)
    comp = comp[["ID"] + [c for c in comp if c != "ID"]]
    tables["composition"] = comp
    gcode = gcode_of(records[0])
    rs = pd.DataFrame({r.id: rscu(r, gcode_of(r, gcode)) for r in records})
    rs.index = [f"{aa} {c}" for aa, c in rs.index]
    tables["RSCU"] = rs.reset_index().rename(columns={"index": "codon"})

    H = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
         f"<style>{CSS}</style></head><body>",
         f"<h1>{html.escape(title)}</h1><p class='sub'>{len(records)} genome(s) · generated "
         f"{datetime.now():%Y-%m-%d %H:%M} by MitoSuite {__version__} (The One RingMap {ringmap.__version__})"
         + (f" · {html.escape(sources)}" if sources else "") + "</p>",
         "<h2>1. Summary</h2>", _table(summ, "{:.3f}"),
         "<h2>2. Nucleotide composition</h2><p class='note'>AT-skew = (A−T)/(A+T); GC-skew = (G−C)/(G+C), "
         "computed on the strand of the record (J strand). PCG codon positions on each gene's coding strand.</p>"]
    for r in records:
        H += [f"<h3>{html.escape(r.id)} · <i>{html.escape(r.annotations.get('organism', ''))}</i></h3>",
              _table(composition(r), "{:.3f}")]
    go = gene_order_b64(records) if len(records) > 0 else None
    if go:
        H += ["<h2>3. Gene order</h2><p class='note'>Linear gene order, proportional to length "
              "(spacers ≥ 10 bp shown).</p>", f"<img src='data:image/png;base64,{go}'/>"]

    gene_tabs = []
    for n, r in enumerate(records, 1):
        if progress:
            progress(n / len(records), f"{r.id} ({n}/{len(records)})")
        df = gene_table(r)
        gene_tabs.append(df.assign(ID=r.id))
        H.append(f"<div class='genome'><h2>{3 + n}. {html.escape(r.id)} · "
                 f"<i>{html.escape(r.annotations.get('organism', ''))}</i></h2>")
        m = circular_map_b64(r)
        if m:
            H.append(f"<img class='map' src='data:image/png;base64,{m}'/>")
        H += [f"<h3>Genes ({len(df)})</h3>",
              "<p class='note'>Coordinates 1-based on the record; start &gt; end = gene across the "
              "origin. Incomplete stop codons (T−−, TA−) are completed by polyadenylation.</p>",
              _table(df, "{:.0f}")]
        items = structures.get(r.id)
        if items:
            tr = [i for i in items if i["type"] == "tRNA" and i.get("svg")]
            rr = [i for i in items if i["type"] == "rRNA" and i.get("svg")]
            if tr:
                H.append("<h3>tRNA secondary structures</h3><div class='grid'>")
                for i in tr:
                    b = base64.b64encode(i["svg"].encode()).decode()
                    H.append(f"<div><img src='data:image/svg+xml;base64,{b}'/><br><b>{html.escape(i['gene'])}"
                             f"</b> · {i['length']} nt · ΔG {i['mfe']}</div>")
                H.append("</div>")
            for i in rr:
                b = base64.b64encode(i["svg"].encode()).decode()
                H.append(f"<h3>{i['gene']} secondary structure</h3><p class='note'>{html.escape(i.get('method', ''))}"
                         f" · rRNA model coverage {i.get('integrity')}% · MFE {i.get('mfe_min')} kcal/mol</p>"
                         f"<div class='rrna'><img src='data:image/svg+xml;base64,{b}'/></div>")
        H.append("</div>")
    tables["genes"] = pd.concat(gene_tabs, ignore_index=True)[["ID"] + list(gene_tabs[0].columns[:-1])]

    H += ["<div class='genome'><h2>Relative synonymous codon usage (RSCU)</h2>",
          f"<p class='note'>Genetic code {gcode}; all PCGs without the stop codon.</p>",
          _table(tables["RSCU"], "{:.2f}"), "</div>",
          "<h2>Methods and software</h2><p>" + methods_text(bool(structures)) + "</p>",
          "</body></html>"]
    return {"html": "\n".join(H), "tables": tables}


def methods_text(with_structures: bool) -> str:
    import Bio
    import ringmap
    t = (f"Annotations were produced with The One RingMap {ringmap.__version__} (protein-coding genes with miniprot "
         "against reference proteins; tRNAs by consensus of Infernal cmsearch with the MITOS models, ARWEN "
         "and homologous tRNAs; rRNAs with Infernal) when the genomes came from The One RingMap; otherwise as "
         f"deposited. Statistics were computed with Biopython {Bio.__version__} in MitoSuite: nucleotide "
         "composition and skews (Perna &amp; Kocher 1995), relative synonymous codon usage (Sharp &amp; Li "
         "1987) and spacers/overlaps between adjacent genes.")
    if with_structures:
        t += (" tRNA and rRNA secondary structures: each gene aligned with Infernal cmalign to the model of "
              "the same gene and the model's consensus structure projected onto it (pairs that cannot form "
              "removed); rRNA helices not covered by the model and all free energies from ViennaRNA "
              "(RNAfold/RNAeval, Lorenz et al. 2011); drawings with RNAplot.")
    return t


def _chrome() -> str | None:
    if os.access(os.environ.get("BROWSER_PATH", ""), os.X_OK):
        return os.environ["BROWSER_PATH"]
    for p in glob.glob(os.path.expanduser("~/.local/share/choreographer/deps/*/chrome")) + \
             glob.glob("/root/.local/share/choreographer/deps/*/chrome"):
        if os.access(p, os.X_OK):
            return p
    return None


def to_pdf(html_text: str, timeout: int = 180) -> bytes | None:
    exe = _chrome()
    if not exe:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "r.html", Path(tmp) / "r.pdf"
        src.write_text(html_text)
        # The old headless mode never writes the PDF of a report of more than a few MB (5+ genomes) in Docker:
        # the new headless mode, /tmp instead of the small /dev/shm and no zygote process print 10 genomes in ~10 s
        try:
            subprocess.run([exe, "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                            "--no-zygote", "--no-first-run", "--disable-extensions", "--no-pdf-header-footer",
                            f"--print-to-pdf={out}", src.as_uri()], capture_output=True, timeout=timeout,
                           env={**os.environ, "HOME": tmp})
        except subprocess.TimeoutExpired:
            return None
        return out.read_bytes() if out.exists() else None


def to_xlsx(tables: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in tables.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


def make(records, title: str = "Mitogenome report", cm_dir=None, progress=None) -> dict:
    """The whole report: tRNA/rRNA structures (when cm_dir, Infernal models), HTML, PDF and Excel."""
    from common import structures
    step = progress or (lambda p, t: None)
    ss = {}
    if cm_dir:
        for n, r in enumerate(records, 1):
            step(n / len(records) * 0.5, f"Structures: {r.id} ({n}/{len(records)})")
            ss[r.id] = structures.fold_record(r, Path(cm_dir))
    out = build(records, title, ss, progress=lambda p, t: step(0.5 + p * 0.45, f"Report: {t}"))
    step(0.97, "PDF…")
    out["pdf"] = to_pdf(out["html"])
    out["xlsx"] = to_xlsx(out["tables"])
    out["title"] = title
    return out
