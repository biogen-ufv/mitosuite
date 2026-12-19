"""tRNA and rRNA secondary structures for annotated genomes.

Used by The One RingMap job page. Each tRNA/rRNA is aligned with `cmalign` to the Infernal model of
its own gene (the MITOS/MiTFi models in The One RingMap DB) and the model's consensus structure is
projected onto the sequence (only pairs that can form: Watson-Crick or G-U). That gives the
cloverleaf (or the D-arm-less trnS1) the way MITOS draws it. Without a model the structure comes
from RNAfold (MFE), with the anticodon loop constrained unpaired. The free energy of the final
structure comes from RNAeval, the drawing from RNAplot; rRNAs also get the completeness score of
the rRNA module. Results are stored next to the job.
"""
from __future__ import annotations

import base64
import io
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st
from Bio import SeqIO

from app_rrna import evaluate_mtdna_rrna, svg_for_download
from common.genes import feature_name, infer_leu_ser_anticodons
from ringmap import export

AC_RE = re.compile(r"pos:(complement\()?(\d+)\.\.(\d+)")
VERSION = 7
PAIRS = {"AU", "UA", "GC", "CG", "GU", "UG"}
OPEN, CLOSE = "<([{", ">)]}"


def cm_structure(seq: str, cm: Path, timeout: int = 900) -> tuple[str, int] | None:
    """Consensus structure of `cm` projected onto `seq` (dot-bracket) and the number of model
    pairs dropped because the bases cannot pair. None if cmalign fails."""
    exe = shutil.which("cmalign")
    if not exe or not cm.exists():
        return None
    seq = seq.upper().replace("T", "U")
    with tempfile.TemporaryDirectory() as tmp:
        fa = Path(tmp) / "q.fa"
        fa.write_text(f">q\n{seq}\n")
        r = subprocess.run([exe, "--cpu", "1", "--notrunc", "-g", str(cm), str(fa)], text=True,
                           capture_output=True, timeout=timeout)
    if r.returncode != 0:
        return None
    ali, ss = "", ""
    for line in r.stdout.splitlines():
        if line.startswith("q "):
            ali += line.split()[1]
        elif line.startswith("#=GC SS_cons"):
            ss += line.split()[2]
    if not ali or len(ali) != len(ss):
        return None
    stack, partner = {b: [] for b in OPEN}, {}
    for col, c in enumerate(ss):
        if c in OPEN:
            stack[c].append(col)
        elif c in CLOSE:
            o = OPEN[CLOSE.index(c)]
            if stack[o]:
                i = stack[o].pop()
                partner[i], partner[col] = col, i
    res_idx, n = {}, 0                     # alignment column -> residue index
    for col, c in enumerate(ali):
        if c not in "-.~":
            res_idx[col] = n
            n += 1
    db, dropped = ["."] * len(seq), 0
    for i, j in partner.items():
        if i < j:
            if i in res_idx and j in res_idx:
                a, b = res_idx[i], res_idx[j]
                if seq[a] + seq[b] in PAIRS:
                    db[a], db[b] = "(", ")"
                    continue
            dropped += 1
    # isolated pairs (no stacking neighbour) are not stable helices: drop them
    stack, part = [], {}
    for k, c in enumerate(db):
        if c == "(":
            stack.append(k)
        elif c == ")":
            a = stack.pop()
            part[a], part[k] = k, a
    for a, b in list(part.items()):
        if a < b and part.get(a - 1) != b + 1 and part.get(a + 1) != b - 1:
            db[a] = db[b] = "."
            dropped += 1
    # hairpin loops need >= 3 nt: drop the closing pairs of tighter loops (gaps in the alignment)
    changed = True
    while changed:
        changed = False
        stack = []
        for k, c in enumerate(db):
            if c == "(":
                stack.append(k)
            elif c == ")":
                a = stack.pop()
                if k - a - 1 < 3 and all(x == "." for x in db[a + 1:k]):
                    db[a] = db[k] = "."
                    dropped += 1
                    changed = True
    return "".join(db), dropped


def _eval(seq: str, db: str) -> float | None:
    exe = shutil.which("RNAeval")
    if not exe:
        return None
    r = subprocess.run([exe], input=f"{seq.upper().replace('T', 'U')}\n{db}\n", text=True, capture_output=True)
    m = re.search(r"\(\s*([-\d.]+)\)\s*$", r.stdout.strip())
    return float(m.group(1)) if m else None          # bump to invalidate stored results when the method changes


def _anticodon_offset(feat) -> int | None:
    """0-based offset of the anticodon's first base within the tRNA (5'->3')."""
    m = AC_RE.search(" ".join(feat.qualifiers.get("anticodon", [])))
    if not m:
        return None
    a, b = int(m.group(2)), int(m.group(3))
    start, end = int(feat.location.start) + 1, int(feat.location.end)
    off = (end - b) if feat.location.strand == -1 else (a - start)
    return off if 0 <= off < len(feat) - 2 else None


def fold(seq: str, constraint: str | None = None, cm: Path | None = None, timeout: int = 600,
         complete: bool = False) -> dict:
    """Structure from the gene's CM (cmalign) or, failing that, RNAfold (+ optional hard
    constraint); free energy and SVG drawing for it."""
    seq = seq.upper().replace("T", "U")
    fold_bin, plot_bin = shutil.which("RNAfold"), shutil.which("RNAplot")
    proj = cm_structure(seq, cm) if cm else None
    with tempfile.TemporaryDirectory() as tmp:
        if proj and complete and fold_bin:
            # rRNA: model pairs enforced, RNAfold fills in the helices the consensus leaves out
            db0, dropped = proj
            r = subprocess.run([fold_bin, "--noPS", "-C", "--enforce"], input=f">s\n{seq}\n{db0}\n",
                               text=True, capture_output=True, cwd=tmp, timeout=timeout)
            m = re.search(r"^([().]+)\s+\(\s*([-\d.]+)\)", r.stdout, re.M)
            if m:
                db, mfe = m.group(1), float(m.group(2))
                method = (f"CM {cm.stem} (cmalign: {db0.count('(')} model pairs) + RNAfold for the rest")
            else:
                db, mfe, method = db0, _eval(seq, db0), f"CM {cm.stem} (cmalign)"
        elif proj:
            db, dropped = proj
            mfe, method = _eval(seq, db), f"CM {cm.stem} (cmalign)"
            if dropped:
                method += f"; {dropped} model pair(s) not formed"
        else:
            if not fold_bin:
                return {"structure": "", "mfe": None, "svg": "", "method": "", "error": "RNAfold not found"}
            args, inp = [fold_bin, "--noPS"], f">s\n{seq}\n"
            if constraint:
                args.append("-C")
                inp += constraint + "\n"
            r = subprocess.run(args, input=inp, text=True, capture_output=True, cwd=tmp, timeout=timeout)
            m = re.search(r"^([().]+)\s+\(\s*([-\d.]+)\)", r.stdout, re.M)
            if not m:
                return {"structure": "", "mfe": None, "svg": "", "method": "",
                        "error": (r.stderr or r.stdout)[-300:]}
            db, mfe = m.group(1), float(m.group(2))
            method = "RNAfold MFE" + (" (anticodon loop unpaired)" if constraint else "")
        svg = ""
        if plot_bin:
            subprocess.run([plot_bin, "--output-format=svg"], input=f">s\n{seq}\n{db}\n", text=True,
                           capture_output=True, cwd=tmp, timeout=120)
            p = Path(tmp) / "s_ss.svg"
            svg = svg_for_download(p.read_text(errors="ignore")) if p.exists() else ""
    return {"structure": db, "mfe": mfe, "svg": svg, "method": method, "error": ""}


def _items(rec) -> list[dict]:
    out = []
    infer_leu_ser_anticodons(rec)   # trnL1/L2, trnS1/S2 when the file does not say
    for f in rec.features:
        if f.type not in ("tRNA", "rRNA"):
            continue
        name = feature_name(f)
        if f.type == "rRNA" and name not in ("rrnS", "rrnL"):
            continue
        seq = str(f.extract(rec.seq))
        parts = f.location.parts          # a gene across the origin is a join: first/last part
        if f.location.strand == -1:
            parts = parts[::-1]
        it = {"type": f.type, "gene": name, "start": int(parts[0].start) + 1, "end": int(parts[-1].end),
              "strand": "-" if f.location.strand == -1 else "+", "length": len(seq), "sequence": seq,
              "constraint": None}
        if f.type == "tRNA":
            off = _anticodon_offset(f)
            if off is not None:      # anticodon loop: 2 nt 5' + anticodon + 2 nt 3' kept unpaired
                lo, hi = max(0, off - 2), min(len(seq), off + 5)
                it["constraint"] = "." * lo + "x" * (hi - lo) + "." * (len(seq) - hi)
                it["anticodon"] = seq[off:off + 3].upper()
        out.append(it)
    return out


def fold_record(rec, cm_dir: Path | None = None, threads: int = 4) -> list[dict]:
    items = _items(rec)
    for it in items:
        cm = cm_dir / f"{it['gene']}.cm" if cm_dir else None
        if cm_dir and it["gene"] in ("trnL", "trnS"):
            # unnumbered Leu/Ser tRNA (e.g. NCBI records): the model of the two that fits best
            best = None
            for k in "12":
                c = cm_dir / f"{it['gene']}{k}.cm"
                proj = cm_structure(it["sequence"], c) if c.exists() else None
                if proj and (best is None or proj[0].count("(") - proj[1] > best[0]):
                    best = (proj[0].count("(") - proj[1], c)
            cm = best[1] if best else None
        it["cm"] = cm if cm and cm.exists() else None
    # longest first, so the 16S does not finish last on its own
    order = sorted(range(len(items)), key=lambda i: -items[i]["length"])
    with ThreadPoolExecutor(max(1, threads)) as ex:
        res = dict(zip(order, ex.map(lambda i: fold(items[i]["sequence"], items[i]["constraint"], items[i]["cm"],
                                               complete=items[i]["type"] == "rRNA"), order)))
    for i, it in enumerate(items):
        it.pop("cm")
        it.update(res[i])
        if it["gene"] in ("trnL", "trnS") and it.get("method", "").startswith("CM"):
            it["method"] += f" — best fit of the {it['gene']}1/{it['gene']}2 models (identity not inferred)"
        if it["type"] == "rRNA":
            mfe = fold(it["sequence"]) if it.get("method", "").startswith("CM") else it
            it["mfe_min"] = mfe["mfe"]
    _check_rrnas(items)
    return items


def _check_rrnas(items: list[dict]) -> None:
    for it in items:
        if it["type"] == "rRNA":
            ev = evaluate_mtdna_rrna(it["sequence"], it.get("mfe_min"),
                                     "12S rRNA" if it["gene"] == "rrnS" else "16S rRNA")
            it.update(integrity=ev["score"], status=ev["status"], mfe_density=ev["mfe_density"],
                      remarks=ev["flags"])


# ------------------------------------------------------------- storage ---- #
def _path(job_dir: Path, uid: str) -> Path:
    return job_dir / "structures" / f"{uid}.json"


def load(job_dir: Path, uid: str) -> list[dict] | None:
    p = _path(job_dir, uid)
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("version") == VERSION:
            return d["items"]
        if d.get("version") == 6:                # same structures; only the rRNA check changed
            _check_rrnas(d["items"])
            save(job_dir, uid, d["items"])
            return d["items"]
    return None


def save(job_dir: Path, uid: str, items: list[dict]) -> None:
    p = _path(job_dir, uid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"version": VERSION, "items": items}))


def table(items: list[dict]) -> pd.DataFrame:
    cols = ["type", "gene", "start", "end", "strand", "length", "anticodon", "mfe", "mfe_min", "mfe_density",
            "integrity", "status", "remarks", "method", "structure"]
    df = pd.DataFrame(items)
    return df[[c for c in cols if c in df]]


def zip_bytes(uid: str, items: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{uid}_structures.tsv", table(items).to_csv(sep="\t", index=False))
        z.writestr(f"{uid}_structures.fold", "".join(
            f">{uid}_{i['gene']}_{i['start']}-{i['end']} MFE={i['mfe']}\n{i['sequence'].upper()}\n{i['structure']}\n"
            for i in items))
        for i in items:
            if i.get("svg"):
                z.writestr(f"svg/{uid}_{i['gene']}_{i['start']}.svg", i["svg"])
    return buf.getvalue()


# ------------------------------------------------------------------ UI ---- #
def _img(svg: str, max_h: int) -> str:
    b64 = base64.b64encode(svg.encode()).decode()
    return (f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;max-height:{max_h}px;'
            f'object-fit:contain;background:#fff;border:1px solid #e2e8f0;border-radius:6px"/>')


def job_cm_dir(job_dir: Path) -> Path | None:
    """ncRNA/ folder of the reference DB the job used."""
    try:
        db = json.loads((job_dir / "job.json").read_text())["params"].get("db")
    except Exception:
        db = None
    for d in ([Path(db)] if db else []):
        if (d / "ncRNA").is_dir():
            return d / "ncRNA"
    return None


def render(job_dir: Path, key: str) -> None:
    gbk = job_dir / "all_annotations.gbk"
    cm_dir = job_cm_dir(job_dir)
    recs = {r.id: r for r in SeqIO.parse(str(gbk), "genbank")}
    if not recs:
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    uid = c1.selectbox("Sequence", list(recs), key=f"{key}_uid",
                       format_func=lambda u: u + (" ✓" if load(job_dir, u) is not None else ""))
    items = load(job_dir, uid)
    c2.write("")
    c3.write("")
    if c2.button("⚡ Fold this sequence" if items is None else "↻ Fold again", key=f"{key}_one",
                 use_container_width=True, type="primary" if items is None else "secondary"):
        with st.spinner(f"Folding the tRNAs and rRNAs of {uid}…"):
            items = fold_record(recs[uid], cm_dir)
            save(job_dir, uid, items)
    todo = [u for u in recs if load(job_dir, u) is None]
    if len(recs) > 1 and todo and c3.button(f"⚡ Fold all ({len(todo)} left)", key=f"{key}_all",
                                            use_container_width=True):
        bar = st.progress(0.0)
        for n, u in enumerate(todo, 1):
            save(job_dir, u, fold_record(recs[u], cm_dir))
            bar.progress(n / len(todo), text=f"{u} ({n}/{len(todo)})")
        items = load(job_dir, uid)
    if items is None:
        st.caption("Structures from the Infernal model of each gene (cmalign, as in MITOS) "
                   + ("" if cm_dir else "— no models in this job's DB, so RNAfold MFE is used instead ")
                   + "· free energy from ViennaRNA (RNAeval). Model-guided structures usually have a higher "
                   "ΔG than the MFE (the energy model ignores tertiary contacts); the rRNA score is "
                   "the share of the mitochondrial rRNA model that the gene covers.")
        return

    tr = [i for i in items if i["type"] == "tRNA"]
    rr = [i for i in items if i["type"] == "rRNA"]
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇ Structures (.zip: SVG, TSV, dot-bracket)", zip_bytes(uid, items),
                       export.job_file_name(job_dir, "structures.zip", uid, len(recs)), "application/zip",
                       key=f"{key}_zip", on_click="ignore")
    done = [u for u in recs if load(job_dir, u) is not None]
    if len(done) > 1:
        allz = io.BytesIO()
        with zipfile.ZipFile(allz, "w") as z:
            for u in done:
                z.writestr(f"{u}_structures.zip", zip_bytes(u, load(job_dir, u)))
        d2.download_button(f"⬇ All folded sequences ({len(done)})", allz.getvalue(),
                           export.job_file_name(job_dir, "structures.zip"), "application/zip", key=f"{key}_zipall",
                           on_click="ignore")

    t_trna, t_rrna, t_tab = st.tabs([f"tRNA ({len(tr)})", f"rRNA ({len(rr)})", "Table"])
    with t_trna:
        per_row = 4
        for k in range(0, len(tr), per_row):
            for col, it in zip(st.columns(per_row), tr[k:k + per_row]):
                with col:
                    st.markdown(f"**{it['gene']}** · {it['start']}–{it['end']} ({it['strand']})")
                    if it.get("svg"):
                        st.markdown(_img(it["svg"], 320), unsafe_allow_html=True)
                    st.caption(f"{it['length']} nt · ΔG {it['mfe']} kcal/mol · {it.get('method', '')}"
                               + (f" · anticodon {it['anticodon']}" if it.get("anticodon") else ""))
    with t_rrna:
        for it in rr:
            st.markdown(f"#### {it['gene']} · {it['start']}–{it['end']} ({it['strand']}) · {it['length']} nt")
            st.caption(it.get("method", ""))
            st.markdown(f"ΔG of the drawn (model-guided) structure **{it['mfe']}** kcal/mol · "
                        f"unconstrained MFE {it.get('mfe_min')} · MFE density {it.get('mfe_density')} · model "
                        f"coverage **{it.get('integrity')}**% · {it.get('status', '')}  \n_{it.get('remarks', '')}_")
            if it.get("svg"):
                st.markdown(_img(it["svg"], 700), unsafe_allow_html=True)
    with t_tab:
        st.dataframe(table(items).drop(columns=["structure"]), hide_index=True, use_container_width=True)
