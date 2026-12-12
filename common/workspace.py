"""Session workspace: the genomes a user works with, shared by every MitoSuite module.

Genomes enter once (The One RingMap results, NCBI download or an upload in the sidebar) and each
module offers them through `uploader()`, a drop-in replacement for `st.file_uploader` that
returns file-like objects with the same interface (`name`, `getvalue()`, `read()`, `seek()`).
Every genome is kept as single-record GenBank text; FASTA is derived on demand.
"""
from __future__ import annotations

import hashlib
import io
from typing import Iterable

import streamlit as st
from Bio import SeqIO
from Bio.SeqRecord import SeqRecord

from common.files import safe_filename

_KEY = "ws_genomes"
GB_TYPES = {"gb", "gbk", "gbff", "genbank", "txt"}
FASTA_TYPES = {"fasta", "fa", "fas", "fna"}

# modules the "Send to" menu offers (page key -> label); filled to match the main menu
TARGETS = {
    "report": "📑 Mitogenome Report",
    "phylo": "🌳 Phylogenomics (MitoPhylo)",
    "viewer": "🧬 Circular Genome Viewer",
    "basicstats": "📊 Basic Stats",
    "order": "🔀 Gene Order",
    "crexlike": "🔄 CREx",
    "qgo": "🎯 qGO",
    "qmgr": "📐 qMGR",
    "mauve": "🧩 Mauve",
    "diversity": "🧬 Diversity & Selection",
    "trna": "🧬 tRNA Structural",
    "rrna": "🧬 rRNA Structural",
    "spacer": "📏 Spacers & Overlaps",
    "protein": "🧪 Protein Extraction",
    "repeats": "🔁 Repeats",
    "dfam": "🌐 Dfam",
    "haplo": "🕸️ MitoHaplo",
    "rflp": "✂️ MitoRFLP",
    "delimit": "🧬 Species Delimitation",
    "smithhunter": "🧬 SmithHunter",
    "smaug": "🐉 smAUG - mito ORFs finder",
}


class WsFile(io.BytesIO):
    """Looks like a Streamlit UploadedFile for the code that consumes it."""

    def __init__(self, data: bytes, name: str, mime: str = "text/plain"):
        super().__init__(data)
        self.name = name
        self.size = len(data)
        self.type = mime
        self.file_id = hashlib.md5(data).hexdigest()


# ------------------------------------------------------------- storage ---- #
def genomes() -> dict[str, dict]:
    return st.session_state.setdefault(_KEY, {})


def _record_info(rec: SeqRecord) -> dict:
    feats = [f for f in rec.features if f.type in ("CDS", "tRNA", "rRNA")]
    return {"length": len(rec.seq), "organism": rec.annotations.get("organism", "") or rec.description,
            "genes": len(feats), "annotated": bool(feats)}


def add_records(records: Iterable[SeqRecord], source: str) -> list[str]:
    """Adds (or replaces, same ID) records; returns the IDs added."""
    ws, added = genomes(), []
    for rec in records:
        rec.annotations.setdefault("molecule_type", "DNA")
        rid = safe_filename(rec.id or rec.name or f"seq{len(ws) + 1}", f"seq{len(ws) + 1}")
        rec.id, rec.name = rid, rid[:16]                     # GenBank LOCUS name limit is 16
        buf = io.StringIO()
        SeqIO.write(rec, buf, "genbank")
        ws[rid] = {"gb": buf.getvalue(), "source": source, **_record_info(rec)}
        added.append(rid)
    return added


def add_text(text: str, filename: str, source: str) -> list[str]:
    """Parses a GenBank or FASTA text (format guessed from the content)."""
    fmt = "genbank" if text.lstrip().startswith("LOCUS") else "fasta"
    return add_records(SeqIO.parse(io.StringIO(text), fmt), f"{source}: {filename}")


def remove(ids: Iterable[str]) -> None:
    for i in ids:
        genomes().pop(i, None)


def records(ids: Iterable[str] | None = None) -> list[SeqRecord]:
    ws = genomes()
    return [SeqIO.read(io.StringIO(ws[i]["gb"]), "genbank") for i in (ids or ws) if i in ws]


def as_text(ids: Iterable[str] | None = None, fmt: str = "gb") -> str:
    ws = genomes()
    ids = [i for i in (ids or ws) if i in ws]
    if fmt == "gb":
        return "".join(ws[i]["gb"] for i in ids)
    buf = io.StringIO()
    SeqIO.write(records(ids), buf, "fasta")
    return buf.getvalue()


# ------------------------------------------------------------ widgets ----- #
def _fmt_for(types) -> str:
    t = {x.lower().lstrip(".") for x in (types or [])}
    return "gb" if t & GB_TYPES or not t else "fasta"


def uploader(label: str, type=None, accept_multiple_files: bool = False, key: str | None = None,
             fmt: str | None = None, annotated_only: bool | None = None, **kwargs):
    """`st.file_uploader` that also offers the workspace genomes.

    fmt: "gb" or "fasta" (default: guessed from `type`). Multiple-file uploaders get one file per
    genome; single-file uploaders get one multi-record file. annotated_only defaults to True for GenBank.
    """
    key = key or "wsu_" + hashlib.md5(label.encode()).hexdigest()[:8]
    fmt = fmt or _fmt_for(type)
    if annotated_only is None:
        annotated_only = fmt == "gb"
    ws = {k: v for k, v in genomes().items() if v["annotated"] or not annotated_only}
    if not ws:
        return st.file_uploader(label, type=type, accept_multiple_files=accept_multiple_files, key=key, **kwargs)

    src = st.radio(label, [f"📁 Workspace ({len(ws)} genome(s))", "⬆ Upload files"], horizontal=True,
                   key=f"{key}_src", help="Genomes from the session workspace (sidebar) or new files.")
    if src.startswith("⬆"):
        return st.file_uploader(label, type=type, accept_multiple_files=accept_multiple_files, key=key,
                                label_visibility="collapsed", **kwargs)
    sel = st.multiselect("Workspace genomes", list(ws), default=list(ws), key=f"{key}_sel",
                         format_func=lambda i: f"{i} · {ws[i]['organism'][:40]} · {ws[i]['length']:,} bp")
    if not sel:
        return [] if accept_multiple_files else None
    ext = "gb" if fmt == "gb" else "fasta"
    if accept_multiple_files:
        return [WsFile(as_text([i], fmt).encode(), f"{i}.{ext}") for i in sel]
    name = f"{sel[0]}.{ext}" if len(sel) == 1 else f"workspace_{len(sel)}.{ext}"
    return WsFile(as_text(sel, fmt).encode(), name)


def goto(page: str) -> None:
    st.session_state["current_page"] = page
    st.query_params.pop("job", None)
    st.rerun()


def send_to_menu(key: str, label: str = "Open in") -> None:
    """Row with a module picker and a button that opens it (the workspace already holds the data)."""
    c1, c2 = st.columns([3, 1])
    dest = c1.selectbox(label, list(TARGETS), format_func=TARGETS.get, key=f"{key}_dest")
    c2.write("")
    if c2.button("➡ Open", key=f"{key}_go", use_container_width=True):
        goto(dest)


def sidebar_panel() -> None:
    """Workspace box in the sidebar: add files, list, remove, download."""
    ws = genomes()
    with st.sidebar.expander(f"📁 Workspace · {len(ws)} genome(s)", expanded=False):
        st.caption("Genomes shared by all modules in this session. Add The One RingMap results from the "
                   "annotator's job page, or upload GenBank/FASTA here.")
        ups = st.file_uploader("Add GenBank / FASTA", type=sorted(GB_TYPES | FASTA_TYPES),
                               accept_multiple_files=True, key="ws_side_up", label_visibility="collapsed")
        if ups and st.button("➕ Add to workspace", key="ws_side_add", use_container_width=True):
            n = 0
            for f in ups:
                try:
                    n += len(add_text(f.getvalue().decode("utf-8", "replace"), f.name, "upload"))
                except Exception as exc:
                    st.error(f"{f.name}: {exc}")
            st.success(f"{n} genome(s) added.")
            st.rerun()
        if not ws:
            return
        for i, g in list(ws.items()):
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{i}** · {g['length']:,} bp · {g['genes']} genes"
                        + ("" if g["annotated"] else " · _not annotated_"), help=g["source"])
            if c2.button("✕", key=f"ws_rm_{i}", help="Remove"):
                remove([i])
                st.rerun()
        c1, c2 = st.columns(2)
        c1.download_button("⬇ GenBank", as_text(), "workspace.gb", key="ws_dl_gb",
                           on_click="ignore", use_container_width=True)
        c2.download_button("⬇ FASTA", as_text(fmt="fasta"), "workspace.fasta", key="ws_dl_fa",
                           on_click="ignore", use_container_width=True)
        if st.button("🗑 Clear workspace", key="ws_clear", use_container_width=True):
            genomes().clear()
            st.rerun()
