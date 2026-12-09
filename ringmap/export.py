"""Exporters: GenBank, GFF3, NCBI feature table (.tbl), FASTA (genome/CDS/proteins/rRNA/tRNA),
feature table (TSV/Excel rows), table2asn."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqFeature import SeqFeature, SimpleLocation
from Bio.SeqRecord import SeqRecord

from . import genes, pcg
from .features import Feature, feature_seq, oriented_pos_to_plus, to_location, to_oriented
from .tools import ToolError, find, run


# ------------------------------------------------------ file names ------ #
def species_stem(organism: str) -> str:
    """Organism typed by the user -> file name stem ("Homo sapiens" -> "Homo_sapiens").
    Empty when no species was given (empty or the default "Unknown sp.")."""
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (organism or "").strip()).strip("._-")
    return "" if not s or s.lower() in {"unknown", "unknown_sp"} else s[:80]


def job_species(job_dir: Path) -> str:
    try:
        cfg = json.loads((Path(job_dir) / "job.json").read_text())
    except (OSError, ValueError):
        return ""
    return species_stem((cfg.get("params") or {}).get("organism", ""))


def job_file_name(job_dir: Path, fn: str, uid: str = "", n_seqs: int = 1) -> str:
    """Name of a job file for download, after the species the user gave:
    all_annotations.gbk -> Homo_sapiens.gbk, all_proteins.faa -> Homo_sapiens_proteins.faa,
    results.zip -> Homo_sapiens.zip; per-sequence files (uid) get the uid only when the job
    has more than one sequence. Without a species: <uid or job id>_<fn>, as before."""
    stem = job_species(job_dir)
    if not stem:
        return f"{uid or Path(job_dir).name}_{fn}"
    if uid and n_seqs > 1:
        stem = f"{stem}_{uid}"
    if fn == "results.zip":
        return f"{stem}.zip"
    if fn.startswith("all_annotations."):
        return stem + fn[len("all_annotations"):]
    if fn.startswith("all_"):
        return f"{stem}_{fn[4:]}"
    return f"{stem}_{fn}"

POLYA_NOTE = "TAA stop codon is completed by the addition of 3' A residues to the mRNA"


def _product(f: Feature) -> str:
    if f.kind == "CDS":
        return genes.PCG_PRODUCT.get(f.name, f.name)
    if f.kind == "tRNA":
        return genes.trna_product(f.name)
    if f.kind == "rRNA":
        return genes.RRNAS.get(f.name, f.name)
    return f.name


def _parts_1based(f: Feature, L: int) -> list[tuple[int, int]]:
    """Intervals in biological order as (from, to), 1-based; to < from on the - strand."""
    loc = to_location(f, L)
    out = []
    for p in loc.parts:
        s, e = int(p.start) + 1, int(p.end)
        out.append((s, e) if f.strand == 1 else (e, s))
    return out


def _transl_except(f: Feature, L: int) -> str | None:
    r = len(f.partial_stop)
    if not r:
        return None
    o_end = to_oriented(f.start, f.length, f.strand, L) + f.length
    pos = sorted(oriented_pos_to_plus(o_end - k, f.strand, L) + 1 for k in range(r, 0, -1))
    if r == 1:
        rng = f"{pos[0]}"
    elif pos[-1] - pos[0] == 1:
        rng = f"{pos[0]}..{pos[-1]}"
    else:                                   # the 2 bases are L and 1 (across the origin)
        rng = f"join({L}..{L},1..1)"
    return f"(pos:{rng},aa:TERM)" if f.strand == 1 else f"(pos:complement({rng}),aa:TERM)"


def _anticodon(f: Feature, L: int) -> str | None:
    if f.anticodon_pos is None or not f.anticodon:
        return None
    p = f.anticodon_pos
    aa = genes.AA3.get(f.name[3], "OTHER") if f.name.startswith("trn") else "OTHER"
    first = p if f.strand == 1 else (p - 2) % L          # lowest + strand coordinate (0-based)
    if first + 3 <= L:
        rng = f"{first + 1}..{first + 3}"
    else:                                                # anticodon across the origin
        rng = f"join({first + 1}..{L},1..{(first + 3) - L})"
    if f.strand == 1:
        return f"(pos:{rng},aa:{aa},seq:{f.anticodon})"
    return f"(pos:complement({rng}),aa:{aa},seq:{f.anticodon})"


def protein(seq: str, f: Feature, gcode: int) -> str | None:
    nt = feature_seq(seq, f)
    nt = nt[: len(nt) - len(f.partial_stop)]
    prot = pcg.translate(nt, gcode).rstrip("*")
    if not prot or "*" in prot:
        return None
    return "M" + prot[1:]   # alternative start codons are translated as Met (NCBI convention)


def qualifiers(f: Feature, seq: str, gcode: int) -> dict[str, list[str]]:
    q: dict[str, list[str]] = {}
    if f.kind in ("CDS", "tRNA", "rRNA"):
        q["gene"] = [f.name]
        q["product"] = [_product(f)]
    if f.kind == "CDS":
        q["codon_start"] = ["1"]
        q["transl_table"] = [str(gcode)]
        te = _transl_except(f, len(seq))
        if te:
            q["transl_except"] = [te]
        p = protein(seq, f, gcode)
        if p:
            q["translation"] = [p]
    if f.kind == "tRNA":
        ac = _anticodon(f, len(seq))
        if ac:
            q["anticodon"] = [ac]
        if f.name in genes.CODON_FAMILY:
            q["codon_recognized"] = [genes.CODON_FAMILY[f.name]]
    notes = [n for n in f.notes if n]
    if f.kind in ("D-loop", "misc_feature") and f.name != "control region":
        notes.insert(0, f.name)
    if notes:
        q["note"] = ["; ".join(dict.fromkeys(notes))]
    if f.source and f.source != "largest non-coding region":
        q["inference"] = [f"ab initio prediction:{f.source}"]
    return q


def pseudo_qualifiers(f: Feature) -> dict[str, list[str]]:
    """Pseudogene: a gene feature with /pseudo and a note, and no CDS (INSDC convention)."""
    return {"gene": [f.name], "pseudo": [""], "note": ["; ".join(dict.fromkeys(f.notes))]}


def to_seqrecord(ann) -> SeqRecord:
    p = ann.params
    seq, L = ann.seq, len(ann.seq)
    complete = p.circular
    full_id = re.sub(r"[^A-Za-z0-9_.-]", "_", ann.seq_id)
    rid = full_id[:16]                       # LOCUS name: 16 characters in the GenBank format
    rec = SeqRecord(Seq(seq), id=full_id, name=rid,
                    description=f"{p.organism} mitochondrion, {'complete genome' if complete else 'partial genome'}")
    rec.annotations = {"molecule_type": "DNA", "topology": "circular" if p.circular else "linear",
                       "organism": p.organism, "source": f"mitochondrion {p.organism}",
                       "accessions": [full_id]}       # ACCESSION keeps the whole sequence ID
    rec.features.append(SeqFeature(SimpleLocation(0, L, 1), type="source", qualifiers={
        "organism": [p.organism], "organelle": ["mitochondrion"], "mol_type": ["genomic DNA"]}))
    for f in ann.features:
        loc = to_location(f, L)
        if f.kind == "pseudogene":
            rec.features.append(SeqFeature(loc, type="gene", qualifiers=pseudo_qualifiers(f)))
            continue
        if f.kind in ("CDS", "tRNA", "rRNA"):
            rec.features.append(SeqFeature(loc, type="gene", qualifiers={"gene": [f.name]}))
        rec.features.append(SeqFeature(loc, type=f.kind, qualifiers=qualifiers(f, seq, p.gcode)))
    return rec


def to_genbank(ann) -> str:
    h = io.StringIO()
    SeqIO.write(to_seqrecord(ann), h, "genbank")
    return h.getvalue()


def to_gff3(ann) -> str:
    L, sid = len(ann.seq), ann.seq_id.split()[0]
    lines = ["##gff-version 3", f"##sequence-region {sid} 1 {L}",
             f"{sid}\tringmap\tregion\t1\t{L}\t.\t+\t.\tID={sid};Is_circular={'true' if ann.params.circular else 'false'};"
             f"genome=mitochondrion;transl_table={ann.params.gcode}"]
    n: dict[str, int] = {}
    for f in ann.features:
        strand = "+" if f.strand == 1 else "-"
        s, e = f.start + 1, f.end   # e > L allowed with Is_circular=true
        base = f.name.replace(" ", "_")
        n[base] = n.get(base, 0) + 1
        gid = base if n[base] == 1 else f"{base}_{n[base]}"
        prod = _product(f)
        if f.kind in ("CDS", "tRNA", "rRNA"):
            lines.append(f"{sid}\tringmap\tgene\t{s}\t{e}\t.\t{strand}\t.\tID=gene-{gid};Name={f.name};gene={f.name}")
            ph = "0" if f.kind == "CDS" else "."
            extra = f";transl_table={ann.params.gcode}" if f.kind == "CDS" else ""
            lines.append(f"{sid}\tringmap\t{f.kind}\t{s}\t{e}\t{f.score:.1f}\t{strand}\t{ph}\t"
                         f"ID={f.kind.lower()}-{gid};Parent=gene-{gid};Name={f.name};product={_esc(prod)}{extra}")
        elif f.kind == "pseudogene":
            lines.append(f"{sid}\tringmap\tpseudogene\t{s}\t{e}\t{f.score:.1f}\t{strand}\t.\tID=pseudo-{gid};"
                         f"Name={f.name};gene={f.name};pseudo=true;Note={_esc('; '.join(f.notes))}")
        else:
            note = f";Note={_esc('; '.join(f.notes))}" if f.notes else ""
            lines.append(f"{sid}\tringmap\t{f.kind}\t{s}\t{e}\t.\t{strand}\t.\tID={gid};Name={_esc(f.name)}{note}")
    return "\n".join(lines) + "\n"


def _esc(s: str) -> str:
    return s.replace(";", "%3B").replace("=", "%3D").replace(",", "%2C")


def to_tbl(ann) -> str:
    L, seq, gcode = len(ann.seq), ann.seq, ann.params.gcode
    out = [f">Feature {ann.seq_id.split()[0]}"]

    def block(f: Feature, key: str, quals: list[tuple[str, str]]):
        parts = _parts_1based(f, L)
        out.append(f"{parts[0][0]}\t{parts[0][1]}\t{key}")
        for a, b in parts[1:]:
            out.append(f"{a}\t{b}")
        for k, v in quals:
            out.append(f"\t\t\t{k}\t{v}" if v else f"\t\t\t{k}")

    for f in ann.features:
        if f.kind == "pseudogene":
            block(f, "gene", [("gene", f.name), ("pseudo", ""), ("note", "; ".join(dict.fromkeys(f.notes)))])
            continue
        q = qualifiers(f, seq, gcode)
        if f.kind in ("CDS", "tRNA", "rRNA"):
            block(f, "gene", [("gene", f.name)])
        keep = [(k, v) for k, vs in q.items() for v in vs if k not in ("gene", "translation", "inference")]
        block(f, f.kind, keep)
    return "\n".join(out) + "\n"


def to_fasta_genome(ann) -> str:
    s = ann.seq
    return f">{ann.seq_id.split()[0]} {ann.params.organism} mitochondrion\n" + \
        "\n".join(s[i:i + 70] for i in range(0, len(s), 70)) + "\n"


def to_fasta_cds(ann, proteins: bool = False) -> str:
    out = []
    sid = ann.seq_id.split()[0]
    for f in ann.features:
        if f.kind != "CDS":
            continue
        s = protein(ann.seq, f, ann.params.gcode) if proteins else feature_seq(ann.seq, f)
        if s:
            out.append(f">{sid}_{f.name} {_product(f)}\n{s}")
    return "\n".join(out) + ("\n" if out else "")


def to_fasta_rna(ann, kind: str) -> str:
    """rRNA or tRNA sequences (5'->3' on the gene's strand)."""
    out = []
    sid = ann.seq_id.split()[0]
    L = len(ann.seq)
    for f in ann.features:
        if f.kind != kind:
            continue
        end = (f.end - 1) % L + 1
        extra = f" anticodon={f.anticodon.upper()}" if kind == "tRNA" and f.anticodon else ""
        out.append(f">{sid}_{f.name} {_product(f)} {f.start + 1}-{end}({'+' if f.strand == 1 else '-'})"
                   f"{extra}\n{feature_seq(ann.seq, f)}")
    return "\n".join(out) + ("\n" if out else "")


FEATURE_COLUMNS = ["ID", "type", "gene", "product", "start", "end", "strand", "length", "start_codon",
                   "stop_codon", "anticodon", "intergenic_to_next", "evidence", "score", "notes"]


def feature_rows(ann) -> list[dict]:
    """One row per feature, in genome order (1-based coordinates; end may be < start across the
    origin). intergenic_to_next: bp to the next feature (< 0 = overlap)."""
    L = len(ann.seq)
    sid = ann.seq_id.split()[0]
    feats = sorted(ann.features, key=lambda f: f.start)
    rows = []
    for i, f in enumerate(feats):
        nt = feature_seq(ann.seq, f)
        start_c = stop_c = ""
        if f.kind == "CDS":
            start_c = nt[:3]
            stop_c = f.partial_stop or nt[-3:]
        nxt = feats[(i + 1) % len(feats)] if len(feats) > 1 else None
        gap = None
        if nxt is not None and (i + 1 < len(feats) or ann.params.circular):
            gap = (nxt.start - f.end) % L
            if gap > L // 2:
                gap -= L
        rows.append({
            "ID": sid, "type": f.kind, "gene": f.name, "product": _product(f),
            "start": f.start + 1, "end": (f.end - 1) % L + 1, "strand": "+" if f.strand == 1 else "-",
            "length": f.length, "start_codon": start_c, "stop_codon": stop_c,
            "anticodon": (f.anticodon or "").upper(), "intergenic_to_next": gap,
            "evidence": f.source, "score": round(f.score, 1) if f.score else None,
            "notes": "; ".join(f.notes)})
    return rows


def table2asn_validate(ann, wd: Path) -> str | None:
    exe = find("table2asn")
    if not exe:
        return None
    wd.mkdir(parents=True, exist_ok=True)
    sid = ann.seq_id.split()[0]
    p = ann.params
    topo = "circular" if p.circular else "linear"
    (wd / f"{sid}.fsa").write_text(
        f">{sid} [organism={p.organism}] [location=mitochondrion] [mgcode={p.gcode}] "
        f"[topology={topo}] [completeness={'complete' if p.circular else 'partial'}] [moltype=genomic DNA]\n"
        + "\n".join(ann.seq[i:i + 70] for i in range(0, len(ann.seq), 70)) + "\n")
    (wd / f"{sid}.tbl").write_text(to_tbl(ann))
    try:
        proc = run([exe, "-i", wd / f"{sid}.fsa", "-f", wd / f"{sid}.tbl", "-o", wd / f"{sid}.sqn",
                    "-V", "v", "-Z"], cwd=wd, timeout=600)
        log = proc.stderr
    except ToolError as exc:
        log = str(exc)
    val = wd / f"{sid}.val"
    return (val.read_text() if val.exists() else "") + ("\n" + log if log.strip() else "")
