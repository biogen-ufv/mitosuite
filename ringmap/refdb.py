"""Reference database.

Uses the MITOS2 layout (refseq89m/f/o, Zenodo 4284483):
    featureProt/<gene>.fas   proteins per gene (">NC_xxxx:cox1-... Species")
    featureNuc/<gene>.fas    nucleotide sequences (fallback for rRNAs via blastn)
    ncRNA/trn*.cm, rrnL.cm, rrnS.cm   Infernal models (MiTFi-like)

`build_from_refseq` builds featureProt/featureNuc from the current NCBI RefSeq
(mitochondrion.*.genomic.gbff.gz) with the lineage in the header, which enables
taxonomic filtering. The CMs are copied from an existing MITOS DB.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
import statistics
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from Bio import SeqIO

from . import genes

# ANNOT_DB_DIR may list several directories separated by ":" (e.g. data/db:/opt/ringmap/db)
DB_ROOTS = [Path(p) for p in os.environ.get(
    "ANNOT_DB_DIR", str(Path(__file__).resolve().parent.parent / "data" / "db")).split(os.pathsep) if p]
DB_ROOT = DB_ROOTS[0]
CACHE_ROOT = Path(os.environ.get("ANNOT_DATA_DIR", Path(__file__).resolve().parent.parent / "data")) / "refcache"


@dataclass
class RefProtein:
    pid: str
    gene: str
    acc: str
    species: str
    lineage: str
    seq: str


@dataclass
class RefDB:
    root: Path
    proteins: dict[str, list[RefProtein]] = field(default_factory=dict)
    trna_cm: Path | None = None
    rrna_cm: Path | None = None
    rrna_cms: dict[str, Path] = field(default_factory=dict)
    cm_clen: dict[str, int] = field(default_factory=dict)
    cache_dir: Path | None = None
    rrna_nuc: dict[str, Path] = field(default_factory=dict)
    median_len: dict[str, int] = field(default_factory=dict)
    # stop of each curated CDS (featureProt/stops.tsv): (accession, gene) -> "TAA" | "T" | "TA"
    stop_kind: dict[tuple[str, str], str] = field(default_factory=dict)
    # start codon of each curated CDS (same file, 4th column): (accession, gene) -> codon
    start_codon: dict[tuple[str, str], str] = field(default_factory=dict)
    # gene order of each curated reference (featureProt/gene_order.tsv): accession -> [(name, strand)]
    gene_order: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    # curated tRNAs (featureNuc/trna.fas, built by build-db): accession -> [(name, seq)]
    trna_nuc: dict[str, list[tuple[str, str]]] = field(default_factory=dict)

    _rrna_seqs: dict | None = None

    def rrna_refs(self, gene: str, accs: list[str]) -> list[tuple[str, str]]:
        """[(accession, seq)] of the curated rRNA `gene` of these accessions, in the given order
        (featureNuc/<gene>.fas, loaded on first use)."""
        if self._rrna_seqs is None:
            with _LOAD_LOCK:
                if self._rrna_seqs is None:
                    d: dict[str, dict[str, str]] = {}
                    for g, p in self.rrna_nuc.items():
                        for rec in SeqIO.parse(str(p), "fasta"):
                            d.setdefault(g, {}).setdefault(rec.id.split(":")[0].split(".")[0],
                                                           str(rec.seq).upper())
                    self._rrna_seqs = d
        seqs = self._rrna_seqs.get(gene, {})
        return [(a, seqs[a.split(".")[0]]) for a in accs if a.split(".")[0] in seqs]

    def trna_refs(self, accs: list[str]) -> list[tuple[str, str, str]]:
        """[(accession, name, seq)] of the curated tRNAs of these accessions, in the given order."""
        return [(a, n, s) for a in accs for n, s in self.trna_nuc.get(a.split(".")[0], [])]

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def is_metazoa(self) -> bool:
        return self.root.name.endswith("m") or "metazoa" in self.root.name.lower()


def list_dbs(roots: list[Path] | None = None) -> list[Path]:
    """Available DBs; the most recent RefSeq release first (default in the interface)."""
    found = {}
    for root in roots or DB_ROOTS:
        if root.exists():
            for p in root.iterdir():
                if (p / "featureProt").is_dir():
                    found.setdefault(p.name, p)

    def release(p: Path) -> int:
        m = re.search(r"refseq(\d+)", p.name)
        return int(m.group(1)) if m else -1
    return sorted(found.values(), key=lambda p: (-release(p), "rev" not in p.name, p.name))


_LOAD_LOCK = threading.RLock()


def _tmp_name(out: Path) -> Path:
    """Unique temp name next to `out` (safe across threads and processes; replace() is atomic)."""
    return out.with_name(f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _concat_cms(files: list[Path], out: Path) -> Path | None:
    if not files:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        tmp = _tmp_name(out)
        with open(tmp, "wb") as fh:
            for f in files:
                fh.write(f.read_bytes())
        tmp.replace(out)
    return out


def _cm_name(path: Path) -> str | None:
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("NAME"):
                return line.split()[1]
    return None


def _cm_clen(path: Path) -> int:
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("CLEN"):
                return int(line.split()[1])
    return 0


def load(root: str | Path) -> RefDB:
    """Loads a reference DB (memoized). Serialized so that concurrent first calls from the
    parallel workers of a job do not build the same cache files at once."""
    with _LOAD_LOCK:
        return _load(str(Path(root)))


@lru_cache(maxsize=4)
def _load(root: str) -> RefDB:
    root = Path(root)
    if not (root / "featureProt").is_dir():
        raise FileNotFoundError(f"Invalid reference DB (missing featureProt/): {root}")
    db = RefDB(root=root)
    for fas in sorted((root / "featureProt").glob("*.fas")):
        gene = genes.MITOS_PROT.get(fas.stem.lower())
        if not gene:
            continue
        lst = []
        for i, rec in enumerate(SeqIO.parse(str(fas), "fasta")):
            acc = rec.id.split(":")[0]
            desc = rec.description.split(None, 1)[1] if " " in rec.description else ""
            species, _, lineage = desc.partition("|")
            seq = str(rec.seq).rstrip("*").upper()
            if len(seq) >= 20:
                lst.append(RefProtein(f"{gene}|{acc}|{i}", gene, acc, species.strip(), lineage.strip(), seq))
        if lst:
            db.proteins[gene] = lst
            db.median_len[gene] = int(statistics.median(len(p.seq) for p in lst))

    key = hashlib.md5(str(root.resolve()).encode()).hexdigest()[:10]
    db.cache_dir = CACHE_ROOT / key
    ncrna = root / "ncRNA"
    if ncrna.is_dir():
        trn, rrn = [], []
        for cm in sorted(ncrna.glob("*.cm")):
            nm = _cm_name(cm) or ""
            if re.fullmatch(r"trn[A-Z]\d?", nm):
                trn.append(cm)
            elif nm in genes.RRNAS:
                rrn.append(cm)
                db.rrna_cms[nm] = cm
                db.cm_clen[nm] = _cm_clen(cm)
        db.trna_cm = _concat_cms(trn, CACHE_ROOT / key / "trna.cm")
        db.rrna_cm = _concat_cms(rrn, CACHE_ROOT / key / "rrna.cm")
    for g in genes.RRNAS:
        p = root / "featureNuc" / f"{g}.fas"
        if p.exists():
            db.rrna_nuc[g] = p
    p = root / "featureProt" / "stops.tsv"
    if p.exists():
        for line in open(p):
            acc, gene, kind, *rest = line.rstrip("\n").split("\t")
            db.stop_kind[(acc.split(".")[0], gene)] = kind
            if rest and rest[0]:
                db.start_codon[(acc.split(".")[0], gene)] = rest[0]
    p = root / "featureProt" / "gene_order.tsv"
    if p.exists():
        for line in open(p):
            acc, _, order = line.rstrip("\n").partition("\t")
            db.gene_order[acc.split(".")[0]] = [(x[:-2], 1 if x[-1] == "+" else -1) for x in order.split(",") if x]
    p = root / "featureNuc" / "trna.fas"
    if p.exists():
        for rec in SeqIO.parse(str(p), "fasta"):
            acc, _, name = rec.id.partition(":")
            db.trna_nuc.setdefault(acc.split(".")[0], []).append((name, str(rec.seq).upper()))
    return db


def trna_name(q: dict, gcode: int) -> str | None:
    """Curated tRNA name (MITOS convention) from GenBank qualifiers; trnL/trnS without subtype
    when the record has no anticodon."""
    ac = None
    if "anticodon" in q:
        m = re.search(r"seq:([acgtu]{3})", q["anticodon"][0], re.I)
        ac = m.group(1) if m else None
    cr = (q.get("codon_recognized") or [None])[0]
    return genes.resolve_trna(q.get("product", []) + q.get("gene", []), ac, cr, q.get("note", []), gcode)


def _write_trna(rec, f, gcode, org, lineage, out, handles, counts) -> None:
    name = trna_name(f.qualifiers, gcode)
    if not name or not name.startswith("trn") or name == "trnX":
        return
    try:
        seq = str(f.extract(rec.seq)).upper()
    except Exception:
        return
    if not (40 <= len(seq) <= 110) or set(seq) - set("ACGT"):
        return
    if name in ("trnL", "trnS"):
        name = genes.subtype_from_seq(name, seq) or name
    fn = out / "featureNuc" / "trna.fas"
    if fn not in handles:
        handles[fn] = open(fn, "w")
    handles[fn].write(f">{rec.id}:{name}\n{seq}\n")     # no lineage: ~4x smaller
    counts["tRNA"] = counts.get("tRNA", 0) + 1


def _start_codon(f, rec) -> str:
    try:
        return str(f.extract(rec.seq)[:3]).upper()
    except Exception:
        return ""


def _stop_kind(f) -> str:
    """Stop of a curated CDS: complete codon ("TAA") or incomplete, completed by polyadenylation
    ("T"/"TA"), from the length of the feature (codon_start 1 only)."""
    if (f.qualifiers.get("codon_start") or ["1"])[0] != "1":
        return ""
    return {0: "TAA", 1: "T", 2: "TA"}[len(f.location) % 3]


def write_stop_table(gbff_files: list[str], db_root: str) -> int:
    """featureProt/stops.tsv for an existing DB (build-db writes it too): stop kind and start
    codon of every CDS of the DB's accessions, read from the same RefSeq .gbff."""
    root = Path(db_root)
    accs = set()
    for fas in (root / "featureProt").glob("*.fas"):
        for line in open(fas):
            if line.startswith(">"):
                accs.add(line[1:].split(":")[0])
    inv = {v: k for k, v in genes.MITOS_PROT.items()}
    n = 0
    with open(root / "featureProt" / "stops.tsv", "w") as out:
        for path in gbff_files:
            opener = gzip.open if str(path).endswith(".gz") else open
            with opener(path, "rt") as fh:
                for rec in SeqIO.parse(fh, "genbank"):
                    if rec.id not in accs:
                        continue
                    gcode = next((int(f.qualifiers["transl_table"][0]) for f in rec.features
                                  if f.type == "CDS" and "transl_table" in f.qualifiers), 2)
                    for f in rec.features:
                        if f.type != "CDS" or "translation" not in f.qualifiers:
                            continue
                        q = f.qualifiers
                        g = genes.normalize((q.get("gene") or q.get("product") or [""])[0], gcode=gcode)
                        kind = _stop_kind(f) if g in inv else ""
                        if kind:
                            out.write(f"{rec.id}\t{g}\t{kind}\t{_start_codon(f, rec)}\n")
                            n += 1
    return n


def gene_order_of(rec, gcode: int) -> list[tuple[str, int, int]]:
    """[(name, strand, start)] of the CDS/rRNA/tRNA and control regions ("CR") of a curated
    record, sorted by start."""
    inv = {v: k for k, v in genes.MITOS_PROT.items()}
    out = []
    for f in rec.features:
        q = f.qualifiers
        if f.type == "D-loop" or (f.type == "misc_feature" and re.search(
                r"control region|D-loop|\bCR\d?\b", " ".join(q.get("note", []) + q.get("gene", [])), re.I)):
            try:
                if len(f.location) >= 100:
                    out.append(("CR", 1, int(f.location.start)))
            except Exception:
                pass
            continue
        if f.type not in ("CDS", "rRNA", "tRNA"):
            continue
        if f.type == "tRNA":
            name = trna_name(q, gcode)
            if not name or not name.startswith("trn") or name == "trnX":
                continue
        else:
            name = genes.normalize((q.get("gene") or q.get("product") or [""])[0], gcode=gcode)
            if name not in genes.RRNAS and name not in inv:
                continue
        try:
            out.append((name, int(f.location.strand or 1), int(f.location.start)))
        except Exception:
            continue
    return sorted(out, key=lambda x: x[2])


def write_gene_order(gbff_files: list[str], db_root: str) -> int:
    """featureProt/gene_order.tsv: accession, then the genes in genome order as name:strand
    (synteny of the curated references; build-db writes it too)."""
    root = Path(db_root)
    accs = set()
    for fas in (root / "featureProt").glob("*.fas"):
        for line in open(fas):
            if line.startswith(">"):
                accs.add(line[1:].split(":")[0])
    n = 0
    with open(root / "featureProt" / "gene_order.tsv", "w") as out:
        for path in gbff_files:
            opener = gzip.open if str(path).endswith(".gz") else open
            with opener(path, "rt") as fh:
                for rec in SeqIO.parse(fh, "genbank"):
                    if rec.id not in accs:
                        continue
                    gcode = next((int(f.qualifiers["transl_table"][0]) for f in rec.features
                                  if f.type == "CDS" and "transl_table" in f.qualifiers), 2)
                    order = gene_order_of(rec, gcode)
                    if order:
                        out.write(rec.id + "\t" + ",".join(f"{g}:{'+' if st == 1 else '-'}" for g, st, _ in order) + "\n")
                        n += 1
    return n


def build_from_refseq(gbff_files: list[str], out_root: str, cm_from: str | None = None,
                      taxon: str | None = None, reviewed_only: bool = True,
                      skip_tool_annotated: bool = True) -> dict:
    """Build featureProt/featureNuc from RefSeq mitochondrion .gbff(.gz).
    reviewed_only: keep only records marked 'REVIEWED REFSEQ' (~2/3 of the release; the
    PROVISIONAL ones are a copy of the submission without curation).
    skip_tool_annotated: drop records whose COMMENT says they were annotated with MITOS/MitoZ
    (avoids feeding those tools' start/stop errors back into the references)."""
    out = Path(out_root)
    (out / "featureProt").mkdir(parents=True, exist_ok=True)
    (out / "featureNuc").mkdir(parents=True, exist_ok=True)
    inv = {v: k for k, v in genes.MITOS_PROT.items()}
    handles, counts = {}, {}
    try:
        for path in gbff_files:
            opener = gzip.open if str(path).endswith(".gz") else open
            with opener(path, "rt") as fh:
                for rec in SeqIO.parse(fh, "genbank"):
                    lineage = ";".join(rec.annotations.get("taxonomy", []))
                    if taxon and taxon.lower() not in lineage.lower():
                        continue
                    comment = rec.annotations.get("comment", "")
                    if reviewed_only and "REVIEWED REFSEQ" not in comment:
                        counts["_skipped_not_reviewed"] = counts.get("_skipped_not_reviewed", 0) + 1
                        continue
                    if skip_tool_annotated and re.search(r"\b(MITOS2?|MitoZ)\b", comment):
                        counts["_skipped_tool_annotated"] = counts.get("_skipped_tool_annotated", 0) + 1
                        continue
                    counts["_records"] = counts.get("_records", 0) + 1
                    org = rec.annotations.get("organism", "")
                    gcode = 2
                    for f in rec.features:
                        if f.type == "CDS" and "transl_table" in f.qualifiers:
                            gcode = int(f.qualifiers["transl_table"][0])
                            break
                    for f in rec.features:
                        if f.type not in ("CDS", "rRNA", "tRNA"):
                            continue
                        q = f.qualifiers
                        if f.type == "tRNA":
                            _write_trna(rec, f, gcode, org, lineage, out, handles, counts)
                            continue
                        g = genes.normalize((q.get("gene") or q.get("product") or [""])[0], gcode=gcode)
                        if f.type == "CDS" and g in inv and "translation" in q:
                            fn, seq = out / "featureProt" / f"{inv[g]}.fas", q["translation"][0]
                            kind = _stop_kind(f)
                            if kind:
                                sf = out / "featureProt" / "stops.tsv"
                                if sf not in handles:
                                    handles[sf] = open(sf, "w")
                                handles[sf].write(f"{rec.id}\t{g}\t{kind}\t{_start_codon(f, rec)}\n")
                        elif f.type == "rRNA" and g in genes.RRNAS:
                            try:
                                seq = str(f.extract(rec.seq))
                            except Exception:   # record without sequence (annotation only)
                                counts["_rrna_without_sequence"] = counts.get("_rrna_without_sequence", 0) + 1
                                continue
                            fn = out / "featureNuc" / f"{g}.fas"
                        else:
                            continue
                        if fn not in handles:
                            handles[fn] = open(fn, "w")
                        handles[fn].write(f">{rec.id}:{g} {org}|{lineage}\n{seq}\n")
                        counts[g] = counts.get(g, 0) + 1
    finally:
        for h in handles.values():
            h.close()
    write_gene_order(gbff_files, str(out))   # synteny of the references (featureProt/gene_order.tsv)
    if cm_from:
        src = Path(cm_from) / "ncRNA"
        if src.is_dir():
            shutil.copytree(src, out / "ncRNA", dirs_exist_ok=True)
    return counts


def seed_clusters(db: RefDB, min_id: float = 0.9, genes_: tuple = ("COX1", "CYTB"),
                  threads: int = 4) -> dict[str, list[str]] | None:
    """Clusters the pass-1 seed proteins with MMseqs2 (once per DB, cached on disk).
    Returns {representative_pid: [member_pids]} or None when MMseqs2 is not available."""
    from .tools import find
    exe = find("mmseqs")
    if not exe or db.cache_dir is None:
        return None
    out = db.cache_dir / f"seeds_{'_'.join(genes_)}_{min_id}.tsv"
    with _LOAD_LOCK:
        if not out.exists():
            _cluster(exe, db, genes_, min_id, threads, out)
    if not out.exists():
        return None
    clusters: dict[str, list[str]] = {}
    for line in open(out):
        rep, mem = line.rstrip("\n").split("\t")
        clusters.setdefault(rep, []).append(mem)
    return clusters


def _cluster(exe: str, db: RefDB, genes_: tuple, min_id: float, threads: int, out: Path) -> None:
    import subprocess
    import tempfile
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        faa = Path(tmp) / "seeds.faa"
        faa.write_text("".join(f">{p.pid}\n{p.seq}\n" for g in genes_ for p in db.proteins.get(g, [])))
        r = subprocess.run([exe, "easy-cluster", str(faa), str(Path(tmp) / "c"), str(Path(tmp) / "t"),
                            "--min-seq-id", str(min_id), "-c", "0.8", "--threads", str(threads), "-v", "1"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return
        part = _tmp_name(out)
        shutil.move(str(Path(tmp) / "c_cluster.tsv"), str(part))
        part.replace(out)
