"""Nuclear genomes downloaded by the jobs (NCBI assembly accession or a URL), kept in a shared cache: a genome
of several GB is downloaded once and later jobs link to it. Browser uploads stop at a few hundred MB.

data/smithhunter/genomes/<key>/genomic.fna   uncompressed FASTA
                              genomic.gff    NCBI annotation (assemblies only, when asked)
                              source.json    where it came from
"""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import re
import shutil
import os
import time
from pathlib import Path
from typing import Callable

from . import netsafe
from .pipeline import DATA_DIR

GENOMES_DIR = DATA_DIR / "genomes"
ASSEMBLY_ACC = re.compile(r"^GC[AF]_\d{9}(\.\d+)?$")
URL_RE = re.compile(r"^(https?|ftp)://\S+$", re.I)
NCBI_FTP = "https://ftp.ncbi.nlm.nih.gov/genomes/all"
UA = {"User-Agent": "MitoSuite-SmithHunter"}
# uncompressed genome size cap; the largest assemblies (some plants, lungfish) pass 40 GB
MAX_GENOME_BYTES = int(float(os.environ.get("SMITH_MAX_GENOME_GB", 50)) * 1e9)
MIN_FREE_BYTES = 5 * 10**9        # never fill the disk: keep this much free after a download


# headers of organelle sequences in genome assemblies: NCBI "... mitochondrion, complete genome", Ensembl ">MT dna:...",
# UCSC ">chrM"; they are not nuclear and must not be used as such
ORGANELLE = re.compile(r"mitochondri|chloroplast|plastid|apicoplast|kinetoplast|^(chrM|chrMT|MT|M|Mito|mtDNA)\b",
                       re.I)


def organelle_ids(fasta: Path) -> set[str]:
    """IDs of the organelle sequences of a FASTA (from the headers; remembered next to the file)."""
    real = Path(fasta).resolve()
    memo = real.with_name(real.name + ".organelles.json")
    try:
        if memo.exists() and memo.stat().st_mtime >= real.stat().st_mtime:
            return set(json.loads(memo.read_text()))
    except OSError:
        pass
    ids = set()
    with open(real, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                head = line[1:].decode("utf-8", "replace").strip()
                if ORGANELLE.search(head):
                    ids.add(head.split()[0] if head else "")
    try:
        memo.write_text(json.dumps(sorted(ids)))
    except OSError:
        pass
    return ids


def without(fasta: Path, ids: set[str], out: Path) -> Path:
    """Copy of a FASTA without the records whose ID is in ids (streamed)."""
    keep = True
    with open(fasta, "rb") as src, open(out, "wb") as dst:
        for line in src:
            if line.startswith(b">"):
                keep = line[1:].split(maxsplit=1)[0].decode("utf-8", "replace") not in ids if line[1:].strip() \
                    else True
            if keep:
                dst.write(line)
    return out


def check_source(source: str) -> str:
    """'' when the source is an assembly accession or a URL, else the error message."""
    s = (source or "").strip()
    if ASSEMBLY_ACC.match(s.upper()):
        return ""
    if URL_RE.match(s):
        return netsafe.check_syntax(s)
    return f"Not an NCBI assembly accession (GCF_/GCA_ + 9 digits) nor an http(s)/ftp link: {netsafe.redact(s)}"


def _key(source: str) -> str:
    s = source.strip()
    if ASSEMBLY_ACC.match(s.upper()):
        return s.upper()
    return "url-" + hashlib.sha1(s.encode()).hexdigest()[:16]


def assembly_folder(acc: str) -> str:
    """URL of the NCBI FTP folder of an assembly; without a version, the latest one."""
    acc = acc.upper()
    base, _, ver = acc.partition(".")
    digits = base[4:]
    parent = f"{NCBI_FTP}/{base[:3]}/{digits[0:3]}/{digits[3:6]}/{digits[6:9]}/"
    with netsafe.urlopen(parent, UA, timeout=60) as r:
        listing = r.read(16 << 20).decode("utf-8", "replace")
    dirs = sorted(set(re.findall(rf'href="({re.escape(base)}\.(\d+)_[^"/]*)/', listing)), key=lambda x: int(x[1]))
    if ver:
        dirs = [d for d in dirs if d[1] == ver]
    if not dirs:
        raise RuntimeError(f"Assembly {acc} not found at NCBI ({parent})")
    return parent + dirs[-1][0] + "/"


def _download(url: str, out: Path, log: Callable, what: str) -> None:
    """Streams url to disk (progress in the log), then decompresses it when it is gzip (by its magic bytes)."""
    raw = out.with_name(out.name + ".download")
    t0, last = time.time(), [0.0]
    limit = min(MAX_GENOME_BYTES, _room(out))
    if limit <= 0:
        raise netsafe.TooLarge(f"Not enough free disk space to download the {what} "
                               f"({MIN_FREE_BYTES / 1e9:.0f} GB must stay free).")
    try:
        with netsafe.urlopen(url, UA, timeout=120) as r, open(raw, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0)
            if total > limit:
                raise netsafe.TooLarge(f"The {what} has {total / 1e9:.1f} GB; the limit here is {limit / 1e9:.1f} GB "
                                       "(SMITH_MAX_GENOME_GB, free disk space).")

            def tick(got):
                if time.time() - last[0] > 15:
                    last[0] = time.time()
                    pct = f" of {total / 1e6:.0f} MB" if total else ""
                    log(f"Downloading {what}: {got / 1e6:.0f} MB{pct} ({time.time() - t0:.0f} s)")
            got = netsafe.copy_capped(r, fh, limit, on_chunk=tick)
        with open(raw, "rb") as fh:
            gz = fh.read(2) == b"\x1f\x8b"
        if gz:
            log(f"Decompressing {what} ({got / 1e6:.0f} MB)")
            part = out.with_name(out.name + ".part")
            with gzip.open(raw, "rb") as src, open(part, "wb") as dst:     # capped: no gzip bomb
                netsafe.copy_capped(src, dst, min(MAX_GENOME_BYTES, _room(out)))   # raw file already counted
            part.replace(out)
            raw.unlink()
        else:
            raw.replace(out)
    finally:
        for f in (raw, out.with_name(out.name + ".part")):
            f.unlink(missing_ok=True)


def _room(path: Path) -> int:
    """Bytes that may still be written next to path, keeping MIN_FREE_BYTES free."""
    try:
        return max(0, shutil.disk_usage(path.parent).free - MIN_FREE_BYTES)
    except OSError:
        return MAX_GENOME_BYTES


def _check_fasta(path: Path) -> None:
    with open(path, "rb") as fh:
        first = fh.read(1)
    if first != b">":
        path.unlink(missing_ok=True)
        raise RuntimeError("The downloaded file is not a FASTA (it does not start with '>').")


def fetch(source: str, log: Callable, annotation: bool = False) -> tuple[Path, Path | None]:
    """(genomic.fna, genomic.gff or None) of an assembly accession or a URL, from the cache when there."""
    err = check_source(source)
    if err:
        raise ValueError(err)
    source = source.strip()
    d = GENOMES_DIR / _key(source)
    d.mkdir(parents=True, exist_ok=True)
    fna, gff = d / "genomic.fna", d / "genomic.gff"
    with open(d / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)                  # two jobs asking for the same genome: one download
        is_asm = bool(ASSEMBLY_ACC.match(source.upper()))
        need_gff = annotation and is_asm and not gff.exists()
        if not fna.exists() or need_gff:
            folder = assembly_folder(source) if is_asm else ""
            name = folder.rstrip("/").rsplit("/", 1)[-1] if is_asm else ""
            if not fna.exists():
                url = f"{folder}{name}_genomic.fna.gz" if is_asm else source
                log(f"Downloading the nuclear genome {netsafe.redact(source)} ({netsafe.redact(url)})")
                _download(url, fna, log, "genome")
                _check_fasta(fna)
                (d / "source.json").write_text(json.dumps({"source": netsafe.redact(source),
                                                           "url": netsafe.redact(url),
                                                           "date": time.strftime("%Y-%m-%d %H:%M:%S")}))
                log(f"Nuclear genome saved ({fna.stat().st_size / 1e6:.0f} MB); later jobs reuse it")
            if need_gff:
                log(f"Downloading the annotation (GFF3) of {source}")
                _download(f"{folder}{name}_genomic.gff.gz", gff, log, "annotation")
        else:
            log(f"Nuclear genome {netsafe.redact(source)} found in the cache")
        (d / "used").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    if annotation and not gff.exists():
        raise RuntimeError(f"No GFF3 annotation for {source}: give an NCBI assembly with annotation (GCF_ "
                           "RefSeq assemblies have one) or upload the genome and the GFF3.")
    return fna, (gff if gff.exists() else None)


def link(target: Path, at: Path) -> None:
    """at -> target (symbolic link: the job's inputs point to the cached genome, nothing is copied)."""
    at.parent.mkdir(parents=True, exist_ok=True)
    if at.exists() or at.is_symlink():
        at.unlink()
    try:
        at.symlink_to(target)
    except OSError:
        shutil.copyfile(target, at)


def cleanup(days: float) -> int:
    """Removes cached genomes and nuclear indexes not used for `days` days, unless a job still links to them
    (the jobs themselves are removed after the same time). Returns how many folders went away."""
    from .pipeline import INDEX_DIR
    if days <= 0:
        return 0
    now, removed = time.time(), 0
    linked = set()
    jobs_dir = DATA_DIR / "jobs"
    if jobs_dir.is_dir():
        for p in jobs_dir.glob("*/inputs/*"):
            if p.is_symlink():
                try:
                    linked.add(p.resolve().parent)
                except OSError:
                    pass
    for base in (GENOMES_DIR, INDEX_DIR):
        if not base.is_dir():
            continue
        for d in base.iterdir():
            if not d.is_dir() or d.resolve() in linked:
                continue
            stamp = d / "used" if (d / "used").exists() else d
            try:
                if now - stamp.stat().st_mtime > days * 86400:
                    with open(d / ".lock", "w") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)   # in use by a job: skip
                        shutil.rmtree(d, ignore_errors=True)
                    removed += 1
            except (OSError, BlockingIOError):
                continue
    return removed
