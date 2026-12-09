"""Utilitários de I/O para FASTA/FASTQ, manipulação de sequências, downloads e metadados."""
from __future__ import annotations

import gzip
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

_COMPLEMENT = str.maketrans("ACGTNacgtnUu", "TGCANtgcanAa")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_filename(name: str, fallback: str = "file") -> str:
    """Remove caracteres inseguros (incluindo path traversal) para nomes de arquivo."""
    base = Path(name.strip()).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


def sample_id_from_path(path: Path) -> str:
    """Extrai um identificador canônico de amostra removendo extensões comuns de bioinformática."""
    name = path.name
    for suffix in (
        ".mito.bam",
        ".filtered.fastq.gz",
        ".trimmed.fastq.gz",
        ".fastq.gz",
        ".fq.gz",
        ".fastq",
        ".fq",
        ".fasta.gz",
        ".fa.gz",
        ".fasta",
        ".fa",
        ".bam",
    ):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def reverse_complement(seq: str) -> str:
    """Retorna o reverso complementar de uma sequência de DNA/RNA."""
    return seq.translate(_COMPLEMENT)[::-1]


def dna_to_rna(seq: str) -> str:
    return seq.upper().replace("T", "U")


def rna_to_dna(seq: str) -> str:
    return seq.upper().replace("U", "T")


def open_maybe_gzip(path: Path, mode: str = "rt"):
    if str(path).lower().endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8", errors="replace")
    return open(path, mode, encoding="utf-8", errors="replace")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Lê um arquivo FASTA (ou FASTA.GZ) retornando lista de (header_completo, sequencia)."""
    records: list[tuple[str, str]] = []
    if not path.exists():
        return records
    header: str | None = None
    chunks: list[str] = []
    with open_maybe_gzip(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks).upper()))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            records.append((header, "".join(chunks).upper()))
    return records


def fasta_id_from_header(header: str) -> str:
    """Retorna o primeiro token do cabeçalho FASTA (padrão de ferramentas como Bowtie2/RNAhybrid)."""
    return header.strip().split()[0] if header.strip() else ""


def read_fasta_dict(path: Path, use_short_id: bool = True) -> dict[str, str]:
    """Lê FASTA para dicionário {id: sequencia}."""
    out: dict[str, str] = {}
    for h, s in read_fasta(path):
        key = fasta_id_from_header(h) if use_short_id else h
        out[key] = s
    return out


def write_fasta(records: list[tuple[str, str]], out_path: Path, line_width: int = 80) -> Path:
    """Grava registros (header, sequencia) em formato FASTA."""
    ensure_dir(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as fh:
        for header, seq in records:
            fh.write(f">{header}\n")
            if line_width > 0:
                for i in range(0, len(seq), line_width):
                    fh.write(seq[i : i + line_width] + "\n")
            else:
                fh.write(seq + "\n")
    return out_path


def iter_fastq(path: Path) -> Iterator[tuple[str, str, str]]:
    """Itera sobre registros FASTQ/FASTQ.GZ gerando (header, seq, qual)."""
    with open_maybe_gzip(path, "rt") as fh:
        while True:
            header = fh.readline()
            if not header:
                break
            seq = fh.readline().strip()
            fh.readline()  # '+'
            qual = fh.readline().strip()
            yield header.strip().lstrip("@"), seq, qual


def extract_circular_subseq(seq: str, start: int, end: int, strand: str = "+") -> str:
    """
    Extrai subsequência [start, end) em genoma circular (ex: mtDNA),
    tratando wrap-around nas extremidades e fita reversa.
    """
    n = len(seq)
    if n == 0 or end <= start:
        return ""
    length = end - start
    if length >= n:
        sub = seq
    else:
        s_mod = start % n
        e_mod = s_mod + length
        if e_mod <= n:
            sub = seq[s_mod:e_mod]
        else:
            sub = seq[s_mod:] + seq[: e_mod - n]
    return reverse_complement(sub) if strand == "-" else sub


# -------------------------
# Persistência de estado da execução
# -------------------------
def save_run_state(workdir: Path, state: dict) -> Path:
    path = workdir / "run_state.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
    return path


def load_run_state(workdir: Path) -> dict:
    path = workdir / "run_state.json"
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# -------------------------
# Downloads seguros (streaming) NCBI / SRA / ENA
# -------------------------
def _stream_download(url: str, out_path: Path, timeout: int = 120, chunk_size: int = 1024 * 1024) -> None:
    """Baixa um arquivo via HTTP/HTTPS em streaming para não estourar a RAM."""
    ensure_dir(out_path.parent)
    tmp_path = out_path.with_suffix(out_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SmithHunterPy/1.0.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_fh.write(chunk)
        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def download_ncbi_fasta(accession: str, out_dir: Path, subdir: str = "") -> tuple[bool, str, Path | None]:
    """Baixa sequência FASTA do NCBI Nucleotide (Entrez efetch) validando cabeçalho '>'."""
    acc = accession.strip()
    if not acc:
        return False, "Accession cannot be empty.", None

    safe_acc = sanitize_filename(acc, fallback="ncbi_seq")
    target_dir = ensure_dir(out_dir / subdir) if subdir else ensure_dir(out_dir)
    out_path = target_dir / f"{safe_acc}.fasta"

    encoded = urllib.parse.quote(acc)
    url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={encoded}&rettype=fasta&retmode=text"
    )
    try:
        _stream_download(url, out_path, timeout=60)
        head = out_path.read_text(encoding="utf-8", errors="replace")[:300].strip()
        if not head.startswith(">"):
            out_path.unlink(missing_ok=True)
            return False, f"NCBI did not return a valid FASTA sequence for '{acc}'.", None
        return True, f"Sequence saved as {out_path.name}", out_path
    except urllib.error.HTTPError as e:
        return False, f"HTTP error {e.code} while downloading '{acc}' from NCBI.", None
    except Exception as e:
        return False, f"Error downloading '{acc}': {e}", None


def download_ncbi_genbank(accession: str, out_dir: Path, subdir: str = "") -> tuple[bool, str, Path | None]:
    """Downloads GenBank (.gb) annotation from NCBI Nucleotide for a mitochondrial genome."""
    acc = accession.strip()
    if not acc:
        return False, "Accession cannot be empty.", None

    safe_acc = sanitize_filename(acc, fallback="ncbi_mito")
    target_dir = ensure_dir(out_dir / subdir) if subdir else ensure_dir(out_dir)
    out_path = target_dir / f"{safe_acc}.gb"

    encoded = urllib.parse.quote(acc)
    url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=nuccore&id={encoded}&rettype=gbwithparts&retmode=text"
    )
    try:
        _stream_download(url, out_path, timeout=90)
        head = out_path.read_text(encoding="utf-8", errors="replace")[:300].strip()
        if not head.startswith("LOCUS"):
            out_path.unlink(missing_ok=True)
            return False, f"NCBI did not return a valid GenBank file for '{acc}'.", None
        return True, f"GenBank annotation saved as {out_path.name}", out_path
    except urllib.error.HTTPError as e:
        return False, f"HTTP error {e.code} while downloading GenBank '{acc}' from NCBI.", None
    except Exception as e:
        return False, f"Error downloading GenBank '{acc}': {e}", None


def download_sra_or_ncbi_srna(
    accession: str,
    out_dir: Path,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[bool, str, list[Path]]:
    """Baixa FASTQ(s) do SRA via API do ENA (streaming) ou FASTA do NCBI."""
    acc = accession.strip()
    if not acc:
        return False, "Accession cannot be empty.", []

    ensure_dir(out_dir)
    safe_acc = sanitize_filename(acc, fallback="srna_reads")

    if acc.upper().startswith(("SRR", "ERR", "DRR")):
        encoded = urllib.parse.quote(acc)
        api_url = (
            f"https://www.ebi.ac.uk/ena/portal/api/filereport"
            f"?accession={encoded}&result=read_run&fields=fastq_ftp&format=tsv"
        )
        try:
            req = urllib.request.Request(api_url, headers={"User-Agent": "SmithHunterPy/1.0.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read().decode("utf-8").strip()
            lines = content.splitlines()
            if len(lines) >= 2:
                cols = lines[1].split("\t")
                if len(cols) >= 2 and cols[1].strip():
                    ftp_links = [lnk.strip() for lnk in cols[1].split(";") if lnk.strip()]
                    downloaded: list[Path] = []
                    for idx, link in enumerate(ftp_links, start=1):
                        target_url = "https://" + link.replace("ftp://", "").replace("https://", "")
                        suffix = f"_{idx}" if len(ftp_links) > 1 else ""
                        out_file = out_dir / f"{safe_acc}{suffix}.fastq.gz"
                        if log_fn:
                            log_fn(f"Downloading {target_url} -> {out_file.name}")
                        _stream_download(target_url, out_file, timeout=300)
                        downloaded.append(out_file)
                    names = ", ".join(p.name for p in downloaded)
                    return True, f"FASTQ downloaded from ENA: {names}", downloaded
        except Exception as e:
            if log_fn:
                log_fn(f"ENA SRA fetch failed for {acc}: {e}")
            return False, f"Failed to download '{acc}' from ENA/SRA: {e}", []

    ok, msg, path = download_ncbi_fasta(acc, out_dir)
    return ok, msg, ([path] if path else [])


def download_bam_file(
    acc_or_url: str,
    out_dir: Path,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[bool, str, Path | None]:
    """Baixa arquivo BAM em streaming por URL direta ou código de acesso do ENA."""
    target = acc_or_url.strip()
    if not target:
        return False, "URL or accession cannot be empty.", None

    ensure_dir(out_dir)

    if target.startswith(("http://", "https://", "ftp://")):
        raw_name = Path(urllib.parse.urlparse(target).path).name or "sample.bam"
        safe_name = sanitize_filename(raw_name, fallback="sample.bam")
        if not safe_name.lower().endswith(".bam"):
            safe_name += ".bam"
        out_file = out_dir / safe_name
        try:
            _stream_download(target, out_file, timeout=300)
            return True, f"BAM downloaded: {out_file.name}", out_file
        except Exception as e:
            return False, f"Error downloading BAM from URL: {e}", None

    encoded = urllib.parse.quote(target)
    api_url = (
        f"https://www.ebi.ac.uk/ena/portal/api/filereport"
        f"?accession={encoded}&result=read_run&fields=submitted_ftp&format=tsv"
    )
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "SmithHunterPy/1.0.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read().decode("utf-8").strip()
        lines = content.splitlines()
        if len(lines) >= 2:
            cols = lines[1].split("\t")
            if len(cols) >= 2 and cols[1].strip():
                for link in cols[1].split(";"):
                    if link.strip().lower().endswith(".bam"):
                        target_url = "https://" + link.strip().replace("ftp://", "").replace("https://", "")
                        out_file = out_dir / f"{sanitize_filename(target)}.bam"
                        if log_fn:
                            log_fn(f"Downloading BAM from ENA: {target_url}")
                        _stream_download(target_url, out_file, timeout=300)
                        return True, f"BAM downloaded from ENA: {out_file.name}", out_file
    except Exception as e:
        if log_fn:
            log_fn(f"ENA BAM lookup failed: {e}")

    return False, "No BAM file found in ENA. Please provide a direct HTTP/FTP URL.", None
