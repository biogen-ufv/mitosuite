"""Zero-dependency remote NCBI QBLAST client with batching, polite rate-limiting, and disk cache."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .models import BlastConfig, BlastHit, HiddenORF
from .orf_finder import score_orf_priority

NCBI_BLAST_URL = "https://blast.ncbi.nlm.nih.gov/Blast.cgi"

# NCBI Common URL API usage guidelines: no more than one request every 10 s from this server, and no
# poll of any single RID more often than once a minute. Breaking them gets the server's IP blocked
# for every MitoSuite user, so the limits are process-wide.
MIN_REQUEST_GAP_SEC = 10.0
MIN_POLL_GAP_SEC = 60.0
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
ALLOWED_PROGRAMS = {"blastp", "blastx"}
ALLOWED_DATABASES = {"swissprot", "refseq_protein", "nr", "pdb"}
_CACHE_KEY_RE = re.compile(r"^[0-9a-f]{64}$")

# Valid NCBI BLASTP affine gap costs ("existence extension") for each scoring matrix.
# Omitting GAPCOSTS with PAM30 causes NCBI QBLAST to reject the submission with
# "Message ID#36 Error: Gap existence and extension values of 11 and 1 not supported for PAM30".
_MATRIX_GAPCOSTS: Dict[str, str] = {
    "PAM30": "9 1",
    "PAM70": "10 1",
    "PAM250": "14 2",
    "BLOSUM80": "10 1",
    "BLOSUM62": "11 1",
    "BLOSUM45": "15 2",
}
_INVALID_RIDS = {"RTOE", "RID", "STATUS", "UNKNOWN", "FAILED", "WAITING", "READY"}
_SHORT_PEPTIDE_MAX_AA = 35
_MAX_POLL_RETRIES = 2

_request_lock = threading.Lock()
_last_request = 0.0

ProgressCallback = Callable[[int, int, str], None]


class BlastThrottledError(RuntimeError):
    """Raised when NCBI QBLAST reports a queue wait (RTOE) far beyond our timeout (IP throttling/overload)."""


def _extract_organism_from_title(title: str) -> str:
    m = re.search(r"\[([^\[\]]+)\]\s*$", title)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"OS=([^=]+?)(?:\s+OX=|\s+GN=|\s+PE=|$)", title)
    if m2:
        return m2.group(1).strip()
    return ""


def _cache_key(seq: str, cfg: BlastConfig) -> str:
    payload = f"{cfg.program}|{cfg.database}|{cfg.evalue}|{cfg.max_hits}|{cfg.entrez_query}|{seq.upper()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_cached_hits(cache_dir: Optional[str], key: str) -> Optional[List[BlastHit]]:
    if not cache_dir or not _CACHE_KEY_RE.match(key):
        return None
    p = Path(cache_dir) / f"{key}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return [BlastHit(**item) for item in data]
    except Exception:
        return None


def _save_cached_hits(cache_dir: Optional[str], key: str, hits: List[BlastHit]) -> None:
    if not cache_dir or not _CACHE_KEY_RE.match(key):
        return
    try:
        d = Path(cache_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{key}.json"
        # Write-then-rename: concurrent sessions never read a half-written cache file
        tmp = d / f".{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps([h.to_dict() for h in hits], indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        pass


def cleanup_cache(cache_dir: str | Path, max_age_days: float) -> int:
    """Remove cached BLAST results written more than `max_age_days` ago, and stale temp files. Returns the count."""
    d = Path(cache_dir)
    if max_age_days <= 0 or not d.is_dir():
        return 0
    limit = time.time() - max_age_days * 86400
    n = 0
    for f in d.iterdir():
        try:
            stale_tmp = f.name.endswith(".tmp") and f.stat().st_mtime < time.time() - 3600
            if f.is_file() and (stale_tmp or (f.suffix == ".json" and f.stat().st_mtime < limit)):
                f.unlink()
                n += 1
        except OSError:
            continue
    return n


def parse_blast_xml(xml_text: str, max_hits: int = 5) -> Dict[str, List[BlastHit]]:
    """Parse NCBI BLAST XML output (single or multi-query batch) into {query_id: [BlastHit]}."""
    results: Dict[str, List[BlastHit]] = {}
    root = ET.fromstring(xml_text)

    for iteration in root.findall(".//Iteration"):
        q_def = (iteration.findtext("Iteration_query-def") or "").strip()
        q_id = q_def.split()[0] if q_def else (iteration.findtext("Iteration_query-ID") or "query")
        q_len_str = iteration.findtext("Iteration_query-len") or "0"
        q_len = max(1, int(q_len_str)) if q_len_str.isdigit() else 1

        hits_list: List[BlastHit] = []
        for hit_el in iteration.findall(".//Hit")[:max_hits]:
            acc = (hit_el.findtext("Hit_accession") or hit_el.findtext("Hit_id") or "").strip()
            title = (hit_el.findtext("Hit_def") or "").strip()
            hsp = hit_el.find(".//Hsp")
            if hsp is None:
                continue

            evalue = float(hsp.findtext("Hsp_evalue") or "10.0")
            bit_score = float(hsp.findtext("Hsp_bit-score") or "0.0")
            align_len = max(1, int(hsp.findtext("Hsp_align-len") or "1"))
            identity = int(hsp.findtext("Hsp_identity") or "0")
            positive = int(hsp.findtext("Hsp_positive") or str(identity))
            gaps = int(hsp.findtext("Hsp_gaps") or "0")
            q_from = int(hsp.findtext("Hsp_query-from") or "0")
            q_to = int(hsp.findtext("Hsp_query-to") or "0")
            h_from = int(hsp.findtext("Hsp_hit-from") or "0")
            h_to = int(hsp.findtext("Hsp_hit-to") or "0")
            qseq = (hsp.findtext("Hsp_qseq") or "").strip()
            midline = (hsp.findtext("Hsp_midline") or "").strip()
            hseq = (hsp.findtext("Hsp_hseq") or "").strip()

            # Compute coverage relative to query length (adjusted for blastx nt->aa if needed)
            covered = abs(q_to - q_from) + 1
            qcov = min(100.0, round((covered / q_len) * 100.0, 1))
            ident_pct = round((identity / align_len) * 100.0, 1)
            pos_pct = round((positive / align_len) * 100.0, 1)
            mismatches = max(0, align_len - identity - gaps)

            hits_list.append(
                BlastHit(
                    accession=acc,
                    title=title,
                    organism=_extract_organism_from_title(title),
                    evalue=evalue,
                    bit_score=round(bit_score, 1),
                    identity_pct=ident_pct,
                    positives_pct=pos_pct,
                    query_coverage_pct=qcov,
                    align_len=align_len,
                    mismatches=mismatches,
                    gaps=gaps,
                    query_start=q_from,
                    query_end=q_to,
                    subject_start=h_from,
                    subject_end=h_to,
                    query_seq=qseq,
                    midline=midline,
                    subject_seq=hseq,
                )
            )
        results[q_id] = hits_list
    return results


def _throttle() -> None:
    """Wait until MIN_REQUEST_GAP_SEC has passed since this process's last NCBI BLAST request."""
    global _last_request
    with _request_lock:
        wait = _last_request + MIN_REQUEST_GAP_SEC - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()


def _read_capped(resp) -> str:
    raw = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("NCBI BLAST response exceeds the size limit.")
    return raw.decode("utf-8", errors="replace")


def _http_post(url: str, params: Dict[str, str], timeout: float = 30.0) -> str:
    params = {k: v for k, v in params.items() if v != ""}
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": "SMAUG/1.0 (Simple Mitochondrial ORF Finder)"},
        method="POST",
    )
    _throttle()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return _read_capped(resp)


def _http_get(url: str, params: Dict[str, str], timeout: float = 30.0) -> str:
    params = {k: v for k, v in params.items() if v != ""}
    full_url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        full_url,
        headers={"User-Agent": "SMAUG/1.0 (Simple Mitochondrial ORF Finder)"},
    )
    _throttle()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return _read_capped(resp)


def _validate_config(cfg: BlastConfig) -> None:
    if cfg.program not in ALLOWED_PROGRAMS:
        raise ValueError(f"Unsupported BLAST program '{cfg.program}'.")
    if cfg.database not in ALLOWED_DATABASES:
        raise ValueError(f"Unsupported BLAST database '{cfg.database}'.")
    if len(cfg.entrez_query) > 500 or any(c in cfg.entrez_query for c in "\r\n\0"):
        raise ValueError("Invalid Entrez query.")


def _extract_qblast_error(body: str) -> str:
    """Extract a readable NCBI QBLAST error message from an HTML/text response."""
    m = re.search(r"Message ID#\d+[^<]*", body, re.S)
    if m:
        detail = re.sub(r"\s+", " ", m.group(0)).strip()
        return detail[:300]
    m_err = re.search(r'<p[^>]*class=["\']error["\'][^>]*>(.*?)</p>', body, re.S | re.I)
    if m_err:
        detail = re.sub(r"<[^>]+>", " ", m_err.group(1))
        detail = re.sub(r"\s+", " ", detail).strip()
        if detail:
            return detail[:300]
    snippet = re.sub(r"<[^>]+>", " ", body)
    return re.sub(r"\s+", " ", snippet).strip()[:240] or "empty response from NCBI"


def _parse_qblast_put_response(body: str) -> Tuple[str, float]:
    """Parse RID and RTOE strictly from single lines inside QBlastInfoBegin..QBlastInfoEnd."""
    block_m = re.search(r"QBlastInfoBegin(.*?)QBlastInfoEnd", body, re.S)
    info = block_m.group(1) if block_m else body

    # Use [ \t]* (never \s*) so an empty "RID =\nRTOE =" never captures "RTOE" as the RID.
    rid_match = re.search(r"(?m)^[ \t]*RID[ \t]*=[ \t]*([A-Z0-9\-]+)[ \t]*$", info)
    rtoe_match = re.search(r"(?m)^[ \t]*RTOE[ \t]*=[ \t]*(\d+)[ \t]*$", info)

    rid = rid_match.group(1).strip() if rid_match else ""
    if not rid or rid.upper() in _INVALID_RIDS:
        raise RuntimeError(f"NCBI QBLAST submission failed: {_extract_qblast_error(body)}")

    rtoe = float(rtoe_match.group(1)) if rtoe_match else MIN_REQUEST_GAP_SEC
    return rid, max(MIN_REQUEST_GAP_SEC, rtoe)


def submit_qblast_batch(
    queries: List[Tuple[str, str]],
    cfg: BlastConfig,
) -> Tuple[str, float]:
    """Submit a batch of (query_id, sequence) pairs to NCBI QBLAST and return (RID, RTOE)."""
    fasta_query = "\n".join(f">{qid}\n{seq}" for qid, seq in queries)
    avg_len = sum(len(s) for _, s in queries) / max(1, len(queries))
    is_short_peptide = cfg.program == "blastp" and cfg.auto_short_params and avg_len <= _SHORT_PEPTIDE_MAX_AA

    params: Dict[str, str] = {
        "CMD": "Put",
        "PROGRAM": cfg.program,
        "DATABASE": cfg.database,
        "QUERY": fasta_query,
        "EXPECT": str(cfg.evalue),
        "HITLIST_SIZE": str(cfg.max_hits),
        "FORMAT_TYPE": "XML",
        "TOOL": "SMAUG",
        "EMAIL": cfg.email,
    }
    if cfg.entrez_query:
        params["ENTREZ_QUERY"] = cfg.entrez_query

    if is_short_peptide:
        matrix = (cfg.matrix or "PAM30").upper()
        params["WORD_SIZE"] = str(cfg.word_size or 2)
        params["MATRIX_NAME"] = matrix
        params["GAPCOSTS"] = _MATRIX_GAPCOSTS.get(matrix, "9 1")
        params["COMPOSITION_BASED_STATISTICS"] = "0"
    elif cfg.word_size:
        params["WORD_SIZE"] = str(cfg.word_size)

    body = _http_post(NCBI_BLAST_URL, params, timeout=45.0)
    return _parse_qblast_put_response(body)


def poll_and_fetch_qblast(
    rid: str,
    cfg: BlastConfig,
    *,
    initial_wait: float = 5.0,
    on_status: Optional[Callable[[str], None]] = None,
) -> Dict[str, List[BlastHit]]:
    """Poll NCBI QBLAST for RID completion and return parsed hits dict."""
    if not rid or rid.upper() in _INVALID_RIDS:
        raise RuntimeError(f"Invalid NCBI BLAST RID '{rid}'.")

    # If NCBI places this server's IP in a long fair-share penalty queue (e.g. RTOE = 22,000s),
    # abort immediately instead of polling uselessly for 15 minutes and worsening the IP throttle.
    throttle_limit = max(cfg.timeout_sec * 1.5, 1800.0)
    if initial_wait > throttle_limit:
        raise BlastThrottledError(
            f"NCBI QBLAST queue wait estimate (RTOE={int(initial_wait)}s) far exceeds the "
            f"{cfg.timeout_sec:.0f}s timeout (RID {rid}). NCBI is currently throttling or heavily loaded; "
            f"try again later or reduce concurrent BLAST queries."
        )

    deadline = time.monotonic() + cfg.timeout_sec
    wait_sec = max(MIN_REQUEST_GAP_SEC, min(initial_wait, 60.0))
    poll_errors = 0

    while True:
        time.sleep(wait_sec)
        if on_status:
            on_status(f"Polling NCBI BLAST RID {rid}...")
        try:
            status_body = _http_get(
                NCBI_BLAST_URL,
                {
                    "CMD": "Get",
                    "FORMAT_OBJECT": "SearchInfo",
                    "RID": rid,
                    "TOOL": "SMAUG",
                    "EMAIL": cfg.email,
                },
                timeout=30.0,
            )
            poll_errors = 0
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            poll_errors += 1
            if poll_errors > _MAX_POLL_RETRIES or time.monotonic() >= deadline:
                raise RuntimeError(f"NCBI BLAST poll failed for RID {rid}: {exc}") from exc
            wait_sec = max(MIN_POLL_GAP_SEC, cfg.poll_interval_sec)
            continue

        status_m = re.search(r"Status\s*=\s*(READY|WAITING|FAILED|UNKNOWN)", status_body)
        status = status_m.group(1) if status_m else ""
        if status == "READY":
            if re.search(r"ThereAreHits\s*=\s*no\b", status_body, re.I) and not re.search(
                r"ThereAreHits\s*=\s*yes\b", status_body, re.I
            ):
                return {}
            break
        if status == "FAILED":
            raise RuntimeError(f"NCBI BLAST job {rid} reported Status=FAILED.")
        if status == "UNKNOWN":
            raise RuntimeError(f"NCBI BLAST job {rid} expired or is UNKNOWN.")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"NCBI BLAST job {rid} timed out after {cfg.timeout_sec:.0f}s.")
        wait_sec = max(MIN_POLL_GAP_SEC, cfg.poll_interval_sec)

    xml_body = _http_get(
        NCBI_BLAST_URL,
        {
            "CMD": "Get",
            "FORMAT_TYPE": "XML",
            "RID": rid,
            "TOOL": "SMAUG",
            "EMAIL": cfg.email,
        },
        timeout=60.0,
    )
    if "<BlastOutput>" not in xml_body:
        return {}
    return parse_blast_xml(xml_body, max_hits=cfg.max_hits)


def _apply_blast_annotation(orf: HiddenORF, hits: List[BlastHit], inferred_from: str = "") -> None:
    """Update an ORF's BLAST fields and refine its annotation product/note.

    `inferred_from` names the conserved cluster whose representative was searched when these hits
    were not obtained for this ORF itself; the product and the note then say so.
    """
    orf.blast_hits = hits
    orf.blast_inferred_from = inferred_from
    src = f" by similarity to {inferred_from}" if inferred_from else ""
    if hits:
        orf.blast_status = "hit"
        top = hits[0]
        clean_title = re.sub(r"\s*\[[^\[\]]+\]\s*$", "", top.title).strip()
        short_title = clean_title.split(";")[0][:90].strip()
        if top.evalue <= 1e-2 or top.identity_pct >= 60.0:
            orf.annotation_product = f"{short_title} (BLASTp {top.identity_pct:.0f}% id{', inferred' if inferred_from else ''})"
        else:
            orf.annotation_product = (
                f"putative {short_title} homolog ({top.identity_pct:.0f}% id{', inferred' if inferred_from else ''})"
            )
        orf.annotation_note = (
            f"{orf.host_summary}; top NCBI BLAST hit{src}: {top.accession} "
            f"'{short_title}' [{top.organism or 'unknown organism'}] "
            f"(E={top.evalue:.2e}, id={top.identity_pct:.1f}%, cov={top.query_coverage_pct:.1f}%)."
        )
        if inferred_from:
            orf.annotation_note += (
                " This ORF was not searched: the values are those of the cluster representative."
            )
    else:
        orf.blast_status = "no_hit"
        if inferred_from:
            orf.annotation_note += f" No hit for the representative of {inferred_from}; this ORF was not searched."
    orf.mdp_score = score_orf_priority(orf)


def run_remote_blast(
    orfs: List[HiddenORF],
    cfg: BlastConfig,
    *,
    on_progress: Optional[ProgressCallback] = None,
    preserve_order: bool = False,
) -> List[str]:
    """Run remote NCBI QBLAST for prioritized hidden ORFs. Returns a list of warnings."""
    warnings: List[str] = []
    if not cfg.enabled or not orfs:
        return warnings
    _validate_config(cfg)

    # Prioritize ORFs by MDP/priority score (unless caller already ordered them, e.g. conserved clusters)
    ranked = list(orfs) if preserve_order else sorted(orfs, key=lambda o: (-o.mdp_score, -o.aa_length, o.start))
    selected = ranked[: cfg.max_queries]
    skipped = ranked[cfg.max_queries :]
    for s_orf in skipped:
        s_orf.blast_status = "skipped"
    if skipped:
        warnings.append(
            f"Remote BLAST limited to top {cfg.max_queries} prioritized ORFs "
            f"({len(skipped)} lower-priority ORFs marked as skipped; "
            f'increase "Max prioritized ORFs" in Remote NCBI BLAST settings to query more).'
        )

    # Check cache first and deduplicate identical query sequences within this run
    seq_groups: Dict[str, List[HiddenORF]] = {}
    unique_to_query: List[Tuple[str, HiddenORF]] = []
    done_count = 0
    total_count = len(selected)

    for orf in selected:
        seq = (orf.nt_sequence if cfg.program == "blastx" else orf.aa_sequence).upper()
        ckey = _cache_key(seq, cfg)
        cached = _load_cached_hits(cfg.cache_dir, ckey)
        if cached is not None:
            _apply_blast_annotation(orf, cached)
            done_count += 1
            if on_progress:
                on_progress(done_count, total_count, f"Loaded cached BLAST for {orf.orf_id}")
        else:
            if seq not in seq_groups:
                seq_groups[seq] = []
                unique_to_query.append((seq, orf))
            seq_groups[seq].append(orf)

    if not unique_to_query:
        return warnings

    # Partition short peptides (<=35 aa, PAM30+GAPCOSTS=9 1+WORD_SIZE=2) from longer peptides (BLOSUM62)
    # so short-peptide parameters are never mismatched against long ORFs in the same batch.
    batch_size = max(1, min(cfg.batch_size, 20))
    if cfg.program == "blastp" and cfg.auto_short_params:
        short_items = [(s, o) for s, o in unique_to_query if len(s) <= _SHORT_PEPTIDE_MAX_AA]
        long_items = [(s, o) for s, o in unique_to_query if len(s) > _SHORT_PEPTIDE_MAX_AA]
        buckets = [b for b in (short_items, long_items) if b]
    else:
        buckets = [unique_to_query]

    batches: List[List[Tuple[str, HiddenORF]]] = []
    for bucket in buckets:
        for i in range(0, len(bucket), batch_size):
            batches.append(bucket[i : i + batch_size])

    consecutive_failures = 0
    for batch_idx, batch in enumerate(batches, start=1):
        # Assign guaranteed-unique query IDs within the batch (important in comparative mode
        # where representative ORFs from different genomes may share the same orf_id like SMAUG_ORF_0001).
        batch_tagged = [(f"Q{q_idx}_{orf.orf_id}", seq, orf) for q_idx, (seq, orf) in enumerate(batch, start=1)]
        query_pairs = [(qid, seq) for qid, seq, _ in batch_tagged]
        if on_progress:
            on_progress(
                done_count,
                total_count,
                f"Submitting NCBI {cfg.program} batch {batch_idx}/{len(batches)} ({len(batch)} unique ORFs)...",
            )
        try:
            rid, rtoe = submit_qblast_batch(query_pairs, cfg)
            hit_map = poll_and_fetch_qblast(
                rid,
                cfg,
                initial_wait=rtoe,
                on_status=(
                    (lambda msg: on_progress(done_count, total_count, msg))
                    if on_progress
                    else None
                ),
            )
            consecutive_failures = 0
            for qid, seq, rep_orf in batch_tagged:
                hits = hit_map.get(qid, hit_map.get(rep_orf.orf_id, []))
                _save_cached_hits(cfg.cache_dir, _cache_key(seq, cfg), hits)
                for member_orf in seq_groups[seq]:
                    _apply_blast_annotation(member_orf, list(hits))
                    done_count += 1
                    if on_progress:
                        status_lbl = f"{len(hits)} hit(s)" if hits else "no hits"
                        on_progress(done_count, total_count, f"BLAST complete for {member_orf.orf_id}: {status_lbl}")
        except BlastThrottledError as exc:
            warn_msg = f"NCBI BLAST batch {batch_idx} stopped: {exc}"
            warnings.append(warn_msg)
            for rem_batch in batches[batch_idx - 1 :]:
                for seq, _ in rem_batch:
                    for member_orf in seq_groups[seq]:
                        member_orf.blast_status = "error"
                        done_count += 1
            if on_progress:
                on_progress(done_count, total_count, warn_msg)
            break
        except (urllib.error.URLError, http.client.HTTPException, ET.ParseError, ValueError,
                TimeoutError, RuntimeError, OSError) as exc:
            consecutive_failures += 1
            warn_msg = f"NCBI BLAST batch {batch_idx} failed: {exc}"
            warnings.append(warn_msg)
            for seq, _ in batch:
                for member_orf in seq_groups[seq]:
                    member_orf.blast_status = "error"
                    done_count += 1
            if on_progress:
                on_progress(done_count, total_count, warn_msg)
            if consecutive_failures >= 2 and batch_idx < len(batches):
                stop_msg = (
                    f"Stopped remaining {len(batches) - batch_idx} NCBI BLAST batch(es) after "
                    f"{consecutive_failures} consecutive failures to avoid NCBI rate-limiting."
                )
                warnings.append(stop_msg)
                for rem_batch in batches[batch_idx:]:
                    for seq, _ in rem_batch:
                        for member_orf in seq_groups[seq]:
                            member_orf.blast_status = "error"
                            done_count += 1
                if on_progress:
                    on_progress(done_count, total_count, stop_msg)
                break

    return warnings
