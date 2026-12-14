"""SmithHunter hardening: safe downloads (SSRF, size caps), job IDs and inputs, run locks, stale jobs,
escaped network graph, adapter validation, capped gzip uploads."""
import gzip
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from smithhunter import genomes, jobs, netsafe  # noqa: E402


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8501/x", "http://localhost/x", "http://redis:6379/", "http://app/x",
    "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/g.fa", "http://192.168.1.1/g.fa",
    "http://[::1]/x", "http://[::ffff:127.0.0.1]/x", "http://0.0.0.0/x", "file:///etc/passwd",
    "gopher://x.org/", "http:///nohost", "http://foo.internal/x",
])
def test_private_and_odd_links_refused(url):
    assert netsafe.check_syntax(url)
    with pytest.raises(netsafe.UnsafeURL):
        netsafe.check_url(url)


def test_public_link_syntax_ok_and_dns_checked(monkeypatch):
    assert netsafe.check_syntax("https://ftp.ncbi.nlm.nih.gov/genomes/x.fna.gz") == ""
    assert genomes.check_source("https://x.org/g.fa.gz") == ""
    assert genomes.check_source("http://127.0.0.1/g.fa")             # refused at submission already
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("10.1.2.3", 80))])
    with pytest.raises(netsafe.UnsafeURL):                         # DNS name pointing inside: refused
        netsafe.check_url("http://evil.example.org/g.fa")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("93.184.216.34", 80))])
    netsafe.check_url("http://example.org/g.fa")


def test_redirect_to_private_address_refused(monkeypatch):
    monkeypatch.setattr(netsafe, "check_url", lambda u: (_ for _ in ()).throw(netsafe.UnsafeURL(u))
                        if "127.0.0.1" in u else None)
    h = netsafe._CheckedRedirect()
    with pytest.raises(netsafe.UnsafeURL):
        h.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/admin")


def test_redact_and_copy_cap():
    assert netsafe.redact("https://user:secret@host.org:8443/a?x=1") == "https://host.org:8443/a?x=1"
    assert netsafe.redact("https://host.org/a") == "https://host.org/a"
    out = io.BytesIO()
    assert netsafe.copy_capped(io.BytesIO(b"x" * 100), out, limit=100) == 100
    with pytest.raises(netsafe.TooLarge):
        netsafe.copy_capped(io.BytesIO(b"x" * 101), io.BytesIO(), limit=100, chunk=10)


def test_gzip_bomb_download_capped(monkeypatch, tmp_path):
    """A small .gz that expands past the cap is refused and leaves nothing behind."""
    payload = gzip.compress(b">chr1\n" + b"A" * 5_000_000)

    class _Resp(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(netsafe, "urlopen", lambda *a, **k: _Resp(payload))
    monkeypatch.setattr(genomes, "MAX_GENOME_BYTES", 1_000_000)
    out = tmp_path / "genomic.fna"
    with pytest.raises(netsafe.TooLarge):
        genomes._download("https://x.org/g.fa.gz", out, lambda m: None, "genome")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["../../etc", "sh-../../x", "sh-a/b", "", "sh-" + "a" * 80, "x-123"])
def test_job_ids_validated(bad):
    assert jobs.read_status(bad) is None
    with pytest.raises(ValueError):
        jobs.job_dir(bad)


@pytest.fixture
def jobs_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(jobs, "_spawn", lambda d, cmd: None)
    return tmp_path / "jobs"


def test_create_refuses_unexpected_input_names_and_cleans_label(jobs_dir):
    from smithhunter.pipeline import Params
    with pytest.raises(ValueError):
        jobs.create({"../../evil.py": b"x"}, {"r.fq": b"@r\nA\n+\nI\n"}, [], Params())
    jid = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"../r.fq": b"@r\nA\n+\nI\n"}, [], Params(),
                      label="a\r\nBcc: someone\x00")
    assert "\n" not in jobs.read_status(jid)["label"] and "\x00" not in jobs.read_status(jid)["label"]
    assert (jobs_dir / jid / "inputs" / "reads" / "r.fq").exists()            # basename only
    with pytest.raises(ValueError):
        jobs.launch_stages(jid, "nonsense", {})


def test_one_run_per_job_and_stale_jobs(jobs_dir):
    from smithhunter.pipeline import Params
    jid = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"r.fq": b"@r\nA\n+\nI\n"}, [], Params())
    d = jobs.job_dir(jid)
    held = jobs._job_lock(d)
    assert held is not None and jobs._job_lock(d) is None      # a second worker of the same job stops
    assert jobs.busy(jid)
    held.close()
    st = json.loads((d / "status.json").read_text())
    st.update(state="running", updated=time.time() - 600)       # worker died 10 min ago
    (d / "status.json").write_text(json.dumps(st))
    assert not jobs.busy(jid)
    assert jobs.read_status(jid)["state"] == "failed"


def test_network_graph_escapes_user_ids(tmp_path):
    from smithhunter import plotting
    if plotting.Network is None:
        pytest.skip("pyvis not installed")
    evil = '</script><script>alert(1)</script>'
    df = pd.DataFrame([{"cluster_id": "smith_1", "target_id": evil, "target_description": '<img src=x onerror=alert(2)>',
                        "energy": -25.0, "pvalue": 0.01}])
    out = plotting.create_network_graph(df, tmp_path / "net.html")
    text = out.read_text()
    assert "<script>alert(1)" not in text and "<img src=x" not in text


def test_adapter_must_be_dna(tmp_path):
    from smithhunter import preprocessing
    fq = tmp_path / "s.fastq"
    fq.write_text("@r\nACGTACGTACGTACGTACGTAC\n+\nIIIIIIIIIIIIIIIIIIIIII\n")
    with pytest.raises(ValueError):
        preprocessing.trim_and_filter_reads(fq, tmp_path / "o", adapter_3p="file:/etc/passwd", tool="python")


def test_page_gunzip_capped(monkeypatch):
    import app_smithhunter as A
    monkeypatch.setattr(A, "MAX_GUNZIP_BYTES", 1000)
    assert A._gunzip(gzip.compress(b"A" * 1000)) == b"A" * 1000
    with pytest.raises(ValueError):
        A._gunzip(gzip.compress(b"A" * 1001))
    with pytest.raises(ValueError):
        A._gunzip(b"\x1f\x8b" + b"garbage")
    assert A._gunzip(b">plain\nACGT\n") == b">plain\nACGT\n"


# ------------------------------------------------------------------ improvements ---- #
def _bam(tmp_path, reads):
    """BAM with reads [(name, pos0, seq, tags)] on chrM."""
    import pysam
    header = {"HD": {"VN": "1.6"}, "SQ": [{"SN": "chrM", "LN": 1000}]}
    path = tmp_path / "s.bam"
    with pysam.AlignmentFile(str(path), "wb", header=header) as out:
        for name, pos, seq, tags in reads:
            a = pysam.AlignedSegment()
            a.query_name, a.query_sequence, a.flag, a.reference_id = name, seq, 0, 0
            a.reference_start, a.mapping_quality, a.cigarstring = pos, 40, f"{len(seq)}M"
            a.query_qualities = pysam.qualitystring_to_array("I" * len(seq))
            a.set_tags(tags)
            out.write(a)
    return path


def test_whole_read_mismatch_limit(tmp_path):
    pytest.importorskip("pysam")
    from smithhunter import alignment
    seq = "ACGTACGTACGTACGTACGTAC"
    bam = _bam(tmp_path, [("r0", 10, seq, [("XM", 0), ("NM", 0)]), ("r2", 10, seq, [("XM", 2), ("NM", 2)]),
                          ("r3", 10, seq, [("NM", 3)]), ("notag", 10, seq, [])])
    assert len(list(alignment.iter_bam_alignments(bam))) == 4                    # no limit: as before
    over = []
    kept = [r.read_name for r in alignment.iter_bam_alignments(bam, max_mismatches=1, dropped=over)]
    assert kept == ["r0", "notag"] and over == [2]
    dropped = {}
    items, mapped = alignment.collapse_bams([bam], None, ["s"], max_mismatches=2, dropped=dropped)
    assert mapped == {"s": 3} and dropped == {"s": 1}
    from smithhunter.pipeline import Params
    assert Params().max_mismatches == -1 and Params.from_dict({"max_mismatches": 1}).max_mismatches == 1


def test_fastp_with_discard_untrimmed_uses_another_trimmer(tmp_path, monkeypatch):
    from smithhunter import preprocessing
    monkeypatch.setattr(preprocessing, "has_tool", lambda t: t == "fastp")      # no cutadapt here
    fq = tmp_path / "s.fastq"
    ad = "TGGAATTCTCGGGTGCCAAGG"
    fq.write_text("@a\n" + "ACGTACGTACGTACGTACGT" + ad + "\n+\n" + "I" * (20 + len(ad)) + "\n"
                  "@b\n" + "ACGTACGTACGTACGTACGTGG" + "\n+\n" + "I" * 22 + "\n")
    log = []
    st = preprocessing.trim_and_filter_reads(fq, tmp_path / "o", adapter_3p=ad, tool="fastp",
                                             discard_untrimmed=True, log_fn=log.append)
    assert st.tool_used == "python" and st.reads_out == 1
    assert any("fastp cannot discard" in m for m in log)


def test_uploads_streamed_to_disk(jobs_dir):
    from smithhunter.pipeline import Params
    data = b"@r\nACGT\n+\nIIII\n" * 1000
    up = io.BytesIO(data)
    up.read(10)                                     # a stream not at its start is rewound
    jid = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"lib.fq": up}, [], Params(), bams={"x.bam": io.BytesIO(b"BAM")})
    assert (jobs_dir / jid / "inputs" / "reads" / "lib.fq").read_bytes() == data
    assert (jobs_dir / jid / "inputs" / "bams" / "x.bam").read_bytes() == b"BAM"


def test_paired_run_warning(tmp_path):
    from smithhunter.pipeline import load_summary
    d = tmp_path / "sh-x"
    d.mkdir()

    def fq(name, n):
        p = tmp_path / name
        with gzip.open(p, "wt") as fh:
            for i in range(50):
                fh.write(f"@r{i}\n{'A' * n}\n+\n{'I' * n}\n")
        return p
    log = []
    jobs._check_paired_run(d, "SRR000001", [fq("a_1.fastq.gz", 22), fq("a_2.fastq.gz", 22)], log.append)
    assert not load_summary(d).get("warnings")
    jobs._check_paired_run(d, "SRR000002", [fq("b_1.fastq.gz", 100), fq("b_2.fastq.gz", 22)], log.append)
    w = load_summary(d)["warnings"]
    assert len(w) == 1 and "SRR000002" in w[0] and any("median read lengths" in m for m in log)


def test_queue_message_and_typical_duration(jobs_dir, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    assert jobs.queue_message(0, 600) == "waiting for a free slot: 0 job(s) ahead"
    assert jobs.queue_message(3, None) == "waiting for a free slot: 3 job(s) ahead"
    assert jobs.queue_message(3, 600) == "waiting for a free slot: 3 job(s) ahead (about 20 min)"
    jobs_dir.mkdir(parents=True)
    for i, dur in enumerate((100, 300, 200)):
        d = jobs_dir / f"sh-2026-{i}"
        d.mkdir()
        (d / "status.json").write_text(json.dumps({"state": "done", "started": 1000 + i, "finished": 1000 + i + dur}))
    (jobs_dir / "sh-2026-9").mkdir()
    (jobs_dir / "sh-2026-9" / "status.json").write_text(json.dumps({"state": "failed", "started": 1, "finished": 9e9}))
    assert jobs._typical_duration() == 200


def test_failed_jobs_lose_large_inputs_after_some_days(jobs_dir):
    from smithhunter.pipeline import Params
    old = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"r.fq": b"@r\nA\n+\nI\n"}, [], Params(), bams={"x.bam": b"B"})
    new = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"r.fq": b"@r\nA\n+\nI\n"}, [], Params())
    done = jobs.create({"mito.fasta": b">m\nACGT\n"}, {"r.fq": b"@r\nA\n+\nI\n"}, [], Params())
    for jid, state, age in ((old, "failed", 5), (new, "failed", 1), (done, "done", 30)):
        jobs._update(jobs.job_dir(jid), state=state, finished=time.time() - age * 86400)
    assert jobs.cleanup_failed_inputs(3) == 1
    assert not list((jobs_dir / old / "inputs" / "reads").iterdir())
    assert not list((jobs_dir / old / "inputs" / "bams").iterdir())
    assert (jobs_dir / old / "inputs" / "mito.fasta").exists() and jobs.read_status(old)["inputs_removed"]
    assert list((jobs_dir / new / "inputs" / "reads").iterdir()) and list((jobs_dir / done / "inputs" / "reads").iterdir())
    assert jobs.cleanup_failed_inputs(3) == 0                     # only once


def test_full_disk_refuses_download(monkeypatch, tmp_path):
    monkeypatch.setattr(genomes, "_room", lambda p: 0)
    monkeypatch.setattr(netsafe, "urlopen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no request")))
    with pytest.raises(netsafe.TooLarge, match="disk space"):
        genomes._download("https://x.org/g.fa", tmp_path / "genomic.fna", lambda m: None, "genome")
    with pytest.raises(netsafe.TooLarge):
        netsafe.copy_capped(io.BytesIO(b"x"), io.BytesIO(), limit=0)


def test_mismatch_count_only_on_kept_references(tmp_path):
    pytest.importorskip("pysam")
    from smithhunter import alignment
    bam = _bam(tmp_path, [("r0", 10, "ACGTACGTACGTACGTACGTAC", [("XM", 3)])])
    over = []
    assert not list(alignment.iter_bam_alignments(bam, max_mismatches=1, dropped=over, only_chroms={"other"}))
    assert over == [0]


def test_dns_rebinding_blocked_at_connection(monkeypatch):
    """The check and the connection use one DNS answer: a host that answers a public address to the check and
    a private one afterwards never gets a connection to the private address."""
    import socket
    answers = iter([("93.184.216.34", 80), ("127.0.0.1", 80)])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                                                  next(answers))])
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: connected.append(addr))
    with pytest.raises(Exception) as exc:
        netsafe.urlopen("http://rebind.example.org/g.fa", timeout=5)
    assert "private or reserved" in str(exc.value)
    assert connected == []


def test_pinned_connection_goes_to_the_checked_address(monkeypatch):
    import socket
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                                                  ("93.184.216.34", 80))])
    connected = []

    def fake_connect(self, addr):
        connected.append(addr)
        raise ConnectionRefusedError("test")
    monkeypatch.setattr(socket.socket, "connect", fake_connect)
    with pytest.raises(Exception):
        netsafe.urlopen("http://example.org/g.fa", timeout=5)
    assert connected == [("93.184.216.34", 80)]
