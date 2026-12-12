"""Regression tests for the hardening of smAUG and the tRNA/rRNA structure tools.

No network: NCBI calls are either rejected before any request or patched.
"""
from __future__ import annotations

import gzip
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HOSTILE = "x');alert(1);//<img src=x onerror=alert(2)>"


def _result_with_hostile_names():
    from smaug.models import AnalysisConfig, GeneFeature, GenomeRecord
    from smaug.pipeline import run_analysis

    seq = ("ATGAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTTTAAACCCGGGTAA" * 40)
    feat = GeneFeature(name=HOSTILE, feature_type="rRNA", start=1, end=1200, strand=1,
                       product=HOSTILE, gene_id=HOSTILE, locus_tag="", segments=[(1, 1200)], qualifiers={})
    genome = GenomeRecord(record_id=HOSTILE, name=HOSTILE, description=HOSTILE, sequence=seq,
                          topology="circular", organism=HOSTILE, accession=HOSTILE, genetic_code=2,
                          features=[feat], source_format="genbank")
    return run_analysis(genome, AnalysisConfig.from_preset("mdp", genetic_code=2))


# ---------------------------------------------------------------- smAUG report ---- #
def test_report_has_no_user_text_inside_inline_js():
    from smaug.report import render_html_report

    res = _result_with_hostile_names()
    out = render_html_report(res)
    # no inline handler carries data: host names go through data-host, file names are sanitised
    assert "filterByHost('" not in out
    assert "onclick=\"openOrf(" not in out
    for line in out.splitlines():
        if "onclick=" in line:
            assert "alert(" not in line and "&#x27;" not in line and "<img" not in line, line
    # outside the data <script> (a JS string literal, rendered through esc()) nothing is raw markup
    assert "<img src=x" not in out[: out.index("<script>")]


def test_report_json_payload_cannot_close_script():
    from smaug.report import render_html_report

    res = _result_with_hostile_names()
    res.orfs[0].annotation_product = "</script><script>alert(3)</script><!--"
    out = render_html_report(res)
    script = out[out.index("const ORFS"):]
    assert "</script><script>alert(3)" not in script
    assert "<!--" not in script.split("\n")[0]


def test_exported_config_hides_server_paths():
    from smaug.models import AnalysisConfig, BlastConfig

    cfg = AnalysisConfig(blast=BlastConfig(cache_dir="/app/data/smaug/blast_cache", email="ops@example.org"))
    d = cfg.to_dict()
    assert "cache_dir" not in d["blast"] and "email" not in d["blast"]


def test_min_aa_above_max_aa_is_rejected():
    from smaug.models import AnalysisConfig

    with pytest.raises(ValueError):
        AnalysisConfig(min_aa=200, max_aa=50)


# ---------------------------------------------------------------- NCBI input ---- #
@pytest.mark.parametrize("acc", ["NC_012920.1,NC_000001", "NC_012920.1 OR human", "../etc/passwd",
                                 "NC_012920.1&rettype=fasta", "x" * 80])
def test_fetch_rejects_malformed_accessions_without_network(acc):
    from smaug import parsers

    with patch.object(parsers.urllib.request, "urlopen", side_effect=AssertionError("network used")):
        with pytest.raises(ValueError):
            parsers.fetch_ncbi_genbank(acc)


def test_fetch_caps_download_size():
    from smaug import parsers

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"LOCUS " + b"A" * (n - 6)

    with patch.object(parsers.urllib.request, "urlopen", return_value=_Resp()):
        with pytest.raises(ValueError, match="larger than"):
            parsers.fetch_ncbi_genbank("NC_000001.11", max_bytes=1024)


def test_gzip_bomb_is_refused():
    import app_smaug

    bomb = gzip.compress(b"A" * (4 * 1024 * 1024))
    with pytest.raises(ValueError):
        app_smaug._gunzip_capped(bomb, 1024 * 1024)
    assert app_smaug._gunzip_capped(gzip.compress(b">x\nACGT\n"), 1024) == b">x\nACGT\n"


# ---------------------------------------------------------------- BLAST client ---- #
def test_blast_rejects_unknown_program_and_database():
    from smaug import blast
    from smaug.models import BlastConfig

    with pytest.raises(ValueError):
        blast._validate_config(BlastConfig(enabled=True, program="tblastn"))
    with pytest.raises(ValueError):
        blast._validate_config(BlastConfig(enabled=True, database="../../x"))


def test_blast_malformed_xml_becomes_a_warning_not_a_crash():
    from smaug import blast
    from smaug.models import BlastConfig

    res = _result_with_hostile_names()
    cfg = BlastConfig(enabled=True, max_queries=2)
    with patch.object(blast, "submit_qblast_batch", return_value=("RID1", 10.0)), \
            patch.object(blast, "poll_and_fetch_qblast", side_effect=ET.ParseError("bad xml")):
        warns = blast.run_remote_blast(res.orfs, cfg)
    assert any("failed" in w for w in warns)
    assert all(o.blast_status in ("error", "skipped") for o in res.orfs)


def test_blast_requests_are_spaced_and_polls_once_a_minute():
    from smaug import blast

    assert blast.MIN_REQUEST_GAP_SEC >= 10 and blast.MIN_POLL_GAP_SEC >= 60
    blast._last_request = time.monotonic()
    with patch.object(blast.time, "sleep") as slept:
        blast._throttle()
    assert slept.call_args[0][0] > 9


def test_blast_cache_key_must_be_a_hash(tmp_path):
    from smaug import blast

    blast._save_cached_hits(str(tmp_path), "../evil", [])
    assert not list(tmp_path.parent.glob("evil.json"))
    assert blast._load_cached_hits(str(tmp_path), "../evil") is None


def test_png_conversion_failure_returns_none():
    from smaug import visualizer

    with patch.object(visualizer, "png_backend_available", return_value="rsvg-convert"), \
            patch.object(visualizer.subprocess, "run", side_effect=subprocess.TimeoutExpired("rsvg", 1)):
        assert visualizer.svg_to_png_bytes("<svg/>") is None


# ---------------------------------------------------------------- RNA tools ---- #
def test_cm_model_name_cannot_escape_the_model_directory(tmp_path):
    from common import rna_analysis as ra

    cm_dir = tmp_path / "ncRNA"
    cm_dir.mkdir()
    (tmp_path / "evil.cm").write_text("not a model")
    with patch("common.structures.fold", side_effect=AssertionError("CM outside cm_dir used")):
        res = ra.fold_rna_structure("GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCA",
                                    gene_name="../evil", method="cm", cm_dir=cm_dir)
    assert "structure" in res


def test_clean_rna_keeps_only_iupac_letters():
    from common import rna_analysis as ra

    assert ra.clean_rna("acgt-\n>S002\nNN..") == "ACGUSNN"


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="POSIX only")
def test_run_tool_kills_the_whole_process_group_on_timeout(tmp_path):
    from common import rna_analysis as ra

    marker = tmp_path / "child_survived"
    # the shell starts a grandchild that would write the marker after 2 s if left alive
    script = f"(sleep 2; touch {marker}) & wait"
    with pytest.raises(subprocess.TimeoutExpired):
        ra.run_tool(["sh", "-c", script], timeout=0.5)
    time.sleep(2.5)
    assert not marker.exists()
