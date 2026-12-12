"""smAUG: background runs (common.bg), spreadsheet-safe exports and BLAST cache expiry."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE_GBK = ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb"


def _genome():
    from smaug.parsers import load_genome
    return load_genome(SAMPLE_GBK)


def test_smaug_is_a_background_page():
    from common import bg, jobs

    assert "smaug" in bg.TOOLS
    assert jobs.RESULT_KEYS["smaug"] == bg.session_key("smaug")
    assert callable(bg._resolve("smaug.pipeline:run_job"))


def test_run_job_returns_result_and_maps_and_reports_progress():
    from smaug.models import AnalysisConfig
    from smaug.pipeline import run_job

    steps = []
    out = run_job(_genome(), AnalysisConfig.from_preset("mdp"), progress=lambda f, t="": steps.append(f))
    assert out["result"].orfs and out["circ_svg"].startswith("<svg") and out["host_svg"].startswith("<svg")
    assert steps and steps == sorted(steps) and steps[-1] < 1.0


def test_background_submit_from_page_and_reopen_from_my_jobs():
    """With BLAST on and 'background' chosen, Run queues smaug.pipeline:run_job; a finished job's result,
    loaded through _apply_bg_result, is shown even with no genome uploaded (opened from My Jobs)."""
    from streamlit.testing.v1 import AppTest

    gb_bytes = SAMPLE_GBK.read_bytes()
    submit_harness = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "import streamlit as st\n"
        "from unittest.mock import patch\n"
        "from common import bg\n"
        "import app_smaug\n"
        "class _Up:\n"
        "    name = 'human.gb'\n"
        f"    def getvalue(self): return {gb_bytes!r}\n"
        "def _submit(page, func, kwargs, label, email=''):\n"
        "    st.session_state['_submitted'] = (page, func, sorted(kwargs), label)\n"
        "with patch('common.workspace.uploader', return_value=[_Up()]), \\\n"
        "     patch.object(bg, 'controls', return_value=bg.Choice(True, '', True)), \\\n"
        "     patch.object(bg, 'watch'), patch.object(bg, 'submit', side_effect=_submit):\n"
        "    app_smaug.main()\n"
    )
    at = AppTest.from_string(submit_harness, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    at.checkbox(key="smaug_blast_on").check().run()
    assert not at.exception, at.exception
    [b for b in at.button if "Run SMAUG" in b.label][0].click().run()
    assert not at.exception, at.exception
    page, func, kw, label = at.session_state["_submitted"]
    assert (page, func, kw) == ("smaug", "smaug.pipeline:run_job", ["config", "genome"])
    assert "NC_012920" in label

    reopen_harness = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "import streamlit as st\n"
        "from unittest.mock import patch\n"
        "from common import bg\n"
        "import app_smaug\n"
        "from smaug.models import AnalysisConfig\n"
        "from smaug.parsers import load_genome\n"
        "from smaug.pipeline import run_job\n"
        "if 'smaug_result' not in st.session_state:\n"
        f"    app_smaug._apply_bg_result(run_job(load_genome({str(SAMPLE_GBK)!r}), AnalysisConfig()))\n"
        "    st.session_state['bg_loaded_smaug'] = 'job-123'\n"
        "with patch('common.workspace.uploader', return_value=[]), patch.object(bg, 'watch'):\n"
        "    app_smaug.main()\n"
    )
    at2 = AppTest.from_string(reopen_harness, default_timeout=60)
    at2.run()
    assert not at2.exception, at2.exception
    assert len(at2.metric) >= 5
    assert any("job-123" in c.value for c in at2.caption)


def test_tsv_neutralises_spreadsheet_formulas():
    from smaug.annotator import _spreadsheet_safe, export_tabular
    from smaug.models import AnalysisConfig
    from smaug.pipeline import run_analysis

    assert _spreadsheet_safe("=HYPERLINK(\"http://x\")") == "'=HYPERLINK(\"http://x\")"
    assert _spreadsheet_safe("@SUM(A1)") == "'@SUM(A1)"
    assert _spreadsheet_safe("+1") == "+1" and _spreadsheet_safe("-2") == "-2" and _spreadsheet_safe(3) == 3

    res = run_analysis(_genome(), AnalysisConfig())
    res.orfs[0].annotation_product = "=cmd|' /C calc'!A0"
    row = export_tabular(res, "\t").splitlines()[1]
    assert "\t'=cmd" in row


def test_blast_cache_cleanup(tmp_path):
    from smaug.blast import cleanup_cache

    old, new, tmp = tmp_path / ("a" * 64 + ".json"), tmp_path / ("b" * 64 + ".json"), tmp_path / ".x.tmp"
    for f in (old, new, tmp):
        f.write_text("[]")
    past = time.time() - 100 * 86400
    os.utime(old, (past, past))
    os.utime(tmp, (past, past))
    assert cleanup_cache(tmp_path, 90) == 2
    assert new.exists() and not old.exists() and not tmp.exists()
    assert cleanup_cache(tmp_path / "missing", 90) == 0


def test_genome_viewer_draws_classic_and_smaug_layout():
    """Circular Genome Viewer: the smAUG layout draws the genes only (no ORF search); classic still works."""
    from streamlit.testing.v1 import AppTest

    gb_bytes = SAMPLE_GBK.read_bytes()
    harness = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from unittest.mock import patch\n"
        "import app_viewer\n"
        "class _Up:\n"
        "    name = 'human.gb'\n"
        f"    def getvalue(self): return {gb_bytes!r}\n"
        "def _no_scan(*a, **k):\n"
        "    raise AssertionError('the viewer must not search ORFs')\n"
        "with patch('common.workspace.uploader', return_value=[_Up()]), \\\n"
        "     patch('smaug.pipeline.run_analysis', _no_scan), patch('smaug.orf_finder.find_hidden_orfs', _no_scan):\n"
        "    app_viewer.render_genome_viewer()\n"
    )
    at = AppTest.from_string(harness, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    at.radio(key="vw_map_style").set_value(at.radio(key="vw_map_style").options[1]).run()
    assert not at.exception, at.exception
    [b for b in at.button if "Generate" in b.label][0].click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert not at.metric

    at.radio(key="vw_map_style").set_value(at.radio(key="vw_map_style").options[0]).run()
    assert not at.exception and not at.error


def test_layout_only_svg_has_no_orf_content():
    from smaug.models import AnalysisConfig, AnalysisResult
    from smaug.parsers import load_genome
    from smaug.visualizer import render_circular_svg

    g = load_genome(SAMPLE_GBK)
    svg = render_circular_svg(AnalysisResult(genome=g, config=AnalysisConfig(genetic_code=g.genetic_code)),
                              show_orfs=False)
    assert "ORF" not in svg and "smaug-orf" not in svg
    assert "ND5" in svg and "16,569 bp" in svg


def test_layout_options_title_radii_and_gc_reference():
    import re

    from smaug.models import AnalysisConfig, AnalysisResult
    from smaug.parsers import load_genome
    from smaug.visualizer import render_circular_svg

    g = load_genome(SAMPLE_GBK)
    res = AnalysisResult(genome=g, config=AnalysisConfig(genetic_code=g.genetic_code))
    with_title = render_circular_svg(res, show_orfs=False)
    no_title = render_circular_svg(res, show_orfs=False, show_title=False, height=820,
                                   radii={"scale": 200, "gc": 120, "gc_amp": 20, "center": 60}, gc_reference=0.5)
    assert "Circular Mitochondrial Genome Map" in with_title
    assert "Circular Mitochondrial Genome Map" not in no_title and 'height="820"' in no_title
    circles = {float(r) for r in re.findall(r'<circle [^>]*r="([\d.]+)"', no_title)}
    assert {200.0, 120.0, 60.0} <= circles


def test_gene_labels_never_turn_back_under_their_text():
    """Each leader's last point lies on the outer side of its elbow (ATP8 between ATP6 and COX2)."""
    import re

    from smaug.models import AnalysisConfig, AnalysisResult
    from smaug.parsers import load_genome
    from smaug.visualizer import render_circular_svg

    g = load_genome(SAMPLE_GBK)
    svg = render_circular_svg(AnalysisResult(genome=g, config=AnalysisConfig(genetic_code=g.genetic_code)),
                              show_orfs=False, show_title=False, height=820)
    cx = None
    for pts in re.findall(r'<polyline points="([^"]+)"', svg):
        (x0, _), (x1, _), (x2, _) = [tuple(map(float, p.split(","))) for p in pts.split()]
        if cx is None:
            cx = float(re.search(r'<circle cx="([\d.]+)"', svg).group(1))
        right = x1 >= cx
        assert (x2 > x1) if right else (x2 < x1), pts


def test_layout_centre_text_and_custom_colours():
    import re

    from smaug.models import AnalysisConfig, AnalysisResult
    from smaug.parsers import load_genome
    from smaug.visualizer import render_circular_svg

    g = load_genome(SAMPLE_GBK)
    res = AnalysisResult(genome=g, config=AnalysisConfig(genetic_code=g.genetic_code))
    svg = render_circular_svg(res, show_orfs=False, show_title=False,
                              colors={"complex_i": "#123456", "gc": "#ABCDEF", "rrna": "red\" onload=\"x"})
    centre = re.findall(r'text-anchor="middle">([^<]+)</text>', svg)
    assert g.organism in centre and "16,569 bp" in centre and f"GC {g.gc_content:.1f}%" in centre
    assert "canonical features" not in svg and "NC_012920" not in " ".join(centre)
    assert 'fill="#123456"' in svg and 'stroke="#ABCDEF"' in svg
    assert "onload" not in svg  # invalid colour ignored, default kept
