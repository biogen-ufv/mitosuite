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


def test_genome_viewer_three_styles_shared_colours_and_legend():
    """Arrow, Box and Dual-ring: Dual-ring draws genes only (no ORF search) with the shared gene-group colours;
    every style draws without error, with or without the legend."""
    from streamlit.testing.v1 import AppTest

    gb_bytes = SAMPLE_GBK.read_bytes()
    harness = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from unittest.mock import patch\n"
        "import streamlit as st\n"
        "import app_viewer\n"
        "import ringmap.dualring as V\n"
        "class _Up:\n"
        "    name = 'human.gb'\n"
        f"    def getvalue(self): return {gb_bytes!r}\n"
        "def _no_scan(*a, **k):\n"
        "    raise AssertionError('the viewer must not search ORFs')\n"
        "_orig = V.dual_ring_svg\n"
        "def _spy(*a, **k):\n"
        "    st.session_state['_dual_kwargs'] = {x: k[x] for x in ('colors', 'show_legend', 'width')}\n"
        "    return _orig(*a, **k)\n"
        "with patch('common.workspace.uploader', return_value=[_Up()]), \\\n"
        "     patch('smaug.pipeline.run_analysis', _no_scan), patch('smaug.orf_finder.find_hidden_orfs', _no_scan), \\\n"
        "     patch.object(V, 'dual_ring_svg', _spy):\n"
        "    app_viewer.render_genome_viewer()\n"
    )
    at = AppTest.from_string(harness, default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    styles = at.radio(key="vw_style").options
    assert len(styles) == 3 and "smAUG" not in " ".join(styles)
    [b for b in at.button if "Generate" in b.label][0].click().run()
    for style in styles:
        for legend in (True, False):
            at.radio(key="vw_style").set_value(style)
            at.checkbox(key="vw_legend").set_value(legend)
            at.run()
            assert not at.exception, (style, legend, at.exception)
            assert not at.error, (style, legend, [e.value for e in at.error])
    assert not at.metric

    at.radio(key="vw_style").set_value(styles[2])
    at.checkbox(key="vw_legend").set_value(True)
    at.color_picker(key="g_cnd").set_value("#123456")
    at.run()
    kw = at.session_state["_dual_kwargs"]
    assert kw["colors"]["ND"] == "#123456" and kw["show_legend"] is True and kw["width"] == 1220


def test_classic_map_has_gene_group_legend():
    import io as _io

    from Bio import SeqIO
    from pycirclize.parser import Genbank

    import app_viewer
    from common.genes import DEFAULT_CLASS_COLORS
    from ringmap.ringplot import draw_map

    rec = next(SeqIO.parse(str(SAMPLE_GBK), "genbank"))
    buf = _io.StringIO()
    SeqIO.write(rec, buf, "genbank")
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".gb", delete=False) as fh:
        fh.write(buf.getvalue())
        path = fh.name
    try:
        gbk = Genbank(path)
        o = dict(start_angle=0, fwd_center=90, rev_center=80, plotstyle="box", gene_height=15, alpha=1, lw=0.7,
                 fig_size=8, tick_interval=1000, tick_r=65, tick_label_size=8, center_font_size=10,
                 label_margin=2, show_labels=False, ignore_hypothetical=True, label_r=100, label_size=7,
                 max_label_length=20, label_place="outside", label_black=False, font="DejaVu Sans",
                 show_gc_content=False, gc_r=(50, 60), show_gc_skew=False, skew_r=(39, 49), show_spacers=False,
                 gc_colors=("#000000",) * 4, show_legend=True)
        groups = {x: app_viewer.gff_groups(gbk, x) for x in (1, -1)}
        fig, _ = draw_map(gbk, "Homo sapiens", o, dict(DEFAULT_CLASS_COLORS), groups_of=groups.get,
                          label=app_viewer.get_feature_label_text)
        texts = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
        assert "Complex I (ND1–ND6, ND4L)" in texts and "tRNA genes" in texts
        o["show_legend"] = False
        fig2, _ = draw_map(gbk, "Homo sapiens", o, dict(DEFAULT_CLASS_COLORS), groups_of=groups.get)
        assert not fig2.legends
    finally:
        os.unlink(path)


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


def test_viewer_and_gene_order_share_the_smaug_palette():
    from common.genes import DEFAULT_CLASS_COLORS
    from ringmap.mapmodel import CLASS_COLORS
    from smaug.visualizer import CANONICAL_COLORS, GC_PROFILE_COLOR

    keys = {"ND": "complex_i", "CYTB": "complex_iii", "COX": "complex_iv", "ATP": "complex_v", "RRNA": "rrna",
            "TRNA": "trna", "DLOOP": "dloop", "CDS": "other"}
    for group, dual_key in keys.items():
        assert DEFAULT_CLASS_COLORS[group].upper() == CANONICAL_COLORS[dual_key][0].upper(), group
    for group, colour in DEFAULT_CLASS_COLORS.items():
        assert CLASS_COLORS[group].upper() == colour.upper(), group
    assert CLASS_COLORS["GC"] == GC_PROFILE_COLOR
    for page, prefix in (("ringmap/viewer_ui.py", "CLASS_COLORS"), ("app_mito_order.py", "DEFAULT_CLASS_COLORS")):
        src = (ROOT / page).read_text()
        assert f'color_picker("Cytochrome c oxidase (COX)", {prefix}["COX"]' in src, page


GB_WRAP = """LOCUS       TESTWRAP                 100 bp    DNA     circular INV 01-JAN-2000
DEFINITION  test.
ACCESSION   TESTWRAP
SOURCE      mitochondrion Testus testus
  ORGANISM  Testus testus
FEATURES             Location/Qualifiers
     source          1..100
                     /organism="Testus testus"
     CDS             join(91..100,1..20)
                     /gene="COX1"
     misc_feature    order(3..5,9..11)
                     /gene="COX1"
                     /note="Subunit I/III interface [polypeptide binding]; other site"
                     /db_xref="CDD:238833"
     misc_feature    30..60
                     /gene="ND1"
                     /note="NADH dehydrogenase subunit 1; Provisional; Region: ND1"
     rep_origin      70..80
                     /note="origin of light strand replication"
     tRNA            complement(61..69)
                     /gene="trnS2"
ORIGIN
        1 atgaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa
       61 aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa aaaaaaaaaa
//
"""


def test_shared_genbank_reading_for_every_map_style():
    """Arrow/Box read GenBank like Dual-ring: same features and names, CDD domain annotations dropped,
    a feature across the origin split in two pieces with one label and one arrow head."""
    from ringmap.ringplot import gene_groups, piece_label
    from smaug.parsers import load_genomes_from_text

    g = load_genomes_from_text(GB_WRAP, filename="t.gb")[0]
    assert sorted((f.feature_type, f.name) for f in g.features) == [("CDS", "COX1"), ("rep_origin", "OL"), ("tRNA", "trnS2")]
    fwd, rev = gene_groups(g, 1), gene_groups(g, -1)
    cox = fwd["COX"]
    assert [(int(f.location.start), int(f.location.end)) for f in cox] == [(90, 100), (0, 20)]
    assert [piece_label(f) for f in cox] == ["", "COX1"]
    assert ["_body" in f.qualifiers for f in cox] == [True, False]     # arrow head where transcription ends
    assert [piece_label(f) for f in fwd["DLOOP"]] == ["OL"]
    assert [piece_label(f) for f in rev["TRNA"]] == ["trnS2"]
    assert not any(rev[k] for k in ("COX", "ND", "DLOOP")) and not fwd["ND"]


def test_citation_metadata_in_step():
    """CITATION.cff and .zenodo.json list the same authors in the same order, and the CITATION version is the
    app version."""
    import json
    import re

    from common.version import __version__
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    zen = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    fam = re.findall(r"- family-names: (.+)", cff)
    assert fam == [c["name"].split(",")[0] for c in zen["creators"]] and len(fam) == 4
    assert re.search(r"^version: (.+)$", cff, re.M).group(1) == __version__
    assert zen["license"] == "MIT" and "license: MIT" in cff and (ROOT / "LICENSE").read_text().startswith("MIT")


def test_viewer_names_follow_mitosuite_convention():
    """Every map style names genes like the rest of MitoSuite, whatever the record's convention:
    HGNC TRNL1 = Leu(UUR) -> trnL2, RNR1 -> rrnS (human); "12S rRNA" -> rrnS (bird); D-loop -> CR."""
    import app_viewer

    names = {f.name for f in app_viewer.shared_reading(SAMPLE_GBK.read_text()).features}
    assert {"trnL1", "trnL2", "trnS1", "trnS2", "rrnS", "rrnL", "COX1", "ND4L", "CR"} <= names
    assert not names & {"TRNL1", "RNR1", "MT-TL1"}
    bird = {f.name for f in app_viewer.shared_reading(
        (ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb").read_text()).features}
    assert {"rrnS", "rrnL", "CR", "COX1"} <= bird and "12S rRNA" not in bird


def test_viewer_leu_ser_by_position():
    """Leu/Ser tRNAs named by their codon family at their own locus (MITOS convention: trnL1 = CUN,
    trnL2 = UUR, trnS1 = AGN, trnS2 = UCN), in the viewer flow (ARAGORN when the file has no anticodon)."""
    import io
    import shutil

    from Bio import SeqIO

    import app_viewer
    from common.genes import infer_leu_ser_anticodons

    def names(path):
        rec = next(SeqIO.parse(str(path), "genbank"))
        infer_leu_ser_anticodons(rec)
        buf = io.StringIO()
        SeqIO.write(rec, buf, "genbank")
        return {f.start: f.name for f in app_viewer.shared_reading(buf.getvalue()).features
                if f.feature_type == "tRNA"}

    human = names(SAMPLE_GBK)        # HGNC TRNL1 (UUR) at 3230, TRNS1 (UCN) at 7446, TRNS2 (AGY), TRNL2 (CUN)
    assert (human[3230], human[7446], human[12207], human[12266]) == ("trnL2", "trnS2", "trnS1", "trnL1")
    if shutil.which("aragorn"):
        bird = names(ROOT / "tests" / "smoke" / "data" / "NC_024682.1.gb")      # no anticodon in the file
        assert (bird[2697], bird[6920], bird[11693], bird[11757]) == ("trnL2", "trnS2", "trnS1", "trnL1")


def test_three_letter_trna_names():
    """trnTrp / trnAsn / tRNA-Tyr name the amino acid by its one-letter code (W, N, Y), never by the first
    letter of the three-letter code (the WANCY block must not read TAACT)."""
    from common.genes import canonical, order_label
    from smaug.parsers import _normalize_feature_name

    wancy = ["trnTrp", "trnAla", "trnAsn", "trnCys", "trnTyr"]
    assert [order_label(n, "trna") for n in wancy] == list("WANCY")
    assert [canonical(n, "trna") for n in ("trnLeu(UUR)", "trnSer2", "trnfMet", "trnThr")] == \
        ["trnL2", "trnS2", "trnM", "trnT"]
    assert [_normalize_feature_name("tRNA", {"product": f"tRNA-{a}"}, 1)
            for a in ("Trp", "Ala", "Asn", "Cys", "Tyr")] == ["trnW", "trnA", "trnN", "trnC", "trnY"]
