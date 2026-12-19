"""Circular maps of The One RingMap: Arrow, Box and Dual-ring, without any other MitoSuite module."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ringmap import mapmodel
from ringmap.dualring import dual_ring_svg
from ringmap.features import Feature
from ringmap.pipeline import Annotation, Params
from ringmap.ringplot import gene_groups


def annotation():
    seq = "ACGTTGCAAC" * 400
    feats = [Feature("CDS", "COX1", 3900, 300, 1), Feature("CDS", "ND6", 1000, 400, -1),
             Feature("tRNA", "trnF", 250, 70, 1), Feature("rRNA", "rrnS", 400, 500, 1),
             Feature("D-loop", "control region", 2000, 500, 1),
             Feature("D-loop", "control region 2 (rCR2)", 2600, 150, 1),
             Feature("misc_feature", "non-coding region", 2900, 350, 1),
             Feature("pseudogene", "ND3", 3300, 200, 1)]
    return Annotation("x_1", seq, feats, Params(organism="Aus bus <i>"))


def test_ringmap_does_not_use_other_modules():
    code = ("import sys, pkgutil, importlib, ringmap\n"
            "[importlib.import_module('ringmap.' + m.name) for m in pkgutil.iter_modules(ringmap.__path__)"
            " if m.name != '__main__']\n"
            "print([m for m in sys.modules if m.split('.')[0] in ('smaug', 'common', 'smithhunter', 'app_viewer')])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "PYTHONPATH": f"{ROOT}:{ROOT / 'webui' / 'compat'}"})
    assert out.stdout.strip().endswith("[]"), out.stdout + out.stderr[-800:]
    assert not [p for p in (ROOT / "ringmap").glob("*.py") if "smaug" in p.read_text().lower()]


def test_labels_and_groups():
    g = mapmodel.from_annotation(annotation())
    assert [mapmodel.label_of(f) for f in g.features] == ["COX1", "ND6", "trnF", "rrnS", "CR", "rCR2", "NC", "ψND3"]
    assert [mapmodel.class_of(f) for f in g.features] == ["COX", "ND", "TRNA", "RRNA", "DLOOP", "DLOOP", "NC", "CDS"]


def test_gene_across_the_origin():
    g = mapmodel.from_annotation(annotation())
    cox = g.features[0]
    assert (cox.start, cox.end, cox.length(g.length)) == (3901, 200, 300)
    pieces = gene_groups(g, 1)["COX"]
    assert [(int(p.location.start), int(p.location.end)) for p in pieces] == [(3900, 4000), (0, 200)]


def test_dual_ring_svg():
    svg = dual_ring_svg(mapmodel.from_annotation(annotation()), show_trna_labels=True, colors={"ND": "#123456", "COX": '"x'})
    for label in ("COX1", "ND6", "trnF", "rrnS", "CR", "rCR2", "NC", "ψND3"):
        assert re.search(rf">{label}</text>", svg), label
    assert "#123456" in svg and '"x' not in svg and "ORF" not in svg and "<i>" not in svg and "strand" in svg
    import xml.dom.minidom
    xml.dom.minidom.parseString(svg)


def test_arrow_map_centre_text():
    """The centre shows the record name literally (no mathtext subscripts) and the GC of the genome."""
    from ringmap import ringplot
    g = mapmodel.from_annotation(annotation())
    o = dict(start_angle=0, fwd_center=90, rev_center=80, plotstyle="arrow", gene_height=15, alpha=1, lw=0.7,
             fig_size=5, tick_interval=1000, tick_r=65, tick_label_size=8, center_font_size=10, label_margin=2,
             show_labels=True, ignore_hypothetical=True, label_r=100, label_size=7, max_label_length=20,
             label_place="outside", label_black=False, font="DejaVu Sans", show_gc_content=True, gc_r=(50, 60),
             show_gc_skew=True, skew_r=(39, 49), show_spacers=True, show_legend=True, gc_colors=("#000000",) * 4)
    for name in ("NC_024682.1", r"A_b %$#&{} ^\x"):
        fig, _ = ringplot.draw_map(g.sequence_source(), name, o, mapmodel.CLASS_COLORS, genome=g)
        text = next(t.get_text() for ax in fig.axes for t in ax.texts if "bp" in t.get_text())
        assert "GC: 50.00%" in text
        assert ringplot._fig_bytes(fig, "png", 50)[:4] == b"\x89PNG"
        if name.startswith("NC"):
            assert r"NC\_024682.1" in text


def test_job_panel_draws_every_style(tmp_path):
    from streamlit.testing.v1 import AppTest
    (tmp_path / "a.json").write_text(annotation().to_json())
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from pathlib import Path\n"
        "from ringmap import ui\n"
        "from ringmap.pipeline import Annotation\n"
        f"d = Path({str(tmp_path)!r})\n"
        "ui._map_panel(d, 'x_1', Annotation.from_json((d / 'a.json').read_text()), 1, 'j', d / 'no.png', d / 'no.svg')\n",
        default_timeout=100)
    at.run()
    styles = at.radio(key="rm_viz_j_x_1").options
    assert len(styles) == 4 and not any("smaug" in s.lower() for s in styles)
    for s in styles:
        at.radio(key="rm_viz_j_x_1").set_value(s).run()
        assert not at.exception and not at.error, (s, at.exception, [e.value for e in at.error])


def test_saved_map_follows_the_chosen_style(tmp_path):
    from ringmap import maps
    out = {}
    for style in (*maps.LABELS, "bogus"):
        png, svg = tmp_path / f"{style}.png", tmp_path / f"{style}.svg"
        maps.save(annotation(), style, png, svg)
        assert png.read_bytes()[:4] == b"\x89PNG" and b"<svg" in svg.read_bytes()[:2000], style
        out[style] = png.read_bytes()
    assert len({out[s] for s in maps.LABELS}) == 4


def test_job_keeps_the_map_style(tmp_path, monkeypatch):
    """Stored in job.json; the same sequences with another style are another job, with the same style they are not."""
    from ringmap import jobs, maps
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: None)
    fa = ">a\n" + "ACGT" * 200 + "\n"
    first, _ = jobs.submit_once(fa, Params(), map_style=maps.BOX)
    assert jobs.map_style(tmp_path / first) == maps.BOX
    assert jobs.submit_once(fa, Params(), map_style=maps.BOX) == (first, False)
    other, created = jobs.submit_once(fa, Params())
    assert created and jobs.map_style(tmp_path / other) == maps.STANDARD
    (tmp_path / first / "job.json").write_text("{}")                  # job of an older version
    assert jobs.map_style(tmp_path / first) == maps.STANDARD


def test_saved_layout_equals_the_viewer_controls():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "import streamlit as st\n"
        "from ringmap import viewer_ui\n"
        "st.session_state['o'] = {s: viewer_ui.settings(s, True, s) for s in viewer_ui.MAP_STYLES}\n", default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    from ringmap import maps
    for style, o in at.session_state["o"].items():
        want = {**maps.default_options(style), "colors": {k: mapmodel.CLASS_COLORS[k] for k in o["colors"]}}
        assert o == want, style


def test_form_offers_the_styles_before_running():
    src = (ROOT / "ringmap" / "ui.py").read_text()
    form = src[src.index("def _new_job"):src.index("def _jobs_panel")]
    assert form.index('key="rm_map_style"') < form.index("jobs.submit_once(") and "map_style=map_style" in form


def test_form_starts_with_the_vertebrate_code(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        "from pathlib import Path\n"
        "from unittest.mock import patch\n"
        "from ringmap import ui\n"
        "with patch.object(ui.refdb, 'list_dbs', return_value=[Path('/db')]):\n"
        "    ui._new_job()\n", default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    code, style = at.selectbox(key="rm_ngc"), at.radio(key="rm_map_style")
    shown = lambda w: w.options[w.value] if isinstance(w.value, int) else w.value     # index in this test client
    assert "Vertebrate" in str(shown(code)) and "Invertebrate" not in str(shown(code))
    assert "standard" in str(shown(style)).lower()
