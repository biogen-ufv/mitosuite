"""Integration tests for SMAUG inside MitoSuite."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Human mitogenome (RefSeq NC_012920, rCRS) kept with the smoke-test data: curated MDPs
# (Humanin, SHLPs) match inside its rRNAs, so it exercises the curated-MDP path too.
SAMPLE_GBK = ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb"


def _pick_sample_gbk() -> Path:
    if SAMPLE_GBK.exists():
        return SAMPLE_GBK
    raise FileNotFoundError("No sample GenBank file available for SMAUG test.")


def test_smaug_is_placed_immediately_below_smithhunter():
    # Parse main.py safely without executing Streamlit page config
    src = (ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    catalog = None
    sidebar = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_CATALOG":
                    catalog = ast.literal_eval(node.value)
                elif isinstance(target, ast.Name) and target.id == "SIDEBAR_ANALYSIS":
                    sidebar = ast.literal_eval(node.value)

    assert catalog is not None and sidebar is not None
    keys = [item["key"] for item in catalog]
    assert keys.index("smaug") == keys.index("smithhunter") + 1
    assert sidebar.index("smaug") == sidebar.index("smithhunter") + 1

    # Verify dispatcher handles "smaug"
    assert 'elif page == "smaug":' in src
    assert "import app_smaug" in src

    # Verify workspace TARGETS order
    ws_src = (ROOT / "common" / "workspace.py").read_text(encoding="utf-8")
    assert '"smaug":' in ws_src
    assert ws_src.index('"smaug":') > ws_src.index('"smithhunter":')


def test_multirecord_genbank_and_fasta_parsing():
    from smaug.parsers import load_genomes_from_text

    gb_text = _pick_sample_gbk().read_text(encoding="utf-8")
    combined = gb_text + "\n" + gb_text
    recs = load_genomes_from_text(combined, filename="multi.gbk")
    assert len(recs) == 2
    assert recs[0].length == recs[1].length

    multi_fa = ">MT1 first\nATGAAACCCGGGTAA\n>MT2 second\nATGGGGCCCTTTTAG\n"
    fa_recs = load_genomes_from_text(multi_fa, filename="multi.fa")
    assert len(fa_recs) == 2
    assert fa_recs[0].record_id == "MT1"
    assert fa_recs[1].record_id == "MT2"


def test_app_smaug_end_to_end_via_streamlit_apptest():
    """Simulate a user opening SMAUG in MitoSuite, uploading a GenBank file, and running analysis."""
    from streamlit.testing.v1 import AppTest

    gb_path = _pick_sample_gbk()
    gb_bytes = gb_path.read_bytes()

    class _FakeUpload:
        def __init__(self, data: bytes, name: str):
            self._data = data
            self.name = name

        def getvalue(self) -> bytes:
            return self._data

    stub_bio = (
        "import sys, types\n"
        "try:\n"
        "    import Bio  # noqa: F401\n"
        "except ImportError:\n"
        "    bio = types.ModuleType('Bio')\n"
        "    bio.SeqIO = types.SimpleNamespace(parse=lambda *a, **k: [], read=lambda *a, **k: None, write=lambda *a, **k: None)\n"
        "    bio_sr = types.ModuleType('Bio.SeqRecord')\n"
        "    bio_sr.SeqRecord = object\n"
        "    sys.modules['Bio'] = bio\n"
        "    sys.modules['Bio.SeqRecord'] = bio_sr\n"
    )

    # 1) Empty state (no upload yet) should render cleanly without error
    harness_empty = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        + stub_bio
        + "import app_smaug\n"
        + "app_smaug.main()\n"
    )
    at_empty = AppTest.from_string(harness_empty, default_timeout=20)
    at_empty.run()
    assert not at_empty.exception, f"Empty state error: {at_empty.exception}"

    # 2) Simulated uploaded GenBank file -> click Run SMAUG Analysis
    harness_run = (
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
        + stub_bio
        + "from unittest.mock import patch\n"
        + "import app_smaug\n"
        + "class _Up:\n"
        + f"    def __init__(self): self.name = {gb_path.name!r}\n"
        + f"    def getvalue(self): return {gb_bytes!r}\n"
        + "with patch('common.workspace.uploader', return_value=[_Up()]):\n"
        + "    app_smaug.main()\n"
    )
    at = AppTest.from_string(harness_run, default_timeout=30)
    at.run()
    assert not at.exception, f"Upload render error: {at.exception}"

    run_buttons = [b for b in at.button if "Run SMAUG" in b.label]
    assert run_buttons, "Run SMAUG Analysis button not rendered"
    run_buttons[0].click().run()
    assert not at.exception, f"Run analysis error: {at.exception}"
    assert len(at.metric) >= 5
    assert len(at.tabs) == 4


def test_smaug_button_label_and_ringmap_viz_option():
    """Verify sidebar/workspace button label and RingMap smAUG visualization integration."""
    main_src = (ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(main_src)
    catalog = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_CATALOG":
                    catalog = ast.literal_eval(node.value)
    assert catalog is not None
    smaug_entry = next(item for item in catalog if item["key"] == "smaug")
    assert "smAUG - mito ORFs finder" in smaug_entry["display_title"]

    ws_src = (ROOT / "common" / "workspace.py").read_text(encoding="utf-8")
    assert "smAUG - mito ORFs finder" in ws_src

    rm_src = (ROOT / "ringmap" / "ui.py").read_text(encoding="utf-8")
    ast.parse(rm_src)  # must compile cleanly
    assert "smAUG - mito ORFs finder (Circular)" in rm_src
    assert "smAUG - Host-Gene Architecture" in rm_src
    assert "def _render_smaug_map(" in rm_src


def test_circular_svg_has_no_overlapping_structures():
    """Verify scale labels (0 kb, 1 kb, 2 kb...), markers, connectors, and outer gene labels never overlap."""
    import math
    import re
    from smaug.models import AnalysisConfig, GenomeRecord
    from smaug.parsers import load_genomes_from_text
    from smaug.pipeline import run_analysis
    from smaug.visualizer import render_circular_svg

    gb_path = _pick_sample_gbk()
    rec = load_genomes_from_text(gb_path.read_text(encoding="utf-8"), filename=gb_path.name)[0]

    # Also test a wrap-around length (16,050 bp) where 16 kb would otherwise collide with 0 kb
    wrap_rec = GenomeRecord(
        record_id="WRAP_16050",
        name="Wrap stress test",
        description="wrap",
        sequence=(rec.sequence * 2)[:16050],
        features=[f for f in rec.features if f.end <= 16050],
    )

    for genome_rec, show_trna in [(rec, False), (rec, True), (wrap_rec, False)]:
        res = run_analysis(genome_rec, AnalysisConfig.from_preset("mdp"))
        svg = render_circular_svg(res, show_trna_labels=show_trna)

        vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', svg)
        assert vb is not None
        W, H = int(vb.group(1)), int(vb.group(2))
        lx = W - 332.0
        cx = min(440.0, lx / 2.0)
        cy = H / 2.0 + 18.0

        # 1) Scale labels inside dedicated annular channel (between H-markers <= 216.8 and ticks >= 244.5)
        scales = re.findall(
            r'<g transform="translate\(([\d.]+),([\d.]+)\) rotate\(([-\d.]+)\)"><text[^>]*>([^<]+)</text></g>',
            svg,
        )
        assert scales, "Expected scale labels (0 kb, 1 kb, ...)"
        s_pts = []
        for xs, ys, rots, lbl in scales:
            x, y, rot = float(xs), float(ys), float(rots)
            w, h = len(lbl) * 5.2, 9.0
            rad = math.radians(rot)
            ca, sa = math.cos(rad), math.sin(rad)
            corners = [
                (x + dx * ca - dy * sa, y + dx * sa + dy * ca)
                for dx in (-w / 2, w / 2)
                for dy in (-h / 2, h / 2)
            ]
            rmin = min(math.hypot(px - cx, py - cy) for px, py in corners)
            rmax = max(math.hypot(px - cx, py - cy) for px, py in corners)
            assert rmin >= 220.0, f"Scale '{lbl}' too close to H-markers (rmin={rmin:.1f})"
            assert rmax <= 243.5, f"Scale '{lbl}' too close to scale ticks (rmax={rmax:.1f})"
            s_pts.append((lbl, x, y, w))

        for i in range(len(s_pts)):
            for j in range(i + 1, len(s_pts)):
                l1, x1, y1, w1 = s_pts[i]
                l2, x2, y2, w2 = s_pts[j]
                assert math.hypot(x1 - x2, y1 - y2) >= (w1 + w2) / 2.0 + 2.0, (
                    f"Scale labels '{l1}' and '{l2}' overlap"
                )

        # 2) Outer canonical gene labels: 2D non-overlapping and strictly within canvas & left of legend
        clbls = re.findall(
            r'<text x="([\d.]+)" y="([\d.]+)" font-size="10\.2" font-weight="600" fill="#1E293B" text-anchor="([^"]+)">([^<]+)</text>',
            svg,
        )
        boxes = []
        for xs, ys, anc, txt in clbls:
            x, y = float(xs), float(ys)
            w = len(txt) * 6.2
            x0 = x if anc == "start" else x - w
            x1 = x + w if anc == "start" else x
            y0, y1 = y - 10.5, y + 2.0
            assert x0 >= 5.0, f"Label '{txt}' clips left border"
            assert x1 <= lx - 4.0, f"Label '{txt}' collides with legend"
            assert y0 >= 66.0 and y1 <= H - 4.0, f"Label '{txt}' clips vertical bounds"
            boxes.append((txt, x0, y0, x1, y1))

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                t1, ax0, ay0, ax1, ay1 = boxes[i]
                t2, bx0, by0, bx1, by1 = boxes[j]
                assert not (ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0), (
                    f"Canonical labels '{t1}' and '{t2}' overlap"
                )

        # 3) Highlight markers must not overlap each other
        d_centers = [
            (float(x), float(y) + 5.8)
            for x, y in re.findall(
                r'<path d="M ([\d.]+) ([\d.]+) L [^"]+ Z" fill="#FFFFFF" stroke="none"/>', svg
            )
        ]
        c_centers = [
            (float(x), float(y))
            for x, y in re.findall(
                r'<circle cx="([\d.]+)" cy="([\d.]+)" r="5\.3" fill="#FFFFFF" stroke="none"/>', svg
            )
        ]
        m_centers = d_centers + c_centers
        for i in range(len(m_centers)):
            for j in range(i + 1, len(m_centers)):
                assert math.hypot(
                    m_centers[i][0] - m_centers[j][0], m_centers[i][1] - m_centers[j][1]
                ) >= 11.6, f"Highlight markers #{i} & #{j} overlap"

        # 4) Connector lines must never cross through scale label text
        conns = re.findall(
            r'<line x1="([\d.]+)" y1="([\d.]+)" x2="([\d.]+)" y2="([\d.]+)" stroke="[^"]+" stroke-opacity="0\.40"',
            svg,
        )
        for x1, y1, x2, y2 in conns:
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            vx, vy = x2 - x1, y2 - y1
            l2 = vx * vx + vy * vy
            if l2 == 0:
                continue
            for lbl, sx, sy, _sw in s_pts:
                t = max(0.0, min(1.0, ((sx - x1) * vx + (sy - y1) * vy) / l2))
                px, py = x1 + t * vx, y1 + t * vy
                assert math.hypot(sx - px, sy - py) >= 8.0, (
                    f"Connector line crosses scale label '{lbl}'"
                )
