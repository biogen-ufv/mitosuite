"""smAUG's default settings must recover the curated mitochondrial-derived peptides."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from smaug.models import DEFAULT_PRESET, PRESETS, AnalysisConfig
from smaug.orf_finder import KNOWN_MDPS
from smaug.parsers import load_genome
from smaug.pipeline import run_analysis

HUMAN = ROOT / "tests" / "smoke" / "data" / "homo_sapiens-mitNC_012920.gb"


def _recovered(config=None):
    result = run_analysis(load_genome(HUMAN), config)
    return {o.known_mdp_match: o for o in result.orfs if o.known_mdp_identity >= 100.0}


def test_the_default_preset_is_the_one_that_finds_the_curated_peptides():
    assert DEFAULT_PRESET == "mdp" and DEFAULT_PRESET in PRESETS
    assert AnalysisConfig().preset == DEFAULT_PRESET
    assert AnalysisConfig.from_preset().preset == DEFAULT_PRESET


def test_running_without_a_configuration_recovers_every_curated_peptide():
    found = _recovered()  # run_analysis with no config: what a user gets by default
    assert set(found) == set(KNOWN_MDPS), sorted(set(KNOWN_MDPS) - set(found))
    assert len(found) == 10


def test_humanin_and_mots_c_are_found_at_their_known_positions():
    found = _recovered()
    humanin = next(o for name, o in found.items() if name.startswith("Humanin ("))
    mots_c = next(o for name, o in found.items() if name.startswith("MOTS-c"))
    assert (humanin.start, humanin.end, humanin.strand) == (2633, 2707, 1)  # inside 16S rRNA
    assert humanin.aa_length == 24 and humanin.genetic_code == 1
    assert (mots_c.start, mots_c.end, mots_c.strand) == (1343, 1393, 1)  # inside 12S rRNA
    assert mots_c.aa_length == 16 and mots_c.genetic_code == 1


def test_the_other_presets_are_marked_as_missing_them():
    for preset in ("standard", "strict"):
        found = _recovered(AnalysisConfig.from_preset(preset, genetic_code=2))
        assert set(found) != set(KNOWN_MDPS)
        assert "Misses" in PRESETS[preset]["description"]
    assert "default" in PRESETS[DEFAULT_PRESET]["label"]
