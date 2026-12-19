"""What the circular maps draw: genes of one genome, their groups, colours and labels.

MapGenome / MapFeature use 1-based inclusive coordinates; end < start (or several segments) = across the origin.
Any object with the same attributes can be drawn (MitoSuite's viewer passes its own GenBank reading).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CLASS_COLORS = {
    "ND": "#2563EB", "CYTB": "#D97706", "COX": "#059669", "ATP": "#7C3AED", "CDS": "#475569",
    "RRNA": "#E11D48", "TRNA": "#0891B2", "DLOOP": "#64748B", "NC": "#CBD5E1", "SPACER": "#b0b0b0",
    "GC": "#0284C7",
}
# Legend text of each gene group, the same in every map style
CLASS_LABELS = {
    "ND": "Complex I (ND1–ND6, ND4L)", "CYTB": "Complex III (CYTB)", "COX": "Complex IV (COX1–COX3)",
    "ATP": "Complex V (ATP6, ATP8)", "CDS": "Other features", "RRNA": "rRNA (12S / 16S)", "TRNA": "tRNA genes",
    "DLOOP": "D-loop / Control Region", "NC": "Non-coding region (NC)", "SPACER": "Intergenic spacers",
}
_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


@dataclass
class MapFeature:
    name: str
    feature_type: str
    start: int
    end: int
    strand: int
    product: str = ""
    segments: list = field(default_factory=list)

    def length(self, genome_length: int) -> int:
        return sum(b - a + 1 if a <= b else genome_length - a + 1 + b
                   for a, b in (self.segments or [(self.start, self.end)]))


@dataclass
class MapGenome:
    name: str
    sequence: str
    organism: str = ""
    features: list = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def gc_content(self) -> float:
        s = self.sequence.upper()
        return round(100.0 * (s.count("G") + s.count("C")) / len(s), 2) if s else 0.0

    def sequence_source(self) -> "SequenceSource":
        return SequenceSource(self.name, self.sequence)


class SequenceSource:
    """Length, GC content and GC skew windows of a sequence, with the interface of pyCirclize's parsers."""

    def __init__(self, name: str, seq: str):
        self.name, self._seq, self.genome_length = name, seq, len(seq)

    def _windows(self):
        from .mapplot import _gc_windows
        w = max(50, self.genome_length // 200)
        return _gc_windows(self._seq, w, max(10, w // 2))

    def calc_gc_content(self):
        pos, gc, _ = self._windows()
        return pos, gc * 100.0

    def calc_gc_skew(self):
        pos, _, skew = self._windows()
        return pos, skew

    def calc_genome_gc_content(self) -> float:
        s = self._seq.upper()
        return 100.0 * (s.count("G") + s.count("C")) / max(1, sum(s.count(b) for b in "ACGT"))


def from_annotation(ann) -> MapGenome:
    """The genes of a RingMap annotation (pipeline.Annotation), as the maps draw them."""
    L = len(ann.seq)
    org = (ann.params.organism or "").strip()
    out = []
    for f in ann.features:
        stranded = f.kind in ("CDS", "tRNA", "rRNA", "pseudogene")
        out.append(MapFeature(f.name, f.kind, f.start % L + 1, (f.end - 1) % L + 1, f.strand if stranded else 1))
    return MapGenome(ann.seq_id.split()[0], ann.seq, "" if org == "Unknown sp." else org, out)


def class_of(feat) -> str:
    """Gene group (CLASS_LABELS key) of a feature."""
    kind = feat.feature_type.lower()
    name = f"{feat.name} {feat.product}".upper()
    if kind == "rrna":
        return "RRNA"
    if kind == "trna":
        return "TRNA"
    if feat.name == "non-coding region":
        return "NC"
    if kind in ("d-loop", "rep_origin") or "D-LOOP" in name or "CONTROL REGION" in name:
        return "DLOOP"
    if kind == "cds":
        if any(k in name for k in ("COX", "CO1", "CO2", "CO3", "COI", "CYTOCHROME C OXIDASE")):
            return "COX"
        if any(k in name for k in ("CYTB", "COB", "CYTOCHROME B")):
            return "CYTB"
        if any(k in name for k in ("ATP6", "ATP8", "ATP SYNTHASE")):
            return "ATP"
        if any(k in name for k in ("ND1", "ND2", "ND3", "ND4", "ND5", "ND6", "NAD", "NADH")):
            return "ND"
    return "CDS"


def label_of(feat) -> str:
    """Short label of a feature; "" for one that has no name of its own (misc_feature_6)."""
    name = feat.name or ""
    if re.fullmatch(rf"{re.escape(feat.feature_type)}_\d+", name):
        return ""
    if name == "non-coding region":
        return "NC"
    if name == "control region":
        return "CR"
    if name.startswith("control region "):
        return "rCR2" if name.endswith("(rCR2)") else "CR" + name.split()[-1]
    return "ψ" + name if feat.feature_type == "pseudogene" else name


def display_name(genome) -> str:
    """Species or record name without underscores (RefSeq accessions such as NC_024682.1 are kept)."""
    s = (genome.organism or genome.name or "").strip()
    return " ".join(t if re.match(r"^[A-Z]{2}_\d", t) else t.replace("_", " ") for t in s.split())


def palette(colors: dict | None) -> dict:
    """CLASS_COLORS with the valid #RRGGBB overrides only (the values go into SVG attributes)."""
    return {**CLASS_COLORS, **{k: v for k, v in (colors or {}).items()
                               if k in CLASS_COLORS and isinstance(v, str) and _HEX.match(v)}}
