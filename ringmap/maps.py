"""The circular map styles by name, with their default layout: what a job saves and what the viewer starts from."""
from __future__ import annotations

import io
from pathlib import Path

from . import dualring, mapmodel, mapplot, ringplot

STANDARD, ARROW, BOX, DUAL = "standard", "arrow", "box", "dual_ring"
LABELS = {STANDARD: "🗺️ Standard", ARROW: "➡️ Arrow", BOX: "▬ Box", DUAL: "◎ Dual-ring"}
HELP = ("Standard: genes coloured by strand and type, GC content and GC skew. Arrow / Box: genes coloured by "
        "respiratory complex, as arrows or boxes, with GC content and GC skew. Dual-ring: genes on two strand "
        "rings with callout labels and a GC profile.")

# Same values as the controls of viewer_ui (tests/test_ringmap_maps.py checks it)
DEFAULTS = {
    "gc_colors": (mapmodel.CLASS_COLORS["GC"], "#808080", "#808000", "#800080"), "show_spacers": True,
    "show_legend": True,
}
RING_DEFAULTS = {
    "start_angle": 0, "fwd_center": 90.0, "rev_center": 80.0, "gene_height": 15.0, "alpha": 1.0, "lw": 0.7,
    "fig_size": 10, "tick_interval": 1000, "tick_r": 65, "tick_label_size": 8, "center_font_size": 10,
    "label_margin": 2, "show_labels": True, "ignore_hypothetical": True, "label_r": 100, "label_size": 7,
    "max_label_length": 20, "label_place": "outside", "label_black": False, "font": ringplot.LABEL_FONTS[0],
    "show_gc_content": True, "gc_r": (50, 60), "show_gc_skew": True, "skew_r": (39, 49), "dpi": 600,
}
DUAL_DEFAULTS = {"show_gc": True, "show_trna": False, "dpi": 300,
                 "radii": {"scale": 250, "gc": 168, "gc_amp": 34, "center": 94}, "gc_reference": 0.5}


def valid(style) -> str:
    """The style, or the standard one for an unknown value (job files written by older versions have none)."""
    return style if style in LABELS else STANDARD


def available() -> list[str]:
    """Styles this installation can draw (all but Dual-ring need pyCirclize)."""
    return [s for s in LABELS if s == DUAL or ringplot.PYCIRCLIZE_AVAILABLE]


def default_options(style: str) -> dict:
    return {**(DUAL_DEFAULTS if style == DUAL else RING_DEFAULTS), **DEFAULTS, "style": style, "colors": {}}


def draw(o: dict, title: str, genome=None, source=None, groups_of=None, label=None) -> tuple:
    """(SVG bytes, PNG bytes or None, caption) of one Arrow, Box or Dual-ring map. genome: mapmodel.MapGenome or
    look-alike; source: the sequence source of the GC tracks (default: genome's); groups_of / label: see
    ringplot.draw_map."""
    if o["style"] == DUAL:
        legend = o["show_legend"]
        svg = dualring.dual_ring_svg(genome, title=title, width=1220 if legend else 880, show_legend=legend,
                                     show_gc=o["show_gc"], show_trna_labels=o["show_trna"], radii=o["radii"],
                                     gc_reference=o["gc_reference"], colors={**o["colors"], "GC": o["gc_colors"][0]})
        return svg.encode("utf-8"), dualring.svg_to_png_bytes(svg, scale=o["dpi"] / 96), ""
    opts = {**o, "plotstyle": "box" if o["style"] == BOX else "arrow"}
    png, svg, heavy = ringplot.render_map(source or genome.sequence_source(), title, opts,
                                          {**mapmodel.CLASS_COLORS, **o["colors"]}, o["dpi"], genome=genome,
                                          groups_of=groups_of, label=label)
    note = (f"Intergenic spacers drawn on the heavy strand ({'+' if heavy == 1 else '−'}, the one carrying most "
            "of the genes).") if o["show_spacers"] else ""
    return svg, png, note


def annotation_map(ann, style: str = STANDARD) -> tuple:
    """(SVG bytes, PNG bytes or None) of an annotation in one style, with its default layout."""
    if style == STANDARD:
        png, svg = io.BytesIO(), io.BytesIO()
        mapplot.circular_map(ann, png, svg)
        return svg.getvalue(), png.getvalue()
    genome = mapmodel.from_annotation(ann)
    return draw(default_options(style), mapmodel.display_name(genome), genome=genome)[:2]


def save(ann, style: str, png: Path, svg: Path) -> None:
    """Writes the map of a job."""
    style = valid(style)
    if style not in available():
        style = DUAL
    svg_bytes, png_bytes = annotation_map(ann, style)
    svg.write_bytes(svg_bytes)
    if png_bytes:
        png.write_bytes(png_bytes)
