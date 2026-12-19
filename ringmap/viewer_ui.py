"""Circular map viewer: the controls and the figure of the Arrow, Box and Dual-ring styles (Streamlit).

Used on a finished RingMap job and by MitoSuite's Circular Genome Viewer page. `prefix` keeps the widget keys
of the two apart.
"""
from __future__ import annotations

import base64
import hashlib

import streamlit as st
import streamlit.components.v1 as components

from . import dualring, maps
from .mapmodel import CLASS_COLORS
from .ringplot import LABEL_FONTS

MAP_STYLES = [maps.ARROW, maps.BOX, maps.DUAL]        # labels: maps.LABELS


def color_settings(prefix: str = "") -> tuple[dict, tuple, bool]:
    """(colour of each gene group, (GC+, GC-, skew+, skew-), show spacers)."""
    with st.expander("🎨 Color Scheme", expanded=False):
        st.markdown("**Genes**")
        cc = st.columns(5)
        color_cox = cc[0].color_picker("Cytochrome c oxidase (COX)", CLASS_COLORS["COX"], key=prefix + "g_ccox")
        color_cytb = cc[1].color_picker("Cytochrome b (CYTB)", CLASS_COLORS["CYTB"], key=prefix + "g_ccytb")
        color_atp = cc[2].color_picker("ATP synthase (ATP)", CLASS_COLORS["ATP"], key=prefix + "g_catp")
        color_nd = cc[3].color_picker("NADH dehydrogenase (ND)", CLASS_COLORS["ND"], key=prefix + "g_cnd")
        color_cds_other = cc[4].color_picker("Other CDS / features", CLASS_COLORS["CDS"], key=prefix + "g_ccds")
        cc2 = st.columns(5)
        color_rrna = cc2[0].color_picker("rRNA", CLASS_COLORS["RRNA"], key=prefix + "g_crrna2")
        color_trna = cc2[1].color_picker("tRNA", CLASS_COLORS["TRNA"], key=prefix + "g_ctrna2")
        color_dloop = cc2[2].color_picker("D-loop / OL / Control", CLASS_COLORS["DLOOP"], key=prefix + "g_cdloop2")
        color_spacer = cc2[3].color_picker("Intergenic spacers", CLASS_COLORS["SPACER"], key=prefix + "g_cspacer")
        show_spacers = cc2[4].checkbox("Show spacers", value=True, key=prefix + "g_show_spacers")

        st.markdown("**GC tracks**")
        col_gc6, col_gc7, col_gc8, col_gc9 = st.columns(4)
        with col_gc6:
            color_gc_pos = st.color_picker("GC Content (+)", CLASS_COLORS["GC"], key=prefix + "g_gc_p",
                                           help="Also the colour of the GC profile in the Dual-ring style.")
        with col_gc7:
            color_gc_neg = st.color_picker("GC Content (-)", "#808080", key=prefix + "g_gc_n")
        with col_gc8:
            color_skew_pos = st.color_picker("GC Skew (+)", "#808000", key=prefix + "g_sk_p")
        with col_gc9:
            color_skew_neg = st.color_picker("GC Skew (-)", "#800080", key=prefix + "g_sk_n")

    class_colors = {
        "COX": color_cox, "CYTB": color_cytb, "ATP": color_atp, "ND": color_nd, "CDS": color_cds_other,
        "RRNA": color_rrna, "TRNA": color_trna, "DLOOP": color_dloop, "SPACER": color_spacer,
    }
    return class_colors, (color_gc_pos, color_gc_neg, color_skew_pos, color_skew_neg), show_spacers


def ring_settings(prefix: str = "") -> dict:
    """Options of the Arrow and Box styles (ringplot.draw_map)."""
    with st.expander("⚙️ pyCirclize Settings", expanded=False):
        col_c1, col_c2, col_c3 = st.columns(3)
        with col_c1:
            st.markdown("**📐 Layout & Scale**")
            pyc_start_angle = st.slider("Start Angle", 0, 360, 0, step=15, key=prefix + "pyc_sa")
            pyc_fwd_center = st.slider("Forward Strand Radius (+)", 50.0, 100.0, 90.0, step=0.5, key=prefix + "pyc_fc")
            pyc_rev_center = st.slider("Reverse Strand Radius (-)", 50.0, 100.0, 80.0, step=0.5, key=prefix + "pyc_rc")
            pyc_gene_height = st.slider("Gene Feature Thickness", 2.0, 20.0, 15.0, step=0.5, key=prefix + "pyc_gh")
            pyc_alpha = st.slider("Feature Opacity", 0.1, 1.0, 1.0, step=0.1, key=prefix + "pyc_al")
            pyc_lw = st.slider("Border Thickness (lw)", 0.0, 2.0, 0.7, step=0.1, key=prefix + "pyc_lw")
            pyc_fig_size = st.slider("Image Size (inches)", 4, 25, 10, step=1, key=prefix + "pyc_fs")
            pyc_dpi = st.select_slider("DPI Resolution (PNG)", options=[150, 300, 600, 1200], value=600, key=prefix + "pyc_dpi")

        with col_c2:
            st.markdown("**🏷️ Labels & Ticks**")
            pyc_tick_interval = st.number_input("Tick Interval (bp)", 100, 500000, 1000, 500, key=prefix + "pyc_ti")
            pyc_tick_r = st.slider("Tick Radius (r)", 10, 100, 65, step=1, key=prefix + "pyc_tr")
            pyc_tick_label_size = st.slider("Tick Font Size", 4, 20, 8, step=1, key=prefix + "pyc_tls")
            pyc_center_font_size = st.slider("Center Text Font Size", 4, 24, 10, step=1, key=prefix + "pyc_cfs")
            pyc_label_margin = st.slider("Scale Offset", 1, 10, 2, step=1, key=prefix + "pyc_lm")
            show_feature_labels = st.checkbox("Display Feature Labels", value=True, key=prefix + "pyc_sfl")
            ignore_hypothetical = st.checkbox("Hide Hypothetical", value=True, key=prefix + "pyc_ih")
            pyc_label_r_offset = st.slider("Label Radius Offset (r)", 95, 150, 100, step=1, key=prefix + "pyc_lro")
            pyc_feature_label_size = st.slider("Label Font Size", 4, 20, 7, step=1, key=prefix + "pyc_fls")
            pyc_max_label_length = st.slider("Truncate Name At", 10, 60, 20, step=5, key=prefix + "pyc_mll")
            label_place = st.radio("Gene names", ["outside", "inside"], horizontal=True, key=prefix + "pyc_lplace",
                                   format_func={"outside": "Around the circle",
                                                "inside": "Inside the genes (tRNAs outside)"}.get,
                                   help="Inside: in the gene itself, in black, as in the Gene Order figure; a "
                                        "gene too short for its name keeps it outside.")
            label_black = st.radio("Names outside the circle", ["colour", "black"], horizontal=True,
                                   key=prefix + "pyc_lcolour", format_func={"colour": "Gene colours",
                                                                    "black": "Black"}.get) == "black"
            label_font = st.selectbox("Font", LABEL_FONTS, key=prefix + "pyc_font",
                                      help="Liberation Sans has the metrics of Arial / Helvetica.")

        with col_c3:
            st.markdown("**📊 GC Content & GC Skew**")
            show_gc_content = st.checkbox("Display GC Content", value=True, key=prefix + "pyc_gc")
            pyc_gc_r = st.slider("GC Content Radius Range", 5, 100, (50, 60), step=1, key=prefix + "pyc_gcr")
            show_gc_skew = st.checkbox("Display GC Skew", value=True, key=prefix + "pyc_skew")
            pyc_skew_r = st.slider("GC Skew Radius Range", 5, 100, (39, 49), step=1, key=prefix + "pyc_skr")
    return dict(start_angle=pyc_start_angle, fwd_center=pyc_fwd_center, rev_center=pyc_rev_center,
                gene_height=pyc_gene_height, alpha=pyc_alpha, lw=pyc_lw,
                fig_size=pyc_fig_size, tick_interval=pyc_tick_interval, tick_r=pyc_tick_r,
                tick_label_size=pyc_tick_label_size, center_font_size=pyc_center_font_size,
                label_margin=pyc_label_margin, show_labels=show_feature_labels,
                ignore_hypothetical=ignore_hypothetical, label_r=pyc_label_r_offset,
                label_size=pyc_feature_label_size, max_label_length=pyc_max_label_length,
                label_place=label_place, label_black=label_black, font=label_font,
                show_gc_content=show_gc_content, gc_r=pyc_gc_r, show_gc_skew=show_gc_skew,
                skew_r=pyc_skew_r, dpi=pyc_dpi)


def dual_settings(prefix: str = "") -> dict:
    """Options of the Dual-ring style (the pyCirclize settings do not apply; colours are shared)."""
    with st.expander("◎ Dual-ring Settings", expanded=True):
        d1, d2, d3 = st.columns(3)
        show_gc = d1.checkbox("GC content profile", value=True, key=prefix + "vw_dual_gc")
        show_trna = d2.checkbox("tRNA labels", value=False, key=prefix + "vw_dual_trna")
        dpi = d3.select_slider("PNG resolution (DPI)", options=[300, 600], value=300, key=prefix + "vw_dual_dpi")
        st.markdown("**Track positions** (radius from the centre; the gene rings start at 257)")
        r1, r2, r3, r4 = st.columns(4)
        r_scale = r1.slider("Size markers (kb ruler)", 120, 255, 250, step=1, key=prefix + "vw_dual_r_scale",
                            help="Ring of the tick marks; the kb labels sit 16 px inside it.")
        r_gc = r2.slider("GC reference circle", 60, 250, 168, step=1, key=prefix + "vw_dual_r_gc", disabled=not show_gc,
                         help="Dashed circle at the reference GC (50% or the genome mean, below).")
        r_gc_amp = r3.slider("GC profile height", 0, 80, 34, step=1, key=prefix + "vw_dual_r_gc_amp", disabled=not show_gc,
                             help="Radial excursion of a ±25 percentage-point GC deviation.")
        r_center = r4.slider("Central circle", 40, 160, 94, step=1, key=prefix + "vw_dual_r_center")
        gc_ref = st.radio("GC reference", ["50", "mean"], horizontal=True, key=prefix + "vw_dual_gc_ref", disabled=not show_gc,
                          format_func={"50": "50% GC", "mean": "Genome mean GC"}.get)
    return dict(show_gc=show_gc, show_trna=show_trna, dpi=dpi,
                radii={"scale": r_scale, "gc": r_gc, "gc_amp": r_gc_amp, "center": r_center},
                gc_reference=0.5 if gc_ref == "50" else None)


def settings(style: str, show_legend: bool, prefix: str = "") -> dict:
    """Every option of one map style, from the controls it draws."""
    colors, gc_colors, show_spacers = color_settings(prefix)
    o = dual_settings(prefix) if style == maps.DUAL else ring_settings(prefix)
    return {**o, "style": style, "colors": colors, "gc_colors": gc_colors, "show_spacers": show_spacers,
            "show_legend": show_legend}


def show(o: dict, title: str, key: str, stem: str, signature: str, **drawing) -> None:
    """Draws (or takes from the session cache) and shows one map with its downloads. signature identifies the
    genome and its annotation; stem is the file name without extension."""
    cache = st.session_state.setdefault("map_cache", {})
    ckey = hashlib.sha256(f"{signature}|{title}|{sorted(o.items(), key=lambda x: x[0])!r}".encode()).hexdigest()
    if ckey not in cache:
        if len(cache) >= 12:                    # a 600 DPI map takes a few MB
            cache.pop(next(iter(cache)))
        cache[ckey] = maps.draw(o, title, **drawing)
    svg, png, note = cache[ckey]
    if o["style"] == maps.DUAL and not png:
        components.html(dualring.svg_viewer_html(svg.decode("utf-8"), f"{stem}_300dpi.png"), height=860, scrolling=True)
    elif o["style"] == maps.DUAL:
        st.image(png, use_container_width=True)
    else:
        b64 = base64.b64encode(svg).decode()
        st.markdown(f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;max-width:'
                    f'{min(1100, 96 * o["fig_size"])}px;background:white">', unsafe_allow_html=True)
    if note:
        st.caption(note)
    b1, b2, _ = st.columns([1, 1, 2])
    if png:
        b1.download_button(f"⬇ PNG ({o['dpi']} DPI)", png, f"{stem}_{o['dpi']}dpi.png", "image/png",
                           key=f"{key}_png", on_click="ignore")
    b2.download_button("⬇ SVG", svg, f"{stem}.svg", "image/svg+xml", key=f"{key}_svg", on_click="ignore")
