"""Plotly charts with high-resolution PNG and vector SVG downloads.

Static export uses kaleido >= 1 (headless Chrome installed in the image by `plotly_get_chrome`).
The image is generated only when the user clicks (download_button with a callable), through one
Chrome kept open per process, so a page with dozens of charts does not slow down.
"""
from __future__ import annotations

import io
import re
import threading
import warnings

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

PUBLICATION_DPI = 600
PREVIEW_DPI = 300
PLOTLY_EXPORT_SCALE = 4

_lock = threading.Lock()

# The "streamlit" Plotly template uses placeholder colors (#000001...) that only the browser swaps
# for the theme palette; exported files would keep them (near-black bars). Light-theme values:
_CAT = ["#0068c9", "#83c9ff", "#ff2b2b", "#ffabab", "#29b09d", "#7defa1", "#ff8700", "#ffd16a", "#6d3fc0", "#d5dae5"]
_SEQ = ["#e4f5ff", "#c7ebff", "#a6dcff", "#83c9ff", "#60b4ff", "#3d9df3", "#1c83e1", "#0068c9", "#0054a3", "#004280"]
_DIV = ["#7d353b", "#bd4043", "#ff4b4b", "#ff8c8c", "#ffc7c7", "#a6dcff", "#60b4ff", "#1c83e1", "#0054a3", "#004280"]
_PLACEHOLDER = {f"#{i:06d}": c for i, c in enumerate(_CAT + _SEQ + _DIV, start=1)}
_PLACEHOLDER.update({"#000031": "#31333f", "#000032": "#31333f", "#000033": "#808495", "#000034": "#31333f",
                     "#000035": "#808495", "#000036": "#e6eaf1", "#000037": "#e6eaf1", "#000038": "#ffffff",
                     "#000039": "#e6eaf1", "#000040": "#f0f2f6"})
_PH_RE = re.compile(r"#0000[0-4]\d\b")


def _real_colors(fig) -> go.Figure:
    """Figure (object, dict or JSON string) with the placeholder colors replaced."""
    txt = fig if isinstance(fig, str) else pio.to_json(go.Figure(fig))
    return pio.from_json(_PH_RE.sub(lambda m: _PLACEHOLDER.get(m.group(0).lower(), m.group(0)), txt))
_server = {"started": False, "error": None}


def _kaleido_ready() -> bool:
    if _server["started"]:
        return True
    if _server["error"]:
        return False
    try:
        import kaleido
        kaleido.start_sync_server(silence_warnings=True)
        _server["started"] = True
    except Exception as exc:     # no kaleido/Chrome: the buttons are hidden
        _server["error"] = str(exc)
    return _server["started"]


def export_image(fig_dict: dict, fmt: str, scale: float = PLOTLY_EXPORT_SCALE, width: int | None = None,
                 height: int | None = None) -> bytes:
    """PNG/SVG/PDF bytes of a figure (given as dict, a snapshot taken when the chart was drawn)."""
    fig = _real_colors(fig_dict)
    # the web page sizes charts to the column; a file needs its own size and room for long labels
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    if fig.layout.title.text:      # keep the title inside the image
        top = fig.layout.margin.t if fig.layout.margin.t is not None else 80
        fig.update_layout(margin_t=max(top, 110), title_y=0.97, title_yanchor="top", title_yref="container")
    n_cat = max((len(t.x) for t in fig.data if getattr(t, "x", None) is not None
                 and getattr(t, "type", "") in ("bar", "box", "violin")), default=0)
    w = width or fig.layout.width or max(1400, min(4000, 28 * n_cat))
    h = height or fig.layout.height or 900
    eff_scale = min(scale, 16000.0 / max(w, h, 1)) if fmt == "png" else 1
    with _lock:
        _kaleido_ready()
        with warnings.catch_warnings():   # "kopts ignored when using a server"
            warnings.simplefilter("ignore", UserWarning)
            return pio.to_image(fig, format=fmt, width=w, height=h, scale=eff_scale)


def show_plotly(fig, name: str, key: str | None = None, scale: float = PLOTLY_EXPORT_SCALE, **kwargs) -> None:
    """st.plotly_chart + "PNG" and "SVG" download buttons. `name` is the file name (no extension)
    and, with `key`, must be unique on the page."""
    key = key or f"plt_{name}"
    config = kwargs.pop("config", {}) or {}
    config.setdefault("displaylogo", False)
    config.setdefault("toImageButtonOptions", {"format": "png", "filename": name, "scale": scale})
    st.plotly_chart(fig, config=config, key=key, **kwargs)
    if not _kaleido_ready():
        return
    snap = fig.to_json()   # snapshot of the figure as drawn
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button("🖼 PNG", data=lambda: export_image(snap, "png", scale), file_name=f"{name}.png",
                       mime="image/png", key=f"{key}_png", on_click="ignore")
    c2.download_button("📐 SVG", data=lambda: export_image(snap, "svg"), file_name=f"{name}.svg",
                       mime="image/svg+xml", key=f"{key}_svg", on_click="ignore")


def safe_dpi(fig, target_dpi: int = PUBLICATION_DPI) -> int:
    """Caps raster DPI only when needed to stay within Agg (2^16 px) and PIL limits."""
    w_in, h_in = fig.get_size_inches()
    max_dim_dpi = 60000.0 / max(w_in, h_in, 1e-6)
    max_area_dpi = (350_000_000.0 / max(w_in * h_in, 1e-6)) ** 0.5
    return max(72, int(min(target_dpi, max_dim_dpi, max_area_dpi)))


def fig_to_bytes(fig, fmt: str = "png", dpi: int = PUBLICATION_DPI) -> bytes:
    """Exports a Matplotlib figure to publication-resolution PNG or vector SVG bytes."""
    buf = io.BytesIO()
    save_kwargs = {
        "format": fmt,
        "bbox_inches": "tight",
        "pad_inches": 0.15,
        "facecolor": "white",
    }
    if fmt.lower() != "svg":
        save_kwargs["dpi"] = safe_dpi(fig, dpi)
    fig.savefig(buf, **save_kwargs)
    return buf.getvalue()


def show_matplotlib(fig, name: str, key: str | None = None, dpi: int = PUBLICATION_DPI,
                    close: bool = True, **pyplot_kwargs) -> None:
    """Renders a Matplotlib figure at 300 DPI + publication PNG (600 DPI) & SVG download buttons."""
    if fig.get_dpi() < PREVIEW_DPI:
        fig.set_dpi(PREVIEW_DPI)
    st.pyplot(fig, **pyplot_kwargs)
    png_bytes = fig_to_bytes(fig, "png", dpi=dpi)
    svg_bytes = fig_to_bytes(fig, "svg")
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    k = key or f"mpl_{name}"
    c1, c2, _ = st.columns([1, 1, 4])
    c1.download_button(f"🖼 PNG ({dpi} DPI)", data=png_bytes, file_name=f"{name}.png",
                       mime="image/png", key=f"{k}_png", on_click="ignore")
    c2.download_button("📐 SVG", data=svg_bytes, file_name=f"{name}.svg",
                       mime="image/svg+xml", key=f"{k}_svg", on_click="ignore")
