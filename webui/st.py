"""The `st.*` API of the MitoSuite modules, drawn with PhyloStudio components.

Covers what the modules use (see tests/test_webui.py); an unknown name raises AttributeError.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import html as _html
import io
import json as _json
import math
import re
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any, Callable

from webui import runtime as _rt
from webui.caching import cache_data, cache_resource  # noqa: F401
from webui.runtime import APIException

__path__: list[str] = []            # lets `import streamlit.components.v1` treat the module as a package


# ------------------------------------------------------------------ text ------------------------- #
def _make_md(raw_html: bool):
    from markdown_it import MarkdownIt
    md = MarkdownIt("commonmark", {"html": raw_html}).enable(["table", "strikethrough"])

    def link_open(self, tokens, idx, options, env):
        tokens[idx].attrSet("target", "_blank")
        tokens[idx].attrSet("rel", "noopener noreferrer")
        return self.renderToken(tokens, idx, options, env)
    md.add_render_rule("link_open", link_open)
    return md


_MD = {False: _make_md(False), True: _make_md(True)}
_URL = re.compile(r"(?<![\w\"'(<=\[/`])(https?://[^\s<>()`]+[^\s<>()`.,;:!?])")
_TEX = re.compile(r"\$([^$\s](?:[^$\n]*[^$\s])?)\$")


def _tex_svg(tex: str, size: int = 13) -> str | None:
    """LaTeX (the part Matplotlib's mathtext knows) as an inline SVG."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image
    tex = tex.replace(r"\left", "").replace(r"\right", "")
    buf = io.BytesIO()
    try:
        math_to_image(f"${tex}$", buf, prop=FontProperties(size=size), format="svg")
    except Exception:  # noqa: BLE001 - not valid mathtext: the source text is shown
        return None
    import base64
    b = base64.b64encode(buf.getvalue()).decode()
    return f'<img class="tex" alt="{_html.escape(tex)}" src="data:image/svg+xml;base64,{b}">'


def _markdown(text: Any, raw_html: bool = False, inline: bool = False) -> str:
    import textwrap
    text = textwrap.dedent(str(text)).strip("\n") if not inline else str(text)
    held: list[str] = []

    def tex(m):
        if not re.search(r"[\\_^]", m.group(1)):
            return m.group(0)
        svg = _tex_svg(m.group(1))
        if not svg:
            return m.group(0)
        held.append(svg)
        return f"\x02{len(held) - 1}\x03"
    if "$" in text:
        text = _TEX.sub(tex, text)
    if not raw_html:
        text = _URL.sub(r"<\1>", text)
    md = _MD[raw_html]
    out = md.renderInline(text) if inline else md.render(text)
    return re.sub("\x02(\\d+)\x03", lambda m: held[int(m.group(1))], out)


def _label(text: Any) -> str:
    return _markdown(text, inline=True)


def _plain(text: Any) -> str:
    return re.sub(r"<[^>]+>", "", _html.unescape(_label(text))) if text else ""


# ------------------------------------------------------------------ data ------------------------- #
def _cell(v):
    """(JSON value, is a number)"""
    import numpy as np
    import pandas as pd
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v) if abs(int(v)) < 2 ** 53 else str(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(v) else (None if math.isnan(v) else str(v))
    if isinstance(v, (list, tuple, set)):
        return ", ".join(str(x) for x in v)
    return str(v)


def _frame(data):
    import pandas as pd
    if hasattr(data, "data") and hasattr(data, "_translate"):
        return data.data, data
    if isinstance(data, pd.DataFrame):
        return data, None
    if isinstance(data, (pd.Series, pd.Index)):
        return data.to_frame(), None
    if isinstance(data, dict) and data and not any(hasattr(v, "__len__") and not isinstance(v, str)
                                                   for v in data.values()):
        return pd.DataFrame({"value": data}), None
    return pd.DataFrame(data), None


def _name(c) -> str:
    return " / ".join(str(x) for x in c) if isinstance(c, tuple) else str(c)


def _table_payload(data, hide_index, column_config=None) -> dict:
    import pandas as pd
    df, styler = _frame(data)
    show_index = not hide_index
    cfg = column_config or {}
    cols = []
    if show_index:
        names = [n if n is not None else "" for n in df.index.names]
        cols += [{"name": _name(n), "index": True} for n in names]
    keep = []
    for j, c in enumerate(df.columns):
        cc = cfg.get(c, cfg.get(_name(c), {}))
        if c in cfg and cfg[c] is None:
            continue
        if isinstance(cc, str):
            cc = {"label": cc}
        keep.append(j)
        s = df.iloc[:, j]
        kind = ("bool" if pd.api.types.is_bool_dtype(s) else "num" if pd.api.types.is_numeric_dtype(s) else "text")
        cols.append({"name": _name(c), "kind": kind, **{k: v for k, v in (cc or {}).items() if v is not None}})
    idx = [list(t) if isinstance(t, tuple) else [t] for t in df.index] if show_index else [[]] * len(df)
    series = [df.iloc[:, j].tolist() for j in keep]
    rows = [[_cell(x) for x in idx[i]] + [_cell(s[i]) for s in series] for i in range(len(df))]
    out = {"cols": cols, "rows": rows}
    if styler is not None:
        styler._compute()
        tr = styler._translate(False, False)
        css: dict[str, str] = {}
        for st_ in tr.get("cellstyle", []):
            txt = ";".join(f"{k}:{v}" for k, v in st_["props"] if v)
            for sel in st_["selectors"]:
                css[sel] = txt
        text, style, off = {}, {}, (df.index.nlevels if show_index else 0)
        pos = {j: n + off for n, j in enumerate(keep)}
        for i, row in enumerate(tr["body"]):
            body = [c for c in row if c["type"] == "td"]
            for j, c in enumerate(body):
                if j not in pos:
                    continue
                key = f"{i},{pos[j]}"
                text[key] = str(c["display_value"])
                st_ = css.get(f"row{i}_col{j}")
                if st_:
                    style[key] = st_
        out["text"], out["style"] = text, style
    return out


class UploadedFile(io.BytesIO):
    def __init__(self, rec: "Upload"):
        super().__init__(rec.data)
        self.name, self.type, self.size, self.file_id = rec.name, rec.mime, len(rec.data), rec.id


class Upload:
    def __init__(self, fid: str, name: str, mime: str, data: bytes):
        self.id, self.name, self.mime, self.data, self.created = fid, name, mime, data, time.time()


# ------------------------------------------------------------------ column config ----------------- #
class _ColumnConfig:
    @staticmethod
    def _make(type_):
        def f(label=None, *, width=None, help=None, disabled=None, default=None, options=None, format=None,
              display_text=None, required=None, pinned=None, **_):
            d = {"label": label, "width": width, "help": help, "disabled": disabled, "format": format,
                 "display_text": display_text, "type": type_}
            if options is not None:
                d["options"] = [str(o) for o in options]
            return d
        return staticmethod(f)


for _t in ("Column", "TextColumn", "NumberColumn", "CheckboxColumn", "SelectboxColumn", "LinkColumn"):
    setattr(_ColumnConfig, _t, _ColumnConfig._make(_t.replace("Column", "").lower() or None))
column_config = _ColumnConfig()


# ------------------------------------------------------------------ elements ---------------------- #
def _index_of(options: list, v) -> int | None:
    for i, o in enumerate(options):
        if o is v:
            return i
    for i, o in enumerate(options):
        try:
            if type(o) is type(v) and bool(o == v):
                return i
        except Exception:  # noqa: BLE001 - objects without a usable ==
            continue
    for i, o in enumerate(options):
        try:
            if bool(o == v):
                return i
        except Exception:  # noqa: BLE001
            continue
    return None


class Element:
    """A place on the page. A "box" appends children; a "slot" (st.empty, a drawn element) is replaced."""

    def __init__(self, run, path: str, kind: str):
        self._run, self._path, self._kind, self._n = run, path, kind, 0

    # ------------------------------------------------ tree
    def _here(self) -> "Element":
        return self

    def _add(self, type_: str, props: dict | None = None, box: bool = False) -> "Element":
        if self._run is None:
            return self
        if self._kind == "box":
            path = f"{self._path}/{self._n}"
            self._n += 1
        else:
            path = self._path
        self._run.emit(path, type_, props or {})
        return Element(self._run, path, "box" if box else "slot")

    def __enter__(self):
        if self._run is not None:
            self._run.stack.append(self)
        return self

    def __exit__(self, *exc):
        if self._run is not None:
            self._run.stack.pop()
        return False

    # ------------------------------------------------ text
    def markdown(self, body, unsafe_allow_html=False, *, help=None, **_):
        return self._add("md", {"html": _markdown(body, unsafe_allow_html), "raw": bool(unsafe_allow_html),
                                "help": _plain(help)})

    def html(self, body, **_):
        return self._add("md", {"html": str(body), "raw": True})

    def caption(self, body, unsafe_allow_html=False, *, help=None, **_):
        return self._add("caption", {"html": _markdown(body, unsafe_allow_html), "raw": bool(unsafe_allow_html),
                                     "help": _plain(help)})

    def _heading(self, level, body, help=None):
        return self._add("heading", {"level": level, "html": _label(body), "help": _plain(help)})

    def title(self, body, *_, help=None, **__):
        return self._heading(1, body, help)

    def header(self, body, *_, help=None, divider=False, **__):
        return self._heading(2, body, help)

    def subheader(self, body, *_, help=None, divider=False, **__):
        return self._heading(3, body, help)

    def text(self, body, **_):
        return self._add("text", {"text": str(body)})

    def code(self, body, language="python", **_):
        return self._add("code", {"text": str(body)})

    def latex(self, body, **_):
        svg = _tex_svg(str(body), 15)
        return self._add("md", {"html": f"<p>{svg or _html.escape(str(body))}</p>", "raw": False})

    def divider(self, **_):
        return self._add("divider")

    def json(self, body, *, expanded=True, **_):
        if isinstance(body, str):
            try:
                body = _json.loads(body)
            except ValueError:
                pass
        return self._add("code", {"text": _json.dumps(body, indent=2, ensure_ascii=False, default=str)})

    def _alert(self, level, body, icon=None):
        return self._add("alert", {"level": level, "html": _markdown(f"{icon} {body}" if icon else body)})

    def info(self, body, *, icon=None, **_):
        return self._alert("info", body, icon)

    def success(self, body, *, icon=None, **_):
        return self._alert("success", body, icon)

    def warning(self, body, *, icon=None, **_):
        return self._alert("warning", body, icon)

    def error(self, body, *, icon=None, **_):
        return self._alert("error", body, icon)

    def exception(self, exc, **_):
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        return self._add("exception", {"title": f"{type(exc).__name__}: {exc}", "trace": tb})

    def write(self, *args, unsafe_allow_html=False, **_):
        import pandas as pd
        texts: list[str] = []

        def flush():
            if texts:
                self.markdown(" ".join(texts), unsafe_allow_html)
                texts.clear()
        for a in args:
            mod = type(a).__module__
            if isinstance(a, str):
                texts.append(a)
            elif isinstance(a, (pd.DataFrame, pd.Series)) or hasattr(a, "_translate"):
                flush()
                self.dataframe(a)
            elif isinstance(a, BaseException):
                flush()
                self.exception(a)
            elif isinstance(a, (dict, list, tuple)):
                flush()
                self.json(a)
            elif mod.startswith("plotly"):
                flush()
                self.plotly_chart(a)
            elif mod.startswith("matplotlib.figure"):
                flush()
                self.pyplot(a)
            elif mod.startswith("altair"):
                flush()
                self.altair_chart(a)
            else:
                texts.append(f"`{a}`" if not isinstance(a, (int, float)) else str(a))
        flush()

    def metric(self, label, value, delta=None, *_, help=None, **__):
        return self._add("metric", {"label": _label(label), "value": "—" if value is None else str(value),
                                    "delta": "" if delta is None else str(delta), "help": _plain(help)})

    # ------------------------------------------------ data and figures
    def dataframe(self, data=None, *, width=None, height=None, hide_index=None, column_config=None,
                  use_container_width=None, key=None, **_):
        p = _table_payload(data, hide_index, column_config)
        props = {"height": height if isinstance(height, int) else None, "n": len(p["rows"])}
        if len(p["rows"]) > 200 and self._run is not None:
            props["src"] = self._run.add_media(
                _json.dumps(p, ensure_ascii=False).encode("utf-8", "replace"), "application/json")
        else:
            props["data"] = p
        return self._add("dataframe", props)

    def table(self, data=None, **_):
        return self._add("table", {"data": _table_payload(data, False)})

    def image(self, image, caption=None, width=None, use_container_width=None, **_):
        imgs = image if isinstance(image, (list, tuple)) else [image]
        caps = caption if isinstance(caption, (list, tuple)) else [caption] * len(imgs)
        items = [{"src": self._image_src(i), "caption": _label(c) if c else ""} for i, c in zip(imgs, caps)]
        return self._add("image", {"items": items, "width": width if isinstance(width, int) else None,
                                   "fill": bool(use_container_width) or width == "stretch"})

    def _image_src(self, img) -> str:
        if isinstance(img, Path):
            img = str(img)
        if isinstance(img, str):
            if re.match(r"(https?:|data:)", img):
                return img
            if re.match(r"\s*(<\?xml|<!DOCTYPE svg|<svg|<!--)", img):
                img = img.encode()
            else:
                img = Path(img).read_bytes()
        elif hasattr(img, "getvalue"):
            img = img.getvalue()
        elif hasattr(img, "save") or type(img).__module__ == "numpy":
            from PIL import Image
            im = img if hasattr(img, "save") else Image.fromarray(img)
            buf = io.BytesIO()
            im.save(buf, "PNG")
            img = buf.getvalue()
        data = bytes(img)
        mime = ("image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg" if data[:3] == b"\xff\xd8\xff"
                else "image/gif" if data[:4] == b"GIF8" else "image/webp" if data[8:12] == b"WEBP"
                else "image/svg+xml")
        return self._run.add_media(data, mime) if self._run is not None else ""

    def pyplot(self, fig=None, clear_figure=None, use_container_width=True, **kw):
        import matplotlib.pyplot as plt
        own = fig is None
        fig = plt.gcf() if own else fig
        buf = io.BytesIO()
        kw = {"dpi": 200, "bbox_inches": "tight", "format": "png",
              **{k: v for k, v in kw.items() if k in ("dpi", "bbox_inches", "pad_inches", "facecolor")}}
        fig.savefig(buf, **kw)
        if clear_figure or (own and clear_figure is None):
            fig.clf()
        return self.image(buf.getvalue(), use_container_width=use_container_width)

    def plotly_chart(self, figure_or_data, use_container_width=True, *, config=None, key=None, theme=None, **_):
        import plotly.graph_objects as go
        import plotly.io as pio
        fig = figure_or_data if isinstance(figure_or_data, go.Figure) else go.Figure(figure_or_data)
        src = self._run.add_media(pio.to_json(fig).encode(), "application/json") if self._run is not None else ""
        return self._add("plotly", {"src": src, "config": config or {}, "fill": bool(use_container_width),
                                    "height": fig.layout.height or 450})

    def altair_chart(self, chart, use_container_width=None, **_):
        if use_container_width:
            chart = chart.properties(width="container")
        doc = chart.to_html(inline=True, embed_options={"actions": {"export": True, "source": False,
                                                                    "compiled": False, "editor": False}})
        doc = doc.replace("<head>", "<head><style>body{margin:0;background:#fff}#vis,.vega-embed{width:100%}</style>", 1)
        h = chart.to_dict().get("height")
        return self.iframe_html(doc, height=(h if isinstance(h, (int, float)) else 320) + 90)

    def bar_chart(self, data=None, *, x=None, y=None, color=None, **_):
        import plotly.express as px
        df, _s = _frame(data)
        fig = px.bar(df, x=x, y=y, color=color) if x or y else px.bar(df)
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), showlegend=df.shape[1] > 1)
        return self.plotly_chart(fig)

    def iframe_html(self, doc: str, height: int = 150, scrolling: bool = False, width=None):
        src = self._run.add_media(str(doc).encode("utf-8", "replace"), "text/html") if self._run is not None else ""
        return self._add("iframe", {"src": src, "height": int(height or 150), "scroll": bool(scrolling)})

    # ------------------------------------------------ layout
    def container(self, *, border=False, height=None, key=None, **_):
        return self._add("box", {"border": bool(border), "height": height if isinstance(height, int) else None}, True)

    def columns(self, spec, *, gap="small", vertical_alignment="top", border=False, **_):
        w = [1] * spec if isinstance(spec, int) else [float(x) for x in spec]
        row = self._add("columns", {"weights": w, "align": vertical_alignment}, True)
        return [row._add("column", {"w": x, "border": bool(border)}, True) for x in w]

    def tabs(self, tabs, *, default=None, **_):
        names = [str(t) for t in tabs]
        box = self._add("tabs", {"labels": [_label(t) for t in names],
                                 "default": names.index(default) if default in names else 0}, True)
        return [box._add("tab", {}, True) for _t in names]

    def expander(self, label, expanded=False, *, icon=None, **_):
        return self._add("expander", {"label": _label(f"{icon} {label}" if icon else label),
                                      "open": bool(expanded)}, True)

    def popover(self, label, **_):
        return self.expander(label)

    def empty(self):
        """st.empty() makes a replaceable slot; on an element already drawn, it clears it."""
        return self._add("empty")

    def form(self, key, clear_on_submit=False, *, border=True, **_):
        return _Form(self._add("form", {"border": bool(border)}, True), key)

    def status(self, label, *, expanded=False, state="running", **_):
        return _Status(self, label, expanded, state)

    def progress(self, value, text=None, **_):
        v = value / 100 if isinstance(value, int) and not isinstance(value, bool) else float(value)
        return self._add("progress", {"value": min(1.0, max(0.0, v)), "text": _label(text) if text else ""})

    # ------------------------------------------------ widgets
    def _widget(self, type_, label, key, default, decode, props, *, check=None, encode=None, on_change=None,
                args=None, kwargs=None, identity=(), help=None, disabled=False, label_visibility="visible",
                files=""):
        """Registers the widget, works out its value and draws it."""
        run = self._run
        if run is None or run.detached:
            return default
        s = run.session
        if key is not None:
            key = str(key)
            ident = repr((type_, "key", key, identity))
        else:
            ident = repr((type_, label, identity, {k: v for k, v in props.items()}, help))
        base = wid = type_[:3] + hashlib.blake2b(ident.encode("utf-8", "replace"), digest_size=9).hexdigest()
        if key is not None:
            for w in run.widgets:
                if s.meta[w]["key"] == key:
                    raise APIException(f"There are multiple elements with the same `key='{key}'`.")
        else:
            n = 1
            while wid in run.widgets:
                n += 1
                wid = f"{base}_{n}"
        if key is not None:
            if key in s.state._user:
                s.values[wid] = s.state._user.pop(key)
            s.key2wid[key] = wid
        v = s.values.get(wid, default)
        if check:
            v = check(v)
        s.values[wid] = v
        run.widgets.add(wid)
        cb = (lambda: on_change(*(args or ()), **(kwargs or {}))) if on_change else None
        s.meta[wid] = {"key": key, "decode": decode, "callback": cb, "scope": run.scope[-1], "files": files}
        self._add(type_, {**props, "wid": wid, "label": _label(label), "help": _plain(help),
                          "disabled": bool(disabled), "labels": label_visibility, "form": run.form,
                          "value": encode(v) if encode else v})
        return v

    def _click(self, type_, label, key, props, help, disabled, on_click, args, kwargs):
        run = self._run
        if run is None or run.detached:
            return False
        s = run.session
        ident = repr((type_, key)) if key is not None else repr((type_, label, help, props))
        base = wid = "btn" + hashlib.blake2b(ident.encode("utf-8", "replace"), digest_size=9).hexdigest()
        n = 1
        while wid in run.widgets:
            if key is not None:
                raise APIException(f"There are multiple elements with the same `key='{key}'`.")
            n += 1
            wid = f"{base}_{n}"
        run.widgets.add(wid)
        s.buttons.add(wid)
        if key is not None:
            s.key2wid[str(key)] = wid
        cb = (lambda: on_click(*(args or ()), **(kwargs or {}))) if callable(on_click) else None
        s.meta[wid] = {"key": str(key) if key is not None else None, "decode": lambda r: r, "callback": cb,
                       "scope": run.scope[-1]}
        self._add(type_, {**props, "wid": wid, "label": _label(label), "help": _plain(help),
                          "disabled": bool(disabled), "form": run.form})
        return wid if type_ == "download" else wid in run.triggers

    def button(self, label, key=None, help=None, on_click=None, args=None, kwargs=None, *, type="secondary",
               icon=None, disabled=False, use_container_width=False, width=None, **_):
        return self._click("button", f"{icon} {label}" if icon else label, key,
                           {"kind": type, "fill": bool(use_container_width) or width == "stretch"},
                           help, disabled, on_click, args, kwargs)

    def form_submit_button(self, label="Submit", help=None, on_click=None, args=None, kwargs=None, *, key=None,
                           type="secondary", disabled=False, use_container_width=False, **_):
        return self._click("button", label, key, {"kind": type, "fill": bool(use_container_width), "submit": True},
                           help, disabled, on_click, args, kwargs)

    def download_button(self, label, data, file_name=None, mime=None, key=None, help=None, on_click="rerun",
                        args=None, kwargs=None, *, type="secondary", disabled=False, use_container_width=False,
                        width=None, **_):
        run = self._run
        if run is None or run.detached:
            return False
        if mime is None:
            mime = "text/plain" if isinstance(data, str) else "application/octet-stream"
        if hasattr(data, "getvalue"):
            data = data.getvalue()
        elif hasattr(data, "read"):
            data = data.read()
        name = file_name or "download"
        props = {"kind": type, "fill": bool(use_container_width) or width == "stretch", "file": name,
                 "rerun": on_click != "ignore", "lazy": callable(data)}
        wid = self._click("download", label, key, props, help, disabled,
                          on_click if callable(on_click) else None, args, kwargs)
        run.session.downloads[wid] = (data, name, mime)
        return wid in run.triggers

    def link_button(self, label, url, *, help=None, type="secondary", disabled=False, use_container_width=False, **_):
        return self._add("link", {"label": _label(label), "url": str(url), "kind": type, "help": _plain(help),
                                  "disabled": bool(disabled), "fill": bool(use_container_width)})

    def _choice(self, type_, label, options, index, format_func, key, props, identity=(), **kw):
        options = list(options)
        fmt = [str((format_func or str)(o)) for o in options]
        default = options[index] if options and index is not None else None

        def check(v):
            if v is None:
                return default if index is not None else None
            i = _index_of(options, v)
            return options[i] if i is not None else default

        def encode(v):
            return None if v is None else _index_of(options, v)

        def decode(raw):
            return None if raw is None else options[int(raw)]
        shown = [_label(x) for x in fmt] if type_ in ("radio", "segmented") else fmt
        return self._widget(type_, label, key, default, decode, {"options": shown, **props}, check=check,
                            encode=encode, identity=identity if key is not None else (*identity, index), **kw)

    def selectbox(self, label, options, index=0, format_func=str, key=None, help=None, on_change=None, args=None,
                  kwargs=None, *, placeholder=None, disabled=False, label_visibility="visible", **_):
        return self._choice("select", label, options, index, format_func, key, {"placeholder": placeholder or ""},
                            help=help, on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def radio(self, label, options, index=0, format_func=str, key=None, help=None, on_change=None, args=None,
              kwargs=None, *, disabled=False, horizontal=False, label_visibility="visible", **_):
        return self._choice("radio", label, options, index, format_func, key, {"horizontal": bool(horizontal)},
                            help=help, on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def segmented_control(self, label, options, *, selection_mode="single", default=None, format_func=str, key=None,
                          help=None, on_change=None, args=None, kwargs=None, disabled=False,
                          label_visibility="visible", **_):
        options = list(options)
        i = _index_of(options, default) if default is not None else None
        return self._choice("segmented", label, options, i, format_func, key, {}, help=help, on_change=on_change,
                            args=args, kwargs=kwargs, disabled=disabled, label_visibility=label_visibility)

    def select_slider(self, label, options=(), value=None, format_func=str, key=None, help=None, on_change=None,
                      args=None, kwargs=None, *, disabled=False, label_visibility="visible", **_):
        options = list(options)
        i = _index_of(options, value) if value is not None else 0
        return self._choice("selslider", label, options, i or 0, format_func, key, {}, help=help,
                            on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def multiselect(self, label, options, default=None, format_func=str, key=None, help=None, on_change=None,
                    args=None, kwargs=None, *, max_selections=None, placeholder=None, disabled=False,
                    label_visibility="visible", **_):
        options = list(options)
        if default is None:
            default = []
        elif isinstance(default, str) or not hasattr(default, "__iter__"):
            default = [default]
        default = list(default)
        for d in default:
            if _index_of(options, d) is None:
                raise APIException(f"The default value '{d}' is not part of the options of '{label}'.")

        def check(v):
            idx = [_index_of(options, x) for x in (v or [])]
            return [options[i] for i in dict.fromkeys(i for i in idx if i is not None)]
        return self._widget("multi", label, key, default, lambda raw: [options[int(i)] for i in raw],
                            {"options": [str((format_func or str)(o)) for o in options], "max": max_selections,
                             "placeholder": placeholder or ""},
                            check=check, encode=lambda v: [_index_of(options, x) for x in v],
                            identity=() if key is not None else (repr(default),), help=help, on_change=on_change,
                            args=args, kwargs=kwargs, disabled=disabled, label_visibility=label_visibility)

    def checkbox(self, label, value=False, key=None, help=None, on_change=None, args=None, kwargs=None, *,
                 disabled=False, label_visibility="visible", **_):
        return self._widget("check", label, key, bool(value), bool, {}, check=bool,
                            identity=() if key is not None else (bool(value),), help=help, on_change=on_change,
                            args=args, kwargs=kwargs, disabled=disabled, label_visibility=label_visibility)

    def toggle(self, label, value=False, key=None, **kw):
        return self.checkbox(label, value, key, **kw)

    def text_input(self, label, value="", max_chars=None, key=None, type="default", help=None, autocomplete=None,
                   on_change=None, args=None, kwargs=None, *, placeholder=None, disabled=False,
                   label_visibility="visible", **_):
        d = None if value is None else str(value)
        return self._widget("text_in", label, key, d, lambda r: str(r)[:max_chars] if max_chars else str(r),
                            {"password": type == "password", "placeholder": str(placeholder or ""), "max": max_chars},
                            check=lambda v: None if v is None else str(v),
                            identity=() if key is not None else (d,), help=help, on_change=on_change, args=args,
                            kwargs=kwargs, disabled=disabled, label_visibility=label_visibility)

    def text_area(self, label, value="", height=None, max_chars=None, key=None, help=None, on_change=None, args=None,
                  kwargs=None, *, placeholder=None, disabled=False, label_visibility="visible", **_):
        d = None if value is None else str(value)
        return self._widget("area", label, key, d, str,
                            {"height": height if isinstance(height, int) else 110,
                             "placeholder": str(placeholder or ""), "max": max_chars},
                            check=lambda v: None if v is None else str(v),
                            identity=() if key is not None else (d,), help=help, on_change=on_change, args=args,
                            kwargs=kwargs, disabled=disabled, label_visibility=label_visibility)

    def color_picker(self, label, value=None, key=None, help=None, on_change=None, args=None, kwargs=None, *,
                     disabled=False, label_visibility="visible", **_):
        d = value or "#000000"

        def decode(r):
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", str(r)):
                raise ValueError(r)
            return str(r)
        return self._widget("color", label, key, d, decode, {}, identity=() if key is not None else (d,), help=help,
                            on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def number_input(self, label, min_value=None, max_value=None, value="min", step=None, format=None, key=None,
                     help=None, on_change=None, args=None, kwargs=None, *, placeholder=None, disabled=False,
                     label_visibility="visible", **_):
        if value == "min":
            value = min_value if min_value is not None else (0.0 if any(isinstance(x, float) for x in
                                                                        (max_value, step)) else 0)
        nums = [x for x in (value, min_value, max_value, step) if x is not None]
        as_int = bool(nums) and all(float(x).is_integer() and not isinstance(x, float) for x in nums)
        conv = int if as_int else float
        step = conv(step) if step is not None else (1 if as_int else 0.01)
        fmt = format or ("%d" if as_int else "%0.2f")

        def check(v):
            if v is None:
                return None
            v = conv(v)
            if min_value is not None and v < min_value:
                v = conv(min_value)
            if max_value is not None and v > max_value:
                v = conv(max_value)
            return v

        def decode(r):
            if r is None or r == "":
                return value if value is None else conv(value)
            f = float(r)
            if not math.isfinite(f):
                raise ValueError(r)
            return check(int(f) if as_int else f)
        return self._widget("number", label, key, None if value is None else conv(value), decode,
                            {"min": min_value, "max": max_value, "step": step, "int": as_int,
                             "placeholder": str(placeholder or "")},
                            check=check, encode=lambda v: "" if v is None else fmt % v,
                            identity=(min_value, max_value, step) if key is not None else (value,), help=help,
                            on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def slider(self, label, min_value=None, max_value=None, value=None, step=None, format=None, key=None, help=None,
               on_change=None, args=None, kwargs=None, *, disabled=False, label_visibility="visible", **_):
        pair = isinstance(value, (list, tuple))
        nums = [x for x in (*(value if pair else [value]), min_value, max_value, step) if x is not None]
        as_int = all(not isinstance(x, float) for x in nums)
        conv = int if as_int else float
        lo = conv(min_value) if min_value is not None else conv(0)
        hi = conv(max_value) if max_value is not None else conv(100 if as_int else 1)
        step = conv(step) if step is not None else (1 if as_int else 0.01)
        if value is None:
            value = lo
        if lo >= hi:
            raise APIException(f"Slider '{label}': `min_value` ({lo}) must be less than `max_value` ({hi}).")

        def one(v):
            return min(hi, max(lo, conv(v)))

        def check(v):
            if pair:
                a, b = (one(x) for x in (v if isinstance(v, (list, tuple)) else value))
                return (min(a, b), max(a, b))
            return one(v)

        def decode(r):
            r = [float(x) for x in r] if pair else float(r)
            if not all(math.isfinite(x) for x in (r if pair else [r])):
                raise ValueError(r)
            return check([round(x) for x in r] if pair and as_int else round(r) if as_int else r)
        return self._widget("slider", label, key, check(value), decode,
                            {"min": lo, "max": hi, "step": step, "pair": pair, "int": as_int}, check=check,
                            identity=(lo, hi, step) if key is not None else (repr(value),), help=help,
                            on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                            label_visibility=label_visibility)

    def file_uploader(self, label, type=None, accept_multiple_files=False, key=None, help=None, on_change=None,
                      args=None, kwargs=None, *, disabled=False, label_visibility="visible", **_):
        run = self._run
        if run is None or run.detached:
            return [] if accept_multiple_files else None
        s = run.session
        types = [type] if isinstance(type, str) else list(type or [])
        exts = sorted({"." + t.lower().lstrip(".") for t in types})

        def decode(raw):
            ids = [str(i) for i in (raw or [])]
            if any(i not in s.uploads or (exts and not s.uploads[i].name.lower().endswith(tuple(exts))) for i in ids):
                raise ValueError("unknown file")
            return ids if accept_multiple_files else ids[-1:]
        ids = self._widget("upload", label, key, [], decode, {"types": exts, "multiple": bool(accept_multiple_files)},
                           check=lambda v: [i for i in (v if isinstance(v, list) else [])
                                            if isinstance(i, str) and i in s.uploads],
                           encode=lambda v: [{"id": i, "name": s.uploads[i].name, "size": len(s.uploads[i].data)}
                                             for i in v],
                           identity=(tuple(exts), bool(accept_multiple_files)) if key is not None else (),
                           help=help, on_change=on_change, args=args, kwargs=kwargs, disabled=disabled,
                           label_visibility=label_visibility, files="many" if accept_multiple_files else "one")
        return _files(s, ids, bool(accept_multiple_files))

    def data_editor(self, data, *, width=None, height=None, use_container_width=None, hide_index=None,
                    column_config=None, num_rows="fixed", disabled=False, key=None, on_change=None, args=None,
                    kwargs=None, **_):
        df, _s = _frame(data)
        payload = _table_payload(df, hide_index, column_config)
        off = len(payload["cols"]) - len(df.columns)
        locked = set(disabled) if isinstance(disabled, (list, tuple, set)) else set()
        for j, c in enumerate(df.columns):
            payload["cols"][j + off]["edit"] = not (disabled is True or c in locked
                                                    or payload["cols"][j + off].get("disabled"))
        sig = hashlib.blake2b(_json.dumps(payload, default=str, sort_keys=True).encode("utf-8", "replace"),
                              digest_size=10).hexdigest()

        def decode(raw):
            out = {}
            for r, cells in dict(raw).items():
                i = int(r)
                if not 0 <= i < len(df):
                    raise IndexError(r)
                for c, v in cells.items():
                    j = int(c) - off
                    col = payload["cols"][j + off]
                    if j < 0 or not col.get("edit"):
                        raise ValueError(c)
                    if col.get("kind") == "bool":
                        v = bool(v)
                    elif col.get("kind") == "num":
                        v = None if v in (None, "") else float(v)
                    elif col.get("options") is not None and v not in (None, "", *col["options"]):
                        raise ValueError(v)
                    else:
                        v = None if v is None else str(v)
                    out.setdefault(i, {})[j] = v
            return out
        edits = self._widget("editor", "", key, {}, decode,
                             {"data": payload, "height": height if isinstance(height, int) else None},
                             check=lambda v: v if isinstance(v, dict) else {},
                             encode=lambda v: {str(i): {str(j + off): x for j, x in c.items()} for i, c in v.items()},
                             identity=(sig,), on_change=on_change, args=args, kwargs=kwargs)
        out = df.copy()
        for i, cells in edits.items():
            for j, v in cells.items():
                if v is not None and out.dtypes.iloc[j].kind in "iu" and float(v).is_integer():
                    v = int(v)
                elif v is not None and out.dtypes.iloc[j].kind in "iu":
                    out.isetitem(j, out.iloc[:, j].astype(float))
                out.iat[i, j] = v
        return out


def _files(session, ids, many: bool):
    out = [UploadedFile(session.uploads[i]) for i in ids if i in session.uploads]
    return out if many else (out[0] if out else None)


class _Form:
    def __init__(self, box: Element, key: str):
        self._box, self._key = box, str(key)

    def __enter__(self):
        self._box.__enter__()
        if self._box._run is not None:
            self._box._run.form = self._key
        return self

    def __exit__(self, *exc):
        if self._box._run is not None:
            self._box._run.form = None
        return self._box.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._box, name)


class _Status:
    def __init__(self, parent: Element, label, expanded, state):
        self._p = {"label": _label(label), "open": bool(expanded), "state": state}
        self._box = parent._add("status", self._p, True)

    def update(self, *, label=None, expanded=None, state=None):
        if label is not None:
            self._p["label"] = _label(label)
        if expanded is not None:
            self._p["open"] = bool(expanded)
        if state is not None:
            self._p["state"] = state
        run = self._box._run
        if run is not None and not run.detached:       # same element: its children stay
            run.send(["e", self._box._path, "status", dict(self._p)])

    def __enter__(self):
        self._box.__enter__()
        return self

    def __exit__(self, et, *exc):
        self._box.__exit__(et, *exc)
        if self._p["state"] == "running" and not (et and issubclass(et, _rt.ScriptControl)):
            self.update(state="error" if et else "complete")
        return False

    def __getattr__(self, name):
        return getattr(self._box, name)


class spinner:
    """with st.spinner("text"): ..."""

    def __init__(self, text="In progress…", **_):
        self._text = text

    def __enter__(self):
        self._el = _top()._add("spinner", {"text": _label(self._text)})
        return self

    def __exit__(self, et, *exc):
        if not (et and issubclass(et, _rt.ScriptControl)):
            self._el._add("empty")
        return False


# ------------------------------------------------------------------ module level -------------------- #
def _top() -> Element:
    run = _rt.current()
    return run.stack[-1] if run else Element(None, "", "slot")


class _Sidebar:
    """st.sidebar: the Options panel (or the Workspace panel while the shell draws it)."""

    def _root(self) -> Element:
        run = _rt.current()
        return run.roots[getattr(run, "sidebar_root", "side")] if run else Element(None, "", "slot")

    def __enter__(self):
        self._root().__enter__()
        return self

    def __exit__(self, *exc):
        return self._root().__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._root(), name)


class _State:
    """st.session_state of the session whose script is running."""

    def _d(self):
        run = _rt.current()
        return run.session.state if run else _orphan

    def __getattr__(self, k):
        d = self._d()
        if hasattr(type(d), k) and not k.startswith("_"):
            return getattr(d, k)
        try:
            return self[k]
        except KeyError:
            raise AttributeError(f"st.session_state has no attribute '{k}'.") from None

    def __setattr__(self, k, v):
        self._d()[k] = v

    def __delattr__(self, k):
        del self._d()[k]

    def __getitem__(self, k):
        v, run = self._d()[k], _rt.current()
        if run:                                        # an uploader's entry holds ids: give the files
            m = run.session.meta.get(run.session.key2wid.get(str(k)))
            if m and m.get("files"):
                return _files(run.session, v, m["files"] == "many")
        return v

    def __setitem__(self, k, v):
        self._d()[k] = v

    def __delitem__(self, k):
        del self._d()[k]

    def __contains__(self, k):
        return k in self._d()

    def __iter__(self):
        return iter(self._d())

    def __len__(self):
        return len(self._d())

    def get(self, k, default=None):
        return self[k] if k in self._d() else default


class _Query:
    def _d(self):
        run = _rt.current()
        return run.session.query if run else {}

    def __getattr__(self, k):
        return getattr(self._d(), k)

    def __getitem__(self, k):
        return self._d()[k]

    def __setitem__(self, k, v):
        self._d()[k] = v

    def __delitem__(self, k):
        del self._d()[k]

    def __contains__(self, k):
        return k in self._d()

    def __iter__(self):
        return iter(self._d())


_orphan: dict[str, Any] = {}
sidebar = _Sidebar()
session_state = _State()
query_params = _Query()


def rerun(*, scope: str = "app"):
    run = _rt.current()
    if run and not run.detached:
        raise _rt.RerunRequest(scope)


def stop():
    raise _rt.StopRun()


def set_page_config(*_, **__):
    """The shell owns the page title and layout."""


def toast(body, *, icon=None, **_):
    run = _rt.current()
    if run:
        run.send(["toast", _plain(f"{icon} {body}" if icon else body)])


def fragment(func: Callable | None = None, *, run_every=None):
    """Part of the page that runs again on its own: after its widgets change or every `run_every` seconds."""
    every = run_every.total_seconds() if isinstance(run_every, _dt.timedelta) else run_every

    def deco(fn):
        def wrapped(*a, **kw):
            run = _rt.current()
            if run is None or run.detached:
                return fn(*a, **kw)
            box = run.stack[-1]._add("fragment", {"every": every}, True)
            run.session.fragments[box._path] = (fn, a, kw)
            run.scope.append(box._path)
            try:
                with box:
                    return fn(*a, **kw)
            finally:
                run.scope.pop()
        wrapped.__name__ = getattr(fn, "__name__", "fragment")
        return wrapped
    return deco(func) if callable(func) else deco


def st_autorefresh(interval=1000, limit=None, debounce=True, key=None):
    """Runs the page again every `interval` ms while it is drawn; returns how many times it did."""
    run = _rt.current()
    if run is None or run.detached:
        return 0
    name = f"autorefresh:{key}"
    n = run.session.counters.get(name, -1) + 1
    run.session.counters[name] = n
    if limit is None or n < limit:
        run.stack[-1]._add("autorefresh", {"every": interval / 1000})
    return n


runtime = types.SimpleNamespace(exists=lambda: _rt.current() is not None)
components = types.ModuleType("streamlit.components")
components.v1 = types.ModuleType("streamlit.components.v1")
components.__path__ = []


def _components_html(html, width=None, height=None, scrolling=False, **_):
    return _top().iframe_html(html, height or 150, scrolling)


components.v1.html = _components_html

_DRAW = {n for n in vars(Element) if not n.startswith("_")}


def __getattr__(name: str):
    if name in _DRAW:
        def call(*a, **kw):
            return getattr(_top(), name)(*a, **kw)
        call.__name__ = name
        return call
    raise AttributeError(f"module 'streamlit' (MitoSuite webui) has no attribute '{name}'")


def _plotly_defaults():
    """Figures without a template of their own get the PhyloStudio look (white, Okabe-Ito colours)."""
    import plotly.graph_objects as go
    import plotly.io as pio
    pio.templates["mitosuite"] = go.layout.Template(layout=dict(
        font=dict(family="Arial, Helvetica, sans-serif", color="#0f172a"),
        colorway=["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#7A68A6", "#F0E442",
                  "#64748b", "#882255"]))
    pio.templates.default = "plotly_white+mitosuite"


_plotly_defaults()
assert sys.version_info >= (3, 10)
