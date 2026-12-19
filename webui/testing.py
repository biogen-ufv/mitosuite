"""AppTest for tests (the part of `streamlit.testing.v1` the suite uses): runs a script without a browser."""
from __future__ import annotations

from webui import runtime

_KINDS = {"button": "button", "checkbox": "check", "radio": "radio", "selectbox": "select", "text_input": "text_in",
          "number_input": "number", "color_picker": "color", "multiselect": "multi", "slider": "slider",
          "caption": "caption", "markdown": "md", "metric": "metric", "exception": "exception", "tabs": "tab"}
_ALERTS = ("error", "warning", "info", "success")


class _Node:
    def __init__(self, app: "AppTest", props: dict):
        self._app, self._p = app, props

    def __repr__(self):
        return f"<{self._p.get('title') or self.label or self.value!r}>"

    @property
    def label(self) -> str:
        return self._p.get("label", "")

    @property
    def options(self) -> list[str]:
        return self._p["options"]

    @property
    def value(self):
        return self._p["html"] if "html" in self._p else self._p.get("value")

    def set_value(self, v) -> "AppTest":
        if "options" in self._p:
            v = [self.options.index(x) for x in v] if isinstance(v, list) else self.options.index(v)
        self._app._event.setdefault("values", {})[self._p["wid"]] = v
        return self._app

    def check(self) -> "AppTest":
        return self.set_value(True)

    def click(self) -> "AppTest":
        self._app._event["trigger"] = self._p["wid"]
        return self._app


class _Nodes(list):
    def __call__(self, key: str) -> _Node:
        wid = self[0]._app._s.key2wid[key] if self else None
        return next(n for n in self if n._p.get("wid") == wid)


class AppTest:
    def __init__(self, script):
        self._script, self._s, self._el, self._event = script, runtime.Session(), {}, {}

    @classmethod
    def from_string(cls, source: str, default_timeout: float = 30) -> "AppTest":
        code = compile(source, "<AppTest>", "exec")
        return cls(lambda: exec(code, {"__name__": "__main__"}))

    def run(self, timeout: float | None = None) -> "AppTest":
        ops: list = []
        event, self._event = self._event, {}
        with self._s.lock:
            runtime.execute(self._s, event, ops.append, self._script)
        for op in ops:
            if op[0] == "e":
                self._el[op[1]] = (op[2], op[3])
            elif op[0] == "d":
                for d in op[1]:
                    self._el = {p: v for p, v in self._el.items() if p != d and not p.startswith(d + "/")}
        return self

    @property
    def session_state(self):
        return self._s.state

    def __getattr__(self, name: str) -> _Nodes:
        if name in _ALERTS:
            return _Nodes(_Node(self, p) for k, p in self._el.values() if k == "alert" and p["level"] == name)
        if name in _KINDS:
            return _Nodes(_Node(self, p) for k, p in self._el.values() if k == _KINDS[name])
        raise AttributeError(name)
