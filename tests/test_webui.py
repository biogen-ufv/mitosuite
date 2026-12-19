"""Web interface (webui/): widget state, reruns, fragments, forms, cache, downloads and what the modules use.
Run with PYTHONPATH=webui/compat:. (the production image sets it)."""
import ast
import importlib
import json
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("markdown_it")

ROOT = Path(__file__).resolve().parents[1]
from webui import runtime, st as wst  # noqa: E402


class Page:
    """A browser without a screen: keeps the element tree the operations describe."""

    def __init__(self, script):
        self.s, self.script, self.el, self.ops = runtime.Session(), script, {}, []
        self.fire()

    def fire(self, **event):
        self.ops = []
        with self.s.lock:
            runtime.execute(self.s, event, self.ops.append, self.script)
        for op in self.ops:
            if op[0] == "e":
                self.el[op[1]] = (op[2], op[3])
            elif op[0] == "s":
                assert op[1] in self.el, "the server believes the browser has an element it never got"
            elif op[0] == "d":
                for p in [p for p in self.el for d in op[1] if p == d or p.startswith(d + "/")]:
                    self.el.pop(p, None)
        return self

    def find(self, kind, label=None):
        return [p for k, p in self.el.values() if k == kind and (label is None or p.get("label") == label)]

    def wid(self, kind, label=None):
        return self.find(kind, label)[0]["wid"]

    def set(self, kind, value, label=None):
        return self.fire(values={self.wid(kind, label): value})

    def click(self, label):
        return self.fire(trigger=self.wid("button", label))

    def texts(self):
        return [p["text"] for p in self.find("text")]


def test_widget_value_key_and_session_state():
    def script():
        n = wst.number_input("N", 1, 10, 3, key="n")
        pick = wst.selectbox("S", ["a", "b", "c"], index=1)
        wst.text(f"{n} {pick} {wst.session_state['n']}")
    p = Page(script)
    assert p.texts() == ["3 b 3"]
    assert p.set("number", "7").texts() == ["7 b 7"]
    assert p.set("select", 2).texts() == ["7 c 7"]
    assert p.set("number", "99").texts() == ["10 c 10"]          # kept inside the limits
    assert p.set("select", 50).texts() == ["10 c 10"]            # not an option: ignored


def test_state_set_before_widget_and_error_after():
    def script():
        if wst.button("reset"):
            wst.session_state["t"] = "new"
        wst.text(wst.text_input("T", "old", key="t"))
        if wst.button("late"):
            wst.session_state["t"] = "no"
    p = Page(script)
    assert p.click("reset").texts() == ["new"]
    assert "cannot be modified" in p.click("late").find("exception")[0]["title"]


def test_button_is_true_for_one_run_and_rerun_resets_it():
    seen = []

    def script():
        b = wst.button("go")
        seen.append(b)
        if b:
            wst.rerun()
    p = Page(script)
    p.click("go")
    assert seen == [False, True, False]


def test_widget_not_drawn_loses_its_value_but_stop_keeps_it():
    def script():
        if wst.checkbox("stop", key="stop"):
            wst.stop()
        if not wst.checkbox("hide", key="hide"):
            wst.text(wst.text_input("T", "x", key="t"))
    p = Page(script)
    p.set("text_in", "kept")
    p.set("check", True, "stop")
    assert p.set("check", False, "stop").texts() == ["kept"]
    p.set("check", True, "hide")
    assert p.set("check", False, "hide").texts() == ["x"]


def test_only_changes_are_sent_and_leftovers_deleted():
    def script():
        n = wst.slider("n", 0, 5, 3)
        wst.text("same")
        for i in range(n):
            wst.markdown(f"row {i}")
    p = Page(script)
    assert len(p.find("md")) == 3
    p.set("slider", 1)
    assert len(p.find("md")) == 1
    assert ["s", "main/1"] in p.ops and not any(o[0] == "e" and o[1] == "main/1" for o in p.ops)


def test_fragment_runs_alone_and_can_rerun_the_app():
    runs = {"app": 0, "frag": 0}

    def script():
        runs["app"] += 1

        @wst.fragment(run_every=5)
        def frag():
            runs["frag"] += 1
            wst.text(f"f{runs['frag']}")
            if wst.button("inner"):
                pass
            if wst.button("all"):
                wst.rerun(scope="app")
        frag()
        wst.text("after")
    p = Page(script)
    path = next(k for k, v in p.el.items() if v[0] == "fragment")
    p.fire(fragment=path)
    assert runs == {"app": 1, "frag": 2} and p.texts() == ["f2", "after"]
    p.click("inner")
    assert runs == {"app": 1, "frag": 3}
    p.click("all")
    assert runs == {"app": 2, "frag": 5}


def test_placeholder_spinner_progress_and_columns():
    def script():
        slot = wst.empty()
        with wst.spinner("wait"):
            bar = wst.progress(0.0, "a")
            bar.progress(50, text="b")
        bar.empty()
        with slot.container():
            wst.text("one")
            wst.text("two")
        a, b = wst.columns([3, 1])
        a.metric("m", 1)
        with b:
            wst.text("right")
        wst.sidebar.text("side")
    p = Page(script)
    assert not p.find("spinner") and not p.find("progress")
    assert p.el["main/0/0"][1]["text"] == "one" and p.el["main/3/1/0"][1]["text"] == "right"
    assert p.el["side/0"][1]["text"] == "side"


def test_module_error_is_shown_and_session_survives():
    def script():
        if wst.checkbox("boom"):
            raise ValueError("bad genome")
        wst.text("ok")
    p = Page(script)
    assert "bad genome" in p.set("check", True).find("exception")[0]["title"]
    assert p.set("check", False).texts() == ["ok"] and not p.find("exception")


def test_except_exception_does_not_swallow_rerun():
    n = []

    def script():
        n.append(1)
        try:
            if len(n) == 1:
                wst.rerun()
        except Exception:
            wst.text("swallowed")
    assert Page(script).texts() == [] and len(n) == 2


def test_cancel_replaces_a_run_and_next_run_is_complete():
    started, go = threading.Event(), threading.Event()

    def script():
        n = wst.number_input("n", 0, 9, 0)
        if n == 1:
            started.set()
            go.wait(5)
        wst.text(f"n={n}")
    p = Page(script)
    wid, ops = p.wid("number"), []

    def work():
        with p.s.lock:
            runtime.execute(p.s, {"values": {wid: "1"}}, ops.append, script)
    t = threading.Thread(target=work)
    t.start()
    assert started.wait(5)
    p.s.run.cancelled = True
    go.set()
    t.join(5)
    assert ops[-1] == ["end", "cancelled"]
    assert p.fire(values={wid: "2"}).texts() == ["n=2"]


def test_multiselect_radio_pair_slider_types():
    def script():
        m = wst.multiselect("m", [10, 20, 30], default=[10], format_func=lambda x: f"#{x}")
        r = wst.radio("r", ["x", "y"], horizontal=True)
        lo, hi = wst.slider("p", 0.0, 1.0, (0.2, 0.4), 0.1)
        wst.text(repr((m, r, lo, hi)))
    p = Page(script)
    p.set("multi", [2, 0])
    p.set("radio", 1)
    assert p.set("slider", [0.9, 0.1]).texts() == ["([30, 10], 'y', 0.1, 0.9)"]


def test_upload_types_and_files():
    def script():
        f = wst.file_uploader("f", type=["gb", "gbk"], key="f")
        many = wst.file_uploader("g", accept_multiple_files=True)
        wst.text(f"{f.name if f else None} {f.getvalue() if f else b''} {len(many)} {bool(wst.session_state.get('f'))}")
    p = Page(script)
    p.s.uploads["a"] = wst.Upload("a", "x.gb", "", b"LOCUS")
    p.s.uploads["b"] = wst.Upload("b", "x.exe", "", b"MZ")
    assert p.set("upload", ["b"], "f").texts() == ["None b'' 0 False"]
    assert p.set("upload", ["a"], "f").texts() == ["x.gb b'LOCUS' 0 True"]
    assert p.set("upload", ["a", "b"], "g").texts() == ["x.gb b'LOCUS' 2 True"]
    assert p.set("upload", ["other-session"], "g").texts() == ["x.gb b'LOCUS' 2 True"]


def test_data_editor_applies_edits_and_respects_locked_columns():
    import pandas as pd

    def script():
        df = pd.DataFrame({"ID": ["a", "b"], "n": [1, 2], "ok": [False, True]})
        out = wst.data_editor(df, disabled=["ID"], hide_index=True, key="e")
        wst.text(out.to_json(orient="values"))
    p = Page(script)
    assert p.set("editor", {"1": {"1": 5, "2": False}}).texts() == ['[["a",1,false],["b",5,false]]']
    assert p.set("editor", {"0": {"0": "hacked"}}).texts() == ['[["a",1,false],["b",5,false]]']


def test_tables_numbers_missing_values_and_styler():
    import pandas as pd
    df = pd.DataFrame({"x": [1.5, None], "big": [2 ** 60, 1]}, index=["r1", "r2"])
    d = wst._table_payload(df, False)
    assert d["rows"] == [["r1", 1.5, str(2 ** 60)], ["r2", None, 1]]
    json.dumps(d, allow_nan=False)
    df = pd.DataFrame({"x": [1.5, None, 3.0]})
    s = wst._table_payload(df.style.format("{:.3f}", na_rep="–").background_gradient(cmap="Blues"), True)
    assert s["text"] == {"0,0": "1.500", "1,0": "–", "2,0": "3.000"} and "background-color" in s["style"]["2,0"]


def test_markdown_escapes_html_unless_asked():
    assert "<img" not in wst._markdown("<img src=x onerror=alert(1)>")
    assert "<b>" in wst._markdown("<b>x</b>", True)
    assert "javascript:" not in wst._markdown("[a](javascript:alert(1))").split("href")[-1] or \
        "href" not in wst._markdown("[a](javascript:alert(1))")


def test_cache_returns_copies_and_tells_types_apart():
    calls = []

    @wst.cache_data(show_spinner=False, max_entries=2)
    def f(x, _skip=None):
        calls.append(x)
        return [x]
    f(1).append("changed")
    assert f(1, _skip=object()) == [1] and len(calls) == 1
    f(1.0), f("1"), f(1)                                          # 1 was pushed out by max_entries
    assert len(calls) == 4


def test_form_values_wait_for_the_submit_button():
    def script():
        with wst.form("k"):
            v = wst.text_input("t", "a")
            ok = wst.form_submit_button("send")
        wst.text(f"{v} {ok}")
    p = Page(script)
    assert p.find("text_in")[0]["form"] == "k" and p.find("button")[0]["submit"]
    assert p.fire(values={p.wid("text_in"): "b"}, trigger=p.wid("button")).texts() == ["b True"]


def _api_used():
    used, cfg = set(), set()
    for f in [*ROOT.glob("*.py"), *ROOT.glob("common/*.py"), *ROOT.glob("ringmap/*.py"), *ROOT.glob("trf/*.py"),
              *ROOT.glob("smaug/*.py"), *ROOT.glob("smithhunter/*.py"), *ROOT.glob("mitohaplo/*.py")]:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        if not any(isinstance(n, ast.Import) and any(a.name == "streamlit" and a.asname == "st" for a in n.names)
                   for n in ast.walk(tree)):
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "st":
                used.add(n.attr)
            if isinstance(n, ast.Attribute) and ast.unparse(n.value) == "st.column_config":
                cfg.add(n.attr)
    return used - {"st_mtime"}, cfg


def test_every_st_name_the_modules_use_exists():
    used, cfg = _api_used()
    assert len(used) > 40
    assert [n for n in sorted(used) if not hasattr(wst, n)] == []
    assert [n for n in sorted(cfg) if not hasattr(wst.column_config, n)] == []


def test_every_catalog_page_has_a_module():
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    cat = next(n.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "MODULE_CATALOG")
    keys = {m["key"] for m in ast.literal_eval(cat)} | {"about"}
    from webui import shell
    assert keys == set(shell.PAGES)
    for name, entries in shell.PAGES.values():
        src = ast.parse((ROOT / (name.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        assert {n.name for n in src.body if isinstance(n, ast.FunctionDef)} & set(entries), name


@pytest.fixture
def client(monkeypatch):
    if getattr(sys.modules.get("streamlit"), "__name__", "") not in ("", "webui.st"):
        pytest.skip("the real streamlit is loaded in this process")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    server = importlib.import_module("webui.server")
    monkeypatch.setattr(server.shell, "catalog", lambda: {})

    def script():
        wst.download_button("d", lambda: "lazy ção", "relatório.txt", on_click="ignore")
        wst.components.v1.html("<script>1</script>")
    monkeypatch.setattr(server.shell, "script", script)
    return TestClient(server.root), server


def test_http_sessions_downloads_and_frames(client):
    c, server = client
    s = c.post("/mitosuite/api/session", json={}).json()
    lines = c.post("/mitosuite/api/run", json={"sid": s["sid"]}).text.splitlines()
    ops = [o for line in lines for o in json.loads(line)]
    assert ops[-1] == ["end", "done"]
    el = {o[2]: o[3] for o in ops if o[0] == "e"}
    r = c.get(f"/mitosuite/api/download/{s['mid']}/{el['download']['wid']}")
    assert r.content.decode() == "lazy ção" and "attachment" in r.headers["content-disposition"]
    r = c.get("/mitosuite/" + el["iframe"]["src"])
    csp = r.headers["content-security-policy"]
    assert csp.startswith("sandbox") and "allow-same-origin" not in csp
    assert c.get(f"/mitosuite/api/download/{s['sid']}/{el['download']['wid']}").status_code == 404
    assert c.post("/mitosuite/api/run", json={"sid": s["mid"]}).status_code == 410   # the media id sends no events
    assert c.post("/mitosuite/api/upload?name=a", content=b"x").status_code == 410
    up = c.post("/mitosuite/api/upload?name=a.gb", content=b"x", headers={"x-session": s["sid"]}).json()
    assert server.SESSIONS[s["sid"]].uploads[up["id"]].data == b"x"
    c.post("/mitosuite/api/close", json={"sid": s["sid"]})
    assert c.post("/mitosuite/api/run", json={"sid": s["sid"]}).status_code == 410
