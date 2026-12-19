"""Sessions and script runs.

The page of a session is a tree of elements addressed by path ("main/3/0"). Every user event runs the
script again (or one fragment of it); each element is sent only when it differs from what the browser
already has, and paths the run did not touch are deleted when it ends. Operations sent to the browser:
  ["e", path, type, props]  create or update an element     ["s", path]   unchanged
  ["d", [paths]]            delete                           ["shell", {}] page, badges
  ["run", fragment]         a run starts
  ["q", query]              address-bar query                ["toast", text]   ["end", status]
"""
from __future__ import annotations

import hashlib
import json
import secrets
import threading
import time
import traceback
from collections.abc import MutableMapping
from typing import Any, Callable

ROOTS = ("main", "side", "ws")
CONTAINERS = {"box", "columns", "column", "tabs", "tab", "expander", "form", "fragment", "status"}


class ScriptControl(BaseException):
    """Not an Exception, so `except Exception` in a module does not swallow it."""


class StopRun(ScriptControl):
    """st.stop()"""


class Cancelled(ScriptControl):
    """A newer event (or the Stop button) replaced this run."""


class RerunRequest(ScriptControl):
    def __init__(self, scope: str = "app"):
        super().__init__(scope)
        self.scope = scope


class APIException(Exception):
    """Wrong use of the st API."""


_local = threading.local()


def current() -> "Run | None":
    return getattr(_local, "run", None)


class SessionState(MutableMapping):
    """Per-session store. A widget with a key reads and writes the same entry."""

    def __init__(self, session: "Session"):
        self._s = session
        self._user: dict[str, Any] = {}

    def __getitem__(self, k):
        k = str(k)
        if k in self._user:
            return self._user[k]
        wid = self._s.key2wid.get(k)
        if wid is not None:
            if wid in self._s.buttons:
                run = current()
                return bool(run and wid in run.triggers)
            if wid in self._s.values:
                return self._s.values[wid]
        raise KeyError(k)

    def __setitem__(self, k, v):
        k = str(k)
        run, wid = current(), self._s.key2wid.get(k)
        if wid is not None and run is not None and wid in run.widgets:
            raise APIException(f"`st.session_state.{k}` cannot be modified after the widget with key `{k}` "
                               "is instantiated.")
        self._user[k] = v

    def __delitem__(self, k):
        k = str(k)
        found = k in self._user
        self._user.pop(k, None)
        wid = self._s.key2wid.pop(k, None)
        if wid is not None:
            self._s.values.pop(wid, None)
            found = True
        if not found:
            raise KeyError(k)

    def __iter__(self):
        return iter(list(dict.fromkeys([*self._user, *self._s.key2wid])))

    def __len__(self):
        return len(list(iter(self)))

    def __contains__(self, k):
        try:
            self[k]
        except KeyError:
            return False
        return True


class QueryParams(MutableMapping):
    def __init__(self, session: "Session"):
        self._s, self._d = session, {}

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v):
        self._d[str(k)] = str(v)
        self._changed()

    def __delitem__(self, k):
        del self._d[k]
        self._changed()

    def __iter__(self):
        return iter(dict(self._d))

    def __len__(self):
        return len(self._d)

    def _changed(self):
        run = current()
        if run:
            run.send(["q", dict(self._d)])


class Session:
    def __init__(self, query: dict[str, str] | None = None):
        self.id = secrets.token_urlsafe(24)
        self.media_id = secrets.token_urlsafe(24)      # reads images/downloads only, never sends events
        self.state = SessionState(self)
        self.query = QueryParams(self)
        self.query._d.update(query or {})
        self.values: dict[str, Any] = {}               # widget id -> Python value
        self.meta: dict[str, dict] = {}                # widget id -> decode / callback / scope of the last run
        self.key2wid: dict[str, str] = {}
        self.buttons: set[str] = set()
        self.sent: dict[str, tuple[str, str]] = {}     # path -> (type, hash) the browser has
        self.fragments: dict[str, tuple] = {}          # path -> (function, args, kwargs)
        self.media: dict[str, tuple[bytes, str]] = {}
        self.media_scope: dict[str, set[str]] = {}
        self.downloads: dict[str, tuple[Any, str, str]] = {}
        self.uploads: dict[str, Any] = {}
        self.counters: dict[str, int] = {}
        self.page: str | None = None
        self.incomplete = True                         # the last full run did not finish
        self.run: Run | None = None
        self.lock = threading.Lock()                   # one run at a time
        self.seen = time.time()
        self.closed = False

    def upload_bytes(self) -> int:
        return sum(len(u.data) for u in list(self.uploads.values()))


class Run:
    """One execution of the script (fragment=None) or of one fragment."""

    def __init__(self, session: Session, send: Callable[[list], None], fragment: str | None = None,
                 triggers: set[str] | None = None, detached: bool = False):
        self.session = session
        self._send = send
        self.fragment = fragment
        self.triggers = triggers or set()
        self.nav = False                               # opened from the menu (not by a module)
        self.detached = detached                       # no page (lazy download): elements are dropped
        self.cancelled = False
        self.thread = threading.get_ident()
        self.reset()

    def reset(self):
        from webui.st import Element
        self.touched: set[str] = set()
        self.widgets: set[str] = set()
        self.media_used: dict[str, set[str]] = {}
        self.scope = [self.fragment or ""]
        self.roots = {r: Element(self, r, "box") for r in ROOTS}
        top = Element(self, self.fragment, "box") if self.fragment else self.roots["main"]
        self.stack = [top]
        self.form: str | None = None

    # -------------------------------------------------------------- output
    def send(self, op: list):
        if not self.detached:
            self._send(op)

    def check(self):
        if self.cancelled and threading.get_ident() == self.thread:
            raise Cancelled()

    def emit(self, path: str, kind: str, props: dict):
        if self.detached:
            return
        self.check()
        s = self.session
        body = json.dumps(props, ensure_ascii=False, sort_keys=True, default=str)
        digest = hashlib.blake2b(body.encode("utf-8", "replace"), digest_size=12).hexdigest()
        old = s.sent.get(path)
        if path in self.touched and (kind in CONTAINERS or (old and old[0] in CONTAINERS)):
            self._forget(path)                         # a slot filled again starts empty
            self.send(["d", [path]])
            old = None
        elif old and old[0] != kind:
            self._forget(path)
        self.touched.add(path)
        if old == (kind, digest):
            self.send(["s", path])
            return
        s.sent[path] = (kind, digest)
        self.send(["e", path, kind, json.loads(body)])

    def _forget(self, path: str):
        pre = path + "/"
        for p in [p for p in self.session.sent if p == path or p.startswith(pre)]:
            del self.session.sent[p]
            self.touched.discard(p)

    def clear_root(self, root: str):
        gone = [p for p in self.session.sent if p.startswith(root + "/")]
        for p in gone:
            del self.session.sent[p]
        top = [p for p in gone if p.count("/") == 1]
        if top:
            self.send(["d", top])

    def add_media(self, data: bytes, mime: str) -> str:
        mid = hashlib.blake2b(data + mime.encode(), digest_size=16).hexdigest()
        self.session.media[mid] = (data, mime)
        self.media_used.setdefault(self.scope[-1], set()).add(mid)
        return f"api/media/{self.session.media_id}/{mid}"

    # -------------------------------------------------------------- end of run
    def in_scope(self, scope: str) -> bool:
        return not self.fragment or scope == self.fragment or scope.startswith(self.fragment + "/")

    def finish(self, drop_widgets: bool):
        """Deletes what this run did not draw; widgets that are gone lose their value."""
        s = self.session
        pre = (self.fragment + "/") if self.fragment else ""
        gone = {p for p in s.sent if p.startswith(pre) and p not in self.touched}
        for p in gone:
            del s.sent[p]
            s.fragments.pop(p, None)
        top = [p for p in gone if p.rsplit("/", 1)[0] not in gone]
        if top:
            self.send(["d", top])
        for sc in [k for k in s.media_scope if self.in_scope(k)]:
            del s.media_scope[sc]
        s.media_scope.update(self.media_used)
        used = set().union(*s.media_scope.values()) if s.media_scope else set()
        for m in [m for m in s.media if m not in used]:
            del s.media[m]
        if not drop_widgets:
            return
        for wid in [w for w, m in s.meta.items() if w not in self.widgets and self.in_scope(m["scope"])]:
            s.meta.pop(wid)
            s.values.pop(wid, None)
            s.downloads.pop(wid, None)
            s.buttons.discard(wid)
        for k in [k for k, w in s.key2wid.items() if w not in s.meta]:
            del s.key2wid[k]
        held = {i for w, m in s.meta.items() if m.get("files") for i in (s.values.get(w) or [])}
        for i in [i for i, u in list(s.uploads.items()) if i not in held and time.time() - u.created > 120]:
            s.uploads.pop(i, None)


def apply_event(s: Session, event: dict) -> tuple[set[str], str | None, list[Callable]]:
    """Stores the values the browser sent; returns (clicked buttons, fragment to run, callbacks)."""
    triggers, callbacks, scopes = set(), [], set()
    for wid, raw in (event.get("values") or {}).items():
        m = s.meta.get(wid)
        if not m or wid in s.buttons:
            continue
        try:
            s.values[wid] = m["decode"](raw)
        except (ValueError, TypeError, IndexError, KeyError):
            continue                                   # not a value this widget can have
        if m["key"]:
            s.state._user.pop(m["key"], None)
        scopes.add(m["scope"])
        if m["callback"]:
            callbacks.append(m["callback"])
    t = event.get("trigger")
    if t in s.buttons and t in s.meta:
        triggers.add(t)
        scopes.add(s.meta[t]["scope"])
        if s.meta[t]["callback"]:
            callbacks.append(s.meta[t]["callback"])
    frag = event.get("fragment")
    if not frag and len(scopes) == 1:
        frag = next(iter(scopes)) or None
    if s.incomplete or event.get("nav") or frag not in s.fragments:
        frag = None
    return triggers, frag, callbacks


def execute(s: Session, event: dict, send: Callable[[list], None], script: Callable[[], None]) -> None:
    """Runs one event to the end (following st.rerun()). Called with s.lock held, in its own thread."""
    status = "done"
    try:
        if event.get("fresh"):                         # the browser lost its copy of the page
            s.sent.clear()
            s.incomplete = True
            send(["reset"])
        if event.get("nav"):
            s.state["current_page"] = str(event["nav"])
        triggers, frag, callbacks = apply_event(s, event)
        run = Run(s, send, frag, triggers)
        run.nav = bool(event.get("nav"))
        s.run, _local.run = run, run
        if s.closed:
            return
        for _ in range(50):                            # st.rerun() chain
            drop = True
            send(["run", run.fragment])
            if not run.fragment:
                s.incomplete = True
            try:
                for cb in callbacks:
                    cb()
                callbacks = []
                if run.fragment:
                    fn, a, kw = s.fragments[run.fragment]
                    run.touched.add(run.fragment)
                    fn(*a, **kw)
                else:
                    script()
            except StopRun:
                drop = False
            except RerunRequest as r:
                run.triggers = set()
                callbacks = []
                if not (r.scope == "fragment" and run.fragment):
                    run.fragment = None
                run.reset()
                continue
            except Cancelled:
                status = "cancelled"
                return
            except Exception as exc:  # noqa: BLE001 - shown on the page, as any module error
                drop = False
                run.stack[0].exception(exc)
            run.finish(drop)
            if not run.fragment:
                s.incomplete = False
            return
        send(["toast", "The page asked to be redrawn too many times."])
    except Cancelled:
        status = "cancelled"
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        status = "error"
    finally:
        _local.run = None
        s.run = None
        send(["end", status])


class detached_run:
    """Session context without a page, for callables that run on a request (lazy downloads)."""

    def __init__(self, session: Session):
        self.run = Run(session, lambda op: None, detached=True)

    def __enter__(self):
        _local.run = self.run

    def __exit__(self, *exc):
        _local.run = None
