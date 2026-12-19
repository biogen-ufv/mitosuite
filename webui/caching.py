"""cache_data (returns copies) and cache_resource (returns the object itself)."""
from __future__ import annotations

import functools
import hashlib
import inspect
import os
import pickle
import threading
import time
from collections import OrderedDict

MAX_BYTES = int(float(os.environ.get("WEBUI_CACHE_MB", 2048)) * 1024 * 1024)

_lock = threading.RLock()
_caches: list["_Cache"] = []


def _feed(h, o):
    """Adds `o` to the hash with its type, so 1, 1.0, True and "1" differ."""
    h.update(type(o).__qualname__.encode() + b"|")
    if o is None:
        return
    if isinstance(o, (bool, int, float, complex, str)):
        b = repr(o).encode("utf-8", "surrogatepass")
        h.update(str(len(b)).encode() + b":" + b)
    elif isinstance(o, (bytes, bytearray, memoryview)):
        h.update(str(len(o)).encode() + b":" + bytes(o))
    elif isinstance(o, (list, tuple)):
        h.update(str(len(o)).encode() + b"[")
        for x in o:
            _feed(h, x)
    elif isinstance(o, dict):
        h.update(str(len(o)).encode() + b"{")
        for k, v in o.items():
            _feed(h, k)
            _feed(h, v)
    elif isinstance(o, (set, frozenset)):
        for d in sorted(digest(x) for x in o):
            h.update(d.encode())
    elif hasattr(o, "getvalue"):                       # uploaded files, BytesIO, StringIO
        _feed(h, getattr(o, "name", ""))
        _feed(h, o.getvalue())
    else:
        try:
            h.update(pickle.dumps(o, protocol=4))
        except Exception as exc:
            raise TypeError(f"Cannot hash an argument of type {type(o).__name__} for the cache; start its name "
                            "with an underscore to leave it out.") from exc


def digest(o) -> str:
    h = hashlib.blake2b(digest_size=20)
    _feed(h, o)
    return h.hexdigest()


class _Cache:
    def __init__(self, fn, copy, ttl, max_entries, show_spinner):
        self.fn, self.copy, self.show_spinner = fn, copy, show_spinner
        self.ttl = ttl.total_seconds() if hasattr(ttl, "total_seconds") else ttl
        self.max_entries = max_entries
        self.sig = inspect.signature(fn)
        self.data: OrderedDict[str, tuple[float, object, int]] = OrderedDict()
        self.busy: dict[str, threading.Lock] = {}
        _caches.append(self)

    def key(self, a, kw):
        b = self.sig.bind(*a, **kw)
        b.apply_defaults()
        return digest([(k, v) for k, v in b.arguments.items() if not k.startswith("_")])

    def get(self, k):
        with _lock:
            e = self.data.get(k)
            if e is None:
                return None
            if self.ttl is not None and time.time() - e[0] > self.ttl:
                del self.data[k]
                return None
            self.data.move_to_end(k)
        return (pickle.loads(e[1]) if self.copy else e[1],)

    def put(self, k, v):
        blob = pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL) if self.copy else v
        with _lock:
            self.data[k] = (time.time(), blob, len(blob) if self.copy else 0)
            while self.max_entries and len(self.data) > self.max_entries:
                self.data.popitem(last=False)
            total = sum(e[2] for c in _caches for e in c.data.values())
            while total > MAX_BYTES:                   # oldest entry of any function
                c = min((c for c in _caches if c.copy and c.data), key=lambda c: next(iter(c.data.values()))[0])
                total -= c.data.popitem(last=False)[1][2]

    def __call__(self, *a, **kw):
        from webui import st
        k = self.key(a, kw)
        hit = self.get(k)
        if hit:
            return hit[0]
        with _lock:
            lk = self.busy.setdefault(k, threading.Lock())
        try:
            with lk:
                hit = self.get(k)
                if hit:
                    return hit[0]
                if self.show_spinner:
                    text = self.show_spinner if isinstance(self.show_spinner, str) else f"Running {self.fn.__name__}…"
                    with st.spinner(text):
                        v = self.fn(*a, **kw)
                else:
                    v = self.fn(*a, **kw)
                self.put(k, v)
                return v
        finally:
            with _lock:
                self.busy.pop(k, None)

    def clear(self):
        with _lock:
            self.data.clear()


class _Decorator:
    def __init__(self, copy: bool):
        self.copy = copy

    def __call__(self, func=None, *, ttl=None, max_entries=None, show_spinner=True, **_):
        def deco(fn):
            c = _Cache(fn, self.copy, ttl, max_entries, show_spinner)
            wrapped = functools.wraps(fn)(lambda *a, **kw: c(*a, **kw))
            wrapped.clear = c.clear
            return wrapped
        return deco(func) if callable(func) else deco

    def clear(self):
        for c in _caches:
            if c.copy == self.copy:
                c.clear()


cache_data = _Decorator(copy=True)
cache_resource = _Decorator(copy=False)
