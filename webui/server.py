"""HTTP side of the web interface.

  GET  /                          page                POST /api/session            new session
  POST /api/run                   one event; the answer streams the page operations (NDJSON)
  POST /api/stop /api/ping /api/close                 POST /api/upload             one file
  GET  /api/media/{mid}/{id}      images, tables, embedded HTML
  GET  /api/download/{mid}/{wid}  file of a download button (made now when it is lazy)

Sessions live in memory: run one process (uvicorn --workers 1).
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import re
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

import webui.compat.streamlit  # noqa: F401 - registers the st API under the name `streamlit`
from webui import runtime, shell
from webui.st import Upload

HERE = Path(__file__).parent
STATIC = HERE / "static"
BASE = "/" + os.environ.get("WEBUI_BASE_PATH", "mitosuite").strip("/")
MAX_UPLOAD = int(float(os.environ.get("WEBUI_MAX_UPLOAD_MB", 200)) * 1024 * 1024)
MAX_SESSION_UPLOAD = int(float(os.environ.get("WEBUI_MAX_SESSION_UPLOAD_MB", 4096)) * 1024 * 1024)
MAX_EVENT = 16 * 1024 * 1024
MAX_SESSIONS = int(os.environ.get("WEBUI_MAX_SESSIONS", 500))
# Uploads are held in memory, so without this a few hundred sessions of large files could ask
# for more than the machine has: every session was capped, their sum was not.
MAX_TOTAL_UPLOAD = int(float(os.environ.get("WEBUI_MAX_TOTAL_UPLOAD_MB", 32768)) * 1024 * 1024)
IDLE = float(os.environ.get("WEBUI_SESSION_IDLE_MIN", 60)) * 60    # without a ping (an open page pings)

SESSIONS: dict[str, runtime.Session] = {}
MEDIA: dict[str, runtime.Session] = {}


def _close(s: runtime.Session) -> None:
    SESSIONS.pop(s.id, None)
    MEDIA.pop(s.media_id, None)
    s.closed = True
    if s.run:
        s.run.cancelled = True


def _total_upload_bytes() -> int:
    return sum(x.upload_bytes() for x in SESSIONS.values())


def _reap_idle() -> None:
    """Close the sessions nobody has pinged for IDLE. The reaper does this once a minute; an
    upload that would not fit calls it first, so the memory of pages long gone is not what
    turns it away."""
    now = time.time()
    for s in list(SESSIONS.values()):
        if now - s.seen > IDLE and not s.lock.locked():
            _close(s)


async def _reaper():
    while True:
        await asyncio.sleep(60)
        _reap_idle()


@asynccontextmanager
async def _lifespan(_app):
    task = asyncio.create_task(_reaper())
    yield
    task.cancel()


app = FastAPI(title="MitoSuite", docs_url=None, redoc_url=None, openapi_url=None)
root = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=_lifespan)


@root.middleware("http")
async def _headers(request: Request, call_next):
    r = await call_next(request)
    r.headers.setdefault("X-Content-Type-Options", "nosniff")
    r.headers.setdefault("Referrer-Policy", "no-referrer")
    return r


# ---------------------------------------------------------------- page and static files
_gz: dict[tuple, bytes] = {}


def _static(request: Request, path: Path, mime: str) -> Response:
    if "gzip" not in request.headers.get("accept-encoding", "") or mime.startswith("image/"):
        return FileResponse(path, media_type=mime, headers={"Cache-Control": "public, max-age=86400"})
    k = (str(path), path.stat().st_mtime)
    if k not in _gz:
        _gz[k] = gzip.compress(path.read_bytes(), 6)
    return Response(_gz[k], media_type=mime, headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding",
                                                      "Cache-Control": "public, max-age=86400"})


def _plotly_js() -> Path:
    import plotly
    return Path(plotly.__file__).parent / "package_data" / "plotly.min.js"


ASSETS = {
    "phylostudio.css": (STATIC / "phylostudio.css", "text/css"),
    "mitosuite.css": (STATIC / "mitosuite.css", "text/css"),
    "app.js": (STATIC / "app.js", "text/javascript"),
    "biogen.png": (HERE.parent / "biogen.png", "image/png"),
}


@app.get("/static/{name}")
def static(name: str, request: Request):
    if name == "plotly.min.js":
        return _static(request, _plotly_js(), "text/javascript")
    if name not in ASSETS:
        raise HTTPException(404)
    return _static(request, *ASSETS[name])


@app.get("/", response_class=HTMLResponse)
def index():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    stamp = str(int(max(p.stat().st_mtime for p, _ in ASSETS.values())))
    return HTMLResponse(page.replace("__V__", stamp), headers={
        "Cache-Control": "no-store", "X-Frame-Options": "SAMEORIGIN",
        # modules' HTML goes through sandboxed frames; Plotly sets inline styles and blob images
        "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                                   "img-src 'self' data: blob: https:; font-src 'self' data:; "
                                   "object-src 'none'; base-uri 'none'; form-action 'none'"})


@root.get("/healthz")
def health():
    return {"ok": True, "sessions": len(SESSIONS)}


# ---------------------------------------------------------------- sessions and runs
async def _json(request: Request) -> dict:
    data = b""
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_EVENT:
            raise HTTPException(413, "Event too large.")
    try:
        d = json.loads(data or b"{}")
    except ValueError:
        raise HTTPException(400, "Invalid JSON.") from None
    if not isinstance(d, dict):
        raise HTTPException(400, "Invalid JSON.")
    return d


def _session(sid) -> runtime.Session:
    s = SESSIONS.get(str(sid))
    if s is None:
        raise HTTPException(410, "This session has expired. Reload the page.")
    s.seen = time.time()
    return s


@app.post("/api/session")
async def new_session(request: Request):
    d = await _json(request)
    if len(SESSIONS) >= MAX_SESSIONS:
        raise HTTPException(503, "The server is full. Try again in a few minutes.")
    q = {str(k): str(v)[:500] for k, v in list((d.get("query") or {}).items())[:20]}
    s = runtime.Session(q)
    cat = await run_in_threadpool(shell.catalog)
    SESSIONS[s.id] = MEDIA[s.media_id] = s
    return {"sid": s.id, "mid": s.media_id, "max_upload": MAX_UPLOAD, "catalog": cat}


@app.post("/api/run")
async def run_event(request: Request):
    event = await _json(request)
    s = _session(event.get("sid"))
    timer = bool(event.get("fragment") or event.get("timer"))
    if timer and s.lock.locked():                      # a refresh never interrupts work
        return Response('[["end","busy"]]\n', media_type="application/x-ndjson")
    if s.run:
        s.run.cancelled = True
    loop, queue = asyncio.get_running_loop(), asyncio.Queue()

    def send(op):
        loop.call_soon_threadsafe(queue.put_nowait, op)

    def work():
        with s.lock:                                   # waits for the run being replaced
            runtime.execute(s, event, send, shell.script)

    threading.Thread(target=work, daemon=True, name="mitosuite-run").start()

    async def stream():
        done = False
        while not done:
            try:
                ops = [await asyncio.wait_for(queue.get(), 15)]
            except asyncio.TimeoutError:
                s.seen = time.time()
                yield "[]\n"                           # keeps the proxy from closing a long analysis
                continue
            while not queue.empty():
                ops.append(queue.get_nowait())
            done = ops[-1][0] == "end"
            yield json.dumps(ops, ensure_ascii=False).encode("utf-8", "replace").decode() + "\n"
    return StreamingResponse(stream(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


@app.post("/api/stop")
async def stop(request: Request):
    s = _session((await _json(request)).get("sid"))
    if s.run:
        s.run.cancelled = True
    return {"ok": True}


@app.post("/api/ping")
async def ping(request: Request):
    _session((await _json(request)).get("sid"))
    return {"ok": True}


@app.post("/api/close")
async def close(request: Request):
    s = SESSIONS.get(str((await _json(request)).get("sid")))
    if s:
        _close(s)
    return {"ok": True}


@app.post("/api/upload")
async def upload(request: Request, name: str = "file"):
    s = _session(request.headers.get("x-session"))     # header: not sent by forms of other sites
    too_big = HTTPException(413, f"Files are limited to {MAX_UPLOAD // (1024 * 1024)} MB.")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
        raise too_big
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise too_big
    if s.upload_bytes() + len(data) > MAX_SESSION_UPLOAD:
        raise HTTPException(413, "This session holds too many files. Remove some and try again.")
    if _total_upload_bytes() + len(data) > MAX_TOTAL_UPLOAD:
        _reap_idle()                                  # the pages already gone free their files first
        if _total_upload_bytes() + len(data) > MAX_TOTAL_UPLOAD:
            raise HTTPException(
                503, "The server is holding as many uploaded files as it can right now. "
                     "Please try again in a few minutes.")
    fid = secrets.token_hex(12)
    s.uploads[fid] = Upload(fid, name[:255], request.headers.get("content-type") or "application/octet-stream",
                            bytes(data))
    return {"id": fid, "name": name[:255], "size": len(data)}


# ---------------------------------------------------------------- media and downloads
# embedded documents run their own scripts in an opaque origin: no access to the page or its session
FRAME_CSP = "sandbox allow-scripts allow-downloads allow-popups allow-popups-to-escape-sandbox allow-modals allow-forms"


def _media_session(mid: str) -> runtime.Session:
    s = MEDIA.get(mid)
    if s is None:
        raise HTTPException(404)
    return s


@app.get("/api/media/{mid}/{item}")
def media(mid: str, item: str, request: Request):
    hit = _media_session(mid).media.get(item)
    if hit is None:
        raise HTTPException(404)
    data, mime = hit
    h = {"Cache-Control": "private, max-age=3600",
         "Content-Security-Policy": FRAME_CSP if mime == "text/html"
         else "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:"}
    if len(data) > 4096 and not (mime.startswith("image/") and mime != "image/svg+xml") \
            and "gzip" in request.headers.get("accept-encoding", ""):
        data = gzip.compress(data, 5)
        h |= {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"}
    if mime.startswith("text/"):
        mime += "; charset=utf-8"
    return Response(data, media_type=mime, headers=h)


@app.get("/api/download/{mid}/{wid}")
def download(mid: str, wid: str):
    s = _media_session(mid)
    hit = s.downloads.get(wid)
    if hit is None:
        raise HTTPException(404, "This file is no longer on the page.")
    data, name, mime = hit
    if callable(data):
        with runtime.detached_run(s):
            data = data()
    if hasattr(data, "getvalue"):
        data = data.getvalue()
    if isinstance(data, str):
        data = data.encode("utf-8", "replace")
    if not re.fullmatch(r"[\w.+-]+/[\w.+-]+(;.*)?", mime or "") or re.search(r"[\r\n]", mime):
        mime = "application/octet-stream"
    name = re.sub(r"[\r\n/\\\"]+", "_", str(name)) or "download"
    ascii_name = name.encode("ascii", "ignore").decode() or "download"
    return Response(bytes(data), media_type=mime, headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}",
        "Cache-Control": "no-store", "Content-Security-Policy": "sandbox"})


@app.exception_handler(HTTPException)
async def _http_error(_request, exc: HTTPException):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


if BASE != "/":
    @root.get(BASE)
    def _slash(request: Request):                      # relative links need the trailing slash
        q = f"?{request.url.query}" if request.url.query else ""
        return RedirectResponse(f"{BASE}/{q}", status_code=307)

    root.mount(BASE, app)
else:
    root.mount("/", app)
