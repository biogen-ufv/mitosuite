"""Downloads from links given by users: only public hosts (no SSRF to the server's own network), checked
again on every redirect, with a size cap.

SMITH_ALLOW_PRIVATE_URLS=1 lifts the host check (tests, or a private mirror on an internal network).
SMITH_MAX_DOWNLOAD_GB caps one download (compressed size; default 30 GB).
"""
from __future__ import annotations

import ipaddress
import os
import socket
import urllib.parse
import urllib.request

ALLOW_PRIVATE = os.environ.get("SMITH_ALLOW_PRIVATE_URLS", "") == "1"
MAX_DOWNLOAD_BYTES = int(float(os.environ.get("SMITH_MAX_DOWNLOAD_GB", 30)) * 1e9)
SCHEMES = ("http", "https", "ftp")
_LOCAL_NAMES = {"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"}


class UnsafeURL(ValueError):
    pass


def redact(url: str) -> str:
    """The URL without user:password@ (safe for logs and source.json)."""
    try:
        p = urllib.parse.urlsplit(url)
    except ValueError:
        return "<invalid URL>"
    if p.username or p.password:
        netloc = p.hostname or ""
        if p.port:
            netloc += f":{p.port}"
        return urllib.parse.urlunsplit((p.scheme, netloc, p.path, p.query, p.fragment))
    return url


def _bad_ip(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def check_syntax(url: str) -> str:
    """'' when the URL may be downloaded (scheme, host present, not a literal private address / local name);
    no DNS lookup (used when the job is submitted)."""
    try:
        p = urllib.parse.urlsplit((url or "").strip())
        host = (p.hostname or "").lower().rstrip(".")
        p.port                                            # raises on a bad port
    except ValueError:
        return "Invalid link."
    if p.scheme.lower() not in SCHEMES:
        return "Only http, https and ftp links can be downloaded."
    if not host:
        return "The link has no host name."
    if ALLOW_PRIVATE:
        return ""
    if host in _LOCAL_NAMES or host.endswith((".localhost", ".local", ".internal")) or "." not in host \
            and ":" not in host:
        return f"Links to local or internal hosts are not allowed ({host})."
    try:
        if _bad_ip(ipaddress.ip_address(host)):
            return f"Links to private, loopback or reserved addresses are not allowed ({host})."
    except ValueError:
        pass
    return ""


def check_url(url: str) -> None:
    """Raises UnsafeURL unless every address the host resolves to is public."""
    err = check_syntax(url)
    if err:
        raise UnsafeURL(err)
    if ALLOW_PRIVATE:
        return
    p = urllib.parse.urlsplit(url.strip())
    port = p.port or {"http": 80, "https": 443, "ftp": 21}[p.scheme.lower()]
    try:
        infos = socket.getaddrinfo(p.hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise UnsafeURL(f"Host not found: {p.hostname} ({exc})") from None
    for info in infos:
        if _bad_ip(ipaddress.ip_address(info[4][0].split("%")[0])):
            raise UnsafeURL(f"{p.hostname} resolves to a private or reserved address; not downloaded.")


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_CheckedRedirect)


def urlopen(url: str, headers: dict | None = None, timeout: float = 120):
    """urllib urlopen of a checked URL whose redirects are checked too."""
    check_url(url)
    return _opener.open(urllib.request.Request(url, headers=headers or {}), timeout=timeout)


class TooLarge(RuntimeError):
    pass


def copy_capped(src, dst, limit: int | None = None, chunk: int = 8 << 20, on_chunk=None) -> int:
    """Copies the stream src to dst, raising TooLarge past `limit` bytes (None: MAX_DOWNLOAD_BYTES)."""
    limit = MAX_DOWNLOAD_BYTES if limit is None else max(0, int(limit))
    got = 0
    while True:
        b = src.read(chunk)
        if not b:
            return got
        got += len(b)
        if got > limit:
            raise TooLarge(f"Larger than the limit of {limit / 1e9:.1f} GB (SMITH_MAX_DOWNLOAD_GB).")
        dst.write(b)
        if on_chunk:
            on_chunk(got)
