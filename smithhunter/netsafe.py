"""Downloads from links given by users: only public hosts (no SSRF to the server's own network), checked
again on every redirect, with a size cap.

The address is checked when the connection is made and the connection goes to that very address (no second
DNS lookup), so a host whose DNS answers a public address to the check and a private one to the download
(DNS rebinding) cannot reach the internal network. Proxies from the environment are not used.

SMITH_ALLOW_PRIVATE_URLS=1 lifts the host check (tests, or a private mirror on an internal network).
SMITH_MAX_DOWNLOAD_GB caps one download (compressed size; default 30 GB).
"""
from __future__ import annotations

import http.client
import ipaddress
import os
import socket
import ssl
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
    _public_addresses(p.hostname, port)      # early, clear error; the connection itself is checked again


def _public_addresses(host: str, port: int) -> list:
    """getaddrinfo of host, refusing it when any address is private or reserved (unless ALLOW_PRIVATE)."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURL(f"Host not found: {host} ({exc})") from None
    if not ALLOW_PRIVATE:
        for info in infos:
            if _bad_ip(ipaddress.ip_address(info[4][0].split("%")[0])):
                raise UnsafeURL(f"{host} resolves to a private or reserved address; not downloaded.")
    return infos


def _pinned_socket(host: str, port: int, timeout, source_address=None) -> socket.socket:
    """A TCP connection to the first reachable address of host, every address checked in the same lookup."""
    err = None
    for family, stype, proto, _, addr in _public_addresses(host, port):
        sock = socket.socket(family, stype, proto)
        try:
            if timeout is not None and timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
                sock.settimeout(timeout)
            if source_address:
                sock.bind(source_address)
            sock.connect(addr)
            return sock
        except OSError as exc:
            err = exc
            sock.close()
    raise err or OSError(f"Could not connect to {host}")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def connect(self):
        self.sock = _pinned_socket(self.host, self.port, self.timeout, self.source_address)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        sock = _pinned_socket(self.host, self.port, self.timeout, self.source_address)
        ctx = getattr(self, "_context", None) or ssl.create_default_context()
        self.sock = ctx.wrap_socket(sock, server_hostname=self.host)     # certificate of the host name


class _PinnedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_PinnedHTTPConnection, req)


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_PinnedHTTPSConnection, req, context=ssl.create_default_context())


class _PinnedFTPHandler(urllib.request.FTPHandler):
    def connect_ftp(self, user, passwd, host, port, dirs, timeout):
        # urllib has already resolved host to the one address it connects to: check that address
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = ipaddress.ip_address(_public_addresses(host, port)[0][4][0].split("%")[0])
        if not ALLOW_PRIVATE and _bad_ip(ip):
            raise UnsafeURL(f"{host} is a private or reserved address; not downloaded.")
        return super().connect_ftp(user, passwd, host, port, dirs, timeout)


class _CheckedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _PinnedHTTPHandler, _PinnedHTTPSHandler,
                                      _PinnedFTPHandler, _CheckedRedirect)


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
