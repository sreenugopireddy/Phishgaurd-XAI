"""Safe page fetcher.

Static fetch only: never executes JavaScript, never renders the page, never submits forms.
Guards against SSRF (private / loopback / link-local targets, including after redirects),
caps download size and redirect count.

NOTE: for real deployments run this in an isolated container with egress limited to the public
internet. DNS-rebinding between the check and the request cannot be fully excluded in-process.
"""
from __future__ import annotations

import ipaddress
import socket
import time
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlsplit

import requests
import urllib3

from .config import FETCH_MAX_BYTES, FETCH_MAX_REDIRECTS, FETCH_TIMEOUT, USER_AGENT

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


@dataclass
class FetchResult:
    ok: bool
    html: str = ""
    final_url: str = ""
    status: int | None = None
    redirects: list[str] = field(default_factory=list)
    tls_invalid: bool = False
    elapsed_ms: float = 0.0
    error: str = ""
    content_type: str = ""

    def meta(self) -> dict:
        return {
            "ok": self.ok, "final_url": self.final_url, "status": self.status,
            "n_redirects": len(self.redirects), "redirect_chain": self.redirects,
            "tls_invalid": self.tls_invalid, "elapsed_ms": round(self.elapsed_ms, 1),
            "error": self.error, "content_type": self.content_type,
        }


class UnsafeTarget(Exception):
    pass


def _check_target(url: str) -> None:
    sp = urlsplit(url)
    if sp.scheme not in ("http", "https"):
        raise UnsafeTarget(f"scheme '{sp.scheme}' not allowed")
    host = sp.hostname
    if not host:
        raise UnsafeTarget("missing host")
    if sp.port not in (None, 80, 443, 8080, 8443):
        raise UnsafeTarget(f"port {sp.port} not allowed")
    try:
        infos = socket.getaddrinfo(host, sp.port or (443 if sp.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise UnsafeTarget(f"DNS failure: {e}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise UnsafeTarget(f"target resolves to a non-public address ({ip})")


def fetch_page(url: str, timeout: float = FETCH_TIMEOUT) -> FetchResult:
    t0 = time.perf_counter()
    if "://" not in url:
        url = "http://" + url
    res = FetchResult(ok=False, final_url=url)
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.5"}
    cur = url
    verify = True
    try:
        for _ in range(FETCH_MAX_REDIRECTS + 1):
            _check_target(cur)
            try:
                r = requests.get(cur, headers=headers, timeout=timeout, allow_redirects=False,
                                 stream=True, verify=verify)
            except requests.exceptions.SSLError:
                res.tls_invalid = True
                verify = False  # inspect the page anyway, but remember the certificate was bad
                r = requests.get(cur, headers=headers, timeout=timeout, allow_redirects=False,
                                 stream=True, verify=False)
            if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                nxt = urljoin(cur, r.headers["Location"])
                res.redirects.append(nxt)
                r.close()
                cur = nxt
                continue
            res.status = r.status_code
            res.content_type = r.headers.get("Content-Type", "")
            chunks, size = [], 0
            for chunk in r.iter_content(65_536):
                chunks.append(chunk)
                size += len(chunk)
                if size >= FETCH_MAX_BYTES:
                    break
            r.close()
            raw = b"".join(chunks)[:FETCH_MAX_BYTES]
            enc = r.encoding or "utf-8"
            res.html = raw.decode(enc, errors="replace")
            res.final_url = cur
            res.ok = "html" in res.content_type.lower() or res.html.lstrip()[:15].lower().startswith(("<!doctype", "<html"))
            if not res.ok:
                res.error = f"not an HTML page ({res.content_type or 'unknown type'})"
            break
        else:
            res.error = "too many redirects"
    except UnsafeTarget as e:
        res.error = f"blocked: {e}"
    except requests.RequestException as e:
        res.error = f"{type(e).__name__}: {str(e)[:160]}"
    res.elapsed_ms = (time.perf_counter() - t0) * 1000
    return res
