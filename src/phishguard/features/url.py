"""Lexical / structural URL features. Pure string analysis: no network access."""
from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit

import tldextract

from ..brands import impersonated_brands, is_legit_brand_domain, typosquat_target

# Offline public-suffix snapshot only (never touches the network)
_EXT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

SUSPICIOUS_TLDS = {
    "zip", "mov", "top", "xyz", "tk", "ml", "ga", "cf", "gq", "click", "link", "work", "support",
    "country", "kim", "loan", "men", "review", "rest", "icu", "buzz", "cyou", "sbs", "cfd", "live",
    "monster", "quest", "surf",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly",
    "shorturl.at", "tiny.cc", "rb.gy", "bl.ink", "lnkd.in", "s.id", "v.gd",
}
KEYWORDS = (
    "login", "signin", "sign-in", "verify", "verification", "secure", "security", "account", "update",
    "confirm", "banking", "wallet", "password", "passwd", "credential", "suspend", "unlock", "billing",
    "invoice", "payment", "recover", "support", "helpdesk", "authenticate", "webscr", "activity",
)
EXEC_EXT = (".exe", ".apk", ".scr", ".msi", ".bat", ".cmd", ".jar", ".dmg", ".iso", ".vbs", ".ps1")
_IPV4_ISH = re.compile(r"^(0x[0-9a-f]+|\d+)(\.(0x[0-9a-f]+|\d+)){0,3}$", re.I)


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


@lru_cache(maxsize=200_000)
def _extract(host: str):
    return _EXT(host)


def parse_url(url: str) -> dict:
    """Split a URL into the parts every other module needs. Never raises."""
    raw = (url or "").strip()
    cand = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else "http://" + raw.lstrip("/")
    try:
        sp = urlsplit(cand)
        host = (sp.hostname or "").lower().rstrip(".")
        port = sp.port
    except ValueError:
        sp = urlsplit("http://invalid")
        host, port = "", None
    ext = _extract(host) if host else _extract("")
    sub, dom, suf = ext.subdomain, ext.domain, ext.suffix
    registered = ".".join(p for p in (dom, suf) if p)
    is_ip = False
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_ip = True
    except ValueError:
        is_ip = bool(host) and bool(_IPV4_ISH.match(host)) and "." in host or host.isdigit()
    return {
        "raw": raw, "url": cand, "scheme": sp.scheme.lower(), "host": host, "port": port,
        "userinfo": "@" in (sp.netloc or ""), "path": sp.path or "", "query": sp.query or "",
        "fragment": sp.fragment or "", "subdomain": sub, "domain": dom, "suffix": suf,
        "registered": registered, "is_ip": is_ip,
    }


def extract_url_features(url: str, parts: dict | None = None) -> dict[str, float]:
    p = parts or parse_url(url)
    host, path, query, full = p["host"], p["path"], p["query"], p["url"]
    low_full = full.lower()
    sub_labels = [x for x in p["subdomain"].split(".") if x]
    host_labels = [x for x in host.split(".") if x]
    n = max(len(full), 1)
    digits = sum(c.isdigit() for c in full)
    letters = sum(c.isalpha() for c in full)
    non_ascii = sum(ord(c) > 127 for c in full)
    host_digits = sum(c.isdigit() for c in host)
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", low_full) if t]
    kw_hits = sum(1 for k in KEYWORDS if k in low_full)
    brand_text = f"{p['subdomain']} {path} {query}".lower()
    imp = impersonated_brands(brand_text, p["registered"])
    squat = typosquat_target(p["domain"], p["registered"])
    path_low = path.lower()
    vowels = sum(c in "aeiou" for c in p["domain"])

    return {
        "url_len": float(len(full)),
        "host_len": float(len(host)),
        "path_len": float(len(path)),
        "query_len": float(len(query)),
        "domain_len": float(len(p["domain"])),
        "n_dots": float(full.count(".")),
        "n_hyphens": float(full.count("-")),
        "n_underscores": float(full.count("_")),
        "n_slashes": float(path.count("/")),
        "n_digits": float(digits),
        "digit_ratio": digits / n,
        "letter_ratio": letters / n,
        "n_special": float(sum(not c.isalnum() for c in full)),
        "n_params": float(query.count("&") + (1 if query else 0)),
        "n_pct_encoded": float(len(re.findall(r"%[0-9a-fA-F]{2}", full))),
        "n_non_ascii": float(non_ascii),
        "has_at": float(p["userinfo"] or "@" in path),
        "has_ip_host": float(p["is_ip"]),
        "has_punycode": float("xn--" in host),
        "is_https": float(p["scheme"] == "https"),
        "nonstd_port": float(p["port"] not in (None, 80, 443)),
        "n_subdomains": float(len(sub_labels)),
        "n_host_labels": float(len(host_labels)),
        "has_www": float(bool(sub_labels) and sub_labels[0] == "www"),
        "tld_len": float(len(p["suffix"].split(".")[-1])) if p["suffix"] else 0.0,
        "tld_suspicious": float(p["suffix"].split(".")[-1] in SUSPICIOUS_TLDS) if p["suffix"] else 0.0,
        "is_shortener": float(p["registered"] in SHORTENERS),
        "host_digit_ratio": host_digits / max(len(host), 1),
        "domain_hyphens": float(p["domain"].count("-")),
        "domain_vowel_ratio": vowels / max(len(p["domain"]), 1),
        "host_entropy": _entropy(host),
        "path_entropy": _entropy(path),
        "url_entropy": _entropy(full),
        "longest_token": float(max((len(t) for t in tokens), default=0)),
        "n_tokens": float(len(tokens)),
        "avg_token_len": float(sum(len(t) for t in tokens) / max(len(tokens), 1)),
        "n_keywords": float(kw_hits),
        "kw_in_host": float(any(k in host for k in KEYWORDS)),
        "n_brands_offdomain": float(len(imp)),
        "brand_impersonation": float(bool(imp)),
        "typosquat": float(squat is not None),
        "is_known_brand_domain": float(is_legit_brand_domain(p["registered"])),
        "domain_in_path": float(bool(re.search(r"[a-z0-9-]+\.(com|net|org|in|co|io)\b", path_low))),
        "path_has_exec": float(path_low.endswith(EXEC_EXT)),
        "path_ext_php": float(path_low.endswith((".php", ".asp", ".aspx", ".jsp"))),
        "double_slash_path": float("//" in path),
        "repeated_char_run": float(max((len(m.group(0)) for m in re.finditer(r"(.)\1+", low_full)), default=1)),
    }


URL_FEATURE_NAMES: list[str] = list(extract_url_features("http://example.com/").keys())

# Plain-English meaning of each feature, used by the dashboard's explanations.
URL_FEATURE_DOC: dict[str, str] = {
    "url_len": "Total length of the URL (phishing URLs tend to be long)",
    "host_len": "Length of the host name",
    "path_len": "Length of the path after the domain",
    "query_len": "Length of the ?query string",
    "domain_len": "Length of the main domain name",
    "n_dots": "Number of dots in the URL",
    "n_hyphens": "Number of hyphens in the URL",
    "n_underscores": "Number of underscores in the URL",
    "n_slashes": "Number of / segments in the path",
    "n_digits": "Number of digits in the URL",
    "digit_ratio": "Share of characters that are digits",
    "letter_ratio": "Share of characters that are letters",
    "n_special": "Number of non-alphanumeric characters",
    "n_params": "Number of query parameters",
    "n_pct_encoded": "Number of %-encoded characters (can hide the real text)",
    "n_non_ascii": "Non-ASCII characters (look-alike letters)",
    "has_at": "Contains '@' (browser ignores everything before it)",
    "has_ip_host": "Uses a raw IP address instead of a domain name",
    "has_punycode": "Internationalised domain (xn--), often used for look-alike domains",
    "is_https": "Uses HTTPS",
    "nonstd_port": "Uses an unusual network port",
    "n_subdomains": "Number of sub-domain levels",
    "n_host_labels": "Number of dot-separated parts in the host",
    "has_www": "Starts with www",
    "tld_len": "Length of the top-level domain",
    "tld_suspicious": "Top-level domain often abused by attackers (.top, .xyz, ...)",
    "is_shortener": "Link-shortening service hides the real destination",
    "host_digit_ratio": "Share of digits in the host name",
    "domain_hyphens": "Hyphens inside the main domain name",
    "domain_vowel_ratio": "Vowel share of the domain (random-looking names score low)",
    "host_entropy": "Randomness of the host name",
    "path_entropy": "Randomness of the path",
    "url_entropy": "Randomness of the whole URL",
    "longest_token": "Longest word-like chunk in the URL",
    "n_tokens": "Number of word-like chunks in the URL",
    "avg_token_len": "Average chunk length",
    "n_keywords": "Sensitive words such as login, verify, secure, account",
    "kw_in_host": "Sensitive word placed inside the host name",
    "n_brands_offdomain": "Number of brand names used on a domain that is not theirs",
    "brand_impersonation": "A well-known brand name appears in the sub-domain/path of an unrelated domain",
    "typosquat": "Domain name is a near-copy of a well-known brand",
    "is_known_brand_domain": "Domain belongs to a well-known brand",
    "domain_in_path": "Another domain name is written inside the path",
    "path_has_exec": "Path points to an executable/installer file",
    "path_ext_php": "Path points to a server script (.php/.asp)",
    "double_slash_path": "Contains '//' inside the path (redirect trick)",
    "repeated_char_run": "Longest run of the same repeated character",
}
