"""Label-preserving evasion transformations used to stress-test the detector (and to adversarially train it).

URL perturbations imitate things phishers really do: look-alike characters, hyphen/subdomain padding,
benign-looking path junk, TLD swaps, percent-encoding. HTML perturbations hide the strongest page signals.
Every function is deterministic given the RNG, so experiments are reproducible.
"""
from __future__ import annotations

import random
import re
from urllib.parse import urlsplit, urlunsplit

from .features.url import parse_url

_LOOK = {"o": "0", "l": "1", "e": "3", "a": "4", "i": "1", "s": "5"}
_JUNK_WORDS = ["wp-content", "uploads", "2024", "assets", "static", "images", "css", "blog", "news", "cdn", "files", "docs"]
_BENIGN_TEXT = (
    "The city council met on Tuesday to discuss the new community garden project and the upcoming spring festival. "
    "Residents are invited to share feedback, volunteer for planting days and read the annual report on local parks. "
) * 25


def _split(url: str):
    p = parse_url(url)
    return urlsplit(p["url"]), p


def homoglyph(url: str, rng: random.Random) -> str:
    sp, p = _split(url)
    dom = p["domain"]
    if not dom:
        return url
    idx = [i for i, c in enumerate(dom) if c in _LOOK]
    rng.shuffle(idx)
    chars = list(dom)
    for i in idx[:2]:
        chars[i] = _LOOK[chars[i]]
    new_host = sp.netloc.replace(dom, "".join(chars), 1)
    return urlunsplit((sp.scheme, new_host, sp.path, sp.query, sp.fragment))


def subdomain_padding(url: str, rng: random.Random) -> str:
    sp, _ = _split(url)
    pad = rng.choice(["www", "mail", "cdn", "static", "portal", "app", "my"])
    return urlunsplit((sp.scheme, f"{pad}.{sp.netloc}", sp.path, sp.query, sp.fragment))


def path_junk(url: str, rng: random.Random) -> str:
    sp, _ = _split(url)
    junk = "/".join(rng.choice(_JUNK_WORDS) for _ in range(rng.randint(2, 4)))
    path = f"/{junk}{sp.path}" if sp.path else f"/{junk}/index.html"
    return urlunsplit((sp.scheme, sp.netloc, path, sp.query, sp.fragment))


def hyphen_split(url: str, rng: random.Random) -> str:
    sp, p = _split(url)
    d = p["domain"]
    if len(d) < 5:
        return url
    k = rng.randint(2, len(d) - 2)
    return urlunsplit((sp.scheme, sp.netloc.replace(d, d[:k] + "-" + d[k:], 1), sp.path, sp.query, sp.fragment))


def tld_swap(url: str, rng: random.Random) -> str:
    sp, p = _split(url)
    if not p["suffix"]:
        return url
    return urlunsplit((sp.scheme, sp.netloc.replace("." + p["suffix"], "." + rng.choice(["com", "net", "org", "online"]), 1),
                       sp.path, sp.query, sp.fragment))


def percent_encode(url: str, rng: random.Random) -> str:
    sp, _ = _split(url)
    path = "".join(f"%{ord(c):02x}" if c.isalpha() and rng.random() < 0.3 else c for c in sp.path)
    return urlunsplit((sp.scheme, sp.netloc, path, sp.query, sp.fragment))


def benign_query(url: str, rng: random.Random) -> str:
    sp, _ = _split(url)
    q = sp.query + ("&" if sp.query else "") + f"utm_source={rng.choice(['newsletter', 'google', 'twitter'])}&ref=home"
    return urlunsplit((sp.scheme, sp.netloc, sp.path, q, sp.fragment))


def https_upgrade(url: str, rng: random.Random) -> str:
    sp, _ = _split(url)
    return urlunsplit(("https", sp.netloc, sp.path, sp.query, sp.fragment))


def keyword_obfuscate(url: str, rng: random.Random) -> str:
    out = url
    for kw, rep in (("login", "l0gin"), ("signin", "s1gnin"), ("verify", "v3rify"), ("secure", "s3cure"),
                    ("account", "acc0unt"), ("update", "upd4te"), ("password", "passw0rd")):
        out = re.sub(kw, rep, out, flags=re.I)
    return out


URL_PERTURBATIONS = {
    "homoglyph": homoglyph, "subdomain_padding": subdomain_padding, "path_junk": path_junk,
    "hyphen_split": hyphen_split, "tld_swap": tld_swap, "percent_encode": percent_encode,
    "benign_query": benign_query, "https_upgrade": https_upgrade, "keyword_obfuscate": keyword_obfuscate,
}
# Perturbations that must not change a URL's meaning (used for explanation-stability tests)
HARMLESS = {"benign_query": benign_query, "https_upgrade": https_upgrade}


def combined(url: str, rng: random.Random, exclude: tuple = ()) -> str:
    """Apply 2-3 random evasion tricks in sequence (worst-case style attacker). `exclude` = held-out tricks."""
    pool = [n for n in URL_PERTURBATIONS if n not in exclude]
    out = url
    for name in rng.sample(pool, min(len(pool), rng.randint(2, 3))):
        out = URL_PERTURBATIONS[name](out, rng)
    return out


# ---------------------------------------------------------------- HTML perturbations
def pad_benign_text(html: str, rng: random.Random) -> str:
    block = f'<div style="display:none">{_BENIGN_TEXT}</div>'
    return html.replace("</body>", block + "</body>", 1) if "</body>" in html else html + block


def drop_title(html: str, rng: random.Random) -> str:
    return re.sub(r"<title>.*?</title>", "", html, flags=re.I | re.S)


def mask_password_field(html: str, rng: random.Random) -> str:
    return re.sub(r"""type\s*=\s*["']?password["']?""", 'type="text" style="-webkit-text-security:disc"', html, flags=re.I)


HTML_PERTURBATIONS = {"pad_benign_text": pad_benign_text, "drop_title": drop_title, "mask_password_field": mask_password_field}
