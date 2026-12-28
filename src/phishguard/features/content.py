"""Page-content features extracted from raw HTML (static analysis only; no JavaScript is executed)."""
from __future__ import annotations

import re
from functools import lru_cache
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup

from ..brands import impersonated_brands
from ..config import MAX_HTML_CHARS, MAX_TEXT_CHARS
from .url import _extract, parse_url

LOGIN_WORDS = (
    "sign in", "log in", "login", "password", "username", "verify your", "account", "e-mail", "email address",
    "credentials", "otp", "pin", "card number", "cvv", "ssn", "security code",
)
URGENCY_WORDS = (
    "suspended", "urgent", "immediately", "within 24", "unusual activity", "unauthorized", "confirm your identity",
    "will be closed", "limited", "expire", "action required", "verify now", "locked", "restricted",
)
_RIGHT_CLICK = re.compile(r"contextmenu|event\.button\s*==\s*2|which\s*==\s*3|button\s*==\s*2", re.I)
_OBF = re.compile(r"eval\(|atob\(|unescape\(|fromCharCode|document\.write\(|\\x[0-9a-f]{2}|\\u00[0-9a-f]{2}", re.I)
_NULL_HREF = ("#", "javascript:", "about:blank", "void(0)")
_URLISH = re.compile(r"^(https?://)?([a-z0-9-]+\.)+[a-z]{2,}(/\S*)?$", re.I)


@lru_cache(maxsize=100_000)
def _reg(host: str) -> str:
    e = _extract(host)
    return ".".join(p for p in (e.domain, e.suffix) if p)


def _host_reg(u: str) -> str:
    try:
        h = (urlsplit(u).hostname or "").lower()
    except ValueError:
        return ""
    return _reg(h) if h else ""


def _empty_action(a: str | None) -> bool:
    a = (a or "").strip().lower()
    return a in ("", "#", "about:blank") or a.startswith("javascript:")


def analyze_html(html: str, url: str) -> tuple[dict[str, float], str, dict]:
    """Return (features, text_blob, summary). `summary` is human-readable evidence for the dashboard."""
    html = (html or "")[:MAX_HTML_CHARS]
    parts = parse_url(url)
    page_reg = parts["registered"]
    soup = BeautifulSoup(html, "lxml") if html else BeautifulSoup("", "lxml")

    title = (soup.title.get_text(" ", strip=True) if soup.title else "")[:300]
    for t in soup(["script", "style", "noscript", "template"]):
        if t.name != "script":
            t.decompose()
    scripts = soup.find_all("script")
    inline_js = " ".join((s.string or "") for s in scripts if not s.get("src"))[:300_000]
    for s in scripts:
        s.extract()
    text = soup.get_text(" ", strip=True)
    text_low = text.lower()

    forms = soup.find_all("form")
    inputs = soup.find_all("input")
    pw = [i for i in inputs if (i.get("type") or "").lower() == "password"]
    hidden = [i for i in inputs if (i.get("type") or "").lower() == "hidden"]
    ext_actions, null_actions, http_actions, mailto = 0, 0, 0, 0
    action_domains: list[str] = []
    for f in forms:
        a = f.get("action")
        if _empty_action(a):
            null_actions += 1
            continue
        absu = urljoin(parts["url"], a)
        if absu.lower().startswith("mailto:"):
            mailto += 1
        reg = _host_reg(absu)
        if reg and reg != page_reg:
            ext_actions += 1
            action_domains.append(reg)
        if absu.lower().startswith("http://") and parts["scheme"] == "https":
            http_actions += 1

    anchors = soup.find_all("a", href=True)
    ext_links, null_links, self_links, anchor_mismatch = 0, 0, 0, 0
    ext_domains: set[str] = set()
    for a in anchors:
        href = a["href"].strip()
        hl = href.lower()
        if hl.startswith(_NULL_HREF) or hl == "":
            null_links += 1
            continue
        if hl.startswith("#"):
            self_links += 1
            continue
        if hl.startswith(("mailto:", "tel:")):
            continue
        reg = _host_reg(urljoin(parts["url"], href))
        if reg and reg != page_reg:
            ext_links += 1
            ext_domains.add(reg)
        label = a.get_text(" ", strip=True)
        if label and _URLISH.match(label) and reg and _host_reg("http://" + label.split("//")[-1]) not in ("", reg):
            anchor_mismatch += 1
    n_links = max(len(anchors), 1)

    imgs = soup.find_all("img", src=True)
    ext_imgs = sum(1 for i in imgs if (_host_reg(urljoin(parts["url"], i["src"])) not in ("", page_reg)))
    data_uris = sum(1 for i in imgs if i["src"].startswith("data:"))
    sscripts = [s for s in scripts if s.get("src")]
    ext_scripts = sum(1 for s in sscripts if (_host_reg(urljoin(parts["url"], s["src"])) not in ("", page_reg)))
    css = [l for l in soup.find_all("link", href=True) if "stylesheet" in " ".join(l.get("rel") or [])]
    ext_css = sum(1 for l in css if (_host_reg(urljoin(parts["url"], l["href"])) not in ("", page_reg)))
    iframes = soup.find_all("iframe")
    hidden_iframes = 0
    for fr in iframes:
        st = (fr.get("style") or "").replace(" ", "").lower()
        if "display:none" in st or "visibility:hidden" in st or fr.get("width") in ("0", "1") or fr.get("height") in ("0", "1"):
            hidden_iframes += 1
    meta_refresh = sum(1 for m in soup.find_all("meta") if (m.get("http-equiv") or "").lower() == "refresh")
    icon = soup.find("link", rel=lambda r: r and "icon" in " ".join(r).lower())
    icon_present = icon is not None and bool(icon.get("href"))
    icon_ext = icon_present and _host_reg(urljoin(parts["url"], icon["href"])) not in ("", page_reg)

    brand_text = f"{title} {text_low[:2000]}"
    imp_brands = impersonated_brands(brand_text, page_reg) if page_reg else []
    title_brand = impersonated_brands(title.lower(), page_reg) if title and page_reg else []
    dom_label = parts["domain"]
    title_has_domain = float(bool(dom_label) and dom_label in re.sub(r"[^a-z0-9]", "", title.lower()))

    login_hits = sum(text_low.count(w) for w in LOGIN_WORDS)
    urgency_hits = sum(text_low.count(w) for w in URGENCY_WORDS)

    feats = {
        "html_len": float(len(html)) ** 0.5,
        "text_len": float(len(text)) ** 0.5,
        "text_ratio": len(text) / max(len(html), 1),
        "has_title": float(bool(title)),
        "title_len": float(len(title)),
        "title_has_domain": title_has_domain,
        "title_brand_mismatch": float(bool(title_brand)),
        "n_forms": float(len(forms)),
        "n_password": float(len(pw)),
        "n_inputs": float(len(inputs)),
        "n_hidden_inputs": float(len(hidden)),
        "form_action_external": float(ext_actions > 0),
        "form_action_null": float(null_actions > 0),
        "form_action_http": float(http_actions > 0),
        "form_mailto": float(mailto > 0),
        "pw_form_external": float(bool(pw) and ext_actions > 0),
        "pw_form_null": float(bool(pw) and null_actions > 0),
        "n_links": float(len(anchors)),
        "ext_link_ratio": ext_links / n_links,
        "null_link_ratio": null_links / n_links,
        "self_link_ratio": self_links / n_links,
        "n_ext_domains": float(len(ext_domains)),
        "anchor_mismatch": float(anchor_mismatch),
        "n_images": float(len(imgs)),
        "ext_img_ratio": ext_imgs / max(len(imgs), 1),
        "data_uri_images": float(data_uris),
        "n_scripts": float(len(scripts)),
        "ext_script_ratio": ext_scripts / max(len(sscripts), 1),
        "inline_js_len": float(len(inline_js)) ** 0.5,
        "ext_css_ratio": ext_css / max(len(css), 1),
        "n_iframes": float(len(iframes)),
        "hidden_iframes": float(hidden_iframes),
        "meta_refresh": float(meta_refresh),
        "icon_present": float(icon_present),
        "icon_external": float(icon_ext),
        "right_click_disabled": float(bool(_RIGHT_CLICK.search(html))),
        "status_bar_tricks": float("window.status" in html),
        "popups": float(len(re.findall(r"window\.open\(", inline_js))),
        "obfuscation_hits": float(len(_OBF.findall(inline_js))),
        "brand_in_text_offdomain": float(len(imp_brands)),
        "login_word_hits": float(login_hits),
        "urgency_word_hits": float(urgency_hits),
        "login_without_brand_domain": float(bool(pw) and bool(imp_brands)),
        "empty_page": float(len(text) < 50),
    }
    summary = {
        "title": title,
        "n_forms": len(forms),
        "n_password_fields": len(pw),
        "form_action_domains": sorted(set(action_domains)),
        "external_link_domains": sorted(ext_domains)[:15],
        "n_links": len(anchors),
        "n_iframes": len(iframes),
        "hidden_iframes": hidden_iframes,
        "brands_named_offdomain": imp_brands,
        "text_preview": text[:400],
    }
    blob = f"{title} {text}"[:MAX_TEXT_CHARS].lower()
    return feats, blob, summary


CONTENT_FEATURE_NAMES: list[str] = list(analyze_html("<html></html>", "http://example.com")[0].keys())

CONTENT_FEATURE_DOC: dict[str, str] = {
    "html_len": "Size of the page source",
    "text_len": "Amount of visible text",
    "text_ratio": "Visible text compared with markup (phishing kits are often image/markup heavy)",
    "has_title": "Page has a title",
    "title_len": "Length of the page title",
    "title_has_domain": "Page title mentions the site's own domain name",
    "title_brand_mismatch": "Title names a famous brand that does not own this domain",
    "n_forms": "Number of forms on the page",
    "n_password": "Number of password fields",
    "n_inputs": "Number of input fields",
    "n_hidden_inputs": "Number of hidden input fields",
    "form_action_external": "A form sends data to a different domain",
    "form_action_null": "A form has an empty / '#' / javascript action",
    "form_action_http": "A form on an HTTPS page submits over plain HTTP",
    "form_mailto": "A form sends data by e-mail",
    "pw_form_external": "A password form sends data to a different domain",
    "pw_form_null": "A password form has an empty or javascript action",
    "n_links": "Number of links",
    "ext_link_ratio": "Share of links that leave the site",
    "null_link_ratio": "Share of dead links (#, javascript:void)",
    "self_link_ratio": "Share of links that point to the same page",
    "n_ext_domains": "Number of distinct outside domains linked",
    "anchor_mismatch": "Link text shows one address but points to another",
    "n_images": "Number of images",
    "ext_img_ratio": "Share of images loaded from other domains",
    "data_uri_images": "Images embedded directly in the page",
    "n_scripts": "Number of scripts",
    "ext_script_ratio": "Share of scripts loaded from other domains",
    "inline_js_len": "Amount of inline JavaScript",
    "ext_css_ratio": "Share of stylesheets loaded from other domains",
    "n_iframes": "Number of iframes",
    "hidden_iframes": "Invisible iframes",
    "meta_refresh": "Page auto-redirects with a meta-refresh tag",
    "icon_present": "Page declares a favicon",
    "icon_external": "Favicon is loaded from another domain",
    "right_click_disabled": "Right-click is blocked to stop inspection",
    "status_bar_tricks": "Script changes the browser status bar",
    "popups": "Script opens pop-up windows",
    "obfuscation_hits": "Obfuscated JavaScript patterns (eval, atob, unescape...)",
    "brand_in_text_offdomain": "Page text names famous brands that do not own this domain",
    "login_word_hits": "Login / credential words in the visible text",
    "urgency_word_hits": "Urgent or threatening wording in the visible text",
    "login_without_brand_domain": "Password page that names a brand it does not belong to",
    "empty_page": "Almost no visible text",
}
