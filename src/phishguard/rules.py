"""Transparent rule engine: human-readable evidence that complements the ML score.

Each rule returns an id, a severity, a plain-English title and the concrete detail that triggered it.
The rule score combines hits as 1 - prod(1 - w) so independent evidence accumulates but never exceeds 1.
"""
from __future__ import annotations

from .brands import impersonated_brands, typosquat_target
from .features.url import KEYWORDS, SHORTENERS, SUSPICIOUS_TLDS

SEVERITY_WEIGHT = {"info": 0.0, "low": 0.05, "medium": 0.15, "high": 0.35, "critical": 0.60}


def _hit(rid: str, sev: str, title: str, detail: str = "", why: str = "") -> dict:
    return {"id": rid, "severity": sev, "title": title, "detail": detail, "why": why}


def evaluate_rules(parts: dict, url_f: dict, content_f: dict | None = None,
                   summary: dict | None = None, fetch_meta: dict | None = None) -> list[dict]:
    hits: list[dict] = []
    host, reg = parts["host"], parts["registered"]
    low = parts["url"].lower()

    # ---------------- URL rules ----------------
    if url_f["has_ip_host"]:
        hits.append(_hit("U01", "medium", "Raw IP address used as the site name", host,
                         "Legitimate services almost always use a registered domain name."))
    if parts["userinfo"]:
        hits.append(_hit("U02", "high", "URL contains '@'", parts["url"][:80],
                         "Browsers ignore everything before '@', so attackers hide the real host after it."))
    if url_f["has_punycode"]:
        hits.append(_hit("U03", "medium", "Internationalised (punycode) domain", host,
                         "Can render as look-alike letters of a famous brand."))
    imp = impersonated_brands(f"{parts['subdomain']} {parts['path']} {parts['query']}".lower(), reg)
    if imp:
        hits.append(_hit("U04", "high", f"Brand name '{imp[0]}' used on an unrelated domain", f"actual domain: {reg}",
                         "The brand appears in the sub-domain or path, but the domain is owned by someone else."))
    squat = typosquat_target(parts["domain"], reg)
    if squat:
        hits.append(_hit("U05", "high", f"Domain imitates '{squat}'", f"'{parts['domain']}' is a near-copy",
                         "Typo-squatting: one or two characters changed or swapped for look-alikes."))
    if url_f["tld_suspicious"]:
        hits.append(_hit("U06", "low", f"Top-level domain .{parts['suffix'].split('.')[-1]} is frequently abused", reg,
                         "Cheap or free TLDs are over-represented in phishing feeds."))
    if url_f["n_subdomains"] >= 4:
        hits.append(_hit("U07", "low", "Unusually deep sub-domain nesting", parts["subdomain"],
                         "Long sub-domain chains hide the real domain on small screens."))
    if reg in SHORTENERS:
        hits.append(_hit("U08", "medium", "Link-shortening service", reg, "The real destination is hidden."))
    if parts["scheme"] != "https":
        hits.append(_hit("U09", "low", "Connection is not encrypted (HTTP)", "", "Credentials would travel in clear text."))
    if url_f["n_keywords"] >= 3:
        hits.append(_hit("U10", "medium", "Several credential-related words in the URL",
                         ", ".join(k for k in KEYWORDS if k in low)[:80], "Keyword stuffing such as login+verify+secure."))
    if url_f["nonstd_port"]:
        hits.append(_hit("U11", "low", "Unusual network port", str(parts["port"]), ""))
    if url_f["path_has_exec"]:
        hits.append(_hit("U12", "high", "Link points to an executable / installer file", parts["path"][-60:], "Possible malware download."))
    if url_f["url_len"] > 120:
        hits.append(_hit("U13", "info", "Very long URL", f"{int(url_f['url_len'])} characters", ""))

    # ---------------- content rules ----------------
    if content_f is not None:
        s = summary or {}
        if content_f["pw_form_external"]:
            hits.append(_hit("C01", "critical", "Password form sends data to a different domain",
                             ", ".join(s.get("form_action_domains", [])) or "external", "Typical credential-harvesting behaviour."))
        elif content_f["pw_form_null"]:
            hits.append(_hit("C02", "medium", "Password form has an empty or script-only action", "",
                             "Data is handled by JavaScript or a hidden endpoint."))
        if content_f["form_action_http"]:
            hits.append(_hit("C03", "high", "Form on an HTTPS page submits over plain HTTP", "", "Data leaves the page unencrypted."))
        if content_f["login_without_brand_domain"] or content_f["title_brand_mismatch"]:
            b = ", ".join(s.get("brands_named_offdomain", [])[:3])
            hits.append(_hit("C04", "high", "Page claims to be a brand it does not belong to", b,
                             "Page title/text names a famous brand but the domain is not theirs."))
        if content_f["hidden_iframes"]:
            hits.append(_hit("C05", "medium", "Invisible iframe embedded in page", "", "Used to load content or track victims silently."))
        if content_f["obfuscation_hits"] >= 3:
            hits.append(_hit("C06", "medium", "Obfuscated JavaScript", f"{int(content_f['obfuscation_hits'])} patterns", "eval/atob/unescape hide the real code."))
        if content_f["right_click_disabled"]:
            hits.append(_hit("C07", "low", "Right-click is disabled", "", "Stops victims and analysts from inspecting the page."))
        if content_f["meta_refresh"]:
            hits.append(_hit("C08", "low", "Automatic redirect via meta-refresh", "", ""))
        if content_f["n_password"] and content_f["urgency_word_hits"] >= 2:
            hits.append(_hit("C09", "low", "Urgent / threatening wording next to a login form", "", "Social-engineering pressure."))
        if content_f["anchor_mismatch"]:
            hits.append(_hit("C10", "medium", "Link text shows one address but points elsewhere", f"{int(content_f['anchor_mismatch'])} link(s)", ""))
        if content_f["n_links"] >= 5 and content_f["null_link_ratio"] > 0.6:
            hits.append(_hit("C11", "low", "Most links are dead ('#' / javascript:)", "", "Cloned pages often keep placeholders."))
        if content_f["ext_img_ratio"] > 0.8 and content_f["n_images"] >= 3:
            hits.append(_hit("C12", "low", "Images are loaded from other domains", "", "Content copied from the real site."))

    # ---------------- fetch-time rules ----------------
    if fetch_meta and fetch_meta.get("ok"):
        if fetch_meta.get("tls_invalid"):
            hits.append(_hit("F01", "medium", "HTTPS certificate failed validation", "", ""))
        fu = fetch_meta.get("final_url", "")
        if fu:
            from .features.url import parse_url
            fr = parse_url(fu)["registered"]
            if fr and reg and fr != reg:
                hits.append(_hit("F02", "medium", "Redirects to a different domain", f"{reg} -> {fr}", ""))
        if fetch_meta.get("n_redirects", 0) >= 3:
            hits.append(_hit("F03", "low", "Long redirect chain", f"{fetch_meta['n_redirects']} hops", ""))
    return hits


def rule_score(hits: list[dict]) -> float:
    p = 1.0
    for h in hits:
        p *= 1.0 - SEVERITY_WEIGHT[h["severity"]]
    return round(1.0 - p, 4)
