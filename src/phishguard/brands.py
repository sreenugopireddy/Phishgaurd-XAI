"""Brand knowledge used for impersonation / typosquatting detection.

Maps a brand token to the registered domains that legitimately belong to it.
This is a small, hand-curated seed list; extend it for your target region.
"""
from __future__ import annotations

import re

BRANDS: dict[str, tuple[str, ...]] = {
    "paypal": ("paypal.com", "paypal.me"),
    "apple": ("apple.com", "icloud.com"),
    "icloud": ("icloud.com", "apple.com"),
    "google": ("google.com", "gmail.com", "youtube.com", "goo.gl", "google.co.in"),
    "gmail": ("gmail.com", "google.com"),
    "microsoft": ("microsoft.com", "live.com", "office.com", "microsoftonline.com", "outlook.com", "windows.com"),
    "office365": ("office.com", "microsoft.com", "microsoftonline.com"),
    "outlook": ("outlook.com", "live.com", "office.com", "microsoft.com"),
    "onedrive": ("onedrive.com", "live.com", "microsoft.com", "sharepoint.com"),
    "sharepoint": ("sharepoint.com", "microsoft.com"),
    "amazon": ("amazon.com", "amazon.in", "amazon.co.uk", "amazon.de", "amazonaws.com", "amazon.co.jp"),
    "netflix": ("netflix.com",),
    "facebook": ("facebook.com", "fb.com", "meta.com"),
    "instagram": ("instagram.com",),
    "whatsapp": ("whatsapp.com", "whatsapp.net"),
    "linkedin": ("linkedin.com",),
    "twitter": ("twitter.com", "x.com"),
    "dropbox": ("dropbox.com",),
    "adobe": ("adobe.com",),
    "docusign": ("docusign.com", "docusign.net"),
    "wellsfargo": ("wellsfargo.com",),
    "chase": ("chase.com", "jpmorganchase.com"),
    "bankofamerica": ("bankofamerica.com",),
    "citibank": ("citibank.com", "citi.com"),
    "hsbc": ("hsbc.com", "hsbc.co.in", "hsbc.co.uk"),
    "paytm": ("paytm.com",),
    "phonepe": ("phonepe.com",),
    "flipkart": ("flipkart.com",),
    "icici": ("icicibank.com", "icici.com"),
    "hdfc": ("hdfcbank.com", "hdfc.com"),
    "sbi": ("sbi.co.in", "onlinesbi.sbi", "onlinesbi.com"),
    "axisbank": ("axisbank.com",),
    "irctc": ("irctc.co.in",),
    "aadhaar": ("uidai.gov.in",),
    "incometax": ("incometax.gov.in", "incometaxindia.gov.in"),
    "dhl": ("dhl.com",),
    "fedex": ("fedex.com",),
    "usps": ("usps.com",),
    "coinbase": ("coinbase.com",),
    "binance": ("binance.com",),
    "metamask": ("metamask.io",),
    "steam": ("steampowered.com", "steamcommunity.com"),
    "yahoo": ("yahoo.com",),
    "telegram": ("telegram.org", "t.me"),
    "spotify": ("spotify.com",),
    "ebay": ("ebay.com",),
    "alibaba": ("alibaba.com", "aliexpress.com"),
    "airtel": ("airtel.in", "airtel.com"),
    "github": ("github.com",),
    "zoom": ("zoom.us",),
    "walmart": ("walmart.com",),
    "bing": ("bing.com", "microsoft.com"),
}

_ALL_LEGIT = {d for ds in BRANDS.values() for d in ds}
_SPLIT = re.compile(r"[^a-z0-9]+")
_LOOKALIKE = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "4": "a", "7": "t", "$": "s"})


def is_legit_brand_domain(registered_domain: str) -> bool:
    return registered_domain in _ALL_LEGIT


def find_brands(text: str) -> list[str]:
    """Brand tokens mentioned in `text` (long tokens by substring, short ones as whole tokens)."""
    text = text.lower()
    tokens = set(_SPLIT.split(text))
    found = []
    for brand in BRANDS:
        if len(brand) >= 5:
            if brand in text:
                found.append(brand)
        elif brand in tokens:
            found.append(brand)
    return found


def impersonated_brands(text: str, registered_domain: str) -> list[str]:
    """Brands named in `text` whose legitimate domains do NOT include `registered_domain`."""
    return [b for b in find_brands(text) if registered_domain not in BRANDS[b]]


def levenshtein(a: str, b: str, limit: int = 3) -> int:
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def typosquat_target(domain_label: str, registered_domain: str) -> str | None:
    """Return the brand that `domain_label` imitates (edit distance <= 2 or digit look-alikes)."""
    if not domain_label or is_legit_brand_domain(registered_domain):
        return None
    cand = {domain_label, domain_label.translate(_LOOKALIKE), domain_label.replace("rn", "m")}
    for brand in BRANDS:
        if len(brand) < 5:
            continue
        max_d = 1 if len(brand) <= 6 else 2
        for c in cand:
            # d == 0 also counts: the brand name on a domain that is not the brand's (paypal.xyz)
            if levenshtein(c, brand, max_d) <= max_d:
                return brand
    return None
