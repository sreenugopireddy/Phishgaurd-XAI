#!/usr/bin/env python
"""Generate a SYNTHETIC demo dataset (URLs + HTML) so you can try the whole pipeline in a minute.

!! This is toy data. Scores on it are meaningless and MUST NOT appear in the paper. !!
It exists to smoke-test training, evaluation and the dashboard before you download the real datasets.

    python scripts/make_demo_data.py --n 6000 --out data/processed/demo.parquet
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

WORDS = ("green leaf city news daily garden coffee travel photo tech blue river stone cloud pixel craft bakery studio "
         "forest market sports music health learn code book art home farm ocean solar urban design logic yoga atlas "
         "harbor summit maple cedar amber lotus nova orbit pearl quartz").split()
TOPIC = ("community project festival annual report residents volunteer recipe review update guide season local council "
         "players league story interview research students campus museum exhibit weather harvest garden market").split()
BRAND_SITES = {"paypal": "paypal.com", "apple": "apple.com", "microsoft": "microsoft.com", "amazon": "amazon.com",
               "netflix": "netflix.com", "facebook": "facebook.com", "google": "google.com", "dropbox": "dropbox.com",
               "hdfc": "hdfcbank.com", "icici": "icicibank.com", "paytm": "paytm.com", "coinbase": "coinbase.com",
               "metamask": "metamask.io", "phonepe": "phonepe.com", "linkedin": "linkedin.com", "adobe": "adobe.com"}
LATE_BRANDS = ["coinbase", "metamask", "phonepe"]
KW = ["login", "verify", "secure", "account", "update", "signin", "confirm", "billing", "wallet"]
TLD_OK = ["com", "org", "net", "in", "co.uk", "edu", "io", "info"]
TLD_PH_EARLY = ["com", "net", "xyz", "top", "info", "online", "site", "tk"]
TLD_PH_LATE = ["cfd", "sbs", "cyou", "icu", "top", "xyz", "com"]
URGENT = ["Your account has been suspended", "Unusual activity detected", "Action required within 24 hours",
          "Confirm your identity immediately", "Your account will be closed"]


def typo(w, r):
    k = r.randint(0, 3)
    i = r.randrange(1, len(w) - 1)
    if k == 0:
        return w[:i] + w[i + 1:]
    if k == 1:
        return w[:i] + w[i] + w[i:]
    if k == 2:
        return w[:i] + {"o": "0", "l": "1", "e": "3", "a": "4", "i": "1"}.get(w[i], w[i + 1]) + w[i + 1:]
    return w[:i] + w[i + 1] + w[i] + w[i + 2:]


def slug(r, n=3):
    return "-".join(r.choice(WORDS + TOPIC) for _ in range(n))


def benign(r):
    kind = r.random()
    w = r.choice(WORDS) + r.choice(WORDS)
    tld = r.choice(TLD_OK)
    if kind < 0.55:
        return f"https://www.{w}.{tld}/{r.choice(['blog', 'news', 'products', 'about', 'posts'])}/{slug(r)}", w, False
    if kind < 0.70:
        return f"https://accounts.{w}.com/login?next=/home", w, True        # hard negative: login on a legit site
    if kind < 0.85:
        b = r.choice(list(BRAND_SITES.values()))
        return f"https://www.{b}/{r.choice(['signin', 'help', 'account', 'security'])}", b.split(".")[0], True
    return f"http://{w}.{tld}/", w, False


def phish(r, late):
    kind = r.random()
    brand = r.choice(LATE_BRANDS if (late and r.random() < 0.5) else list(BRAND_SITES))
    tld = r.choice(TLD_PH_LATE if late else TLD_PH_EARLY)
    w = r.choice(WORDS) + r.choice(WORDS)
    if kind < 0.18:
        return f"http://{brand}.com.{w}-{r.choice(KW)}.{tld}/{r.choice(KW)}.php", brand
    if kind < 0.33:
        return f"https://{typo(brand, r)}.{r.choice(['com', 'net', tld])}/{r.choice(KW)}", brand
    if kind < 0.43:
        ip = ".".join(str(r.randint(11, 220)) for _ in range(4))
        return f"http://{ip}/{brand}/{r.choice(KW)}.php", brand
    if kind < 0.68:                                                          # compromised, clean-looking host
        return f"https://www.{w}.{r.choice(TLD_OK)}/wp-includes/{r.choice(KW)}/{slug(r, 1)}/index.php", brand
    if kind < 0.80:
        return f"https://secure-{brand}-{r.choice(KW)}-{r.choice(KW)}.{tld}/", brand
    if kind < 0.86:
        return f"http://{brand}.com@{w}.{tld}/{r.choice(KW)}", brand
    return f"https://{w}.{r.choice(TLD_OK)}/{brand}/{r.choice(KW)}", brand


def benign_html(r, url, w, login):
    paras = " ".join(" ".join(r.choice(TOPIC + WORDS) for _ in range(r.randint(18, 35))) + "." for _ in range(r.randint(3, 8)))
    nav = "".join(f'<li><a href="/{slug(r, 1)}">{r.choice(TOPIC)}</a></li>' for _ in range(r.randint(6, 14)))
    ext = '<a href="https://twitter.com/share">Share</a><a href="https://www.facebook.com/x">Facebook</a>' if r.random() < .5 else ""
    form = ""
    if login or r.random() < 0.10:
        form = '<form action="/session" method="post"><input name="user"><input type="password" name="pw"><button>Sign in</button></form>'
    scripts = '<script src="/static/app.js"></script>' + ('<script src="https://www.googletagmanager.com/gtag/js"></script>' if r.random() < .5 else "")
    return (f"<html><head><title>{w.title()} - {slug(r, 2)}</title><link rel='icon' href='/favicon.ico'>"
            f"<link rel='stylesheet' href='/css/site.css'></head><body><nav><ul>{nav}</ul></nav><h1>{w.title()}</h1>"
            f"<p>{paras}</p>{form}{ext}<img src='/img/a.jpg'><img src='/img/b.jpg'>{scripts}<footer>&copy; {w}</footer></body></html>")


def phish_html(r, url, brand):
    hard = r.random() < 0.35
    title = f"{brand.title()} - Log in" if not hard else r.choice(["Sign in", "Verification", "Secure Login", "Account"])
    action = r.choice([f"https://{r.choice(WORDS)}{r.randint(10, 99)}.{r.choice(['tk', 'xyz', 'top'])}/post.php", "#", "post.php", ""]) \
        if not hard else r.choice(["post.php", "login.php", "#"])
    urgent = r.choice(URGENT) if r.random() < .7 else ""
    extras = ""
    if r.random() < .25:
        extras += '<iframe width="0" height="0" src="http://x.tk/t"></iframe>'
    if r.random() < .30:
        extras += "<script>eval(atob('ZG9jdW1lbnQ='));document.oncontextmenu=function(){return false};</script>"
    dead = "".join(f'<a href="#">{r.choice(["Help", "Privacy", "Terms", "Contact"])}</a>' for _ in range(r.randint(2, 5)))
    pw = '<input type="password" name="password">'
    if r.random() < .12:
        pw = '<input type="text" name="password" style="-webkit-text-security:disc">'
    body = (f"<h2>{urgent}</h2><p>Please {r.choice(['sign in', 'verify your account', 'confirm your password'])} to continue. "
            f"Enter your email address and password.</p><form action='{action}' method='post'><input name='email'>{pw}"
            f"<button>Continue</button></form>{dead}{extras}")
    img = f"<img src='https://{brand}-cdn.example-assets.com/logo.png'>" if r.random() < .6 else ""
    return f"<html><head><title>{title}</title></head><body>{img}{body}</body></html>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--phish-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/processed/demo.parquet")
    a = ap.parse_args()
    r = random.Random(a.seed)
    dates = pd.date_range("2025-01-01", "2025-12-31", periods=a.n)
    rows = []
    for d in dates:
        late = d.month >= 7
        if r.random() < a.phish_share:
            url, brand = phish(r, late)
            html = phish_html(r, url, brand) if r.random() > 0.08 else "<html><body>Account suspended. This domain is parked.</body></html>" + " " * 120
            label = 1
        else:
            url, w, login = benign(r)
            html = benign_html(r, url, w, login)
            label = 0
        if r.random() < 0.01:
            label = 1 - label                                           # label noise
        rows.append({"url": url, "label": label, "html": html, "date": d, "source": "demo-synthetic"})
    df = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df.label.mean():.0%} phishing) -> {a.out}   [SYNTHETIC - do not report these numbers]")


if __name__ == "__main__":
    main()
