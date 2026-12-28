#!/usr/bin/env python
"""Collect a FRESH, time-stamped phishing/benign dataset from free feeds, then crawl the pages (static, sandboxed).

    python scripts/collect_fresh.py feeds  --max-phish 3000 --max-benign 3000     # run daily for 1-2 weeks
    python scripts/collect_fresh.py crawl  --workers 16                           # run right after `feeds` (pages die fast)
    python scripts/collect_fresh.py build  --out data/processed/fresh.parquet

Sources: OpenPhish community feed, Phishing.Database (GitHub), PhishTank (optional --phishtank-key), Tranco top sites.
Each URL keeps its `first_seen` date, which gives you a genuine future test set (train on PhreshPhish, test on data
collected AFTER it).

SAFETY: this downloads real phishing pages. Run it in a VM/container, never in your daily browser profile. The crawler
only fetches HTML (no JavaScript, no forms submitted) and refuses private/local addresses.
Caveat: Tranco gives site home pages, which are easier than a typical benign page; mix in deeper benign pages from other sources if possible.
"""
import argparse
import csv
import gzip
import io
import random
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from phishguard.config import FRESH_DIR, MAX_HTML_CHARS  # noqa: E402
from phishguard.dataset import clean_frame  # noqa: E402
from phishguard.fetcher import fetch_page  # noqa: E402

QUEUE = FRESH_DIR / "queue.csv"
SHARDS = FRESH_DIR / "shards"
UA = {"User-Agent": "PhishGuardResearch/0.1"}


def get(url: str, timeout: int = 60) -> bytes:
    r = requests.get(url, headers=UA, timeout=timeout)
    r.raise_for_status()
    return r.content


def load_queue() -> pd.DataFrame:
    if QUEUE.exists():
        return pd.read_csv(QUEUE)
    return pd.DataFrame(columns=["url", "label", "first_seen", "source"])


def cmd_feeds(a):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    new: list[dict] = []
    def add(urls, label, source, cap):
        urls = [u.strip() for u in urls if u.strip().startswith(("http://", "https://"))]
        random.Random(0).shuffle(urls)
        for u in urls[:cap]:
            new.append({"url": u, "label": label, "first_seen": now, "source": source})
        print(f"  {source}: {min(len(urls), cap):,} of {len(urls):,} URLs")
    feeds = [("openphish", "https://openphish.com/feed.txt")]
    feeds.append(("phishing.database", "https://raw.githubusercontent.com/mitchellkrogza/Phishing.Database/master/phishing-links-ACTIVE.txt"))
    for name, url in feeds:
        try:
            add(get(url).decode("utf-8", "ignore").splitlines(), 1, name, a.max_phish)
        except Exception as e:
            print(f"  {name}: FAILED ({e})")
    if a.phishtank_key:
        try:
            raw = get(f"https://data.phishtank.com/data/{a.phishtank_key}/online-valid.csv.gz")
            df = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
            add(df["url"].tolist(), 1, "phishtank", a.max_phish)
        except Exception as e:
            print(f"  phishtank: FAILED ({e})")
    try:
        z = zipfile.ZipFile(io.BytesIO(get("https://tranco-list.eu/top-1m.csv.zip", 120)))
        rows = list(csv.reader(io.TextIOWrapper(z.open(z.namelist()[0]), "utf-8")))
        doms = [r[1] for r in rows[: a.tranco_top]]
        random.Random(int(now.replace("-", ""))).shuffle(doms)
        add([f"https://{d}/" for d in doms], 0, "tranco", a.max_benign)
    except Exception as e:
        print(f"  tranco: FAILED ({e})")
    q = pd.concat([load_queue(), pd.DataFrame(new)]).drop_duplicates("url")
    FRESH_DIR.mkdir(parents=True, exist_ok=True)
    q.to_csv(QUEUE, index=False)
    print(f"queue now holds {len(q):,} URLs -> {QUEUE}")


def crawled_urls() -> set:
    done = set()
    for f in SHARDS.glob("*.parquet"):
        done |= set(pd.read_parquet(f, columns=["url"])["url"])
    return done


def cmd_crawl(a):
    q = load_queue()
    todo = q[~q["url"].isin(crawled_urls())]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"crawling {len(todo):,} pages with {a.workers} workers ...")
    SHARDS.mkdir(parents=True, exist_ok=True)
    rows, ok = [], 0
    def work(r):
        fr = fetch_page(r.url)
        return r, fr
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, r) for r in todo.itertuples()]
        for i, f in enumerate(as_completed(futs), 1):
            r, fr = f.result()
            if fr.ok and len(fr.html) > 200:
                ok += 1
                rows.append({"url": r.url, "label": r.label, "html": fr.html[:MAX_HTML_CHARS],
                             "date": r.first_seen, "source": r.source})
            if i % 200 == 0:
                print(f"  {i:,}/{len(todo):,} done, {ok:,} pages alive")
    if rows:
        out = SHARDS / f"shard_{datetime.now():%Y%m%d_%H%M%S}.parquet"
        pd.DataFrame(rows).to_parquet(out, index=False)
        print(f"saved {len(rows):,} live pages -> {out}")
    else:
        print("no live pages fetched")


def cmd_build(a):
    parts = [pd.read_parquet(f) for f in sorted(SHARDS.glob("*.parquet"))]
    if not parts:
        raise SystemExit("no shards yet - run `crawl` first")
    df = clean_frame(pd.concat(parts))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} rows ({df.label.mean():.1%} phishing), {df.date.min():%Y-%m-%d} .. {df.date.max():%Y-%m-%d} -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feeds")
    f.add_argument("--max-phish", type=int, default=3000)
    f.add_argument("--max-benign", type=int, default=3000)
    f.add_argument("--tranco-top", type=int, default=100000)
    f.add_argument("--phishtank-key", default=None)
    f.set_defaults(fn=cmd_feeds)
    c = sub.add_parser("crawl")
    c.add_argument("--workers", type=int, default=16)
    c.add_argument("--limit", type=int, default=None)
    c.set_defaults(fn=cmd_crawl)
    b = sub.add_parser("build")
    b.add_argument("--out", default="data/processed/fresh.parquet")
    b.set_defaults(fn=cmd_build)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
