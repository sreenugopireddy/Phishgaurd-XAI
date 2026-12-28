#!/usr/bin/env python
"""Download PhreshPhish (URL + full HTML + date) from Hugging Face into the unified schema.

    pip install datasets
    python scripts/data_phreshphish.py --max-per-class 40000 --out data/processed/phreshphish.parquet

Needs internet access to huggingface.co. Use --max-per-class to keep the download and feature extraction manageable
(HTML is large). Streaming + shuffle buffer is used, so you do not download the whole dataset.
If you already downloaded parquet files, pass --parquet-dir instead.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from phishguard.config import MAX_HTML_CHARS  # noqa: E402
from phishguard.dataset import clean_frame  # noqa: E402


def rows_from_hf(max_per_class: int, seed: int):
    from datasets import load_dataset
    ds = load_dataset("phreshphish/phreshphish", streaming=True)
    counts = {0: 0, 1: 0}
    for split in ds:
        for r in ds[split].shuffle(seed=seed, buffer_size=5000):
            lab = 1 if str(r["label"]).lower().startswith("phish") else 0
            if counts[lab] >= max_per_class:
                if all(c >= max_per_class for c in counts.values()):
                    return
                continue
            counts[lab] += 1
            yield {"url": r["url"], "label": lab, "html": (r.get("html") or "")[:MAX_HTML_CHARS],
                   "date": r.get("date"), "source": f"phreshphish:{split}"}
            if counts[lab] % 5000 == 0:
                print(f"  label={lab}: {counts[lab]:,}")


def rows_from_parquet(d: Path):
    for f in sorted(d.rglob("*.parquet")):
        df = pd.read_parquet(f)
        df["label"] = df["label"].astype(str).str.lower().str.startswith("phish").astype(int)
        df["html"] = df["html"].astype(str).str[:MAX_HTML_CHARS]
        df["source"] = f"phreshphish:{f.stem}"
        yield from df[["url", "label", "html", "date", "source"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-class", type=int, default=40000)
    ap.add_argument("--parquet-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/processed/phreshphish.parquet")
    a = ap.parse_args()
    src = rows_from_parquet(Path(a.parquet_dir)) if a.parquet_dir else rows_from_hf(a.max_per_class, a.seed)
    df = clean_frame(pd.DataFrame(list(src)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"{len(df):,} rows ({df.label.mean():.1%} phishing), dates {df.date.min()} .. {df.date.max()} -> {a.out}")


if __name__ == "__main__":
    main()
