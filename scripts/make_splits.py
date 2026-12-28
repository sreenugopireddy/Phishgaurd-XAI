#!/usr/bin/env python
"""Create train / val / test splits from one unified table.

    python scripts/make_splits.py --input data/processed/phreshphish.parquet --strategy temporal --out-dir data/processed/splits

Strategies
  temporal : oldest 70% -> train, next 10% -> val, newest 20% -> test (needs a `date` column). The realistic setting.
  group    : random split where no registered domain appears in more than one split (stops host memorisation).
  random   : plain stratified shuffle (shown only to quantify how optimistic it is).
A leakage report (domain overlap between train and test) is always printed and saved.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit, train_test_split  # noqa: E402

from phishguard.dataset import read_table  # noqa: E402
from phishguard.features.url import parse_url  # noqa: E402


def split_frame(df: pd.DataFrame, strategy: str, seed: int = 42):
    df = df.copy()
    df["_dom"] = df["url"].map(lambda u: parse_url(u)["registered"])
    if strategy == "temporal":
        if df["date"].isna().all():
            raise SystemExit("temporal split needs a date column")
        df = df.sort_values("date").reset_index(drop=True)
        n = len(df)
        tr, va, te = df.iloc[: int(.7 * n)], df.iloc[int(.7 * n): int(.8 * n)], df.iloc[int(.8 * n):]
    elif strategy == "group":
        g1 = GroupShuffleSplit(1, test_size=0.2, random_state=seed)
        rest, te_i = next(g1.split(df, groups=df["_dom"]))
        te, rest = df.iloc[te_i], df.iloc[rest]
        g2 = GroupShuffleSplit(1, test_size=1 / 8, random_state=seed)
        tr_i, va_i = next(g2.split(rest, groups=rest["_dom"]))
        tr, va = rest.iloc[tr_i], rest.iloc[va_i]
    else:
        tr, rest = train_test_split(df, test_size=0.3, stratify=df["label"], random_state=seed)
        va, te = train_test_split(rest, test_size=2 / 3, stratify=rest["label"], random_state=seed)
    return tr, va, te


def leakage(tr, te) -> dict:
    a, b = set(tr["_dom"]), set(te["_dom"])
    share = float(te["_dom"].isin(a).mean())
    return {"train_domains": len(a), "test_domains": len(b), "shared_domains": len(a & b),
            "test_rows_on_train_domains": round(share, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--strategy", choices=["temporal", "group", "random"], default="temporal")
    ap.add_argument("--out-dir", default="data/processed/splits")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    df = read_table(a.input)
    tr, va, te = split_frame(df, a.strategy, a.seed)
    out = Path(a.out_dir) / a.strategy
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part.drop(columns=["_dom"]).to_parquet(out / f"{name}.parquet", index=False)
        d = part["date"]
        rng = f", {d.min():%Y-%m-%d} .. {d.max():%Y-%m-%d}" if d.notna().any() else ""
        print(f"{name:5s} {len(part):>8,} rows, {part.label.mean():.1%} phishing{rng}")
    rep = leakage(tr, te)
    print("leakage report:", rep)
    (out / "leakage.json").write_text(json.dumps(rep, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
