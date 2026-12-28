#!/usr/bin/env python
"""How optimistic is a random split? Train the URL-only GBM under random / domain-grouped / temporal splits.

    python scripts/split_study.py --input data/processed/phreshphish.parquet --out results/split_study.json

Reports ROC-AUC / PR-AUC / F1 per strategy and the domain overlap between train and test. The gap between `random`
and `temporal` is a ready-made paper result about evaluation validity.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lightgbm as lgb  # noqa: E402

from make_splits import leakage, split_frame  # noqa: E402
from phishguard.dataset import featurize, read_table  # noqa: E402
from phishguard.metrics import summarize  # noqa: E402
from phishguard.models import GBM_PARAMS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--out", default="results/split_study.json")
ap.add_argument("--max-rows", type=int, default=200000)
a = ap.parse_args()
df = read_table(a.input)
if len(df) > a.max_rows:
    df = df.sample(a.max_rows, random_state=42)
res = {}
for strat in ("random", "group", "temporal"):
    if strat == "temporal" and df["date"].isna().all():
        continue
    tr, va, te = split_frame(df, strat)
    ftr, fte = featurize(tr, use_html=False), featurize(te, use_html=False)
    m = lgb.LGBMClassifier(**GBM_PARAMS).fit(ftr.Xu, ftr.y)
    res[strat] = {**summarize(fte.y, m.predict_proba(fte.Xu)[:, 1]), "leakage": leakage(tr, te)}
    print(strat, {k: res[strat][k] for k in ("roc_auc", "pr_auc", "f1")}, res[strat]["leakage"])
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(res, indent=2))
print("saved", a.out)
