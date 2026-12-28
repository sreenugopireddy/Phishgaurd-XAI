#!/usr/bin/env python
"""Train the hybrid model.

    python scripts/train.py --train data/processed/splits/temporal/train.parquet \
                            --val   data/processed/splits/temporal/val.parquet --out models --n-jobs 4
    python scripts/train.py ... --adv-train --out models_adv      # adversarially augmented variant
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from phishguard.dataset import featurize, load_featurized, Frame  # noqa: E402
from phishguard.models import PhishGuard  # noqa: E402
from phishguard.robustness import HTML_PERTURBATIONS, combined  # noqa: E402


def augment(df: pd.DataFrame, frac: float, seed: int = 1, hold_out: tuple = ()) -> pd.DataFrame:
    """Adversarial augmentation: perturbed copies of BOTH classes (so 'looks perturbed' is not a shortcut)."""
    rng = random.Random(seed)
    take = df.sample(frac=frac, random_state=seed)
    rows = []
    for _, r in take.iterrows():
        html = r["html"]
        if isinstance(html, str) and len(html) > 100 and rng.random() < 0.5:
            pool = [fn for n, fn in HTML_PERTURBATIONS.items() if n not in hold_out]
            if pool:
                html = rng.choice(pool)(html, rng)
        rows.append({"url": combined(r["url"], rng, hold_out), "label": r["label"], "html": html, "date": r["date"], "source": "aug"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=None, help="subsample train rows (quick experiments)")
    ap.add_argument("--adv-train", action="store_true")
    ap.add_argument("--aug-frac", type=float, default=0.3)
    ap.add_argument("--hold-out", default="", help="comma-separated perturbation names NOT used in augmentation "
                    "(so robustness on them is measured on unseen attacks), e.g. homoglyph,tld_swap,drop_title")
    ap.add_argument("--fast", action="store_true", help="fewer trees/folds for a quick demo run")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    print("featurising train ...")
    df_tr, tr = load_featurized(a.train, a.n_jobs, not a.no_cache, a.max_rows)
    print("featurising val ...")
    _, va = load_featurized(a.val, a.n_jobs, not a.no_cache)
    if a.adv_train:
        hold = tuple(x for x in a.hold_out.split(",") if x)
        aug = augment(df_tr, a.aug_frac, hold_out=hold)
        print(f"adversarial augmentation: +{len(aug):,} perturbed rows")
        tr = Frame.concat(tr, featurize(aug, n_jobs=a.n_jobs))
    params = dict(n_estimators=120) if a.fast else {}
    model = PhishGuard(gbm_params=params, n_folds=3 if a.fast else 5)
    model.fit(tr, va)
    model.info["adv_train"] = bool(a.adv_train)
    model.info["aug_holdout"] = [x for x in a.hold_out.split(",") if x]
    model.info["train_file"] = str(a.train)
    model.save(a.out)
    print(json.dumps({k: model.info[k] for k in ("trained_rows", "rows_with_html", "has_content_models", "train_seconds")}, indent=1))
    print("policy (fast):", model.policy["fast"])
    if model.has_content:
        print("policy (full):", model.policy["full"])
    print(f"model saved -> {a.out}/")


if __name__ == "__main__":
    main()
