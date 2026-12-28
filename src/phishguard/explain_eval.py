"""Quantitative evaluation of explanation quality (beyond showing a SHAP plot).

fidelity   - do the features SHAP calls important really drive the model?  (deletion test vs random deletion)
stability  - do harmless URL edits leave the explanation unchanged?         (top-k Jaccard vs random pairs)
agreement  - when the rule engine fires, does SHAP independently rank the matching feature highly?
"""
from __future__ import annotations

import random

import numpy as np

from .dataset import Frame, featurize
from .features.url import URL_FEATURE_NAMES, extract_url_features, parse_url
from .robustness import HARMLESS
from .rules import evaluate_rules

RULE_TO_FEATURES = {
    "U01": ["has_ip_host"], "U02": ["has_at"], "U03": ["has_punycode"],
    "U04": ["brand_impersonation", "n_brands_offdomain"], "U05": ["typosquat"],
    "U06": ["tld_suspicious"], "U08": ["is_shortener"], "U10": ["n_keywords", "kw_in_host"],
}


def _shap(model, X: np.ndarray) -> np.ndarray:
    return model.url_gbm.booster_.predict(X, pred_contrib=True)[:, :-1]


def fidelity(model, f: Frame, ks=(1, 3, 5), n: int = 1000, seed: int = 0) -> dict:
    """Delete (set to the median) the k most positive SHAP features of correctly flagged phishing URLs."""
    rng = np.random.default_rng(seed)
    X = f.Xu[f.y == 1]
    if len(X) == 0:
        return {}
    X = X[rng.permutation(len(X))[:n]]
    base = model.url_gbm.booster_.predict(X, raw_score=True)
    keep = base > 0
    X, base = X[keep], base[keep]
    if len(X) == 0:
        return {}
    sh = _shap(model, X)
    med = np.median(f.Xu, axis=0)
    out = {"n": int(len(X))}
    for k in ks:
        top = np.argsort(-sh, axis=1)[:, :k]
        Xt = X.copy()
        for i in range(len(X)):
            Xt[i, top[i]] = med[top[i]]
        drop_top = base - model.url_gbm.booster_.predict(Xt, raw_score=True)
        Xr = X.copy()
        for i in range(len(X)):
            cols = rng.choice(X.shape[1], k, replace=False)
            Xr[i, cols] = med[cols]
        drop_rand = base - model.url_gbm.booster_.predict(Xr, raw_score=True)
        out[f"k{k}"] = {"logit_drop_shap_top": round(float(drop_top.mean()), 4),
                        "logit_drop_random": round(float(drop_rand.mean()), 4),
                        "ratio": round(float(drop_top.mean() / max(drop_rand.mean(), 1e-6)), 2)}
    return out


def stability(model, urls: list[str], k: int = 5, n: int = 500, seed: int = 0) -> dict:
    rng = random.Random(seed)
    urls = rng.sample(urls, min(n, len(urls)))

    def topk(us):
        feats = [extract_url_features(u) for u in us]
        X = np.array([[d[c] for c in URL_FEATURE_NAMES] for d in feats], dtype=np.float32)
        return [set(np.argsort(-np.abs(r))[:k]) for r in _shap(model, X)]

    base = topk(urls)
    res = {}
    jac = lambda a, b: len(a & b) / len(a | b)
    for name, fn in HARMLESS.items():
        pert = topk([fn(u, rng) for u in urls])
        res[name] = round(float(np.mean([jac(a, b) for a, b in zip(base, pert)])), 4)
    shuffled = base[:]
    rng.shuffle(shuffled)
    res["random_pair_baseline"] = round(float(np.mean([jac(a, b) for a, b in zip(base, shuffled)])), 4)
    return {"top_k": k, "n": len(urls), "jaccard": res}


def agreement(model, f: Frame, k: int = 5, n: int = 3000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(f))[:n]
    X = f.Xu[idx]
    sh = _shap(model, X)
    names = np.array(URL_FEATURE_NAMES)
    hit = {r: [0, 0] for r in RULE_TO_FEATURES}
    for row, i in enumerate(idx):
        parts = parse_url(f.urls[i])
        uf = dict(zip(URL_FEATURE_NAMES, X[row].tolist()))
        fired = {h["id"] for h in evaluate_rules(parts, uf)}
        top = set(names[np.argsort(-np.abs(sh[row]))[:k]])
        for rid, cols in RULE_TO_FEATURES.items():
            if rid in fired:
                hit[rid][1] += 1
                hit[rid][0] += int(any(c in top for c in cols))
    return {rid: {"fired": t, "in_shap_top_k": a, "agreement": round(a / t, 3) if t else None}
            for rid, (a, t) in hit.items()}
