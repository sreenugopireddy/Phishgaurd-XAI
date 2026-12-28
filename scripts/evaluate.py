#!/usr/bin/env python
"""Evaluate a trained model on one or more test sets and write everything the paper (and dashboard) needs.

    python scripts/evaluate.py --model models --tag main \
        --test temporal=data/processed/splits/temporal/test.parquet \
        --test phiusiil=data/processed/phiusiil.parquet \
        --test fresh=data/processed/fresh.parquet

Outputs in results/<tag>/:  metrics.json  curves.json  fig_*.png
  * per-test-set metrics for every branch, both fusion paths and the final calibrated model (ablation)
  * operating-point metrics at the validation-chosen thresholds
  * robustness table (URL + HTML evasion) and explanation-quality metrics
  * latency per scan
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402

from phishguard import explain_eval  # noqa: E402
from phishguard.config import RESULTS_DIR  # noqa: E402
from phishguard.dataset import featurize, load_featurized  # noqa: E402
from phishguard.metrics import curves, summarize  # noqa: E402
from phishguard.models import FAST, FULL, PhishGuard  # noqa: E402
from phishguard.robustness import HTML_PERTURBATIONS, URL_PERTURBATIONS, combined  # noqa: E402


def ablation(model: PhishGuard, f) -> dict:
    bl = model.branch_logits(f)
    out = {}
    for b in FULL:
        ok = ~np.isnan(bl[b])
        if ok.sum() > 20:
            out[b] = summarize(f.y[ok], expit(bl[b][ok]))
    out["fusion_fast (URL only)"] = summarize(f.y, model.predict_proba(f, "fast"))
    if model.has_content and f.has_html.sum() > 20:
        m = f.has_html
        sub = f.take(np.where(m)[0])
        out["fusion_full (URL + page)"] = summarize(sub.y, model.predict_proba(sub, "full"))
        out["fusion_fast on same rows"] = summarize(sub.y, model.predict_proba(sub, "fast"))
    return out


def operating_point(model, f) -> dict:
    res = {}
    for path in ("fast", "full"):
        if path == "full" and not (model.has_content and f.has_html.sum() > 20):
            continue
        sub = f if path == "fast" else f.take(np.where(f.has_html)[0])
        p = model.predict_proba(sub, path)
        pol = model.policy[path]
        y = sub.y
        warn, block = p >= pol["t_warn"], p >= pol["t_block"]
        res[path] = {
            "t_warn": pol["t_warn"], "t_block": pol["t_block"],
            "recall_at_warn": round(float(warn[y == 1].mean()), 4) if (y == 1).any() else None,
            "fpr_at_warn": round(float(warn[y == 0].mean()), 4) if (y == 0).any() else None,
            "recall_at_block": round(float(block[y == 1].mean()), 4) if (y == 1).any() else None,
            "fpr_at_block": round(float(block[y == 0].mean()), 4) if (y == 0).any() else None,
        }
    return res


def robustness(model, df, f, n: int = 1500, seed: int = 0) -> dict:
    """Detection rate on phishing and false-alarm rate on benign pages after evasion edits (threshold = block point)."""
    rng = random.Random(seed)
    thr = model.policy["fast"]["t_warn"]
    out = {"threshold": thr, "url": {}, "html": {}}
    d = df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)

    def rates(frame):
        p = model.predict_proba(frame, "fast")
        return (float((p[frame.y == 1] >= thr).mean()) if (frame.y == 1).any() else None,
                float((p[frame.y == 0] >= thr).mean()) if (frame.y == 0).any() else None)

    clean = featurize(d, use_html=False)
    out["clean"] = dict(zip(("phish_detection", "benign_false_alarm"), rates(clean)))
    tests = dict(URL_PERTURBATIONS)
    tests["combined_2-3_tricks"] = combined
    for name, fn in tests.items():
        d2 = d.copy()
        d2["url"] = [fn(u, rng) for u in d["url"]]
        det, fa = rates(featurize(d2, use_html=False))
        out["url"][name] = {"held_out_from_training": name in model.info.get("aug_holdout", []),
                            "phish_detection": det, "benign_false_alarm": fa,
                            "detection_drop": None if det is None else round(out["clean"]["phish_detection"] - det, 4)}
    if model.has_content and f.has_html.sum() > 50:
        dh = df[df["html"].notna() & (df["html"].astype(str).str.len() > 100)].sample(
            min(n, int(f.has_html.sum())), random_state=seed).reset_index(drop=True)
        thr_f = model.policy["full"]["t_warn"]
        out["html_threshold"] = thr_f

        def rates_full(frame):
            p = model.predict_proba(frame, "full")
            return float((p[frame.y == 1] >= thr_f).mean()) if (frame.y == 1).any() else None

        base = rates_full(featurize(dh))
        out["html"]["clean"] = {"phish_detection": base}
        for name, fn in HTML_PERTURBATIONS.items():
            d2 = dh.copy()
            d2["html"] = [fn(h, rng) for h in dh["html"]]
            det = rates_full(featurize(d2))
            out["html"][name] = {"held_out_from_training": name in model.info.get("aug_holdout", []),
                             "phish_detection": det, "detection_drop": None if det is None or base is None else round(base - det, 4)}
    return out


def latency(model, df, n: int = 200) -> dict:
    d = df.sample(min(n, len(df)), random_state=1)
    fast, full = [], []
    for _, r in d.iterrows():
        t = time.perf_counter()
        model.scan(r["url"])
        fast.append((time.perf_counter() - t) * 1000)
        if isinstance(r["html"], str) and len(r["html"]) > 100 and model.has_content:
            t = time.perf_counter()
            model.scan(r["url"], html=r["html"])
            full.append((time.perf_counter() - t) * 1000)
    pct = lambda a: {"p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2)} if a else None
    return {"fast_path": pct(fast), "full_path_given_html": pct(full)}


def figures(model, f, outdir: Path, shap_sample: int = 2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    from phishguard.features.url import URL_FEATURE_NAMES
    rng = np.random.default_rng(0)
    X = f.Xu[rng.permutation(len(f))[:shap_sample]]
    sv = shap.TreeExplainer(model.url_gbm).shap_values(X)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, X, feature_names=URL_FEATURE_NAMES, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(outdir / "fig_shap_url_summary.png", dpi=160)
    plt.close()
    if model.has_content:
        from phishguard.features.content import CONTENT_FEATURE_NAMES
        Xh = f.Xh[f.has_html][:shap_sample]
        sh = shap.TreeExplainer(model.html_gbm).shap_values(Xh)
        sh = sh[1] if isinstance(sh, list) else sh
        plt.figure(figsize=(8, 6))
        shap.summary_plot(sh, Xh, feature_names=CONTENT_FEATURE_NAMES, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(outdir / "fig_shap_page_summary.png", dpi=160)
        plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--test", action="append", required=True, help="name=path (repeatable). First one is the primary test set.")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--skip-robustness", action="store_true")
    ap.add_argument("--skip-figures", action="store_true")
    a = ap.parse_args()

    model = PhishGuard.load(a.model)
    out = RESULTS_DIR / a.tag
    out.mkdir(parents=True, exist_ok=True)
    metrics: dict = {"model_dir": a.model, "model_info": model.info, "tests": {}}
    cv: dict = {}
    primary = None
    for spec in a.test:
        name, path = spec.split("=", 1)
        print(f"== {name}: {path}")
        df, f = load_featurized(path, a.n_jobs, True, a.max_rows)
        if primary is None:
            primary = (df, f)
        entry = {"rows": len(df), "rows_with_html": int(f.has_html.sum()), "ablation": ablation(model, f),
                 "operating_point": operating_point(model, f)}
        p = model.predict_proba(f, "auto")
        entry["final"] = summarize(f.y, p, model.policy["fast"]["t_warn"])
        metrics["tests"][name] = entry
        if len(set(f.y.tolist())) == 2:
            cv[name] = curves(f.y, p)
        print("   final:", entry["final"])

    df, f = primary
    metrics["latency"] = latency(model, df)
    print("latency:", metrics["latency"])
    if not a.skip_robustness:
        print("robustness ...")
        metrics["robustness"] = robustness(model, df, f)
    print("explanation quality ...")
    metrics["explanation"] = {
        "fidelity": explain_eval.fidelity(model, f),
        "stability": explain_eval.stability(model, df["url"].tolist()),
        "rule_agreement": explain_eval.agreement(model, f),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (out / "curves.json").write_text(json.dumps(cv))
    if not a.skip_figures:
        try:
            figures(model, f, out)
        except Exception as e:  # figures are optional
            print("figure generation skipped:", e)
    print(f"results written to {out}/")


if __name__ == "__main__":
    main()
