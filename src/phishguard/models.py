"""The hybrid model.

Four heterogeneous base learners are fused by a stacking meta-learner and then Platt-calibrated:

  url_gbm   - LightGBM on hand-crafted lexical URL features          (fast path, ~ms)
  url_char  - TF-IDF character n-grams + logistic regression on the raw URL string (fast path)
  html_gbm  - LightGBM on static page-structure features             (full path, needs HTML)
  page_text - TF-IDF words + logistic regression on title + visible text (full path)

Because the meta-learner and the calibrator are both linear in log-odds space, every prediction decomposes
EXACTLY into per-branch contributions and (via TreeSHAP / linear coefficients) per-feature contributions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .config import DEFAULT_POLICY, MAX_HTML_CHARS, SEED
from .dataset import Frame, char_view
from .features.content import CONTENT_FEATURE_DOC, CONTENT_FEATURE_NAMES, analyze_html
from .features.url import URL_FEATURE_DOC, URL_FEATURE_NAMES, extract_url_features, parse_url
from .rules import evaluate_rules, rule_score

FAST = ["url_gbm", "url_char"]
FULL = FAST + ["html_gbm", "page_text"]
BRANCH_LABEL = {
    "url_gbm": "URL structure (GBM)",
    "url_char": "URL characters (n-gram LR)",
    "html_gbm": "Page structure (GBM)",
    "page_text": "Page text (TF-IDF LR)",
}
GBM_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2, random_state=SEED)


def _clip_logit(z):
    return np.clip(z, -30, 30)


def _fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(y) < 50 or len(set(y.tolist())) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (a, b) if a > 0 else (1.0, 0.0)


def _policy(p: np.ndarray, y: np.ndarray) -> dict:
    """Pick operating points on validation data: block at <=0.5% false-positive rate, warn at >=95% recall."""
    pol = dict(DEFAULT_POLICY)
    if len(y) < 50 or len(set(y.tolist())) < 2:
        return pol
    neg, pos = p[y == 0], p[y == 1]
    # WARN = high-recall band (>=95% of phishing, but never above 0.5); BLOCK = high-precision (<=0.5% false positives)
    t_warn = float(np.clip(np.quantile(pos, 0.05), 0.05, 0.50))
    t_block = float(np.clip(np.quantile(neg, 0.995), t_warn + 0.10, 0.95))
    pol.update(t_warn=round(t_warn, 4), t_block=round(t_block, 4))
    return pol


def decide(prob: float, r_score: float, policy: dict) -> dict:
    """Map calibrated probability + rule evidence to an action: SAFE / WARN / BLOCK."""
    if prob >= policy["t_block"]:
        return {"state": "BLOCK", "reason": "Model probability above the block threshold.", "escalated": False}
    if prob >= policy["t_warn"]:
        return {"state": "WARN", "reason": "Model probability in the suspicious band.", "escalated": False}
    if r_score >= policy.get("rule_escalation", 0.6):
        return {"state": "WARN", "reason": "Model score is low but strong rule evidence was found.", "escalated": True}
    return {"state": "SAFE", "reason": "No strong phishing evidence.", "escalated": False}


class PhishGuard:
    def __init__(self, gbm_params: dict | None = None, n_folds: int = 5, char_C: float = 4.0, text_C: float = 4.0,
                 max_char_feats: int = 200_000, max_word_feats: int = 80_000, log=print):
        self.gbm_params = {**GBM_PARAMS, **(gbm_params or {})}
        self.n_folds, self.char_C, self.text_C = n_folds, char_C, text_C
        self.max_char_feats, self.max_word_feats = max_char_feats, max_word_feats
        self.log = log
        self.url_gbm = self.url_char = self.char_vec = None
        self.html_gbm = self.page_text = self.text_vec = None
        self.meta = {}          # "fast"/"full" -> LogisticRegression
        self.platt = {}         # "fast"/"full" -> (a, b)
        self.policy = {"fast": dict(DEFAULT_POLICY), "full": dict(DEFAULT_POLICY)}
        self.info: dict = {}
        self._char_names = None
        self._word_names = None

    # ------------------------------------------------------------------ training
    @property
    def has_content(self) -> bool:
        return self.html_gbm is not None

    def _oof(self, make, X, y, kind: str) -> np.ndarray:
        oof = np.zeros(len(y))
        skf = StratifiedKFold(self.n_folds, shuffle=True, random_state=SEED)
        for tr_i, te_i in skf.split(np.zeros(len(y)), y):
            m = make().fit(X[tr_i], y[tr_i])
            oof[te_i] = m.booster_.predict(X[te_i], raw_score=True) if kind == "gbm" else m.decision_function(X[te_i])
        return _clip_logit(oof)

    def fit(self, tr: Frame, va: Frame) -> "PhishGuard":
        t0 = time.time()
        y = tr.y
        mk_gbm = lambda: lgb.LGBMClassifier(**self.gbm_params)
        mk_lr = lambda C: (lambda: LogisticRegression(C=C, solver="liblinear", max_iter=300))

        self.log(f"[1/5] URL feature GBM on {len(y):,} rows")
        oof_ug = self._oof(mk_gbm, tr.Xu, y, "gbm")
        self.url_gbm = mk_gbm().fit(tr.Xu, y)

        self.log("[2/5] URL character n-gram model")
        self.char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, lowercase=False,
                                        max_features=self.max_char_feats, sublinear_tf=True, dtype=np.float32)
        Xc = self.char_vec.fit_transform(tr.char_view)
        oof_uc = self._oof(mk_lr(self.char_C), Xc, y, "lr")
        self.url_char = mk_lr(self.char_C)().fit(Xc, y)

        idx = np.where(tr.has_html)[0]
        content_ok = len(idx) >= 100 and len(set(y[idx].tolist())) == 2 and min(np.bincount(y[idx])) >= 20
        oof_hg = oof_tx = None
        if content_ok:
            self.log(f"[3/5] Page-content models on {len(idx):,} rows with HTML")
            Xh, yh = tr.Xh[idx], y[idx]
            oof_hg = self._oof(mk_gbm, Xh, yh, "gbm")
            self.html_gbm = mk_gbm().fit(Xh, yh)
            texts = [tr.texts[i] for i in idx]
            self.text_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, stop_words="english",
                                            max_features=self.max_word_feats, sublinear_tf=True, dtype=np.float32)
            Xt = self.text_vec.fit_transform(texts)
            oof_tx = self._oof(mk_lr(self.text_C), Xt, yh, "lr")
            self.page_text = mk_lr(self.text_C)().fit(Xt, yh)
        else:
            self.log("[3/5] Not enough HTML rows: content branches skipped (URL-only model)")

        self.log("[4/5] Stacking meta-learners")
        self.meta["fast"] = LogisticRegression(C=1.0, max_iter=1000).fit(np.column_stack([oof_ug, oof_uc]), y)
        if content_ok:
            Z = np.column_stack([oof_ug[idx], oof_uc[idx], oof_hg, oof_tx])
            self.meta["full"] = LogisticRegression(C=1.0, max_iter=1000).fit(Z, y[idx])

        self.log("[5/5] Calibration + operating points on validation split")
        bl = self.branch_logits(va)
        zf = self.meta["fast"].decision_function(np.column_stack([bl["url_gbm"], bl["url_char"]]))
        self.platt["fast"] = _fit_platt(zf, va.y)
        pf = expit(self.platt["fast"][0] * zf + self.platt["fast"][1])
        self.policy["fast"] = _policy(pf, va.y)
        if content_ok:
            m = va.has_html
            if m.sum() >= 50:
                zfu = self.meta["full"].decision_function(np.column_stack([bl[b][m] for b in FULL]))
                self.platt["full"] = _fit_platt(zfu, va.y[m])
                pfu = expit(self.platt["full"][0] * zfu + self.platt["full"][1])
                self.policy["full"] = _policy(pfu, va.y[m])
            else:
                self.platt["full"] = (1.0, 0.0)
        self.info = {
            "trained_rows": int(len(y)), "rows_with_html": int(len(idx)),
            "phish_share": float(y.mean()), "has_content_models": bool(content_ok),
            "n_url_features": len(URL_FEATURE_NAMES), "n_content_features": len(CONTENT_FEATURE_NAMES),
            "policy": self.policy, "platt": {k: list(v) for k, v in self.platt.items()},
            "meta_coef": {k: dict(zip(FAST if k == "fast" else FULL, map(float, m.coef_[0]))) for k, m in self.meta.items()},
            "train_seconds": round(time.time() - t0, 1),
        }
        return self

    # ------------------------------------------------------------------ batch inference
    def branch_logits(self, f: Frame) -> dict[str, np.ndarray]:
        n = len(f)
        out = {
            "url_gbm": _clip_logit(self.url_gbm.booster_.predict(f.Xu, raw_score=True)),
            "url_char": _clip_logit(self.url_char.decision_function(self.char_vec.transform(f.char_view))),
            "html_gbm": np.full(n, np.nan), "page_text": np.full(n, np.nan),
        }
        if self.has_content and f.has_html.any():
            m = f.has_html
            out["html_gbm"][m] = _clip_logit(self.html_gbm.booster_.predict(f.Xh[m], raw_score=True))
            out["page_text"][m] = _clip_logit(
                self.page_text.decision_function(self.text_vec.transform([f.texts[i] for i in np.where(m)[0]])))
        return out

    def predict_proba(self, f: Frame, path: str = "auto") -> np.ndarray:
        """path: 'fast' (URL only), 'full' (needs HTML, falls back to fast per row), or 'auto' (= full when possible)."""
        bl = self.branch_logits(f)
        zf = self.meta["fast"].decision_function(np.column_stack([bl["url_gbm"], bl["url_char"]]))
        a, b = self.platt["fast"]
        p = expit(a * zf + b)
        if path != "fast" and "full" in self.meta and f.has_html.any():
            m = f.has_html
            zfu = self.meta["full"].decision_function(np.column_stack([bl[k][m] for k in FULL]))
            a2, b2 = self.platt["full"]
            p[m] = expit(a2 * zfu + b2)
        return p

    # ------------------------------------------------------------------ single-URL inference with explanation
    def _names(self):
        if self._char_names is None:
            self._char_names = self.char_vec.get_feature_names_out()
        if self._word_names is None and self.text_vec is not None:
            self._word_names = self.text_vec.get_feature_names_out()

    def scan(self, url: str, html: str | None = None, fetch_meta: dict | None = None, top_k: int = 10) -> dict:
        t_all = time.perf_counter()
        self._names()
        parts = parse_url(url)
        t = time.perf_counter()
        uf = extract_url_features(url, parts)
        xu = np.array([[uf[k] for k in URL_FEATURE_NAMES]], dtype=np.float32)
        t_url = (time.perf_counter() - t) * 1000

        use_full = bool(html) and len(html) > 100 and self.has_content
        cf = blob = summary = None
        t_content = 0.0
        if use_full:
            t = time.perf_counter()
            cf, blob, summary = analyze_html(html[:MAX_HTML_CHARS], parts["url"])
            t_content = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        path = "full" if use_full else "fast"
        names = FULL if use_full else FAST
        logits: dict[str, float] = {}
        feats: list[dict] = []     # raw per-feature contributions inside each branch's own log-odds space
        shap_u = self.url_gbm.booster_.predict(xu, pred_contrib=True)[0]
        logits["url_gbm"] = float(shap_u.sum())
        feats += [("url_gbm", URL_FEATURE_NAMES[i], float(xu[0, i]), float(shap_u[i]), URL_FEATURE_DOC.get(URL_FEATURE_NAMES[i], ""))
                  for i in range(len(URL_FEATURE_NAMES))]
        xc = self.char_vec.transform([char_view(parts)])
        logits["url_char"] = float(self.url_char.decision_function(xc)[0])
        ngrams = []
        if xc.nnz:
            w = self.url_char.coef_[0][xc.indices] * xc.data
            ngrams = [("url_char", str(self._char_names[j]), float(v)) for j, v in zip(xc.indices, w)]
        words = []
        if use_full:
            xh = np.array([[cf[k] for k in CONTENT_FEATURE_NAMES]], dtype=np.float32)
            shap_h = self.html_gbm.booster_.predict(xh, pred_contrib=True)[0]
            logits["html_gbm"] = float(shap_h.sum())
            feats += [("html_gbm", CONTENT_FEATURE_NAMES[i], float(xh[0, i]), float(shap_h[i]),
                       CONTENT_FEATURE_DOC.get(CONTENT_FEATURE_NAMES[i], "")) for i in range(len(CONTENT_FEATURE_NAMES))]
            xt = self.text_vec.transform([blob])
            logits["page_text"] = float(self.page_text.decision_function(xt)[0])
            if xt.nnz:
                w = self.page_text.coef_[0][xt.indices] * xt.data
                words = [("page_text", str(self._word_names[j]), float(v)) for j, v in zip(xt.indices, w)]

        meta = self.meta["full" if use_full else "fast"]
        a, b = self.platt["full" if use_full else "fast"]
        coef = meta.coef_[0]
        z_meta = float(meta.intercept_[0] + sum(c * _clip_logit(logits[n]) for c, n in zip(coef, names)))
        z_final = a * z_meta + b
        prob = float(expit(z_final))
        scale = {n: a * float(c) for n, c in zip(names, coef)}
        branches = [{"name": n, "label": BRANCH_LABEL[n], "logit": round(logits[n], 4), "weight": round(scale[n], 4),
                     "contribution": round(scale[n] * logits[n], 4)} for n in names]
        bias = float(a * meta.intercept_[0] + b)
        t_model = (time.perf_counter() - t) * 1000

        top = sorted(feats, key=lambda r: -abs(scale[r[0]] * r[3]))
        top = [{"branch": BRANCH_LABEL[r[0]], "feature": r[1], "value": round(r[2], 4),
                "contribution": round(scale[r[0]] * r[3], 4), "meaning": r[4]}
               for r in top if abs(scale[r[0]] * r[3]) > 1e-3][:top_k]
        top_ngrams = sorted(ngrams, key=lambda r: -abs(r[2]))[:8]
        top_words = sorted(words, key=lambda r: -abs(r[2]))[:8]
        top_ngrams = [{"token": r[1], "contribution": round(scale["url_char"] * r[2], 4)} for r in top_ngrams]
        top_words = [{"token": r[1], "contribution": round(scale["page_text"] * r[2], 4)} for r in top_words]

        hits = evaluate_rules(parts, uf, cf, summary, fetch_meta)
        r_score = rule_score(hits)
        pol = self.policy["full" if use_full else "fast"]
        verdict = decide(prob, r_score, pol)
        return {
            "url": parts["url"], "path": path, "probability": round(prob, 5), "verdict": verdict,
            "policy": {k: pol[k] for k in ("t_warn", "t_block")},
            "branches": branches, "bias": round(bias, 4), "logit": round(z_final, 4),
            "top_features": top, "top_url_ngrams": top_ngrams, "top_page_words": top_words,
            "rules": hits, "rule_score": r_score,
            "url_parts": {k: parts[k] for k in ("scheme", "subdomain", "domain", "suffix", "registered", "path", "query")},
            "page": summary, "fetch": fetch_meta,
            "latency_ms": {"url_features": round(t_url, 2), "content_features": round(t_content, 2),
                           "model": round(t_model, 2), "total": round((time.perf_counter() - t_all) * 1000, 2)},
        }

    def __getstate__(self):
        state = self.__dict__.copy()
        state["log"] = None          # loggers/lambdas must never be pickled
        return state

    # ------------------------------------------------------------------ persistence
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self._char_names = self._word_names = None
        joblib.dump(self, d / "phishguard.joblib", compress=3)
        (d / "info.json").write_text(json.dumps(self.info, indent=2))

    @staticmethod
    def load(directory: str | Path) -> "PhishGuard":
        m = joblib.load(Path(directory) / "phishguard.joblib")
        m.log = print
        return m
