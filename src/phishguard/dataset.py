"""Dataset helpers: unified schema, cleaning, de-duplication, featurisation.

Unified schema (parquet or csv): url | label (1 = phishing, 0 = benign) | html (optional) | date (optional) | source
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import MAX_HTML_CHARS
from .features.content import CONTENT_FEATURE_NAMES, analyze_html
from .features.url import URL_FEATURE_NAMES, extract_url_features, parse_url


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return clean_frame(df)


def dedup_key(url: str) -> str:
    p = parse_url(url)
    return f"{p['host']}{p['path'].rstrip('/')}?{p['query']}"


def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce schema, drop empty/duplicate URLs (a classic source of train/test leakage)."""
    df = df.copy()
    for col, default in (("html", None), ("date", pd.NaT), ("source", "unknown")):
        if col not in df.columns:
            df[col] = default
    df = df[df["url"].notna() & (df["url"].astype(str).str.len() > 3)]
    df["label"] = df["label"].astype(int)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["_k"] = df["url"].astype(str).map(dedup_key)
    # keep the row that has HTML if the same URL appears twice
    df["_has_html"] = df["html"].notna() & (df["html"].astype(str).str.len() > 100)
    df = df.sort_values("_has_html", ascending=False).drop_duplicates("_k").drop(columns=["_k", "_has_html"])
    return df.reset_index(drop=True)[["url", "label", "html", "date", "source"]]


@dataclass
class Frame:
    urls: list[str]
    char_view: list[str]
    Xu: np.ndarray
    Xh: np.ndarray            # NaN rows where no HTML is available
    texts: list[str]
    has_html: np.ndarray
    y: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.urls)

    def take(self, idx) -> "Frame":
        idx = np.asarray(idx)
        return Frame([self.urls[i] for i in idx], [self.char_view[i] for i in idx], self.Xu[idx], self.Xh[idx],
                     [self.texts[i] for i in idx], self.has_html[idx], None if self.y is None else self.y[idx])

    @staticmethod
    def concat(a: "Frame", b: "Frame") -> "Frame":
        y = None if a.y is None or b.y is None else np.concatenate([a.y, b.y])
        return Frame(a.urls + b.urls, a.char_view + b.char_view, np.vstack([a.Xu, b.Xu]), np.vstack([a.Xh, b.Xh]),
                     a.texts + b.texts, np.concatenate([a.has_html, b.has_html]), y)


def char_view(parts: dict) -> str:
    return parts["url"].lower()[:300]


def _html_job(batch: list[tuple[str, str]]):
    out = []
    for url, html in batch:
        try:
            f, blob, _ = analyze_html(html, url)
            out.append(([f[k] for k in CONTENT_FEATURE_NAMES], blob))
        except Exception:  # malformed page: treat as unavailable
            out.append((None, ""))
    return out


def featurize(df: pd.DataFrame, n_jobs: int = 1, use_html: bool = True) -> Frame:
    n = len(df)
    urls = df["url"].astype(str).tolist()
    parts = [parse_url(u) for u in urls]
    def _row(u, p):
        d = extract_url_features(u, p)
        return [d[k] for k in URL_FEATURE_NAMES]

    Xu = np.array([_row(u, p) for u, p in zip(urls, parts)], dtype=np.float32) if n \
        else np.zeros((0, len(URL_FEATURE_NAMES)), np.float32)
    cv = [char_view(p) for p in parts]
    Xh = np.full((n, len(CONTENT_FEATURE_NAMES)), np.nan, dtype=np.float32)
    texts = [""] * n
    has_html = np.zeros(n, dtype=bool)
    if use_html and "html" in df.columns:
        htmls = df["html"].tolist()
        idx = [i for i, h in enumerate(htmls) if isinstance(h, str) and len(h) > 100]
        if idx:
            jobs = [(urls[i], htmls[i][:MAX_HTML_CHARS]) for i in idx]
            size = 64
            batches = [jobs[j:j + size] for j in range(0, len(jobs), size)]
            results = Parallel(n_jobs=n_jobs)(delayed(_html_job)(b) for b in batches)
            flat = [r for b in results for r in b]
            for i, (feat, blob) in zip(idx, flat):
                if feat is not None:
                    Xh[i] = feat
                    texts[i] = blob
                    has_html[i] = True
    y = df["label"].to_numpy(dtype=int) if "label" in df.columns else None
    return Frame(urls, cv, Xu, Xh, texts, has_html, y)


def load_featurized(path: str | Path, n_jobs: int = 1, cache: bool = True, max_rows: int | None = None,
                    use_html: bool = True) -> tuple[pd.DataFrame, Frame]:
    """Read a table and featurise it, caching the result next to the data (feature extraction is the slow part)."""
    import joblib
    from .config import PROCESSED_DIR

    path = Path(path)
    st = path.stat()
    key = f"{path.stem}_{st.st_size}_{int(st.st_mtime)}_{max_rows}_{int(use_html)}"
    cdir = PROCESSED_DIR / "cache"
    cfile = cdir / f"{key}.joblib"
    df = read_table(path)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=42).reset_index(drop=True)
    if cache and cfile.exists():
        return df, joblib.load(cfile)
    fr = featurize(df, n_jobs=n_jobs, use_html=use_html)
    if cache:
        cdir.mkdir(parents=True, exist_ok=True)
        joblib.dump(fr, cfile, compress=3)
    return df, fr
