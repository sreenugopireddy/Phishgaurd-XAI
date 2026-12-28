"""High-level entry point shared by the API and the dashboard."""
from __future__ import annotations

from pathlib import Path

from .config import MODEL_DIR
from .fetcher import fetch_page
from .models import PhishGuard
from . import store


class Engine:
    def __init__(self, model_dir: str | Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.model = PhishGuard.load(self.model_dir)

    def info(self) -> dict:
        return {"model_dir": str(self.model_dir), "has_content_models": self.model.has_content, **self.model.info}

    def scan(self, url: str, fetch: bool = False, html: str | None = None, source: str = "api", log: bool = True) -> dict:
        fetch_meta = None
        if html is None and fetch:
            fr = fetch_page(url)
            fetch_meta = fr.meta()
            html = fr.html if fr.ok else None
        res = self.model.scan(url, html=html, fetch_meta=fetch_meta)
        if fetch and fetch_meta and not fetch_meta["ok"]:
            res["notice"] = f"Page content unavailable ({fetch_meta['error'] or 'fetch failed'}); verdict uses the URL only."
        if log:
            try:
                store.log_scan(res, source)
            except Exception:
                pass
        return res

    def scan_many(self, urls: list[str], source: str = "batch") -> list[dict]:
        return [self.scan(u, source=source) for u in urls]
