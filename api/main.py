"""FastAPI inference service.

    uvicorn api.main:app --host 127.0.0.1 --port 8000

Env vars
  PHISHGUARD_MODEL_DIR   model folder (default ./models)
  PHISHGUARD_API_KEY     if set, every request must send header  X-API-Key: <key>
  PHISHGUARD_CORS        comma-separated allowed origins (default: *  -> fine for localhost use)
  PHISHGUARD_RATE        max requests / minute / client (default 120)
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import Depends, FastAPI, Header, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from phishguard import __version__, store  # noqa: E402
from phishguard.config import MODEL_DIR  # noqa: E402
from phishguard.engine import Engine  # noqa: E402

API_KEY = os.environ.get("PHISHGUARD_API_KEY")
RATE = int(os.environ.get("PHISHGUARD_RATE", "120"))
_hits: dict[str, deque] = defaultdict(deque)
_engine: Engine | None = None

app = FastAPI(title="PhishGuard-XAI API", version=__version__,
              description="Hybrid explainable phishing website detection: URL fast path + page-content full path.")
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("PHISHGUARD_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def engine() -> Engine:
    global _engine
    if _engine is None:
        try:
            _engine = Engine(MODEL_DIR)
        except Exception as e:
            raise HTTPException(503, f"Model not loaded from {MODEL_DIR}: {e}. Run scripts/train.py first.")
    return _engine


def guard(request: Request, x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "invalid or missing X-API-Key")
    ip = request.client.host if request.client else "?"
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE:
        raise HTTPException(429, "rate limit exceeded")
    q.append(now)


class ScanRequest(BaseModel):
    url: str = Field(min_length=4, max_length=2048)
    fetch_content: bool = Field(False, description="Server fetches the page (static, sandboxed) and runs the full path")
    html: str | None = Field(None, max_length=2_000_000, description="Page HTML supplied by the client (e.g. the extension)")
    source: str = "api"


class BatchRequest(BaseModel):
    urls: list[str] = Field(min_length=1, max_length=500)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "model_loaded": _engine is not None}


@app.get("/model/info", dependencies=[Depends(guard)])
def model_info():
    return engine().info()


@app.post("/scan", dependencies=[Depends(guard)])
def scan(req: ScanRequest):
    return engine().scan(req.url, fetch=req.fetch_content, html=req.html, source=req.source)


@app.post("/scan/batch", dependencies=[Depends(guard)])
def scan_batch(req: BatchRequest):
    out = []
    for r in engine().scan_many([u for u in req.urls if len(u) <= 2048]):
        out.append({"url": r["url"], "probability": r["probability"], "state": r["verdict"]["state"],
                    "rule_score": r["rule_score"], "rules": [h["id"] for h in r["rules"]]})
    return {"n": len(out), "results": out}


@app.get("/history", dependencies=[Depends(guard)])
def history(limit: int = 100):
    return store.recent(min(limit, 1000))
