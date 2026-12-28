"""Tiny SQLite log of scans (feeds the dashboard's History tab)."""
from __future__ import annotations

import json
import sqlite3
import threading
import time

from .config import DB_PATH

_LOCK = threading.Lock()


def _conn():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.execute("""CREATE TABLE IF NOT EXISTS scans(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, url TEXT, path TEXT, prob REAL,
        state TEXT, rule_score REAL, latency_ms REAL, source TEXT, detail TEXT)""")
    return c


def log_scan(res: dict, source: str = "dashboard") -> None:
    with _LOCK:
        c = _conn()
        c.execute("INSERT INTO scans(ts,url,path,prob,state,rule_score,latency_ms,source,detail) VALUES(?,?,?,?,?,?,?,?,?)",
                  (time.time(), res["url"][:500], res["path"], res["probability"], res["verdict"]["state"],
                   res["rule_score"], res["latency_ms"]["total"], source,
                   json.dumps([h["id"] for h in res["rules"]])))
        c.commit()
        c.close()


def recent(limit: int = 500) -> list[dict]:
    with _LOCK:
        c = _conn()
        rows = c.execute("SELECT ts,url,path,prob,state,rule_score,latency_ms,source,detail FROM scans "
                         "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        c.close()
    keys = ["ts", "url", "path", "prob", "state", "rule_score", "latency_ms", "source", "rules"]
    return [dict(zip(keys, r)) for r in rows]


def clear() -> None:
    with _LOCK:
        c = _conn()
        c.execute("DELETE FROM scans")
        c.commit()
        c.close()
