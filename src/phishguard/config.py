"""Central configuration. Paths can be overridden with the PHISHGUARD_HOME env var."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("PHISHGUARD_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FRESH_DIR = DATA_DIR / "fresh"
MODEL_DIR = Path(os.environ.get("PHISHGUARD_MODEL_DIR", ROOT / "models"))
RESULTS_DIR = ROOT / "results"
DB_PATH = DATA_DIR / "scans.db"

SEED = 42

# HTML handling
MAX_HTML_CHARS = 600_000      # truncate pages before parsing (keeps feature extraction fast)
MAX_TEXT_CHARS = 4_000        # visible text kept for the text model
FETCH_TIMEOUT = 8             # seconds
FETCH_MAX_BYTES = 1_500_000
FETCH_MAX_REDIRECTS = 5
USER_AGENT = "Mozilla/5.0 (compatible; PhishGuardScanner/0.1; research)"

# Verdict policy defaults (overridden by models/policy.json written during training)
DEFAULT_POLICY = {"t_warn": 0.35, "t_block": 0.80, "rule_escalation": 0.60}

# Unified dataset schema used everywhere
SCHEMA = ["url", "label", "html", "date", "source"]  # label: 1 = phishing, 0 = benign
