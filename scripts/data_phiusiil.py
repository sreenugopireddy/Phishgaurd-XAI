#!/usr/bin/env python
"""Convert the PhiUSIIL CSV (UCI id 967) to the unified schema, URL column only (no pre-computed features).

    python scripts/data_phiusiil.py --csv data/raw/PhiUSIIL_Phishing_URL_Dataset.csv --out data/processed/phiusiil.parquet

PhiUSIIL labels: 1 = legitimate, 0 = phishing  ->  we flip to 1 = phishing. It has no HTML and no dates, so it is used
as a URL-only cross-dataset test set.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from phishguard.dataset import clean_frame  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--out", default="data/processed/phiusiil.parquet")
a = ap.parse_args()
raw = pd.read_csv(a.csv, usecols=["URL", "label"])
df = clean_frame(pd.DataFrame({"url": raw["URL"], "label": 1 - raw["label"].astype(int), "source": "phiusiil"}))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(a.out, index=False)
print(f"{len(df):,} rows after de-duplication ({df.label.mean():.1%} phishing) -> {a.out}")
