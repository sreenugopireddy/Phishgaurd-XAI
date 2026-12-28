# PhishGuard-XAI
**A Hybrid Explainable AI Approach for Robust Phishing Website Detection and Prevention**

Four different learners are fused and calibrated into one phishing probability that is turned into an action
(SAFE / WARN / BLOCK), and every verdict comes with an exact explanation.

```
                 ┌─ URL lexical features ──► LightGBM ───────┐
URL ─────────────┤                                           ├─► stacking ─► Platt ─► probability ─► SAFE / WARN / BLOCK
                 └─ raw URL characters ───► n-gram LR ───────┤   (LR)       calib.        ▲
                                                             │                            │
page HTML ───────┬─ page structure feats ─► LightGBM ────────┤                  rule engine (transparent evidence,
(optional)       └─ title + visible text ─► TF-IDF LR ───────┘                  can escalate a low score to WARN)
```
* **Fast path** = URL only (~2 ms). **Full path** = URL + static page analysis (~5 ms once HTML is available).
* **Exact explanations**: stacker and calibrator are linear in log-odds, so every score = baseline + per-model
  contributions = baseline + per-feature contributions (TreeSHAP for trees, coefficients for linear models). A unit test checks this.
* **Robustness tooling**: 9 URL evasion attacks + 3 HTML attacks, optional adversarial training with *held-out* attack types.
* **Evaluation-validity tooling**: temporal / domain-grouped / random splits, leakage report, cross-dataset tests.
* **Prevention**: FastAPI service + Chrome extension (interstitial warning page, badge, optional deep mode).

## 1. Setup
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                            # 13 tests, ~5 s
```

## 2. Two-minute demo (SYNTHETIC data, only to see everything working)
```bash
python scripts/make_demo_data.py
python scripts/make_splits.py --input data/processed/demo.parquet --strategy temporal
python scripts/train.py --train data/processed/splits/temporal/train.parquet \
                        --val   data/processed/splits/temporal/val.parquet --out models --fast
python scripts/evaluate.py --model models --tag demo --test temporal=data/processed/splits/temporal/test.parquet
streamlit run dashboard/app.py                      # dashboard  -> http://localhost:8501
uvicorn api.main:app --host 127.0.0.1 --port 8000   # API (new terminal) -> http://127.0.0.1:8000/docs
```
Run every command from the project root. Demo scores are meaningless (toy data). **Never report them in the paper.**

## 3. Real experiments (what goes in the paper)
```bash
# --- data -----------------------------------------------------------------------------------------
pip install datasets
python scripts/data_phreshphish.py --max-per-class 40000 --out data/processed/phreshphish.parquet   # URL + HTML + date
# download PhiUSIIL_Phishing_URL_Dataset.csv from https://archive.ics.uci.edu/dataset/967 into data/raw/
python scripts/data_phiusiil.py --csv data/raw/PhiUSIIL_Phishing_URL_Dataset.csv                    # URL-only cross-dataset test

# fresh data: run in a VM/container! repeat feeds+crawl daily for 1-2 weeks, then build
python scripts/collect_fresh.py feeds --max-phish 3000 --max-benign 3000
python scripts/collect_fresh.py crawl --workers 16
python scripts/collect_fresh.py build --out data/processed/fresh.parquet

# --- evaluation-validity study (random vs domain-grouped vs temporal) ------------------------------
python scripts/split_study.py --input data/processed/phreshphish.parquet

# --- main model -------------------------------------------------------------------------------------
python scripts/make_splits.py --input data/processed/phreshphish.parquet --strategy temporal
python scripts/train.py --train data/processed/splits/temporal/train.parquet \
                        --val   data/processed/splits/temporal/val.parquet --out models --n-jobs 4
python scripts/evaluate.py --model models --tag main --n-jobs 4 \
    --test temporal=data/processed/splits/temporal/test.parquet \
    --test phiusiil=data/processed/phiusiil.parquet \
    --test fresh=data/processed/fresh.parquet

# --- adversarially trained model, evaluated on attacks it never saw ------------------------------
python scripts/train.py --train data/processed/splits/temporal/train.parquet \
                        --val   data/processed/splits/temporal/val.parquet \
                        --adv-train --hold-out homoglyph,tld_swap,drop_title --out models_adv --n-jobs 4
python scripts/evaluate.py --model models_adv --tag adv --test temporal=data/processed/splits/temporal/test.parquet
```
`evaluate.py` writes `results/<tag>/metrics.json`, `curves.json` and SHAP figures; the dashboard's **Model insights** tab
reads them (pick a run, compare runs). Add `--max-rows 50000` while experimenting; feature extraction is cached in `data/processed/cache/`.

### Suggested paper structure → where each number comes from
| Section | Source |
|---|---|
| Dataset & split protocol, leakage | `make_splits.py` leakage report, `split_study.py` |
| Ablation (each branch vs fusion) | `metrics.json → tests.<name>.ablation` |
| Cross-dataset / future-data generalisation | `tests.phiusiil`, `tests.fresh` |
| Calibration & operating points | `ece`, `brier`, `operating_point` |
| Robustness | `robustness` (flag `held_out_from_training`), compare `main` vs `adv` |
| Explanation quality | `explanation.fidelity / stability / rule_agreement` |
| System / latency | `latency`, dashboard + extension screenshots |

## 4. Chrome extension (prevention demo)
1. Start the API: `uvicorn api.main:app --host 127.0.0.1 --port 8000`
2. Chrome → `chrome://extensions` → enable **Developer mode** → **Load unpacked** → select the `extension/` folder.
3. Browse. Badge: ✓ safe · ! suspicious · ✕ blocked (BLOCK shows the warning page). The popup explains the verdict;
   **Deep scan** (or *Deep mode* in settings) sends page HTML to your API for the full path.

The extension detects during navigation and then redirects, so a blocked page may flash briefly.

## 5. Project map
```
src/phishguard/   brands · features/{url,content} · fetcher (SSRF-safe) · rules · models (hybrid) · dataset
                  robustness · explain_eval · metrics · engine · store
scripts/          data_* · collect_fresh · make_splits · split_study · train · evaluate · make_demo_data
api/main.py       FastAPI (/scan, /scan/batch, /model/info, /history, /health; optional API key, rate limit)
dashboard/app.py  Streamlit: Scan · Batch · Model insights · History · About
extension/        Manifest V3 browser extension
tests/            pytest
```

## 6. Safety & limitations
* Page analysis is static (no JS execution, nothing rendered or submitted). The fetcher blocks private/loopback/link-local
  targets, caps size and redirects, but DNS-rebinding cannot be fully excluded in-process: run it in a container.
* `collect_fresh.py` downloads live phishing pages. Use a VM; never open those pages in your normal browser.
* Brand list (`brands.py`) is a small seed list; extend it for your region. Static analysis misses JavaScript-only pages and cloaking.
* The character-level URL model is TF-IDF n-grams + logistic regression (CPU only). A CharCNN/BiGRU could be added as a fifth branch.
* A verdict is a risk estimate, not proof.
