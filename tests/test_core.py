import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from phishguard.dataset import clean_frame, featurize  # noqa: E402
from phishguard.features import analyze_html, extract_url_features, parse_url  # noqa: E402
from phishguard.fetcher import UnsafeTarget, _check_target, fetch_page  # noqa: E402
from phishguard.models import PhishGuard, decide  # noqa: E402
from phishguard.robustness import URL_PERTURBATIONS, combined  # noqa: E402
from phishguard.rules import evaluate_rules, rule_score  # noqa: E402


def test_url_features_flags():
    f = extract_url_features("http://paypal.com.secure-login.verify-account.xyz/update.php")
    assert f["brand_impersonation"] == 1 and f["tld_suspicious"] == 1 and f["n_keywords"] >= 3
    assert extract_url_features("http://192.168.0.1/login")["has_ip_host"] == 1
    assert extract_url_features("http://user@evil.tk/")["has_at"] == 1
    assert extract_url_features("https://paypa1.com/signin")["typosquat"] == 1
    assert extract_url_features("https://www.paypal.com/signin")["brand_impersonation"] == 0
    assert extract_url_features("https://www.paypal.com/signin")["typosquat"] == 0


def test_parse_never_raises():
    for u in ["", "http://[bad", "////", "http://a b.com", "javascript:alert(1)", "x" * 5000]:
        parse_url(u)
        extract_url_features(u)


def test_html_features_password_form_external():
    html = '<title>PayPal - Log in</title><form action="http://evil.tk/p.php"><input type=password></form>'
    f, text, summary = analyze_html(html, "http://secure-pay.xyz/login")
    assert f["pw_form_external"] == 1 and f["title_brand_mismatch"] == 1
    assert summary["form_action_domains"] == ["evil.tk"]
    f2, _, _ = analyze_html("", "http://x.com")
    assert f2["empty_page"] == 1


def test_rules_and_score():
    u = "http://paypal.com.secure-login.verify-account.xyz/update.php"
    p = parse_url(u)
    hits = evaluate_rules(p, extract_url_features(u, p))
    ids = {h["id"] for h in hits}
    assert {"U04", "U06", "U09"} <= ids
    assert 0 < rule_score(hits) < 1
    assert rule_score([]) == 0


def test_decide_policy():
    pol = {"t_warn": 0.4, "t_block": 0.8, "rule_escalation": 0.6}
    assert decide(0.9, 0, pol)["state"] == "BLOCK"
    assert decide(0.5, 0, pol)["state"] == "WARN"
    assert decide(0.1, 0, pol)["state"] == "SAFE"
    esc = decide(0.1, 0.7, pol)
    assert esc["state"] == "WARN" and esc["escalated"]


@pytest.mark.parametrize("target", ["http://127.0.0.1/", "http://localhost/", "http://10.0.0.5/", "ftp://example.com/",
                                    "http://169.254.169.254/latest/meta-data/", "http://example.com:22/"])
def test_ssrf_guard(target):
    with pytest.raises(UnsafeTarget):
        _check_target(target)
    r = fetch_page(target)
    assert not r.ok and r.error.startswith("blocked")


def test_perturbations_return_urls():
    rng = random.Random(0)
    u = "https://www.example-shop.com/login/verify?id=3"
    for fn in URL_PERTURBATIONS.values():
        assert isinstance(fn(u, rng), str)
    assert combined(u, rng, exclude=("homoglyph",))


def test_model_end_to_end(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "scripts/make_demo_data.py"), "--n", "1500", "--out", str(tmp_path / "d.parquet")],
                   check=True, capture_output=True)
    import pandas as pd
    df = clean_frame(pd.read_parquet(tmp_path / "d.parquet")).sort_values("date").reset_index(drop=True)
    n = len(df)
    tr, va, te = df.iloc[: int(.7 * n)], df.iloc[int(.7 * n): int(.85 * n)], df.iloc[int(.85 * n):]
    m = PhishGuard(gbm_params=dict(n_estimators=40), n_folds=3, log=lambda *_: None).fit(featurize(tr), featurize(va))
    fte = featurize(te)
    p = m.predict_proba(fte)
    assert p.shape == (len(te),) and ((p >= 0) & (p <= 1)).all()
    # explanation decomposes exactly: bias + sum(branch contributions) == final logit
    for _, r in te.head(5).iterrows():
        res = m.scan(r["url"], html=r["html"])
        assert abs(res["bias"] + sum(b["contribution"] for b in res["branches"]) - res["logit"]) < 5e-3
    # scan() agrees with batch predict_proba
    r0 = te.iloc[0]
    assert abs(m.scan(r0["url"], html=r0["html"])["probability"] - p[0]) < 1e-3
    m.save(tmp_path / "m")
    m2 = PhishGuard.load(tmp_path / "m")
    assert abs(m2.scan(r0["url"])["probability"] - m.scan(r0["url"])["probability"]) < 1e-9
