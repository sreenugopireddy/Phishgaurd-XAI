"""PhishGuard-XAI dashboard.   streamlit run dashboard/app.py"""
from __future__ import annotations

import html as H
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from phishguard import store  # noqa: E402
from phishguard.engine import Engine  # noqa: E402

st.set_page_config(page_title="PhishGuard-XAI", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

GREEN, AMBER, RED, BLUE, MUTED = "#10b981", "#f59e0b", "#ef4444", "#60a5fa", "#8b95b0"
STATE_STYLE = {"SAFE": (GREEN, "LOOKS SAFE", "✓"), "WARN": (AMBER, "SUSPICIOUS", "!"), "BLOCK": (RED, "BLOCKED", "✕")}
SEV_COLOR = {"critical": "#dc2626", "high": RED, "medium": AMBER, "low": BLUE, "info": MUTED}
EXAMPLES = {
    "Legitimate": "https://www.wikipedia.org/wiki/Machine_learning",
    "Brand on wrong domain": "http://paypal.com.secure-login.verify-account.xyz/update.php",
    "Typosquat": "https://paypa1.com/signin",
    "Raw IP host": "http://185.220.101.4/hdfc/login.php",
    "'@' trick": "http://microsoft.com@login-check.top/verify",
}

st.markdown("""
<style>
html, body, [class*="css"] { font-family: Inter, system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -.02em; }
.pg-hero { display:flex; align-items:center; gap:16px; margin-bottom:6px; }
.pg-logo { font-size:38px; line-height:1; }
.pg-title { font-size:30px; font-weight:800; margin:0; }
.pg-sub { color:#8b95b0; margin:0; font-size:14.5px; }
.pill { display:inline-block; padding:3px 10px; border-radius:99px; font-size:12px; font-weight:600; margin-right:6px; border:1px solid #2a3350; color:#aab3cc; background:#121826; }
.pill.ok { color:#34d399; border-color:rgba(16,185,129,.4); background:rgba(16,185,129,.08); }
.verdict { border-radius:16px; padding:22px 26px; border:1px solid; display:flex; justify-content:space-between; align-items:center; margin:8px 0 18px; }
.verdict .big { font-size:30px; font-weight:800; letter-spacing:.02em; }
.verdict .why { color:#c3cadb; font-size:14px; margin-top:2px; }
.verdict .pr { font-size:46px; font-weight:800; line-height:1; text-align:right; }
.verdict .pr small { display:block; font-size:12px; font-weight:600; color:#8b95b0; letter-spacing:.06em; text-transform:uppercase; }
.card { background:#121826; border:1px solid #232c47; border-radius:14px; padding:16px 18px; height:100%; }
.card h4 { margin:0 0 10px; font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:#8b95b0; font-weight:700; }
.kpi { background:#121826; border:1px solid #232c47; border-radius:14px; padding:14px 16px; }
.kpi .v { font-size:26px; font-weight:800; line-height:1.1; }
.kpi .l { font-size:12px; color:#8b95b0; text-transform:uppercase; letter-spacing:.06em; margin-top:4px; }
.seg { display:inline-block; padding:5px 10px; margin:2px 4px 2px 0; border-radius:8px; font-family:ui-monospace, Menlo, monospace; font-size:13px; background:#0b0f17; border:1px solid #2a3350; }
.seg b { color:#8b95b0; font-weight:600; font-size:10.5px; display:block; text-transform:uppercase; letter-spacing:.06em; font-family:Inter,sans-serif; }
.rule { border-left:4px solid; background:#121826; border-radius:8px; padding:10px 14px; margin-bottom:8px; }
.rule .t { font-weight:600; }
.rule .d { color:#8b95b0; font-size:13px; }
.chip { font-size:10.5px; font-weight:800; letter-spacing:.06em; padding:2px 8px; border-radius:99px; margin-right:8px; color:#0b0f17; text-transform:uppercase; }
.note { background:rgba(245,158,11,.10); border:1px solid rgba(245,158,11,.35); color:#fbbf24; border-radius:10px; padding:10px 14px; font-size:13.5px; margin-bottom:12px; }
div[data-testid="stTabs"] button { font-weight:600; }
footer, #MainMenu { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- helpers
def pchart(fig, key=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif", size=13, color="#c3cadb"), margin=dict(l=10, r=10, t=36, b=10))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpi(col, value, label, color="#e6e9ef"):
    col.markdown(f'<div class="kpi"><div class="v" style="color:{color}">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def available_models() -> list[str]:
    return sorted(d.name for d in ROOT.iterdir() if (d / "phishguard.joblib").exists())


@st.cache_resource(show_spinner="Loading model ...")
def get_engine(model_dir: str) -> Engine:
    return Engine(ROOT / model_dir)


def fmt_pct(x, d=1):
    return "—" if x is None else f"{x * 100:.{d}f}%"


# ----------------------------------------------------------------------------- sidebar
models = available_models()
with st.sidebar:
    st.markdown("### 🛡️ PhishGuard-XAI")
    if not models:
        st.error("No trained model found.")
        st.code("python scripts/make_demo_data.py\npython scripts/make_splits.py --input data/processed/demo.parquet\n"
                "python scripts/train.py --train data/processed/splits/temporal/train.parquet \\\n"
                "       --val data/processed/splits/temporal/val.parquet --fast", language="bash")
        st.stop()
    model_dir = st.selectbox("Model", models, help="Any folder next to the dashboard that contains phishguard.joblib")
    engine = get_engine(model_dir)
    info = engine.info()
    st.caption(f"Trained on {info['trained_rows']:,} rows · {info['rows_with_html']:,} with HTML")
    st.markdown("**Verdict policy**")
    pol = info["policy"]["fast"]
    st.caption(f"Warn ≥ {pol['t_warn']:.2f} · Block ≥ {pol['t_block']:.2f}\n\nRule escalation ≥ {pol['rule_escalation']:.2f}")
    st.divider()
    st.caption("Page analysis is **static**: the server downloads the HTML only (no JavaScript is run, nothing is rendered or "
               "submitted) and refuses private or local addresses.")
    if "demo" in str(info.get("train_file", "")):
        st.markdown('<div class="note">This model was trained on <b>synthetic demo data</b>. Scores are not real results.</div>',
                    unsafe_allow_html=True)

st.markdown(f"""
<div class="pg-hero"><div class="pg-logo">🛡️</div><div>
<p class="pg-title">PhishGuard-XAI</p>
<p class="pg-sub">Hybrid explainable phishing detection &amp; prevention — URL fast path + full page analysis</p></div></div>
<span class="pill ok">● model loaded</span>
<span class="pill {'ok' if info['has_content_models'] else ''}">page-content analysis {'on' if info['has_content_models'] else 'off'}</span>
<span class="pill">4 base learners → stacking → calibration</span>
""", unsafe_allow_html=True)
st.write("")

tab_scan, tab_batch, tab_insights, tab_hist, tab_about = st.tabs(
    ["🔍  Scan", "📦  Batch", "📊  Model insights", "🕘  History", "ℹ️  About"])


# ----------------------------------------------------------------------------- scan tab
def render_result(res: dict):
    state = res["verdict"]["state"]
    color, label, _ = STATE_STYLE[state]
    prob = res["probability"]
    esc = " · escalated by rule engine" if res["verdict"]["escalated"] else ""
    st.markdown(f"""
    <div class="verdict" style="border-color:{color}55;background:linear-gradient(90deg,{color}22,{color}08)">
      <div><div class="big" style="color:{color}">{label}</div>
      <div class="why">{H.escape(res['verdict']['reason'])}{esc}</div></div>
      <div class="pr" style="color:{color}">{prob * 100:.1f}%<small>phishing probability</small></div>
    </div>""", unsafe_allow_html=True)
    if res.get("notice"):
        st.markdown(f'<div class="note">{H.escape(res["notice"])}</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1.1, 1, 1.5])
    with c1:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%", "font": {"size": 34}},
            gauge={"axis": {"range": [0, 100], "tickcolor": MUTED}, "bar": {"color": color, "thickness": .28},
                   "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                   "steps": [{"range": [0, res["policy"]["t_warn"] * 100], "color": "rgba(16,185,129,.18)"},
                             {"range": [res["policy"]["t_warn"] * 100, res["policy"]["t_block"] * 100], "color": "rgba(245,158,11,.18)"},
                             {"range": [res["policy"]["t_block"] * 100, 100], "color": "rgba(239,68,68,.18)"}]}))
        g.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=0))
        pchart(g)
    with c2:
        lat = res["latency_ms"]
        a, b = st.columns(2)
        kpi(a, f"{lat['total']:.0f} ms", "total latency")
        kpi(b, "Full" if res["path"] == "full" else "Fast", "analysis path")
        a.write("")
        b.write("")
        kpi(a, f"{res['rule_score']:.2f}", "rule score", AMBER if res["rule_score"] >= .3 else "#e6e9ef")
        kpi(b, f"{len(res['rules'])}", "rules triggered")
    with c3:
        p = res["url_parts"]
        segs = [("scheme", p["scheme"]), ("subdomain", p["subdomain"] or "—"), ("domain", p["domain"] or "—"),
                ("suffix", p["suffix"] or "—"), ("path", (p["path"] or "/")[:60]), ("query", (p["query"] or "—")[:40])]
        body = "".join(f'<span class="seg"><b>{k}</b>{H.escape(v)}</span>' for k, v in segs)
        st.markdown(f'<div class="card"><h4>URL anatomy</h4>{body}'
                    f'<div style="margin-top:10px;color:#8b95b0;font-size:13px">Registered domain: '
                    f'<b style="color:#e6e9ef">{H.escape(p["registered"] or "?")}</b></div></div>', unsafe_allow_html=True)

    st.markdown("#### Why this verdict?")
    st.caption("Every bar is in log-odds units: right (red) pushes toward *phishing*, left (green) toward *safe*. "
               "Contributions add up exactly to the final score.")
    l, r = st.columns(2)
    with l:
        rows = [("Baseline", res["bias"])] + [(b["label"], b["contribution"]) for b in res["branches"]]
        fig = go.Figure(go.Bar(x=[v for _, v in rows][::-1], y=[k for k, _ in rows][::-1], orientation="h",
                               marker_color=[RED if v > 0 else GREEN for _, v in rows][::-1],
                               hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
        fig.update_layout(title="Contribution of each model", height=60 + 44 * len(rows), xaxis_title="log-odds", bargap=.35)
        pchart(fig)
    with r:
        tf = res["top_features"][:10]
        if tf:
            fig = go.Figure(go.Bar(x=[f["contribution"] for f in tf][::-1], y=[f["feature"] for f in tf][::-1], orientation="h",
                                   marker_color=[RED if f["contribution"] > 0 else GREEN for f in tf][::-1],
                                   customdata=[[f["value"], f["meaning"]] for f in tf][::-1],
                                   hovertemplate="<b>%{y}</b> = %{customdata[0]}<br>%{customdata[1]}<br>%{x:+.2f}<extra></extra>"))
            fig.update_layout(title="Top feature contributions (TreeSHAP)", height=60 + 34 * len(tf), xaxis_title="log-odds", bargap=.3)
            pchart(fig)

    with st.expander("Feature table in plain English", expanded=False):
        df = pd.DataFrame(res["top_features"])
        if len(df):
            df = df.rename(columns={"branch": "Model", "feature": "Feature", "value": "Value", "contribution": "Push", "meaning": "What it means"})
            table(df)
    n1, n2 = st.columns(2)
    for col, key, ttl in ((n1, "top_url_ngrams", "URL fragments the character model reacted to"),
                          (n2, "top_page_words", "Page words the text model reacted to")):
        items = res[key]
        if items:
            fig = go.Figure(go.Bar(x=[i["contribution"] for i in items][::-1], y=[repr(i["token"]) for i in items][::-1], orientation="h",
                                   marker_color=[RED if i["contribution"] > 0 else GREEN for i in items][::-1]))
            fig.update_layout(title=ttl, height=60 + 28 * len(items), bargap=.3)
            with col:
                pchart(fig)

    st.markdown("#### Evidence from the rule engine")
    if res["rules"]:
        order = ["critical", "high", "medium", "low", "info"]
        for h in sorted(res["rules"], key=lambda x: order.index(x["severity"])):
            c = SEV_COLOR[h["severity"]]
            det = f' — <code>{H.escape(h["detail"])}</code>' if h["detail"] else ""
            st.markdown(f'<div class="rule" style="border-color:{c}"><div class="t"><span class="chip" style="background:{c}">'
                        f'{h["severity"]}</span>{H.escape(h["title"])}{det}</div>'
                        f'<div class="d">{H.escape(h["why"])}</div></div>', unsafe_allow_html=True)
    else:
        st.success("No rule fired.")

    if res.get("page"):
        pg = res["page"]
        st.markdown("#### Page snapshot (static analysis, nothing was rendered)")
        a, b, c, d = st.columns(4)
        kpi(a, pg["n_forms"], "forms")
        kpi(b, pg["n_password_fields"], "password fields", RED if pg["n_password_fields"] else "#e6e9ef")
        kpi(c, pg["n_links"], "links")
        kpi(d, pg["hidden_iframes"], "hidden iframes", RED if pg["hidden_iframes"] else "#e6e9ef")
        st.write("")
        st.markdown(f"**Title:** {H.escape(pg['title'] or '—')}")
        if pg["form_action_domains"]:
            st.markdown("**Forms send data to:** " + ", ".join(f"`{x}`" for x in pg["form_action_domains"]))
        if pg["brands_named_offdomain"]:
            st.markdown("**Brands named but not owned by this domain:** " + ", ".join(f"`{x}`" for x in pg["brands_named_offdomain"]))
        if pg["external_link_domains"]:
            st.markdown("**Links to:** " + ", ".join(f"`{x}`" for x in pg["external_link_domains"][:10]))
        with st.expander("Visible text preview"):
            st.text(pg["text_preview"])
    if res.get("fetch"):
        with st.expander("Fetch details"):
            st.json(res["fetch"])


with tab_scan:
    if "url_in" not in st.session_state:
        st.session_state["url_in"] = ""
    ex_cols = st.columns(len(EXAMPLES))
    for col, (name, u) in zip(ex_cols, EXAMPLES.items()):
        try:
            clicked = col.button(name, key=f"ex_{name}", width="stretch")
        except TypeError:
            clicked = col.button(name, key=f"ex_{name}", use_container_width=True)
        if clicked:
            st.session_state["url_in"] = u
    url = st.text_input("Website address", key="url_in", placeholder="https://example.com/login")
    o1, o2 = st.columns([1, 2])
    fetch = o1.toggle("Analyse page content", value=False, disabled=not info["has_content_models"],
                      help="The server downloads the page (static, sandboxed) and runs the full URL + page model.")
    with st.expander("…or paste page HTML instead"):
        pasted = st.text_area("HTML source", height=120, label_visibility="collapsed")
    go_btn = st.button("Analyse", type="primary")
    if go_btn and url.strip():
        with st.spinner("Analysing ..."):
            try:
                st.session_state["last"] = engine.scan(url.strip(), fetch=fetch and not pasted, html=pasted or None, source="dashboard")
            except Exception as e:  # never show a stack trace to the user
                st.session_state["last"] = None
                st.error(f"Could not analyse this input: {e}")
    elif go_btn:
        st.warning("Enter a URL first.")
    if st.session_state.get("last"):
        render_result(st.session_state["last"])
    else:
        st.info("Enter a URL (or pick an example) and press **Analyse**.")


# ----------------------------------------------------------------------------- batch tab
with tab_batch:
    st.markdown("Scan many URLs at once (URL fast path, up to 2,000).")
    up = st.file_uploader("CSV with a `url` column (or one URL per line in a .txt file)", type=["csv", "txt"])
    txt = st.text_area("…or paste URLs, one per line", height=110)
    urls: list[str] = []
    if up is not None:
        if up.name.endswith(".csv"):
            d = pd.read_csv(up)
            col = "url" if "url" in d.columns else d.columns[0]
            urls = d[col].dropna().astype(str).tolist()
        else:
            urls = [x.strip() for x in up.read().decode("utf-8", "ignore").splitlines() if x.strip()]
    elif txt.strip():
        urls = [x.strip() for x in txt.splitlines() if x.strip()]
    if st.button("Scan batch", type="primary", disabled=not urls):
        urls = urls[:2000]
        bar, out, t0 = st.progress(0.0), [], time.time()
        for i, u in enumerate(urls):
            r = engine.scan(u, source="batch", log=False)
            out.append({"url": r["url"], "verdict": r["verdict"]["state"], "probability": r["probability"],
                        "rule_score": r["rule_score"], "rules": ", ".join(h["id"] for h in r["rules"]),
                        "main_signal": r["top_features"][0]["feature"] if r["top_features"] else ""})
            if i % 25 == 0:
                bar.progress((i + 1) / len(urls))
        bar.empty()
        st.session_state["batch"] = pd.DataFrame(out)
        st.session_state["batch_secs"] = time.time() - t0
    if "batch" in st.session_state:
        bd = st.session_state["batch"]
        k = st.columns(4)
        kpi(k[0], f"{len(bd):,}", "URLs scanned")
        kpi(k[1], f"{(bd.verdict == 'BLOCK').sum():,}", "blocked", RED)
        kpi(k[2], f"{(bd.verdict == 'WARN').sum():,}", "suspicious", AMBER)
        kpi(k[3], f"{len(bd) / max(st.session_state['batch_secs'], 1e-9):.0f}/s", "throughput")
        st.write("")
        f = st.multiselect("Filter verdict", ["BLOCK", "WARN", "SAFE"], default=["BLOCK", "WARN", "SAFE"])
        view = bd[bd.verdict.isin(f)].sort_values("probability", ascending=False)
        table(view, column_config={"probability": st.column_config.ProgressColumn("probability", min_value=0, max_value=1, format="%.3f")})
        st.download_button("Download results (CSV)", view.to_csv(index=False).encode(), "phishguard_batch.csv", "text/csv")


# ----------------------------------------------------------------------------- insights tab
def load_results(tag: str):
    d = ROOT / "results" / tag
    m = json.loads((d / "metrics.json").read_text())
    c = json.loads((d / "curves.json").read_text()) if (d / "curves.json").exists() else {}
    return m, c, d


with tab_insights:
    tags = sorted(p.name for p in (ROOT / "results").glob("*") if (p / "metrics.json").exists())
    if not tags:
        st.info("No evaluation results yet. Run `python scripts/evaluate.py --model models --tag main --test name=path/to/test.parquet`.")
    else:
        tag = st.selectbox("Evaluation run", tags)
        M, C, RD = load_results(tag)
        if "demo" in tag or "demo" in str(M["model_info"].get("train_file", "")):
            st.markdown('<div class="note">Evaluation on <b>synthetic demo data</b> — for testing the pipeline only. Do not report these numbers.</div>',
                        unsafe_allow_html=True)
        test = st.radio("Test set", list(M["tests"]), horizontal=True)
        T = M["tests"][test]
        F = T["final"]
        st.caption(f"{T['rows']:,} rows · {T['rows_with_html']:,} with page HTML")
        k = st.columns(6)
        for col, (key, lab, fmt) in zip(k, [("roc_auc", "ROC-AUC", "{:.4f}"), ("pr_auc", "PR-AUC", "{:.4f}"), ("f1", "F1", "{:.4f}"),
                                            ("fpr", "False-positive rate", "{:.2%}"), ("tpr_at_fpr_1pct", "TPR @ 1% FPR", "{:.2%}"),
                                            ("ece", "Calibration error", "{:.4f}")]):
            kpi(col, fmt.format(F[key]) if key in F else "—", lab)
        st.write("")

        i1, i2, i3 = st.tabs(["Accuracy & ablation", "Robustness", "Explanation quality"])
        with i1:
            ab = pd.DataFrame(T["ablation"]).T
            ab.index.name = "model"
            show = ab[["roc_auc", "pr_auc", "f1", "fpr", "tpr_at_fpr_1pct", "ece"]].reset_index()
            fig = go.Figure(go.Bar(x=show["model"], y=show["pr_auc"], marker_color=[BLUE] * (len(show) - 3) + [GREEN] * 3 if len(show) > 3 else GREEN,
                                   text=[f"{v:.3f}" for v in show["pr_auc"]], textposition="outside"))
            fig.update_layout(title="Ablation: PR-AUC of each branch vs. the fused model", height=340,
                              yaxis=dict(range=[max(0, show["pr_auc"].min() - .05), 1.02]))
            pchart(fig)
            table(show)
            if test in C:
                a, b, c = st.columns(3)
                with a:
                    fg = go.Figure(go.Scatter(x=C[test]["roc"]["fpr"], y=C[test]["roc"]["tpr"], mode="lines", line=dict(color=GREEN, width=3)))
                    fg.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=MUTED, dash="dot"))
                    fg.update_layout(title="ROC", height=300, xaxis_title="FPR", yaxis_title="TPR")
                    pchart(fg)
                with b:
                    fg = go.Figure(go.Scatter(x=C[test]["pr"]["recall"], y=C[test]["pr"]["precision"], mode="lines", line=dict(color=BLUE, width=3)))
                    fg.update_layout(title="Precision-Recall", height=300, xaxis_title="Recall", yaxis_title="Precision")
                    pchart(fg)
                with c:
                    cal = pd.DataFrame(C[test]["calibration"])
                    fg = go.Figure()
                    fg.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=MUTED, dash="dot"))
                    fg.add_trace(go.Scatter(x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers", line=dict(color=AMBER, width=3)))
                    fg.update_layout(title="Calibration", height=300, xaxis_title="Predicted", yaxis_title="Observed")
                    pchart(fg)
            st.markdown("**Operating points** (thresholds chosen on the validation split)")
            table(pd.DataFrame(T["operating_point"]).T.reset_index().rename(columns={"index": "path"}))
            lat = M.get("latency", {})
            if lat:
                st.caption("Latency per scan — fast path: " + (f"p50 {lat['fast_path']['p50_ms']} ms / p95 {lat['fast_path']['p95_ms']} ms" if lat.get("fast_path") else "n/a")
                           + " · full path (HTML supplied): " + (f"p50 {lat['full_path_given_html']['p50_ms']} ms / p95 {lat['full_path_given_html']['p95_ms']} ms" if lat.get("full_path_given_html") else "n/a"))
            imgs = [RD / "fig_shap_url_summary.png", RD / "fig_shap_page_summary.png"]
            imgs = [p for p in imgs if p.exists()]
            if imgs:
                st.markdown("**Global SHAP summaries**")
                for col, p in zip(st.columns(len(imgs)), imgs):
                    col.image(str(p), caption=p.stem.replace("fig_shap_", "").replace("_", " "))
        with i2:
            rb = M.get("robustness")
            if not rb:
                st.info("Robustness was skipped for this run.")
            else:
                st.caption("Detection rate on phishing URLs after label-preserving evasion edits (threshold = warn point). "
                           "Edits marked *held out* were never used for adversarial training.")
                rows = [{"attack": k, "held out": v.get("held_out_from_training"), "detection": v["phish_detection"],
                         "drop": v["detection_drop"], "benign false alarm": v["benign_false_alarm"]} for k, v in rb["url"].items()]
                dfr = pd.DataFrame(rows)
                fig = go.Figure(go.Bar(x=dfr["attack"], y=dfr["detection"], marker_color=[RED if (d or 0) > .1 else GREEN for d in dfr["drop"]],
                                       text=[f"{v:.0%}" for v in dfr["detection"]], textposition="outside"))
                fig.add_hline(y=rb["clean"]["phish_detection"], line_dash="dot", line_color=MUTED,
                              annotation_text=f"clean {rb['clean']['phish_detection']:.0%}")
                fig.update_layout(title="URL evasion: phishing detection rate", height=380, yaxis=dict(range=[0, 1.1]), xaxis_tickangle=-30)
                pchart(fig)
                table(dfr, column_config={"detection": st.column_config.NumberColumn(format="%.3f"),
                                          "drop": st.column_config.NumberColumn(format="%.3f"),
                                          "benign false alarm": st.column_config.NumberColumn(format="%.4f")})
                if rb.get("html"):
                    st.markdown("**Page-content evasion**")
                    hrows = [{"attack": k, "held out": v.get("held_out_from_training"), "detection": v["phish_detection"], "drop": v.get("detection_drop")}
                             for k, v in rb["html"].items()]
                    table(pd.DataFrame(hrows))
                others = [t for t in tags if t != tag]
                if others:
                    cmp_tags = st.multiselect("Compare against other runs (e.g. adversarially trained model)", others)
                    if cmp_tags:
                        fig = go.Figure()
                        for t in [tag] + cmp_tags:
                            m2, _, _ = load_results(t)
                            if m2.get("robustness"):
                                u = m2["robustness"]["url"]
                                fig.add_trace(go.Bar(name=t, x=list(u), y=[v["phish_detection"] for v in u.values()]))
                        fig.update_layout(barmode="group", title="Detection rate under evasion — run comparison", height=400, xaxis_tickangle=-30)
                        pchart(fig)
        with i3:
            ex = M.get("explanation", {})
            if ex.get("fidelity"):
                st.markdown("**Fidelity** — deleting the features SHAP ranks highest should hurt the model far more than deleting random ones.")
                fr = [{"k features removed": int(k[1:]), "logit drop (SHAP top-k)": v["logit_drop_shap_top"],
                       "logit drop (random-k)": v["logit_drop_random"], "ratio": v["ratio"]}
                      for k, v in ex["fidelity"].items() if k.startswith("k")]
                table(pd.DataFrame(fr))
            if ex.get("stability"):
                st.markdown(f"**Stability** — Jaccard overlap of top-{ex['stability']['top_k']} features before/after a harmless URL edit.")
                table(pd.DataFrame([ex["stability"]["jaccard"]]))
            if ex.get("rule_agreement"):
                st.markdown("**SHAP ↔ rule-engine agreement** — when a rule fires, is its matching feature in SHAP's top-5?")
                ra = pd.DataFrame(ex["rule_agreement"]).T.reset_index().rename(columns={"index": "rule"})
                table(ra)


# ----------------------------------------------------------------------------- history tab
with tab_hist:
    rows = store.recent(1000)
    if not rows:
        st.info("No scans recorded yet. Scans from this dashboard, the API and the browser extension appear here.")
    else:
        hd = pd.DataFrame(rows)
        hd["time"] = pd.to_datetime(hd["ts"], unit="s")
        k = st.columns(4)
        kpi(k[0], f"{len(hd):,}", "scans logged")
        kpi(k[1], f"{(hd.state == 'BLOCK').mean():.0%}", "blocked", RED)
        kpi(k[2], f"{(hd.state == 'WARN').mean():.0%}", "suspicious", AMBER)
        kpi(k[3], f"{hd.latency_ms.median():.0f} ms", "median latency")
        st.write("")
        a, b = st.columns([1, 2])
        with a:
            cnt = hd.state.value_counts()
            fig = go.Figure(go.Pie(labels=cnt.index, values=cnt.values, hole=.62, sort=False,
                                   marker_colors=[STATE_STYLE[s][0] for s in cnt.index]))
            fig.update_layout(title="Verdicts", height=300, showlegend=True)
            pchart(fig)
        with b:
            fig = go.Figure(go.Scatter(x=hd["time"], y=hd["prob"], mode="markers",
                                       marker=dict(size=9, color=[STATE_STYLE[s][0] for s in hd.state]), text=hd["url"],
                                       hovertemplate="%{text}<br>%{y:.2f}<extra></extra>"))
            fig.update_layout(title="Risk score over time", height=300, yaxis=dict(range=[0, 1]))
            pchart(fig)
        table(hd[["time", "url", "state", "prob", "rule_score", "path", "source", "latency_ms"]],
              column_config={"prob": st.column_config.ProgressColumn("probability", min_value=0, max_value=1, format="%.3f")})
        if st.button("Clear history"):
            store.clear()
            st.rerun()


# ----------------------------------------------------------------------------- about tab
with tab_about:
    st.markdown("""
### How it works
**1 · Fast path (URL only, a few milliseconds).** Two different learners read the address: LightGBM on ~47 lexical/structural
features, and a TF-IDF character n-gram logistic regression on the raw string.

**2 · Full path (adds the page).** Static HTML analysis (forms, password fields, external form targets, hidden iframes,
obfuscated scripts, brand mentions…) feeds a second LightGBM, and the visible text feeds a TF-IDF text model.

**3 · Fusion & calibration.** A stacking logistic regression combines the branch scores; Platt scaling turns the result into a
calibrated probability. Because every stage is linear in log-odds space, the final score decomposes **exactly** into
per-model and per-feature contributions (TreeSHAP for the trees, coefficients for the linear models).

**4 · Prevention policy.** The probability becomes an action — **SAFE / WARN / BLOCK** — with thresholds chosen on validation
data (block at ≤0.5% false positives, warn at ≥95% recall). A transparent **rule engine** adds human-readable evidence and can
escalate a low-score page that shows strong red flags (e.g. a password form posting to a different domain).

### Limitations (read before trusting a verdict)
- Static analysis cannot see content produced only by JavaScript, or pages that cloak from scanners.
- The brand list is a small seed list; extend `src/phishguard/brands.py` for your region.
- Fresh phishing pages disappear within hours; the model must be re-trained on recent data to keep up.
- A WARN/BLOCK is a risk estimate, not proof. Always verify through the organisation's official channel.
""")
