import streamlit as st
from pathlib import Path
import pandas as pd

from src.utils import (
    init_session_state, load_dataframe, detect_target_column,
    dataset_summary, load_saved_bundle
)

st.set_page_config(
    page_title="AI-Powered Banking Fraud Detection",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.metric-card {padding: 1rem; border-radius: 12px; border: 1px solid rgba(128,128,128,.25);}
.hero {padding: 1.5rem 1.5rem .8rem 1.5rem; border-radius: 16px; background: linear-gradient(135deg, rgba(70,90,180,.12), rgba(0,160,130,.10));}
.small-muted {color: #777; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("🏦 Fraud Detection")
st.sidebar.caption("Robust outlier processing • Imbalanced learning • PR diagnostics")

uploaded = st.sidebar.file_uploader("Upload transaction CSV", type=["csv"])
if uploaded is not None:
    try:
        df = load_dataframe(uploaded)
        st.session_state["df"] = df
        detected = detect_target_column(df)
        if detected:
            st.session_state["target_col"] = detected
        st.sidebar.success(f"Loaded {len(df):,} rows")
    except Exception as exc:
        st.sidebar.error(f"Could not read CSV: {exc}")

st.markdown("""
<div class="hero">
<h1>AI-Powered Banking Fraud Detection</h1>
<p>Robust Outlier Processing • Imbalanced Learning • Precision-Recall Diagnostics</p>
</div>
""", unsafe_allow_html=True)

df = st.session_state.get("df")
bundle = load_saved_bundle()
if bundle and "bundle" not in st.session_state:
    st.session_state["bundle"] = bundle
    st.session_state["model_name"] = bundle.get("model_name")

if df is None:
    st.info("Upload a credit-card transaction CSV from the sidebar to begin.")
    st.markdown("""
### What this project does
- Validates and explores transaction data.
- Splits data before fitting preprocessing to prevent leakage.
- Caps numerical outliers with training-only IQR bounds instead of deleting transactions.
- Scales numerical features and one-hot encodes categorical features.
- Supports class weights, SMOTE, or no balancing.
- Compares Logistic Regression, Random Forest, Gradient Boosting, and optional XGBoost.
- Focuses on Precision, Recall, F1, Average Precision (PR-AUC), and PR curves.
- Supports threshold tuning, single-transaction prediction, and batch CSV prediction.

### Pipeline
`Raw Data → Validation → Stratified Split → Imputation → IQR Capping → Scaling → Imbalance Handling → Model → Probability → Threshold → PR Diagnostics`
""")
else:
    summary = dataset_summary(df, st.session_state.get("target_col"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions", f"{summary['rows']:,}")
    c2.metric("Features", f"{summary['features']:,}")
    c3.metric("Fraud", f"{summary['positive']:,}")
    c4.metric("Fraud %", f"{summary['fraud_pct']:.3f}%")
    st.caption(f"Target column: `{summary['target']}`")
    if "metrics" in st.session_state and st.session_state["metrics"]:
        best = max(st.session_state["metrics"], key=lambda x: x["pr_auc"])
        a, b, c = st.columns(3)
        a.metric("Best Model", best["model"])
        b.metric("PR-AUC", f"{best['pr_auc']:.4f}")
        c.metric("Recall", f"{best['recall']:.4f}")

st.divider()
with st.expander("About the Pipeline", expanded=True):
    st.markdown("""
**Why cap outliers?** Extreme values can distort some algorithms, but deleting them can remove genuine fraud. The IQR capper therefore clips extreme numerical values instead of deleting rows.

**Why scaling?** Financial variables may have very different ranges. Standardization helps models such as Logistic Regression operate more reliably.

**Why SMOTE?** Fraud is often the minority class. SMOTE can generate synthetic minority examples, but it must be applied only to training data.

**Why Precision-Recall?** Accuracy can look excellent when fraud is rare even if the model misses many fraud cases. Precision and recall focus directly on the fraud class.

**Why threshold tuning?** A bank may prefer higher recall to catch more fraud or higher precision to reduce false alerts. The decision threshold controls this trade-off.
""")
