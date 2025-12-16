import os
from pathlib import Path
import json
import base64
from io import BytesIO

import pandas as pd
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

st.set_page_config(layout="wide", page_title="Student Performance Prediction Dashboard")

# ----------------------
# Path helpers
# ----------------------
def project_root() -> Path:
    """Return the project root (parent of the dashboard folder)."""
    return Path(__file__).resolve().parent.parent

def models_dir_candidates():
    root = project_root()
    return [
        root / "models",
        Path.cwd() / "models",
        root / "dashboard" / "models",
    ]

def find_models_dir():
    for p in models_dir_candidates():
        if p.exists() and p.is_dir():
            return p
    # fallback: project_root/models (even if missing, return it)
    return project_root() / "models"

# ----------------------
# Safe loaders & helpers
# ----------------------
@st.cache_data
def load_feature_columns_safe() -> list:
    """Load feature_columns.txt from models dir; return list or raise with message."""
    md = find_models_dir()
    fpath = md / "feature_columns.txt"
    if not fpath.exists():
        # try alternate locations
        alt = project_root() / "models" / "feature_columns.txt"
        if alt.exists():
            fpath = alt
    if not fpath.exists():
        raise FileNotFoundError(f"feature_columns.txt not found. Checked: {fpath}")
    with open(fpath, "r", encoding="utf-8") as f:
        cols = [c.strip() for c in f.read().splitlines() if c.strip()]
    return cols

@st.cache_resource
def load_models_safe():
    """Attempt to load rf and xgb models; return dict with None entries when missing."""
    md = find_models_dir()
    rf_path = md / "rf_model.pkl"
    xgb_path = md / "xgb_model.pkl"

    # allow fallback to project_root/models
    root = project_root()
    if not rf_path.exists():
        rf_alt = root / "models" / "rf_model.pkl"
        if rf_alt.exists():
            rf_path = rf_alt
    if not xgb_path.exists():
        xgb_alt = root / "models" / "xgb_model.pkl"
        if xgb_alt.exists():
            xgb_path = xgb_alt

    result = {"rf": None, "xgb": None, "rf_path": str(rf_path), "xgb_path": str(xgb_path)}
    # Load RF
    if rf_path.exists():
        try:
            result["rf"] = joblib.load(rf_path)
        except Exception as e:
            st.sidebar.error(f"Failed to unpickle RF model: {e}")
            result["rf"] = None
    else:
        st.sidebar.warning(f"RF model not found at: {rf_path}")

    # Load XGB
    if xgb_path.exists():
        try:
            result["xgb"] = joblib.load(xgb_path)
        except Exception as e:
            st.sidebar.error(f"Failed to unpickle XGB model: {e}")
            result["xgb"] = None
    else:
        # XGBoost optional
        st.sidebar.info(f"XGBoost not found at: {xgb_path} (optional)")

    return result

def reindex_input_df(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0
    # drop extra columns not in feature_cols
    return df[feature_cols]

def df_to_download_link(df: pd.DataFrame, filename="predictions.csv"):
    csv = df.to_csv(index=False).encode()
    b64 = base64.b64encode(csv).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download {filename}</a>'
    return href

# ----------------------
# Sidebar (diagnostics + config)
# ----------------------
st.sidebar.title("Configuration & Diagnostics")
md = find_models_dir()
st.sidebar.write("Project root:", project_root())
st.sidebar.write("Working dir (cwd):", Path.cwd())
st.sidebar.write("Models dir checked:", md)

# list models dir contents (safe)
try:
    files = list(md.glob("*"))
    st.sidebar.write("Models dir listing:")
    for f in files:
        st.sidebar.write("-", f.name)
except Exception as e:
    st.sidebar.write("Could not list models directory:", e)

# Load models and feature list (wrapped)
models_loaded = load_models_safe()
rf = models_loaded.get("rf")
xgb = models_loaded.get("xgb")

# Load feature columns - wrap with try to show friendly message in UI
feature_cols = None
try:
    feature_cols = load_feature_columns_safe()
except Exception as e:
    st.sidebar.error(f"feature_columns.txt not found or failed to load: {e}")
    feature_cols = None

st.sidebar.markdown("---")
st.sidebar.write("sklearn version:", None)
try:
    import sklearn
    st.sidebar.write(sklearn.__version__)
except Exception:
    st.sidebar.write("sklearn not available")

# ----------------------
# Main layout
# ----------------------
st.title("🎓 Student Performance Prediction — Professional Dashboard")

st.markdown(
    """
This dashboard performs single and batch predictions using saved models.
If something fails, check the sidebar diagnostics for paths & errors.
"""
)

col_left, col_right = st.columns((2, 1))

with col_left:
    st.header("Data / Upload")
    uploaded = st.file_uploader("Upload processed CSV (train/test format) for analysis or batch prediction", type=["csv"])
    if uploaded is not None:
        try:
            df_uploaded = pd.read_csv(uploaded)
            st.subheader("Preview (first 10 rows)")
            st.dataframe(df_uploaded.head(10))
        except Exception as e:
            st.error(f"Failed to read uploaded CSV: {e}")
            df_uploaded = None
    else:
        st.info("No file uploaded. You can upload `data/processed/test.csv` or `data/processed/train.csv` for evaluation.")

    st.markdown("---")
    if uploaded is not None and "target" in df_uploaded.columns:
        st.subheader("Target distribution (uploaded)")
        fig, ax = plt.subplots()
        df_uploaded["target"].value_counts().plot(kind="bar", ax=ax)
        ax.set_xlabel("Target (0=Fail, 1=Pass)")
        st.pyplot(fig)

with col_right:
    st.header("Models loaded")
    st.write(f"- RandomForest: {'✅' if rf is not None else '❌'}")
    st.write(f"- XGBoost: {'✅' if xgb is not None else '❌'}")
    st.write(f"Feature columns loaded: {len(feature_cols) if feature_cols else 'None'}")
    if st.button("Show first 50 feature names"):
        if feature_cols:
            st.write(feature_cols[:50])
        else:
            st.warning("feature_columns.txt not available")

st.markdown("---")

# ----------------------
# Model quick-eval (if upload present)
# ----------------------
if uploaded is not None and feature_cols and "target" in df_uploaded.columns:
    st.header("Quick evaluation on uploaded dataset")
    try:
        X = reindex_input_df(df_uploaded.drop(columns=["target"], errors="ignore"), feature_cols)
        y = df_uploaded["target"].astype(int)
        rows = []
        if rf is not None:
            try:
                pred_rf = rf.predict(X)
                prob_rf = rf.predict_proba(X)[:, 1]
                rows.append(("RandomForest", accuracy_score(y, pred_rf), f1_score(y, pred_rf), roc_auc_score(y, prob_rf)))
            except Exception as e:
                st.warning(f"RF eval failed: {e}")
        if xgb is not None:
            try:
                pred_xgb = xgb.predict(X)
                prob_xgb = xgb.predict_proba(X)[:, 1]
                rows.append(("XGBoost", accuracy_score(y, pred_xgb), f1_score(y, pred_xgb), roc_auc_score(y, prob_xgb)))
            except Exception as e:
                st.warning(f"XGB eval failed: {e}")

        if rows:
            eval_df = pd.DataFrame(rows, columns=["Model", "Accuracy", "F1", "ROC-AUC"]).set_index("Model")
            st.table(eval_df.round(3))
        else:
            st.info("No models could be evaluated on the uploaded data.")
    except Exception as e:
        st.error(f"Evaluation failed: {e}")

st.markdown("---")
st.header("Global Feature Importance (RandomForest)")

if rf is None or not feature_cols:
    st.info("RandomForest or feature_columns not available — feature importance disabled.")
else:
    try:
        importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
        fig, ax = plt.subplots(figsize=(8, 6))
        importances[-30:].plot(kind="barh", ax=ax)
        ax.set_title("Top 30 feature importances (RandomForest)")
        st.pyplot(fig)
    except Exception as e:
        st.warning(f"Could not compute feature importance: {e}")

st.markdown("---")

# ----------------------
# SHAP (compute only on demand)
# ----------------------
shap_button = st.button("Compute SHAP summary (RandomForest) — compute only on request")
if shap_button:
    if rf is None or not feature_cols:
        st.warning("RF model or feature columns missing — cannot compute SHAP.")
    else:
        try:
            import shap
            st.info("Computing SHAP on a representative sample (may take time)...")
            # build a small sample: try uploaded data, otherwise random zeros with shape
            if uploaded is not None:
                sample_df = reindex_input_df(df_uploaded.drop(columns=["target"], errors="ignore").sample(min(200, max(1, len(df_uploaded)))), feature_cols)
            else:
                # small zero/median sample to avoid extremely long computations
                sample_df = pd.DataFrame(np.zeros((min(50, len(feature_cols)), len(feature_cols))), columns=feature_cols)
            explainer = shap.TreeExplainer(rf)
            shap_values = explainer.shap_values(sample_df)
            st.set_option('deprecation.showPyplotGlobalUse', False)
            fig = shap.summary_plot(shap_values[1], sample_df, show=False)
            st.pyplot(bbox_inches="tight")
        except Exception as e:
            st.warning(f"SHAP computation failed or is unsupported: {e}")

st.markdown("---")
st.header("Single-record prediction")

with st.form("single_predict"):
    st.write("Enter a few common numeric fields (if present). For other features, paste JSON in the 'Other features' field.")
    input_vals = {}
    for c in ["age", "studytime", "failures", "absences", "G1", "G2"]:
        if feature_cols and c in feature_cols:
            input_vals[c] = st.number_input(c, value=0)
    other_text = st.text_area("Other features as JSON (e.g. {\"schoolsup_Yes\":1})", value="{}")
    submit = st.form_submit_button("Predict single record")

if submit:
    try:
        other = json.loads(other_text)
    except Exception as e:
        st.error(f"Invalid JSON: {e}")
        other = {}

    rec = {}
    rec.update(input_vals)
    rec.update(other)
    if not feature_cols:
        st.error("Feature columns not loaded; cannot run prediction.")
    else:
        single_df = pd.DataFrame([rec])
        single_df = reindex_input_df(single_df, feature_cols)
        proba_list = []
        preds = []
        if rf is not None:
            try:
                p_rf = rf.predict_proba(single_df)[:, 1][0]
                preds.append(int(p_rf >= 0.5))
                proba_list.append(p_rf)
            except Exception as e:
                st.warning(f"RF predict failed: {e}")
        if xgb is not None:
            try:
                p_x = xgb.predict_proba(single_df)[:, 1][0]
                preds.append(int(p_x >= 0.5))
                proba_list.append(p_x)
            except Exception as e:
                st.warning(f"XGB predict failed: {e}")

        if proba_list:
            final_proba = float(np.mean(proba_list))
            final_pred = int(final_proba >= 0.5)
            st.success(f"Prediction: {final_pred} (probability: {final_proba:.3f})")
        else:
            st.error("No model produced a probability. Check models in sidebar.")

st.markdown("---")
st.header("Batch prediction (CSV)")

batch = st.file_uploader("Upload CSV for batch prediction", key="batch", type=["csv"])
if batch is not None:
    try:
        df_batch = pd.read_csv(batch)
        st.write("Preview:")
        st.dataframe(df_batch.head())
        if feature_cols:
            X_batch = reindex_input_df(df_batch, feature_cols)
            choice = st.selectbox("Model for prediction", ["RandomForest", "XGBoost", "Ensemble"])
            if st.button("Run batch prediction"):
                probs = None
                preds = None
                if choice == "RandomForest" and rf is not None:
                    preds = rf.predict(X_batch)
                    probs = rf.predict_proba(X_batch)[:, 1]
                elif choice == "XGBoost" and xgb is not None:
                    preds = xgb.predict(X_batch)
                    probs = xgb.predict_proba(X_batch)[:, 1]
                else:
                    arrs = []
                    if rf is not None:
                        arrs.append(rf.predict_proba(X_batch)[:, 1])
                    if xgb is not None:
                        arrs.append(xgb.predict_proba(X_batch)[:, 1])
                    if arrs:
                        probs = np.mean(np.vstack(arrs), axis=0)
                        preds = (probs >= 0.5).astype(int)
                if preds is not None:
                    df_batch["predicted_target"] = preds
                    if probs is not None:
                        df_batch["predicted_proba"] = probs
                    st.dataframe(df_batch.head())
                    st.markdown(df_to_download_link(df_batch, filename="predictions.csv"), unsafe_allow_html=True)
                else:
                    st.error("No predictions produced. Check the models.")
        else:
            st.error("feature_columns.txt not loaded; cannot run batch prediction.")
    except Exception as e:
        st.error(f"Failed to process batch file: {e}")

st.caption("Run this app with `streamlit run dashboard/app.py` from project root.")
