"""Streamlit dashboard for XAI-NIDS.

Run with:  streamlit run app.py
"""

import json
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config, explain, history, preprocessing
from src.data_loader import load_train_test
from src.predict import predict_dataframe
from src.train import load_model

st.set_page_config(page_title="XAI-NIDS", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = load_model()
    preprocessor = preprocessing.load_preprocessor()
    explainer = explain.build_explainer(model)
    return model, preprocessor, explainer


@st.cache_data
def load_test_data() -> pd.DataFrame:
    _, test_raw = load_train_test()
    return test_raw


# ---------------------------------------------------------------------------
# Upload helpers (return an error message instead of crashing the page)
# ---------------------------------------------------------------------------
def read_uploaded_file(uploaded, no_header: bool) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read an uploaded CSV. Returns (DataFrame, None) or (None, error message)."""
    try:
        uploaded.seek(0)  # rewind, in case the file was already read on an earlier rerun
        if no_header:
            data = pd.read_csv(uploaded, header=None)
            n_cols = data.shape[1]
            if n_cols < len(config.FEATURE_COLUMNS) or n_cols > len(config.COLUMN_NAMES):
                return None, (
                    f"Expected between {len(config.FEATURE_COLUMNS)} and "
                    f"{len(config.COLUMN_NAMES)} columns for a no-header file, but found {n_cols}."
                )
            data.columns = config.COLUMN_NAMES[:n_cols]
        else:
            data = pd.read_csv(uploaded)
            data.columns = data.columns.str.strip()
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as error:
        return None, f"Could not read the file: {error}"
    return data, None


def prepare_uploaded_data(data: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate columns and values. Returns (clean DataFrame, None) or (None, error message)."""
    missing = [c for c in config.FEATURE_COLUMNS if c not in data.columns]
    if missing:
        shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        return None, (
            f"Missing {len(missing)} required column(s): {shown}. "
            "If your file has no header row, tick the checkbox above."
        )

    if data.empty:
        return None, "The file has a header but no data rows."

    data = data.copy()
    for col in preprocessing.NUMERIC_COLUMNS:
        converted = pd.to_numeric(data[col], errors="coerce")
        bad = converted.isna() & data[col].notna()
        if bad.any():
            return None, f"Column '{col}' has {int(bad.sum())} non-numeric value(s)."
        data[col] = converted

    nan_cols = [c for c in config.FEATURE_COLUMNS if data[c].isna().any()]
    if nan_cols:
        shown = ", ".join(nan_cols[:10]) + (" ..." if len(nan_cols) > 10 else "")
        return None, f"Missing (empty) values found in: {shown}. Please fill or remove those rows."

    return data, None


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
def show_explanation(raw_row: pd.DataFrame, model, preprocessor, explainer) -> None:
    """Draw the SHAP explanation for one raw record."""
    X_row = preprocessor.transform(raw_row[config.FEATURE_COLUMNS])
    expl = explain.explain_single(model, X_row, explainer=explainer, top_n=10).iloc[::-1]

    colors = ["#d62728" if v >= 0 else "#1f77b4" for v in expl["shap_value"]]
    labels = [f"{f} = {v:g}" for f, v in zip(expl["feature"], expl["value"])]

    fig = go.Figure(go.Bar(x=expl["shap_value"], y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        title="Why this prediction? (red pushes toward Attack, blue toward Normal)",
        xaxis_title="SHAP value",
        height=450,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "SHAP shows which features moved the model's score for this record. "
        "It explains the model's behaviour, not the real cause of an attack."
    )


def show_prediction_summary(result_row: pd.Series) -> None:
    col1, col2 = st.columns(2)
    col1.metric("Prediction", result_row["label"])
    col2.metric("Attack probability", f"{result_row['attack_probability']:.2f}")


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------
def render_sample_mode(model, preprocessor, explainer, threshold: float) -> None:
    test_raw = load_test_data()

    if "row_idx" not in st.session_state:
        st.session_state.row_idx = 0

    def pick_random_row():
        st.session_state.row_idx = int(np.random.randint(len(test_raw)))

    c1, c2 = st.columns([1, 3])
    c1.button("Pick random row", on_click=pick_random_row)
    idx = c2.number_input("Row number", min_value=0, max_value=len(test_raw) - 1, key="row_idx")

    row = test_raw.iloc[[int(idx)]]
    result = predict_dataframe(row, model=model, preprocessor=preprocessor, threshold=threshold)

    show_prediction_summary(result.iloc[0])
    st.write(f"Actual label in dataset: **{row[config.LABEL_COLUMN].iloc[0]}**")
    show_explanation(row, model, preprocessor, explainer)

    with st.expander("Show raw record"):
        st.dataframe(row.T.astype(str))

    if st.button("Save this prediction to history"):
        history.append_predictions(result, source="test_sample")
        st.success("Saved to history.")


def render_upload_mode(model, preprocessor, explainer, threshold: float) -> None:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv", "txt"])
    no_header = st.checkbox("My file has no header row (raw NSL-KDD format)")

    if uploaded is None:
        st.caption("The file needs all 41 NSL-KDD feature columns. A label column is optional.")
        return

    data, error = read_uploaded_file(uploaded, no_header)
    if error:
        st.error(error)
        return

    data, error = prepare_uploaded_data(data)
    if error:
        st.error(error)
        return

    try:
        results = predict_dataframe(data, model=model, preprocessor=preprocessor, threshold=threshold)
    except Exception as error:
        st.error(f"Prediction failed: {error}")
        return

    n_attacks = int(results["prediction"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", len(results))
    c2.metric("Flagged as Attack", n_attacks)
    c3.metric("Flagged as Normal", len(results) - n_attacks)

    # Table shown and downloaded: predictions, plus the file's own label if it has one
    display = results.copy()
    if config.LABEL_COLUMN in data.columns:
        display["actual_label"] = data[config.LABEL_COLUMN].astype(str).values

    st.dataframe(display.head(500), width="stretch")
    if len(display) > 500:
        st.caption(f"Showing the first 500 of {len(display)} rows. The download contains all rows.")

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download predictions (CSV)",
        data=display.to_csv(index_label="row").encode("utf-8"),
        file_name="xai_nids_predictions.csv",
        mime="text/csv",
    )
    if d2.button("Save all predictions to history"):
        history.append_predictions(results, source="uploaded_csv")
        st.success(f"Saved {len(results)} predictions to history.")

    pos = st.number_input("Explain row number", min_value=0, max_value=len(data) - 1, value=0)
    show_prediction_summary(results.iloc[int(pos)])
    show_explanation(data.iloc[[int(pos)]], model, preprocessor, explainer)


def render_performance_tab() -> None:
    st.info(
        "The test set is KDDTest-21, a harder subset of NSL-KDD. It contains attack types "
        "that never appear in training, so test recall is much lower than train recall."
    )
    st.caption(
        "Metrics below were saved by the last training run using the default threshold of 0.5. "
        "The sidebar threshold slider does not change them."
    )

    for split in ("train", "test"):
        metrics_path = config.REPORTS_DIR / f"metrics_{split}.json"
        if not metrics_path.exists():
            st.warning(f"No metrics for {split}. Run `python -m src.train`.")
            continue
        with open(metrics_path, encoding="utf-8") as f:
            m = json.load(f)
        st.subheader(f"{split.capitalize()} results")
        cols = st.columns(5)
        for col, key in zip(cols, ["accuracy", "precision", "recall", "f1_score", "roc_auc"]):
            col.metric(key, f"{m[key]:.4f}")
        st.caption(
            f"False positives: {m['false_positive']:,} | False negatives: {m['false_negative']:,}"
        )

    st.subheader("Confusion matrices")
    img_cols = st.columns(2)
    for col, split in zip(img_cols, ("train", "test")):
        img = config.FIGURES_DIR / f"confusion_matrix_{split}.png"
        if img.exists():
            col.image(str(img))

    recall_path = config.REPORTS_DIR / "recall_by_attack_test.csv"
    if recall_path.exists():
        st.subheader("Detection rate by attack type (test set, 20 most frequent)")
        recall_df = pd.read_csv(recall_path).sort_values("samples", ascending=False).head(20)
        fig = px.bar(recall_df, x="attack", y="detected_ratio", hover_data=["samples"])
        fig.update_layout(yaxis_range=[0, 1], height=400)
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Run `python -m src.evaluate` to generate the attack-wise detection chart.")

    shap_img = config.FIGURES_DIR / "shap_global_importance.png"
    if shap_img.exists():
        st.subheader("Global feature importance (SHAP)")
        st.image(str(shap_img))
    else:
        st.caption("Run `python -m src.explain` to generate the global SHAP chart.")


def render_history_tab() -> None:
    st.subheader("Saved predictions")
    hist = history.load_history()
    if hist.empty:
        st.write("No predictions saved yet.")
    else:
        st.dataframe(hist.astype(str), width="stretch")
        if st.button("Clear prediction history"):
            history.clear_history()
            st.rerun()

    st.subheader("Training runs")
    runs = history.load_run_history()
    if runs.empty:
        st.write("No training runs logged yet.")
    else:
        st.dataframe(runs, width="stretch")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🛡️ XAI-NIDS")
st.caption("Explainable Machine Learning-Based Network Intrusion Detection System")

try:
    model, preprocessor, explainer = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python -m src.train` first, then refresh this page.")
    st.stop()

threshold = st.sidebar.slider(
    "Attack threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.50,
    step=0.05,
    help="Lower value catches more attacks but raises more false alarms.",
)

tab_predict, tab_perf, tab_history = st.tabs(["Detect and Explain", "Model Performance", "History"])

with tab_predict:
    source = st.radio("Input source", ["Sample from test set", "Upload CSV"], horizontal=True)
    if source == "Sample from test set":
        render_sample_mode(model, preprocessor, explainer, threshold)
    else:
        render_upload_mode(model, preprocessor, explainer, threshold)

with tab_perf:
    render_performance_tab()

with tab_history:
    render_history_tab()