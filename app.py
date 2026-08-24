"""Streamlit dashboard for PulseML's monitoring evidence."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import Settings
from src.data_loader import DataValidationError, read_csv_pair
from src.service import build_demo_snapshot, build_monitoring_snapshot

APP_CSS = """
<style>
    :root { color-scheme: dark; }
    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(20,184,166,.13), transparent 34rem),
            radial-gradient(circle at 95% 12%, rgba(56,189,248,.11), transparent 30rem),
            #07111f;
    }
    [data-testid="stHeader"] { background: rgba(7,17,31,.72); backdrop-filter: blur(16px); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091827 0%, #07111f 100%);
        border-right: 1px solid rgba(45,212,191,.16);
    }
    .block-container { max-width: 1220px; padding-top: 2.3rem; padding-bottom: 4rem; }
    .pulse-hero {
        padding: clamp(1.5rem, 4vw, 3.2rem);
        border: 1px solid rgba(45,212,191,.25);
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(13,148,136,.16), rgba(2,132,199,.08));
        box-shadow: 0 22px 70px rgba(0,0,0,.22);
        margin-bottom: 1rem;
    }
    .pulse-kicker { color: #5eead4; font: 700 .72rem/1.3 monospace; letter-spacing: .16em; }
    .pulse-title {
        margin: .5rem 0 .7rem;
        color: #f8fafc;
        font-size: clamp(3rem, 8vw, 6.8rem);
        font-weight: 800;
        letter-spacing: -.065em;
        line-height: .9;
    }
    .pulse-subtitle { max-width: 760px; color: #a5b4c7; font-size: 1.05rem; line-height: 1.7; }
    .pulse-tags { display: flex; flex-wrap: wrap; gap: .55rem; margin: 1.1rem 0 1.6rem; }
    .pulse-tag {
        padding: .38rem .72rem;
        border: 1px solid rgba(45,212,191,.25);
        border-radius: 999px;
        color: #5eead4;
        background: rgba(13,148,136,.08);
        font: 700 .68rem/1.2 monospace;
        letter-spacing: .08em;
    }
    div[data-testid="stMetric"] {
        min-height: 132px;
        padding: 1.15rem 1.25rem;
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 18px;
        background: rgba(15,23,42,.72);
        box-shadow: 0 12px 36px rgba(0,0,0,.12);
    }
    div[data-testid="stMetricValue"] { color: #f8fafc; letter-spacing: -.035em; }
    .pulse-note {
        padding: 1rem 1.15rem;
        border-left: 4px solid #f59e0b;
        border-radius: 12px;
        background: rgba(245,158,11,.08);
        color: #dbe4ef;
        line-height: 1.6;
    }
    .pulse-section {
        margin: 1.3rem 0 .7rem;
        color: #5eead4;
        font: 700 .75rem/1.3 monospace;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .stTabs [data-baseweb="tab-list"] { gap: .4rem; overflow-x: auto; }
    .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: .65rem .9rem; }
    .stButton button { min-height: 2.8rem; border-radius: 12px; font-weight: 700; }
    [data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,.14); border-radius: 14px; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem .85rem 3rem; }
        .pulse-hero { border-radius: 20px; }
        .pulse-title { font-size: 3.5rem; }
    }
</style>
"""


@st.cache_data(show_spinner=False)
def cached_demo_snapshot() -> dict[str, object]:
    """Build the deterministic scenario once for a Streamlit process."""

    return build_demo_snapshot(Settings.from_environment())


def _metric_value(value: object, digits: int = 3) -> str:
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _as_record(value: object, name: str) -> dict[str, object]:
    """Narrow a service response value at the presentation boundary."""

    if not isinstance(value, dict):
        msg = f"{name} must be an object"
        raise TypeError(msg)
    return value


def _render_hero(snapshot: dict[str, object]) -> None:
    evidence = str(snapshot["evidence_status"]).upper()
    st.markdown(
        f"""
        <div class="pulse-hero">
          <div class="pulse-kicker">MODEL OBSERVABILITY · {evidence}</div>
          <div class="pulse-title">PulseML</div>
          <div class="pulse-subtitle">
            Inspect distribution shift and labeled performance change through transparent,
            reproducible evidence—not a mysterious red/green badge.
          </div>
          <div class="pulse-tags">
            <span class="pulse-tag">HELD-OUT EVALUATION</span>
            <span class="pulse-tag">PSI + KS</span>
            <span class="pulse-tag">BONFERRONI CORRECTION</span>
            <span class="pulse-tag">FASTAPI</span>
            <span class="pulse-tag">NO CREDENTIALS</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_snapshot() -> dict[str, object] | None:
    st.sidebar.markdown("## PulseML")
    st.sidebar.caption("Evidence-first model monitoring")
    mode = st.sidebar.radio(
        "Data source",
        ["Built-in synthetic scenario", "Upload labeled CSV pair"],
    )
    if mode == "Built-in synthetic scenario":
        st.sidebar.info(
            "Deterministic simulated transactions with intentional covariate shift. "
            "Metrics are demonstration evidence only."
        )
        with st.spinner("Running reproducible monitoring pipeline…"):
            return cached_demo_snapshot()

    st.sidebar.markdown("### CSV contract")
    st.sidebar.caption(
        "Reference and current files need the same numeric features and a binary 0/1 target. "
        "Each file: 200-5,000 rows; maximum 50 features. Files are processed in memory."
    )
    target_column = st.sidebar.text_input("Target column", value="is_fraud")
    reference_file = st.sidebar.file_uploader("Reference CSV", type=["csv"])
    current_file = st.sidebar.file_uploader("Current CSV", type=["csv"])
    run = st.sidebar.button(
        "Analyze uploaded pair",
        type="primary",
        use_container_width=True,
        disabled=reference_file is None or current_file is None,
    )
    if run and reference_file is not None and current_file is not None:
        try:
            base = Settings.from_environment()
            settings = replace(base, target_column=target_column.strip())
            pair = read_csv_pair(
                reference_file,
                current_file,
                target_column=settings.target_column,
                settings=settings,
            )
            with st.spinner("Training holdout model and computing drift evidence…"):
                st.session_state["uploaded_snapshot"] = build_monitoring_snapshot(pair, settings)
        except (DataValidationError, TypeError, ValueError) as error:
            st.sidebar.error(str(error))
            st.session_state.pop("uploaded_snapshot", None)
    return st.session_state.get("uploaded_snapshot")


def _render_alerts(snapshot: dict[str, object]) -> None:
    alerts = _as_record(snapshot["alerts"], "alerts")
    drift = _as_record(alerts["drift"], "alerts.drift")
    performance = _as_record(alerts["performance"], "alerts.performance")
    left, right = st.columns(2)
    with left:
        if drift["alert"]:
            st.warning(f"**Distribution review** · {drift['message']}")
        else:
            st.success(f"**Distribution stable** · {drift['message']}")
    with right:
        if performance["alert"]:
            st.warning(f"**Performance review** · {performance['message']}")
        else:
            st.success(f"**Performance stable** · {performance['message']}")


def _render_overview(snapshot: dict[str, object]) -> None:
    dataset = _as_record(snapshot["dataset"], "dataset")
    drift = _as_record(snapshot["drift"], "drift")
    performance = _as_record(snapshot["performance"], "performance")
    current_metrics = _as_record(performance["current"], "performance.current")

    columns = st.columns(5)
    columns[0].metric("Reference rows", f"{int(dataset['reference_rows']):,}")
    columns[1].metric("Current rows", f"{int(dataset['current_rows']):,}")
    columns[2].metric("Drift share", f"{float(drift['drift_share']):.0%}")
    columns[3].metric("Current F1", _metric_value(current_metrics["f1"]))
    columns[4].metric(
        "F1 change",
        _metric_value(performance["f1_change"]),
        delta=_metric_value(performance["f1_change"]),
    )
    st.markdown('<div class="pulse-section">Decision signals</div>', unsafe_allow_html=True)
    _render_alerts(snapshot)

    st.markdown('<div class="pulse-section">Evidence boundary</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="pulse-note">
          Dataset drift means the observed feature distributions changed under the configured
          statistical criteria. It does not prove that the model failed. Performance metrics
          require current labels, and synthetic metrics do not establish real-world fraud quality.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_drift(snapshot: dict[str, object]) -> None:
    drift = _as_record(snapshot["drift"], "drift")
    feature_frame = pd.DataFrame(drift["features"])
    threshold = float(dict(drift["thresholds"])["psi_feature"])
    colors = ["#f59e0b" if value else "#2dd4bf" for value in feature_frame["drifted"]]
    figure = go.Figure(
        go.Bar(
            x=feature_frame["feature"],
            y=feature_frame["psi"],
            marker_color=colors,
            hovertemplate="%{x}<br>PSI %{y:.4f}<extra></extra>",
        )
    )
    figure.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#fb7185",
        annotation_text=f"PSI criterion {threshold:.2f}",
    )
    figure.update_layout(
        title="Population Stability Index by feature",
        xaxis_title=None,
        yaxis_title="PSI",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,.35)",
        font_color="#cbd5e1",
        margin={"l": 24, "r": 24, "t": 70, "b": 24},
        height=420,
    )
    st.plotly_chart(figure, use_container_width=True)
    st.dataframe(
        feature_frame[
            [
                "feature",
                "drifted",
                "psi",
                "ks_statistic",
                "ks_pvalue",
                "reference_mean",
                "current_mean",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )
    st.caption(str(drift["method"]))


def _render_performance(snapshot: dict[str, object]) -> None:
    performance = _as_record(snapshot["performance"], "performance")
    reference = _as_record(performance["reference_holdout"], "performance.reference_holdout")
    current = _as_record(performance["current"], "performance.current")
    metrics = ["accuracy", "f1", "precision", "recall", "roc_auc", "average_precision"]
    figure = go.Figure()
    figure.add_bar(
        name="Reference holdout",
        x=metrics,
        y=[reference[item] for item in metrics],
        marker_color="#2dd4bf",
    )
    figure.add_bar(
        name="Current labeled data",
        x=metrics,
        y=[current[item] for item in metrics],
        marker_color="#38bdf8",
    )
    figure.update_layout(
        barmode="group",
        yaxis_range=[0, 1],
        yaxis_title="Score",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,.35)",
        font_color="#cbd5e1",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 24, "r": 24, "t": 70, "b": 24},
        height=430,
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Reference metrics come from a stratified holdout excluded from fitting. "
        "Current metrics use all labeled current rows."
    )


def _render_evidence(snapshot: dict[str, object]) -> None:
    st.markdown("#### Reproducibility contract")
    st.markdown(
        "- The built-in scenario is deterministic for the configured random seed.\n"
        "- Model metrics use an untouched stratified holdout.\n"
        "- KS p-values use a Bonferroni family-wise correction.\n"
        "- PSI bins are derived only from reference quantiles.\n"
        "- Uploaded files are bounded, numeric, labeled, aligned, and processed in memory."
    )
    st.markdown("#### Machine-readable snapshot")
    st.json(snapshot, expanded=False)


def _render_api() -> None:
    st.markdown("#### Run the backend")
    st.code("uvicorn api.main:app --host 127.0.0.1 --port 8000", language="bash")
    st.markdown("Interactive OpenAPI documentation: `http://127.0.0.1:8000/docs`")
    st.code(
        "curl http://127.0.0.1:8000/health\n"
        "curl http://127.0.0.1:8000/v1/demo\n"
        "curl http://127.0.0.1:8000/v1/drift\n"
        "curl http://127.0.0.1:8000/v1/performance",
        language="bash",
    )
    st.caption(
        "POST /v1/monitor accepts bounded labeled reference/current JSON records. "
        "The API is included and tested, but no public API host is claimed."
    )


def main() -> None:
    st.set_page_config(
        page_title="PulseML · Model Monitoring",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    snapshot = _load_snapshot()
    if snapshot is None:
        st.title("Upload two labeled CSV files to begin")
        st.info("No file is transmitted or persisted by PulseML application code.")
        return

    _render_hero(snapshot)
    if snapshot["evidence_status"] == "synthetic demonstration":
        st.info(
            "Synthetic demonstration: this scenario validates the monitoring pipeline and UI; "
            "its model scores are not evidence of real fraud-detection quality."
        )

    overview_tab, drift_tab, performance_tab, evidence_tab, api_tab = st.tabs(
        ["Overview", "Drift evidence", "Performance", "Reproducibility", "API"]
    )
    with overview_tab:
        _render_overview(snapshot)
    with drift_tab:
        _render_drift(snapshot)
    with performance_tab:
        _render_performance(snapshot)
    with evidence_tab:
        _render_evidence(snapshot)
    with api_tab:
        _render_api()

    st.markdown('<div class="pulse-section">Known limitations</div>', unsafe_allow_html=True)
    for limitation in snapshot["limitations"]:
        st.markdown(f"- {limitation}")


if __name__ == "__main__":
    main()
