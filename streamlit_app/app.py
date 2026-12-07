"""Public Overview and Research views for the monthly forecast experiments."""

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import inputs as preview_inputs
import layout as S

from sp500.demo import DEMO_SEED, make_synthetic_data
from sp500.experiments.walk_forward import (
    DEFAULT_END,
    DEFAULT_START,
    RATE_DELAY,
    run_walk_forward,
    summarize,
)

LABELS = {
    "HistMean": "Historical mean",
    "ZeroReturn": "Zero return",
    "AR1": "AR(1)",
    "Ridge": "Ridge",
}
COLORS = {
    "Actual": "#e5e7eb",
    "HistMean": "#22d3ee",
    "ZeroReturn": "#8b93a7",
    "AR1": "#a78bfa",
    "Ridge": "#34d399",
}


heading = S.section_label


@st.cache_data(show_spinner=False)
def run_demo():
    forecasts, _ = run_walk_forward(make_synthetic_data())
    return forecasts, summarize(forecasts)


def overview():
    S.render_header(
        "Can an LSTM beat the historical mean?",
        "In the 112-month walk-forward, the Attention LSTM’s five-seed average did not beat the expanding historical mean.",
    )
    data = preview_inputs.make_overview_data()
    left, right = st.columns([1, 3.3], gap="medium")
    with left:
        heading("EXPLORE THE INPUTS", "Fictional monthly series")
        period = st.radio("Time range", ["1 year", "5 years", "10 years", "Full history"], index=3)
        overlays = st.multiselect(
            "Overlay",
            [column for column in preview_inputs.FEATURES if column != "SP500"],
            format_func=preview_inputs.label,
            placeholder="Add a variable to overlay",
        )
    with right:
        counts = {"1 year": 12, "5 years": 60, "10 years": 120, "Full history": len(data)}
        visible = data.tail(counts[period])[["SP500", *overlays]]
        index = visible["SP500"]
        change = 100 * (index.iloc[-1] / index.iloc[-2] - 1)
        st.metric("Synthetic S&P 500 level", f"{index.iloc[-1]:,.1f}", f"{change:+.1f}% MoM")
        fig = go.Figure(go.Scatter(
            x=index.index, y=index, mode="lines", name="S&P 500",
            line={"color": COLORS["HistMean"], "width": 2},
        ))
        for column in overlays:
            series = visible[column]
            fig.add_scatter(
                x=series.index, y=100 * series / series.iloc[0], mode="lines",
                name=preview_inputs.label(column), line={"dash": "dot"}, yaxis="y2",
            )
        if overlays:
            fig.update_layout(yaxis2={"overlaying": "y", "side": "right", "showgrid": False,
                                      "title": "Overlay (start = 100)"})
        fig.update_layout(
            **S.plotly_layout(
                height=380, yaxis_title="Synthetic index level",
                margin={"l": 60, "r": 70 if overlays else 25, "t": 45, "b": 45},
            )
        )
        st.plotly_chart(fig, width="stretch")
        st.caption(
            f"{visible.index[0]:%Y-%m} to {visible.index[-1]:%Y-%m} · Fictional monthly values. "
            "Selected overlays use the right axis and start at 100. The fictional rates are positive for this display."
        )

    heading("ABOUT", "One-month S&P 500 log returns")
    st.write("I started this project to practice LSTMs on economic time series and check how their forecasts compare with a historical mean.")

    heading("MODELS", "An example of a monthly forecast on synthetic data")
    forecasts, _ = run_demo()
    selected = st.multiselect("Forecasts to show", list(LABELS), default=["HistMean"], format_func=LABELS.__getitem__, key="overview_models")
    forecast_chart(forecasts, selected)

    heading("MARKET-DATA FINDINGS", "January 2012–April 2021 · 112 forecast months")
    S.finding_rows([
        ("0.03895", "Return RMSE for the expanding historical mean, the lowest in the comparison.", "cyan"),
        ("−0.38%", "Mean R²_OS for Attention LSTM across five seeds.", "amber"),
        ("2 of 5", "Attention LSTM seeds with lower squared error than the historical mean.", "neutral"),
    ])

    heading("EVALUATION PERIODS", "Each experiment has its own historical-mean baseline")
    st.markdown("""
| Experiment | Forecast months | Historical mean |
|---|---|---|
| Original LSTM comparison | May 2021–May 2026 | Fixed at the training-period mean |
| Walk-forward comparison | January 2012–April 2021 | Updated monthly |
""")
    st.caption(
        "Read each score against its own historical-mean baseline. The walk-forward months overlap "
        "the original experiment's training and validation history."
    )


def forecast_chart(forecasts, selected):
    chart = go.Figure()
    names = {"Actual": "Synthetic actual return", **LABELS}
    for column in ["Actual", *selected]:
        chart.add_scatter(
            x=forecasts.index,
            y=forecasts[column],
            name=names[column],
            mode="lines",
            line={"color": COLORS[column]},
        )
    chart.update_layout(
        template="plotly_dark",
        paper_bgcolor="#121a2e",
        plot_bgcolor="#121a2e",
        xaxis_title="Target month",
        yaxis_title="Monthly log return",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.22},
        margin={"l": 64, "r": 24, "t": 24, "b": 96},
    )
    st.plotly_chart(chart, width="stretch")


def market_results():
    heading("MARKET-DATA RESULTS", "Monthly walk-forward · January 2012–April 2021")
    st.markdown("""
| Forecast | Return RMSE | R²_OS |
|---|---:|---:|
| Expanding historical mean | **0.03895** | **0.00%** |
| Attention LSTM · five-seed mean | 0.03903 | −0.38% |
| Ridge | 0.03910 | −0.73% |
| Zero return | 0.03939 | −2.26% |
| AR(1) | 0.03941 | −2.34% |
""")
    st.caption("R²_OS compares squared forecast errors with the expanding historical mean. The LSTM row averages scores across seeds.")

def reproduce():
    S.render_header("Reproduce the workflow", "Run the baseline evaluation on fictional inputs.", icon="experiment")
    heading("SYNTHETIC EVALUATION", "Run the four baseline rules on fictional monthly inputs")
    st.caption("The synthetic data is generated without a predictive relationship between past inputs and future return fluctuations. Use the demo to run the evaluation workflow. Its scores describe the synthetic data only.")
    controls, results = st.columns([1, 2.2], gap="large")
    with controls:
        st.caption(
            f"{DEFAULT_START} to {DEFAULT_END} · generator seed {DEMO_SEED} · "
            f"annual AR(1)/Ridge refits · {RATE_DELAY}-month extra delay for yield inputs"
        )
        if st.button("Run synthetic evaluation", type="primary"):
            st.session_state.show_demo = True
        show_demo = st.session_state.get("show_demo", False)
        if show_demo:
            selected = st.multiselect(
                "Forecasts to show",
                list(LABELS),
                default=["HistMean", "Ridge"],
                format_func=LABELS.__getitem__,
            )

    with results:
        if show_demo:
            with st.spinner("Evaluating monthly forecasts…"):
                forecasts, scores = run_demo()
            st.subheader("Synthetic results", anchor=False)
            forecast_chart(forecasts, selected)
            metrics = scores[["Model", "ReturnRMSE", "R2_OS(%)"]].rename(
                columns={"ReturnRMSE": "Return RMSE", "R2_OS(%)": "R²_OS (%)"}
            )
            metrics["Model"] = metrics["Model"].map(LABELS)
            st.dataframe(
                metrics,
                hide_index=True,
                width="stretch",
                column_config={
                    "Return RMSE": st.column_config.NumberColumn(format="%.5f"),
                    "R²_OS (%)": st.column_config.NumberColumn(format="%.2f"),
                },
            )
        else:
            st.info("Run the synthetic evaluation to see monthly forecasts and scores.")

    with st.expander("Reproduce from the command line"):
        st.code(
            "python examples/make_synthetic_data.py\n"
            "python -m sp500 walk-forward --raw output/demo/synthetic_monthly.csv --out output/demo/baselines",
            language="bash",
        )
        st.code(
            "python -m sp500 walk-forward-lstm --raw output/demo/synthetic_monthly.csv --out output/demo/lstm --seeds 42",
            language="bash",
        )
        st.caption("The second command runs the synthetic Attention LSTM example with one seed.")


def research():
    S.render_header("Research", "The data, the models, and the checks that changed the interpretation.", icon="analytics")
    st.write(
        "The model ranking changed after separating the random seeds. I rechecked the results against "
        "a historical mean, then added Attention LSTM to a walk-forward comparison on the same forecast "
        "months as the four simple baselines."
    )
    data_tab, models_tab, inputs_tab = st.tabs(["Data", "Models", "External variables"])
    with data_tab:
        heading("ORIGINAL INPUT CATALOG", "20 series in six categories")
        for key, category in preview_inputs.CATEGORIES.items():
            names = [name for name, group in preview_inputs.FEATURES.values() if group == key]
            st.markdown(f"**{category}** · {', '.join(names)}")
        heading("INPUT VARIABLES", "The walk-forward uses seven features from six market series")
        st.write("S&P 500 and NASDAQ returns, S&P 500 momentum, log VIX, DXY returns, the Treasury term spread, and changes in the 10-year yield. The last two inputs use an extra month of delay.")
        heading("TARGET DISTRIBUTION", "Synthetic monthly log returns")
        returns = np.log(make_synthetic_data()["SP500"]).diff().dropna()
        fig = go.Figure(go.Histogram(x=returns, marker_color=COLORS["HistMean"]))
        fig.update_layout(**S.plotly_layout(xaxis_title="Monthly log return", yaxis_title="Months"))
        st.plotly_chart(fig, width="stretch")

    with models_tab:
        heading("WHY ANOTHER EXPERIMENT?", "From a single split to repeated one-month forecasts")
        st.markdown("""
1. **Original comparison.** Five models shared one chronological split. Separating the random streams changed the price-RMSE ranking.
2. **Diagnostics.** Reruns used return errors and a fixed training-period mean. All five v1.1 model averages fell below that baseline. Several forecasts barely varied across months.
3. **Walk-forward.** The single split had already been explored. An earlier 112-month window made it possible to compare forecasting rules on the same months, with an expanding historical mean. Attention LSTM was added afterwards to test the same question for the neural model.
""")
        market_results()
        heading("PREDICTIONS AND RESIDUALS", "Synthetic data · baseline forecasts from the shared evaluation code")
        forecasts, _ = run_demo()
        selected = st.multiselect("Forecasts to inspect", list(LABELS), default=["HistMean", "Ridge"], format_func=LABELS.__getitem__, key="research_models")
        forecast_chart(forecasts, selected)
        if selected:
            fig = go.Figure()
            for name in selected:
                fig.add_scatter(x=forecasts.index, y=forecasts[name] - forecasts["Actual"], mode="lines",
                                name=LABELS[name], line={"color": COLORS[name]})
            fig.add_hline(y=0, line_dash="dot", line_color="#a8b0c2")
            fig.update_layout(**S.plotly_layout(height=320, yaxis_title="Forecast minus actual", xaxis_title="Target month"))
            st.plotly_chart(fig, width="stretch")

    with inputs_tab:
        heading("FEATURE ABLATION", "v2-3.4 Attention LSTM · May 2021–May 2026 · five-seed means")
        st.markdown("""
| Inputs | Price RMSE (index points) |
|---|---:|
| 15 market and macro series | 235.36 |
| S&P 500 only | 218.20 |
""")
        st.write("This comparison used reconstructed prices in the original evaluation period. Input transformations increased forecast variation in v2-3.3 and all models still had larger return errors than the historical mean. Sample size and weak predictive signal remain possible explanations.")
        with st.expander("한국어 설명"):
            st.write("원래 단일 분할에서는 시드에 따라 순위가 바뀌었습니다. 이후 과거 평균을 기준선으로 삼고, 별도의 112개월에 매달 예측하는 방식으로 비교했습니다. 위 변수 비교는 기존 61개월의 가격 RMSE 결과입니다.")


def lag_interpretation():
    S.render_header("Lag Interpretation", "What the original attention plots measured.", icon="schema")
    heading("ORIGINAL QUESTION", "What did a high attention weight mean?")
    st.write("The v1 LagAware chart showed peaks at a few input positions. The follow-up compared each model's weights across forecast months with the weights computed from its lag embeddings alone.")
    heading("ATTENTION BY LAG", "How a fixed position preference can produce a peak")
    lags = [f"t−{lag}" for lag in range(12, 0, -1)]
    logits = np.zeros(12)
    logits[9] = 2.5
    weights = np.exp(logits) / np.exp(logits).sum()
    fig = go.Figure()
    fig.add_scatter(x=lags, y=weights, mode="lines+markers", name="Illustrative position weights",
                    line={"color": COLORS["HistMean"]})
    fig.add_hline(y=1 / 12, line_dash="dot", line_color="#a8b0c2", annotation_text="Uniform weight")
    fig.update_layout(**S.plotly_layout(title="Illustrative weights", yaxis_title="Weight", xaxis_title="Lag"))
    st.plotly_chart(fig, width="stretch")
    st.caption("These weights are generated for illustration. The measured market-data diagnostic is summarized below.")
    heading("FOLLOW-UP DIAGNOSTIC", "v1.1 aggregate results")
    S.finding_rows([
        ("≈0.9999", "Correlation with lag-embedding-only weights.", "cyan"),
        ("≈1%", "Relative variation of the attention weights across forecast months.", "neutral"),
    ])
    st.write("The peaks mainly reflected a preference for positions in the input window. Useful forecasting information at those positions remains an open question.")


def data_pipeline():
    S.render_header("Data Pipeline", "From monthly inputs to return errors.", icon="settings")
    architecture, availability, sources, preview = st.tabs(["Architecture", "Availability", "Data sources", "Synthetic preview"])
    with architecture:
        heading("PIPELINE", "Generate or load inputs, forecast, then score")
        S.finding_rows([
            ("Inputs", "One row per month. The public demo generates fictional series with a fixed seed.", "cyan"),
            ("Forecast", "Build lagged features and predict the next month using earlier data.", "neutral"),
            ("Score", "Compare return errors on the same forecast months against the historical mean.", "neutral"),
        ])
    with availability:
        heading("TIMING", "What was available at the forecast date?")
        st.write("Backward filling was removed after it was found to use future values. Fixed publication delays approximate availability; the market-data snapshot still contains revised FRED values.")
    with sources:
        heading("SOURCES", "Historical research inputs and public demo inputs")
        st.write("The private research snapshot combined FRED and Yahoo Finance series. This dashboard renders aggregate results and generates its preview locally.")
    with preview:
        heading("INPUT PREVIEW", "Five recent rows of generated monthly values")
        st.dataframe(make_synthetic_data().tail(), width="stretch")


st.set_page_config(page_title="S&P 500 forecast evaluation", page_icon="◆", layout="wide")
S.inject_style()
pages = [
    st.Page(overview, title="Overview", default=True),
    st.Page(research, title="Research", url_path="research"),
    st.Page(lag_interpretation, title="Lag Interpretation", url_path="lag_interpretation"),
    st.Page(data_pipeline, title="Data Pipeline", url_path="data_pipeline"),
    st.Page(reproduce, title="Reproduce the workflow", url_path="reproduce"),
]
current = st.navigation(pages, position="hidden")
current.run()

st.divider()
links = [page for page in pages if page.title != current.title]
for column, page in zip(st.columns(len(links)), links):
    with column, st.container(border=True):
        st.page_link(page, label=page.title, width="stretch")
