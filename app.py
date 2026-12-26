
from __future__ import annotations
import sqlite3
import json
import os
from datetime import timedelta
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch
from mlflow.tracking import MlflowClient

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "mlflow.db"
TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{DB_PATH.as_posix()}"
)
EXPERIMENT_NAME = "smart-shop-restock-planner"


def repair_mlflow_artifact_paths():
    """Make stored MLflow artifact paths portable across operating systems."""
    if not DB_PATH.exists():
        return

    def make_local_uri(old_uri):
        if not old_uri:
            return old_uri

        normalized = old_uri.replace("\\", "/")
        marker = "/mlruns/"

        if marker not in normalized:
            return old_uri

        relative_path = normalized.split(marker, 1)[1]
        local_path = PROJECT_DIR / "mlruns" / Path(relative_path)

        return local_path.resolve().as_uri()

    with sqlite3.connect(DB_PATH) as connection:
        connection.execute(
            "UPDATE experiments SET artifact_location = ? "
            "WHERE artifact_location LIKE ?",
            ("file:" + str((PROJECT_DIR / "mlruns" / "0").resolve()).replace("\\", "/"),
             "%/mlruns/0")
        )

        rows = connection.execute(
            "SELECT experiment_id, artifact_location FROM experiments"
        ).fetchall()

        for experiment_id, old_uri in rows:
            new_uri = make_local_uri(old_uri)
            if new_uri != old_uri:
                connection.execute(
                    "UPDATE experiments SET artifact_location = ? "
                    "WHERE experiment_id = ?",
                    (new_uri, experiment_id)
                )

        for table, column in [
            ("runs", "artifact_uri"),
            ("logged_models", "artifact_location"),
        ]:
            rows = connection.execute(
                f"SELECT rowid, {column} FROM {table}"
            ).fetchall()

            for row_id, old_uri in rows:
                new_uri = make_local_uri(old_uri)
                if new_uri != old_uri:
                    connection.execute(
                        f"UPDATE {table} SET {column} = ? WHERE rowid = ?",
                        (new_uri, row_id)
                    )

        connection.commit()


mlflow.set_tracking_uri(TRACKING_URI)
repair_mlflow_artifact_paths()

st.set_page_config(page_title="Smart Shop Restock Planner", page_icon="📦", layout="wide")
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
      :root {
        --bg: #080d18; --panel: #101a2b; --panel-2: #142238;
        --line: rgba(148, 171, 207, .16); --muted: #91a2bc;
        --text: #edf4ff; --mint: #55e6bd; --blue: #70a7ff;
      }
      html, body, [class*="css"] {font-family: 'DM Sans', sans-serif;}
      .stApp {
        background:
          radial-gradient(ellipse at 8% 0%, rgba(54,111,177,.16), transparent 32%),
          radial-gradient(ellipse at 94% 12%, rgba(35,190,157,.10), transparent 30%),
          #080d18;
        color: var(--text);
      }
      [data-testid="stHeader"] {background: rgba(8,13,24,.78);}
      [data-testid="stToolbar"] {right: 1rem;}
      .block-container {max-width: 1500px; padding-top: 1.2rem; padding-bottom: 4rem;}
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1728, #0a1220);
        border-right: 1px solid var(--line);
      }
      section[data-testid="stSidebar"] * {color: #dce8fa;}
      .brandbar {display:flex; align-items:center; justify-content:space-between; gap:1rem;
        padding:.25rem .1rem 1.1rem; border-bottom:1px solid var(--line); margin-bottom:1.2rem;}
      .brand {font:700 1rem 'Space Grotesk'; letter-spacing:.02em; color:#f5f8ff;}
      .brand-mark {display:inline-grid; place-items:center; width:34px; height:34px; margin-right:.6rem;
        border-radius:11px; background:linear-gradient(135deg,#5be6c0,#5d9eff); color:#071522; font-weight:900;}
      .live-pill {border:1px solid rgba(85,230,189,.28); background:rgba(85,230,189,.08);
        color:#76efca; border-radius:999px; padding:.35rem .7rem; font-size:.72rem; font-weight:700;}
      .hero {position:relative; overflow:hidden; padding:2.2rem 2.4rem; border-radius:24px; margin:.55rem 0 1.15rem;
        border:1px solid rgba(130,173,220,.20);
        background: radial-gradient(circle at 82% 18%, rgba(85,230,189,.22), transparent 23%),
        radial-gradient(circle at 100% 100%, rgba(90,130,255,.18), transparent 35%),
        linear-gradient(115deg,#101e34 0%,#142b42 55%,#102b31 100%);
        box-shadow:0 22px 70px rgba(0,0,0,.22);}
      .hero:after {content:""; position:absolute; width:250px; height:250px; right:-90px; top:-120px;
        border:1px solid rgba(255,255,255,.10); border-radius:50%; box-shadow:0 0 0 25px rgba(255,255,255,.025),0 0 0 55px rgba(255,255,255,.018);}
      .hero h1 {font:700 clamp(1.8rem,3vw,2.65rem) 'Space Grotesk'; letter-spacing:-.045em;
        margin:0 0 .65rem; color:#f7fbff; line-height:1.1;}
      .hero p {font-size:1.02rem; max-width:800px; margin:0; color:#b9cbe0; line-height:1.65;}
      .eyebrow {text-transform:uppercase; letter-spacing:.16em; color:#69e8c2;
        font-weight:700; font-size:.72rem; margin-bottom:.8rem;}
      .hero-foot {display:flex; gap:.55rem; flex-wrap:wrap; margin-top:1.35rem;}
      .hero-chip {font-size:.72rem; color:#dce9f8; padding:.38rem .7rem; border-radius:999px;
        background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.11);}
      .info-card {height:100%; padding:1.1rem 1.15rem; border-radius:17px;
        border:1px solid var(--line); background:linear-gradient(145deg,rgba(21,36,57,.94),rgba(13,24,40,.94));
        transition:transform .22s ease,border-color .22s ease,box-shadow .22s ease;}
      .info-card:hover {transform:translateY(-4px); border-color:rgba(85,230,189,.48);
        box-shadow:0 14px 35px rgba(0,0,0,.2);}
      .info-card h3 {margin:0 0 .45rem; font:600 1rem 'Space Grotesk'; color:#f2f7ff;}
      .info-card p {margin:0; color:#9fb1c9; line-height:1.55; font-size:.9rem;}
      [data-testid="stMetric"] {height:100%; background:linear-gradient(145deg,#14243a,#101a2b);
        border:1px solid var(--line); padding:17px 19px; border-radius:17px;
        box-shadow:0 10px 28px rgba(0,0,0,.12); transition:transform .2s ease,border-color .2s ease;}
      [data-testid="stMetric"]:hover {transform:translateY(-3px); border-color:rgba(112,167,255,.45);}
      [data-testid="stMetricLabel"] {color:#9fb1c9 !important; font-weight:600;}
      [data-testid="stMetricValue"] {font:700 1.8rem 'Space Grotesk'; color:#f4f8ff;}
      [data-testid="stMetricDelta"] {font-weight:600;}
      .section-kicker {font-size:.72rem; text-transform:uppercase; letter-spacing:.14em;
        color:#65dfbd; font-weight:700; margin-bottom:.25rem;}
      .section-title {font:700 1.35rem 'Space Grotesk'; color:#edf4ff; letter-spacing:-.025em;}
      .stTabs [data-baseweb="tab-list"] {gap:.45rem; border-bottom:1px solid var(--line);}
      .stTabs [data-baseweb="tab"] {height:48px; padding:0 1rem; border-radius:12px 12px 0 0;
        color:#9fb1c9; font-weight:600;}
      .stTabs [aria-selected="true"] {color:#6ce9c3 !important; border-bottom:2px solid #55e6bd !important;}
      .stButton>button, .stDownloadButton>button {border-radius:12px; border:1px solid rgba(85,230,189,.28);
        background:linear-gradient(120deg,#1d9e86,#267f9b); color:white; font-weight:700;
        min-height:2.7rem; transition:transform .18s ease,filter .18s ease,box-shadow .18s ease;}
      .stButton>button:hover, .stDownloadButton>button:hover {transform:translateY(-2px); filter:brightness(1.12);
        box-shadow:0 9px 24px rgba(31,175,151,.2); border-color:#65e8c3; color:white;}
      .stButton>button:focus, .stDownloadButton>button:focus {box-shadow:0 0 0 3px rgba(85,230,189,.2);}
      [data-baseweb="select"] > div, [data-testid="stNumberInput"] input {
        background:#111f33; border-color:var(--line); border-radius:11px; color:#edf4ff;}
      [data-testid="stSlider"] [role="slider"] {border-color:#55e6bd;}
      [data-testid="stExpander"] {border:1px solid var(--line); border-radius:14px; background:rgba(16,26,43,.65);}
      [data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:13px; overflow:hidden;}
      hr {border-color:var(--line);}
      p, label, .stMarkdown {color:inherit;}
      .muted-note {color:#91a2bc; font-size:.83rem;}
      @media (max-width: 760px) {
        .block-container {padding-left:1rem; padding-right:1rem;}
        .hero {padding:1.5rem;}
        .hero h1 {font-size:1.8rem;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=15)
def fetch_runs():
    client = MlflowClient(tracking_uri=TRACKING_URI)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return None, []
    runs = client.search_runs(
        [experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=300,
    )
    return experiment, runs


def read_artifact_json(client, run_id, filename):
    path = client.download_artifacts(run_id, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model_input(history, product_index, product_count, future_dates):
    product_one_hot = np.zeros(product_count, dtype=np.float32)
    product_one_hot[product_index] = 1.0
    weekdays = np.eye(7, dtype=np.float32)[pd.DatetimeIndex(future_dates).day_of_week].reshape(-1)
    return np.concatenate([np.log1p(np.maximum(history, 0)), product_one_hot, weekdays]).astype(np.float32)


def network_diagram(input_count, hidden_one, hidden_two, output_labels):
    """Interactive, hover-explorable view of the trained feed-forward network."""
    layer_counts = [min(input_count, 9), min(hidden_one, 9), min(hidden_two, 8), len(output_labels)]
    layer_x = [0.0, 1.8, 3.6, 5.4]
    layer_y = [np.linspace(-1.35, 1.35, count).tolist() for count in layer_counts]
    edge_x, edge_y, edge_hover = [], [], []
    for layer in range(len(layer_counts) - 1):
        for source_idx, y_start in enumerate(layer_y[layer]):
            for target_idx, y_end in enumerate(layer_y[layer + 1]):
                edge_x.extend([layer_x[layer], layer_x[layer + 1], None])
                edge_y.extend([y_start, y_end, None])
                edge_hover.extend([
                    f"Connection: {['Input','Hidden 1','Hidden 2'][layer]} neuron {source_idx + 1} → "
                    f"{['Hidden 1','Hidden 2','Output'][layer]} neuron {target_idx + 1}",
                    f"Connection: {['Input','Hidden 1','Hidden 2'][layer]} neuron {source_idx + 1} → "
                    f"{['Hidden 1','Hidden 2','Output'][layer]} neuron {target_idx + 1}",
                    None,
                ])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(color="rgba(120,155,190,.20)", width=1.15),
        text=edge_hover, hovertemplate="%{text}<br><i>Fully connected pathway</i><extra></extra>",
        showlegend=False, name="Connections",
    ))
    headers = [
        f"INPUT FEATURES<br>{input_count} total",
        f"HIDDEN LAYER 1<br>{hidden_one} neurons",
        f"HIDDEN LAYER 2<br>{hidden_two} neurons",
        f"FORECAST OUTPUT<br>{len(output_labels)} days",
    ]
    colors = ["#70a7ff", "#b49aff", "#55e6bd", "#ffc875"]
    for layer, count in enumerate(layer_counts):
        if layer == 0:
            labels = [f"Input {i + 1}" for i in range(count)]
            descriptions = [
                f"Representative input feature {i + 1}. The complete input vector contains {input_count} values."
                for i in range(count)
            ]
            if count >= 3:
                labels[:3] = ["Sales history", "Product identity", "Calendar signals"]
                descriptions[:3] = [
                    "Recent daily sales, transformed with log1p. These values provide the model with recent demand history.",
                    "One-hot product indicator: identifies which product is being forecast.",
                    "Weekday one-hot indicators for the forecast horizon.",
                ]
        elif layer == len(layer_counts) - 1:
            labels = output_labels
            descriptions = [f"Output neuron {i + 1}: estimated unit demand for {label}." for i, label in enumerate(output_labels)]
        else:
            labels = [f"Neuron {i + 1}" for i in range(count)]
            descriptions = [
                f"Hidden layer {layer} neuron {i + 1}. Learns a weighted combination of signals from the previous layer; "
                "ReLU activation is used, with dropout applied during training."
                for i in range(count)
            ]
        fig.add_trace(go.Scatter(
            x=[layer_x[layer]] * count, y=layer_y[layer], mode="markers+text",
            marker=dict(size=20, color=colors[layer], line=dict(color="rgba(245,249,255,.95)", width=1.4),
                        opacity=.96),
            text=labels, textposition="middle right",
            textfont=dict(size=10, color="#dce8f8"),
            customdata=descriptions,
            hovertemplate="<b>%{text}</b><br>%{customdata}<br><i>Hover a connection line to inspect the pathway.</i><extra></extra>",
            hoverlabel=dict(bgcolor="#13243a", bordercolor=colors[layer], font=dict(color="#f4f8ff", size=12)),
            showlegend=False, name=headers[layer].split("<br>")[0],
        ))
        fig.add_annotation(x=layer_x[layer], y=1.78, text=headers[layer], showarrow=False,
                           font=dict(size=10, color=colors[layer]), align="center")
    fig.update_layout(
        height=535, margin=dict(l=18, r=25, t=95, b=18),
        xaxis=dict(visible=False, range=[-.65, 6.5]),
        yaxis=dict(visible=False, range=[-1.7, 2.12]),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        hovermode="closest", hoverdistance=18,
        font=dict(family="DM Sans, sans-serif", color="#dce8f8"),
    )
    return fig


st.markdown(
    "<div class='brandbar'><div class='brand'><span class='brand-mark'>S</span>STOCKWISE <span style='color:#8296b2;font-weight:500'>/ INTELLIGENCE</span></div>"
    "<span class='live-pill'>● MODEL CONNECTED</span></div>"
    "<div class='hero'><div class='eyebrow'>AI-powered inventory workspace&nbsp; / &nbsp; SALES INTELLIGENCE</div>"
    "<h1>Make your next restock<br>your smartest one.</h1>"
    "<p>Turn historical sales into a clear seven-day demand outlook. Explore product performance, "
    "understand the neural network, and plan stock with a transparent reorder recommendation.</p>"
    "<div class='hero-foot'><span class='hero-chip'>✦ PyTorch forecasting</span><span class='hero-chip'>◈ MLflow tracked</span>"
    "<span class='hero-chip'>↗ 7-day demand planning</span></div></div>",
    unsafe_allow_html=True,
)

intro = st.columns(3)
cards = [
    ("1 · Choose a product", "Pick one of the top-selling products from the sales history."),
    ("2 · Add stock on hand", "Enter the number of units currently available in your shop."),
    ("3 · Plan a reorder", "See the next week's estimated demand and a suggested quantity to consider ordering."),
]
for col, (title, body) in zip(intro, cards):
    with col:
        st.markdown(f"<div class='info-card'><h3>{title}</h3><p>{body}</p></div>", unsafe_allow_html=True)

try:
    experiment, runs = fetch_runs()
except Exception as exc:
    st.error(f"I couldn't open the saved forecast results: {exc}")
    st.info("Start this app from the project folder that contains `mlflow.db`.")
    st.stop()

# MLflow stores Optuna trials as nested child runs. Only the parent run has
# planner_data.json and the final model artifacts used by this dashboard.
finished_runs = [
    run for run in runs
    if run.info.status == "FINISHED" and not run.data.tags.get("mlflow.parentRunId")
]
if not finished_runs:
    st.warning("No forecast model is saved yet. Run the training command first, then refresh this page.")
    if st.button("Refresh results", width="stretch"):
        fetch_runs.clear()
        st.rerun()
    st.stop()

selected_run = finished_runs[0]
if len(finished_runs) > 1:
    with st.expander("View another saved forecast"):
        labels = {
            f"{run.info.start_time} · {run.info.run_id[:8]}": run.info.run_id
            for run in finished_runs
        }
        selected_id = labels[st.selectbox("Training run", list(labels))]
        selected_run = next(run for run in finished_runs if run.info.run_id == selected_id)

client = MlflowClient(tracking_uri=TRACKING_URI)
try:
    planner_data = read_artifact_json(client, selected_run.info.run_id, "planner_data.json")
except Exception as exc:
    st.error(f"The saved forecast data could not be loaded: {exc}")
    st.stop()

products = planner_data["products"]
product_ids = [str(p["product_id"]) for p in products]
history_map = {str(k): np.asarray(v, dtype=np.float32) for k, v in planner_data["daily_history"].items()}
last_date = pd.Timestamp(planner_data["last_date"])
lag_days = int(planner_data["lag_days"])
horizon = int(planner_data["horizon_days"])
history_dates = pd.date_range(planner_data["history_start"], periods=len(next(iter(history_map.values()))), freq="D")

st.divider()
if last_date.year < pd.Timestamp.today().year - 2:
    st.warning(
        f"The included example history ends on {last_date:%B %d, %Y}. This is a working demonstration, "
        "not a current forecast for your shop. For useful planning, train it with recent sales from your own business."
    )

restock_tab, overview_tab, network_tab, model_tab = st.tabs(
    ["🛒  Restock planner", "📊  Sales intelligence", "🧠  Neural network", "🤖  Model performance"]
)

with restock_tab:
    st.markdown("### Get a seven-day estimate")
    product_lookup = {str(p["product_id"]): p for p in products}
    selected_product = st.selectbox(
        "Product",
        product_ids,
        format_func=lambda sku: f"{product_lookup[sku]['product_name']}  ·  code {sku}",
    )
    current_stock = st.number_input("How many units are in stock now?", min_value=0, value=0, step=1)
    safety_buffer = st.slider("Extra safety buffer", min_value=0, max_value=50, value=20, step=5,
                              help="Adds a small cushion above forecast demand in case sales are higher than expected.")

    forecast_dates = pd.date_range(last_date + timedelta(days=1), periods=horizon, freq="D")
    product_index = product_ids.index(selected_product)
    product_history = history_map[selected_product]
    feature_vector = build_model_input(product_history[-lag_days:], product_index, len(products), forecast_dates)

    if st.button("Forecast this product", type="primary", width="stretch"):
        try:
            model = mlflow.pytorch.load_model(f"runs:/{selected_run.info.run_id}/model")
            with torch.no_grad():
                predicted_log_units = model(torch.from_numpy(feature_vector[None, :])).cpu().numpy()[0]
            forecast_units = np.maximum(np.expm1(predicted_log_units), 0.0)
            total_demand = float(forecast_units.sum())
            reorder_qty = max(0, int(np.ceil(total_demand * (1 + safety_buffer / 100) - current_stock)))
            st.session_state["planner_result"] = {
                "run_id": selected_run.info.run_id,
                "product_id": selected_product,
                "dates": [d.strftime("%Y-%m-%d") for d in forecast_dates],
                "forecast": forecast_units.tolist(),
                "stock": int(current_stock),
                "buffer": int(safety_buffer),
                "reorder": reorder_qty,
            }
        except Exception as exc:
            st.error(f"The saved model couldn't make this forecast: {exc}")

    result = st.session_state.get("planner_result")
    if result and result["run_id"] == selected_run.info.run_id and result["product_id"] == selected_product:
        st.markdown("#### Your planning estimate")
        result_cols = st.columns(3)
        result_cols[0].metric("Estimated demand · next 7 days", f"{sum(result['forecast']):,.0f} units")
        result_cols[1].metric("Stock entered", f"{result['stock']:,} units")
        result_cols[2].metric("Suggested reorder", f"{result['reorder']:,} units")
        st.caption(
            f"The suggestion includes your {result['buffer']}% safety buffer. It subtracts only the stock you entered; "
            "it doesn't know about incoming orders or supplier delivery times."
        )
        forecast_df = pd.DataFrame({"Date": pd.to_datetime(result["dates"]), "Forecast units": result["forecast"]})
        product_name = product_lookup[selected_product]["product_name"]
        past_df = pd.DataFrame({
            "Date": history_dates[-56:],
            "Units": product_history[-56:],
            "Series": "Past sales",
        })
        future_df = forecast_df.rename(columns={"Forecast units": "Units"}).assign(Series="Estimated demand")
        chart_df = pd.concat([past_df, future_df], ignore_index=True)
        fig = px.line(chart_df, x="Date", y="Units", color="Series", markers=True,
                      color_discrete_map={"Past sales": "#72a7e8", "Estimated demand": "#42d6a4"},
                      title=f"{product_name}: recent sales and seven-day estimate")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=60, b=10),
                          yaxis_title="Units sold per day", legend_title=None)
        st.plotly_chart(fig, width="stretch")
        with st.expander("See the daily estimate"):
            display_forecast = forecast_df.rename(columns={"Date": "Forecast date", "Forecast units": "Estimated units"})
            st.dataframe(display_forecast, hide_index=True, width="stretch")
            st.download_button(
                "Download daily forecast · CSV",
                data=display_forecast.to_csv(index=False).encode("utf-8"),
                file_name=f"forecast_{selected_product}_{last_date:%Y%m%d}.csv",
                mime="text/csv",
                width="stretch",
            )

with overview_tab:
    st.markdown("### What has sold most in this dataset?")
    st.write("The bars show total recorded units for the products included in this model.")
    product_df = pd.DataFrame(products).sort_values("total_units", ascending=True).tail(15)
    fig = px.bar(product_df, x="total_units", y="product_name", color="total_units",
                 orientation="h", color_continuous_scale="Tealgrn", title="Top products by recorded units sold")
    fig.update_layout(height=560, coloraxis_showscale=False, margin=dict(l=10, r=10, t=55, b=10),
                      xaxis_title="Total units in historical data", yaxis_title=None)
    st.plotly_chart(fig, width="stretch")
    detail = pd.DataFrame(products)[["product_id", "product_name", "total_units"]]
    detail = detail.rename(columns={"product_id": "Product code", "product_name": "Product", "total_units": "Total units sold"})
    with st.expander("View the product list"):
        sorted_detail = detail.sort_values("Total units sold", ascending=False)
        st.dataframe(sorted_detail, hide_index=True, width="stretch")
        st.download_button(
            "Download product sales · CSV",
            data=sorted_detail.to_csv(index=False).encode("utf-8"),
            file_name="product_sales_summary.csv",
            mime="text/csv",
        )

with network_tab:
    st.markdown("<div class='section-kicker'>MODEL EXPLORER</div><div class='section-title'>Inside the neural network</div>", unsafe_allow_html=True)
    st.write(
        "The network receives recent sales and calendar details. It passes that information through two "
        "layers of connected neurons, then produces one demand estimate for each of the next seven days."
    )
    hidden_one = int(selected_run.data.params.get("selected_hidden_size", 64))
    hidden_two = hidden_one // 2
    input_count = lag_days + len(products) + horizon * 7
    forecast_labels = [date.strftime("%a %b %d") for date in pd.date_range(last_date + timedelta(days=1), periods=horizon)]
    st.markdown(f"#### This trained model has **{input_count} inputs → {hidden_one} → {hidden_two} → {horizon} outputs**")
    fig = network_diagram(input_count, hidden_one, hidden_two, forecast_labels)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption(
        "Interactive map: hover over any neuron to inspect its role, or hover over a connection to inspect the pathway. "
        "The diagram shows representative neurons so the connections remain readable; layer counts above are the exact "
        "sizes saved for this training run. Every neuron connects to every neuron in the next layer."
    )
    architecture = pd.DataFrame([
        {"Part": "Inputs", "Count": input_count,
         "What it contains": f"{lag_days} recent sales + {len(products)} product indicators + {horizon * 7} weekday indicators"},
        {"Part": "Hidden layer 1", "Count": hidden_one,
         "What it does": f"Fully connected, ReLU, {float(selected_run.data.params.get('selected_dropout', 0)):.0%} dropout during training"},
        {"Part": "Hidden layer 2", "Count": hidden_two,
         "What it does": f"Fully connected, ReLU, {float(selected_run.data.params.get('selected_dropout', 0)):.0%} dropout during training"},
        {"Part": "Output layer", "Count": horizon,
         "What it produces": f"One demand estimate for each of the next {horizon} days"},
    ])
    st.dataframe(architecture, hide_index=True, width="stretch")
    explanation_cols = st.columns(3)
    with explanation_cols[0]:
        st.markdown("#### 1. Inputs")
        st.write(
            f"The {input_count} inputs are the selected product's last {lag_days} daily sales, "
            f"a {len(products)}-value product code, and weekday indicators for the next {horizon} days."
        )
    with explanation_cols[1]:
        st.markdown("#### 2. Hidden layers")
        dropout = selected_run.data.params.get("selected_dropout", "—")
        st.write(
            f"The first layer has {hidden_one} neurons and the second has {hidden_two}. "
            "They learn combinations such as recent demand changes and weekday patterns. "
            f"Dropout during training was {float(dropout):.0%}, which helps limit overfitting."
            if dropout != "—" else
            f"The first layer has {hidden_one} neurons and the second has {hidden_two}. They learn combinations of recent demand and weekday patterns."
        )
    with explanation_cols[2]:
        st.markdown("#### 3. Seven outputs")
        st.write(
            "Each output neuron estimates demand for one future day. The app adds those seven estimates, "
            "then compares the total with your stock and safety buffer."
        )

with model_tab:
    st.markdown("### How dependable was this forecast on held-aside data?")
    st.write(
        "The model was checked against later dates it did not train on. The comparison baseline simply "
        "repeats the average daily sales from the previous 28 days. Lower forecast error is better; this score "
        "is a measure of error, not a percent chance that a forecast is correct."
    )
    test_mae = selected_run.data.metrics.get("test_mae_units_per_day")
    test_wape = selected_run.data.metrics.get("test_wape")
    baseline_wape = selected_run.data.metrics.get("test_baseline_wape")
    score_cols = st.columns(4)
    score_cols[0].metric("Average daily miss", f"{test_mae:.1f} units" if test_mae is not None else "—",
                         help="Average absolute difference between estimated and actual daily sales in the test period.")
    score_cols[1].metric("Model forecast error", f"{test_wape:.1%}" if test_wape is not None else "—",
                         help="Total forecast miss divided by total actual sales. Lower is better; this is not accuracy.")
    score_cols[2].metric("Simple baseline error", f"{baseline_wape:.1%}" if baseline_wape is not None else "—",
                         help="Error from repeating average daily sales from the previous 28 days.")
    improvement = (1 - test_wape / baseline_wape) * 100 if test_wape is not None and baseline_wape else None
    score_cols[3].metric("Error change vs baseline", f"{improvement:+.1f}%" if improvement is not None else "—",
                         help="Positive means this model made less total error than the simple baseline.")
    st.caption(f"Model selection used {len([r for r in runs if r.data.tags.get('mlflow.parentRunId') == selected_run.info.run_id])} tuning attempts. Lower error than the baseline is a useful sign, but not a guarantee.")

with st.expander("About the data and what this tool cannot know"):
    st.write(
        "The bundled example is derived from UCI's Online Retail transaction dataset. It contains historical "
        "orders from one UK retailer from 2010–2011; this project keeps the 20 products with the highest "
        "positive unit sales and aggregates them by day. The example is old and does not represent current shops. "
        "The suggested order is a planning aid: the model does not know your supplier lead time, promotions, "
        "profit margins, stock arriving soon, or changes in customer demand. In the example test period the tuned "
        "model's total error was lower than a simple 28-day average forecast, but forecasts still miss substantially. "
        "Use recent sales from your own shop for a more relevant estimate, and treat the reorder quantity as a suggestion."
    )
