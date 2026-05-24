"""
Analytics Dashboard for Trading Model Performance

This Streamlit-based interactive dashboard provides comprehensive analysis of trained
trading models from Weights & Biases experiments. Features include:
- Model performance metrics visualization (accuracy, Sharpe ratio, returns)
- Interactive filtering by time periods and technical indicators (ATR, ADX, Kaufman Efficiency)
- Cumulative return comparison with baseline strategies

Run with: streamlit run analytics_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import wandb
import torch
import json
import math
from ta.volatility import AverageTrueRange
from ta.trend import ADXIndicator
from streamlit_javascript import st_javascript

from helpers.config import models_dir, wandb_login
from helpers.data_dictionary import find_asset_class
from helpers.load_conf import load_configuration
from helpers.preds_funcs import get_feature_indexes, load_data

import plotly.graph_objs as go

wandb_login()


@st.cache_data
def load_runs(project_name: str) -> pd.DataFrame:
    api = wandb.Api()
    runs = api.runs(project_name)
    data = []
    for run in runs:
        s = run.summary
    data.append({
        "run_id": run.id,
        "loss": s.get("Loss"),
        "accuracy": s.get("Accuracy"),
        "auc": s.get("AUC"),
        "annual_return": s.get("AnnualizedReturn"),
        "annual_return_costless": s.get("AnnualizedReturnCostless"),
        "sharpe": s.get("SharpeRatio"),
        "sharpe_costless": s.get("SharpeRatioCostless"),
        "hold_mean": s.get("HoldMean"),
        "hold_std": s.get("HoldStd"),
        "spread_cost": s.get("SpreadCostPerMin"),
        "psr": s.get("ProbSharpeRatio"),
        "dsr": s.get("DeflatedSharpeRatio"),
    })
    return pd.DataFrame(data)


@st.cache_data
def load_model_and_data(run_id: str, project_name: str, dtype: str = "val"):
    api = wandb.Api()
    run = api.run(f"{project_name}/{run_id}")
    if run is None:
        raise ValueError(f"No run at {project_name}/{run_id}")
    cfg = run.config
    symbol, timeframe = project_name.split("-")[-2], project_name.split("-")[-1]
    asset_class = find_asset_class(symbol, timeframe)
    idxs = get_feature_indexes(
        timestamp=cfg["timestamp"],
        symbol=symbol, timeframe=timeframe,
        num_features=cfg["num_features"],
        method=cfg["method"],
        base_model=cfg.get("base_model")
    )
    loader, profit_array = load_data(
        timestamp=cfg["timestamp"],
        dtype=dtype,
        indexes=idxs,
        asset_class=asset_class,
        symbol=symbol,
        timeframe=timeframe,
        window_size=cfg["window_size"],
        batch_size=32,
        return_profit=True,
        all_profit_columns=True
    )
    raw = run.summary.get("preds", {})
    items = sorted((int(k), v) for k, v in raw.items() if k.isdigit())
    preds = np.array([v for _, v in items], dtype=int)
    print(f"Loaded {len(preds)} predictions for run {run_id}.")
    if preds.size == 0 or len(preds) != len(profit_array):
        _, model, _, _ = load_configuration(cfg)
        model_path = models_dir() / f"{run_id}.pth"
        model.load_state_dict(torch.load(model_path))
        model.eval()
        with torch.no_grad():
            for x, _, _ in loader:
                out = model(x)
                preds = np.append(preds, (out > 0.5).int().cpu().numpy().flatten())
    df = pd.DataFrame(
        profit_array,
        columns=["time", "high", "low", "open", "next_change", "spread", "close"]
    ).iloc[:len(preds)].reset_index(drop=True)
    return df, preds, symbol, timeframe


@st.cache_data
def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df["hour"] = df["time"].dt.hour
    df["weekday"] = df["time"].dt.day_name()
    df[["high", "low", "close"]] = df[["high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["high", "low", "close"]).reset_index(drop=True)
    df["ATR"] = AverageTrueRange(df["high"], df["low"], df["close"], window=14).average_true_range()
    df["ADX"] = ADXIndicator(df["high"], df["low"], df["close"], window=14, fillna=False).adx()
    change = (df["close"] - df["close"].shift(14)).abs()
    vol = df["close"].diff().abs().rolling(window=14).sum()
    df["Kaufman"] = change / vol
    return df


def simulate_strategy(preds: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    profits = [0.0]
    pos = preds[0]
    for i, p in enumerate(preds):
        ret = df.loc[i, "next_change"]
        cost = df.loc[i, "spread"] / df.loc[i, "close"]
        pnl = (ret if pos == 1 else -ret)
        if i + 1 < len(preds) and preds[i + 1] != pos:
            pnl -= cost
        profits.append(profits[-1] + pnl)
        pos = p
    return np.array(profits[1:])


def compute_metrics(
    profits, df, preds, hours, days, atr_range, adx_range, kauf_range, timeframe
):
    all_rets = np.diff(profits, prepend=0)
    mask = (
        df["hour"].between(*hours)
        & df["weekday"].isin(days)
        & df["ATR"].between(*atr_range)
        & df["ADX"].between(*adx_range)
        & df["Kaufman"].between(*kauf_range)
    )
    filt_rets = all_rets * mask.astype(int)
    filtered_cum = filt_rets.cumsum()
    # baseline = always-long cumulative next_change
    baseline_cum = df["next_change"].cumsum()

    rets = all_rets[mask]
    mean_ret = rets.mean() if rets.size else 0.0
    std_ret = rets.std() if rets.size else 0.0
    ppd = 1440 / timeframe
    ppy = ppd * 365
    active_pct = mask.mean() * 100
    ann_ret = mean_ret * ppy * mask.mean() * 100
    ann_sharpe = (mean_ret / std_ret) * np.sqrt(ppy) if std_ret else 0.0
    pct_long = (preds[mask] == 1).mean() * 100 if rets.size else 0.0
    pct_short = (preds[mask] == 0).mean() * 100 if rets.size else 0.0

    return (
        mean_ret, ann_sharpe, filtered_cum, baseline_cum,
        mask, ann_ret, pct_long, pct_short, active_pct, all_rets
    )


def main():
    st.set_page_config(page_title="Model Analysis", layout="wide")
    st.sidebar.title("Model Dashboard")

    project = "thomas-project/Hp-3-BTCUSD-30"
    st.sidebar.markdown(f"**Project:** {project}")

    raw = st_javascript("localStorage.getItem('model_configs')")
    try:
        saved_configs = json.loads(raw) if raw else []
    except:
        saved_configs = []
    config_names = [c["name"] for c in saved_configs]
    selected_cfg = st.sidebar.selectbox("Load config", [""] + config_names)
    if selected_cfg:
        cfg = next(c["config"] for c in saved_configs if c["name"] == selected_cfg)
        st.session_state.hour_range = tuple(cfg["hour_range"])
        st.session_state.weekdays   = cfg["weekdays"]
        st.session_state.atr_range  = tuple(cfg["atr_range"])
        st.session_state.adx_range  = tuple(cfg["adx_range"])
        st.session_state.kauf_range = tuple(cfg["kauf_range"])

    with st.spinner("Loading runs…"):
        runs = load_runs(project)
    if runs.empty:
        st.sidebar.error("No runs found.")
        return

    st.sidebar.subheader("Select run")
    run_id = st.sidebar.selectbox("Run ID", runs["run_id"])
    dataset_choice = st.sidebar.radio("Dataset", ["Validation", "Test"], key="dataset_choice")
    dtype = "val" if dataset_choice == "Validation" else "test"
    st.dataframe(runs)

    if (
        st.session_state.get("loaded_run") != run_id
        or st.session_state.get("loaded_dtype") != dtype
    ):
        st.session_state.loaded_run = run_id
        st.session_state.loaded_dtype = dtype
        df, preds, _, timeframe = load_model_and_data(run_id, project, dtype=dtype)
        df = prepare_dataframe(df)
        profits = simulate_strategy(preds, df)
        st.session_state.update(df=df, preds=preds, profits=profits, timeframe=int(timeframe))

    df = st.session_state.df
    preds = st.session_state.preds
    profits = st.session_state.profits
    timeframe = st.session_state.timeframe

    atr_max = max(df["ATR"].max(), 1000.0)
    adx_max = max(df["ADX"].max(), 100.0)

    st.sidebar.subheader("Filters")
    hour_range = st.sidebar.slider(
        "Trading hours", 0, 23,
        st.session_state.get("hour_range", (0, 23)),
        key="hour_range"
    )
    weekdays = st.sidebar.multiselect(
        "Weekdays",
        ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
        st.session_state.get("weekdays", ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]),
        key="weekdays"
    )
    atr_range = st.sidebar.slider(
        "ATR range", 0.0, atr_max,
        st.session_state.get("atr_range", (0.0, atr_max)),
        key="atr_range"
    )
    adx_range = st.sidebar.slider(
        "ADX range", 0.0, adx_max,
        st.session_state.get("adx_range", (0.0, adx_max)),
        key="adx_range"
    )
    kauf_range = st.sidebar.slider(
        "Kaufman range", 0.0, 1.0,
        st.session_state.get("kauf_range", (0.0, 1.0)),
        key="kauf_range"
    )

    st.sidebar.markdown("### Save / Reset Configuration")
    name_input = st.sidebar.text_input("Name", "")
    col1, col2 = st.sidebar.columns(2)
    if col1.button("Save"):
        cfg = {
            "hour_range": hour_range,
            "weekdays":   weekdays,
            "atr_range":  atr_range,
            "adx_range":  adx_range,
            "kauf_range": kauf_range,
        }
        saved_configs = [c for c in saved_configs if c["name"] != name_input]
        saved_configs.append({"name": name_input, "config": cfg})
        js_data = json.dumps(saved_configs)
        js_code = (
            "(() => { "
            f"localStorage.setItem('model_configs', '{js_data}'); "
            "window.location.reload(); "
            "return true; "
            "})()"
        )
        st_javascript(js_code)

    if col2.button("Reset"):
        for k in ["hour_range","weekdays","atr_range","adx_range","kauf_range"]:
            st.session_state.pop(k, None)
        js_code = (
            "(() => { "
            "localStorage.removeItem('model_configs'); "
            "window.location.reload(); "
            "return true; "
            "})()"
        )
        st_javascript(js_code)

    (
        mean_ret, ann_sharpe, filt_cum, base_cum,
        mask, ann_ret, pct_long, pct_short, active_pct, all_rets
    ) = compute_metrics(
        profits, df, preds,
        hour_range, weekdays,
        atr_range, adx_range, kauf_range,
        timeframe
    )

    st.markdown(
        "<div style='position:sticky; top:0; background:white; padding:10px 0; z-index:999;'>",
        unsafe_allow_html=True
    )
    cols = st.columns(6)
    cols[0].metric("Mean Return", f"{mean_ret:.6f}")
    cols[1].metric("Annual Return", f"{ann_ret:.2f}%")
    cols[2].metric("Sharpe (annualized)", f"{ann_sharpe:.2f}")
    cols[3].metric("% Long", f"{pct_long:.2f}%")
    cols[4].metric("% Short", f"{pct_short:.2f}%")
    cols[5].metric("Active %", f"{active_pct:.2f}%")
    st.markdown("</div>", unsafe_allow_html=True)

    steps = list(range(len(filt_cum)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=steps, y=filt_cum, name="Filtered Strategy"))
    fig.add_trace(
        go.Scatter(x=steps, y=base_cum, name="Baseline (Long‑Only)", line=dict(dash="dash"))
    )
    fig.update_layout(
        title_text="Cumulative Return (per step)",
        xaxis_title="Step Index",
        yaxis_title="Cumulative Return"
    )
    st.plotly_chart(fig, use_container_width=True)

    filtered_df = df.loc[mask].copy()
    filtered_df["ret"] = all_rets[mask]

    st.subheader(f"Total Return by Hour (Filter: {hour_range[0]}–{hour_range[1]}h)")
    hourly = filtered_df.groupby("hour")["ret"].sum().reindex(range(24), fill_value=0)
    st.bar_chart(hourly)

    st.subheader(f"Total Return by Weekday (Filter: {', '.join(weekdays)})")
    weekday_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    daily = filtered_df.groupby("weekday")["ret"].sum().reindex(weekday_order, fill_value=0)
    fig_wd = go.Figure(go.Bar(x=weekday_order, y=daily.values))
    fig_wd.update_layout(
        xaxis_title="Weekday",
        yaxis_title="Total Return",
        xaxis={"categoryorder":"array","categoryarray":weekday_order}
    )
    st.plotly_chart(fig_wd, use_container_width=True)

    st.subheader("Total Return by ATR Bucket")
    if not filtered_df.empty:
        min_atr = filtered_df["ATR"].min()
        max_atr = filtered_df["ATR"].max()
        start = int(math.floor(min_atr / 100) * 100)
        end = int(math.ceil(max_atr / 100) * 100) + 100
        atr_bins = list(range(start, end, 100))
        atr_labels = [f"{atr_bins[i]}–{atr_bins[i+1]}" for i in range(len(atr_bins)-1)]
        filtered_df["ATR_bucket"] = pd.cut(
            filtered_df["ATR"], bins=atr_bins, labels=atr_labels, right=False
        )
        atr_ret = filtered_df.groupby("ATR_bucket")["ret"].sum().reindex(atr_labels, fill_value=0)
        fig_atr = go.Figure(go.Bar(x=atr_labels, y=atr_ret.values))
        fig_atr.update_layout(
            xaxis_title="ATR Bucket",
            yaxis_title="Total Return",
            xaxis={"categoryorder":"array","categoryarray":atr_labels}
        )
        st.plotly_chart(fig_atr, use_container_width=True)
    else:
        st.write("No data in this filter for ATR buckets.")

    st.subheader("Total Return by ADX Bucket")
    adx_bins = list(range(0, 110, 10))
    adx_labels = [f"{adx_bins[i]}–{adx_bins[i+1]}" for i in range(len(adx_bins)-1)]
    filtered_df["ADX_bucket"] = pd.cut(
        filtered_df["ADX"], bins=adx_bins, labels=adx_labels, right=False
    )
    adx_ret = filtered_df.groupby("ADX_bucket")["ret"].sum().reindex(adx_labels, fill_value=0)
    st.bar_chart(adx_ret)

    st.subheader("Total Return by Kaufman Efficiency Bucket")
    kauf_bins = [i / 10 for i in range(11)]
    kauf_labels = [f"{kauf_bins[i]:.1f}–{kauf_bins[i+1]:.1f}" for i in range(len(kauf_bins)-1)]
    filtered_df["Kaufman_bucket"] = pd.cut(
        filtered_df["Kaufman"], bins=kauf_bins, labels=kauf_labels, right=False
    )
    kauf_ret = filtered_df.groupby("Kaufman_bucket")["ret"].sum().reindex(kauf_labels, fill_value=0)
    st.bar_chart(kauf_ret)


if __name__ == "__main__":
    main()
