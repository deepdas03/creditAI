"""Plotly visualizations for the Credit Risk & ECL Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_ecl_threshold_curve(curve_df: pd.DataFrame, active_cutoff: float) -> go.Figure:
    """Dual-axis chart of Residual ECL & Approved EAD % across PD cutoffs."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff_pct"],
            y=curve_df["residual_ecl"],
            name="Residual Portfolio ECL ($)",
            mode="lines+markers",
            line=dict(color="#ef4444", width=2.5),
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=curve_df["pd_cutoff_pct"],
            y=curve_df["approved_ead_pct"],
            name="Approved EAD (%)",
            mode="lines+markers",
            line=dict(color="#2563eb", width=2.5, dash="dot"),
        ),
        secondary_y=True,
    )

    fig.add_vline(
        x=active_cutoff * 100.0,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"Active Cutoff: {active_cutoff * 100:.0f}%",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Dynamic ECL vs. Approved Volume Across PD Cutoffs",
        hovermode="x unified",
        height=390,
        margin=dict(l=20, r=20, t=55, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
    )
    fig.update_xaxes(title_text="PD Rejection Cutoff (%)")
    fig.update_yaxes(title_text="Residual ECL ($)", secondary_y=False)
    fig.update_yaxes(title_text="Approved EAD (%)", range=[0, 105], secondary_y=True)
    return fig


def plot_pd_distribution(df: pd.DataFrame, active_cutoff: float) -> go.Figure:
    """Histogram of stressed PD distribution segmented by IFRS-9 stage."""
    plot_df = df.copy()
    plot_df["pd_pct"] = plot_df["pd_stressed"] * 100.0

    fig = px.histogram(
        plot_df,
        x="pd_pct",
        color="ifrs9_stage",
        nbins=35,
        barmode="overlay",
        opacity=0.78,
        title="Probability of Default (PD) Distribution by IFRS-9 Stage",
        labels={"pd_pct": "Stressed PD (%)", "ifrs9_stage": "IFRS-9 Stage"},
        color_discrete_map={
            "Stage 1 (Performing)": "#10b981",
            "Stage 2 (Watchlist)": "#f59e0b",
            "Stage 3 (Impaired)": "#ef4444",
        },
    )
    fig.add_vline(
        x=active_cutoff * 100.0,
        line_dash="dash",
        line_color="#111827",
        annotation_text=f"Cutoff {active_cutoff * 100:.0f}%",
    )
    fig.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=55, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5, title_text=""),
    )
    return fig


def plot_segment_ecl(seg_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Baseline vs. Stressed ECL across segments."""
    melted = seg_df.melt(
        id_vars=["segment"],
        value_vars=["baseline_ecl", "stressed_ecl"],
        var_name="scenario",
        value_name="ecl_amount",
    )
    melted["scenario"] = melted["scenario"].replace(
        {"baseline_ecl": "Baseline ECL", "stressed_ecl": "Stressed ECL"}
    )
    fig = px.bar(
        melted,
        x="segment",
        y="ecl_amount",
        color="scenario",
        barmode="group",
        title="Expected Credit Loss (ECL) by Portfolio Segment",
        labels={"segment": "Portfolio Segment", "ecl_amount": "ECL ($)", "scenario": ""},
        color_discrete_map={"Baseline ECL": "#3b82f6", "Stressed ECL": "#ef4444"},
    )
    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=55, b=60),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def plot_feature_importance(fi_df: pd.DataFrame) -> go.Figure | None:
    """Horizontal bar chart of top PD model risk drivers."""
    if fi_df is None or fi_df.empty:
        return None
    sorted_df = fi_df.sort_values("importance", ascending=True)
    fig = px.bar(
        sorted_df,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Credit Default Drivers (Permutation Importance on Test Set)",
        labels={"importance": "Mean ROC-AUC Drop on Permutation", "feature": "Feature"},
        color="importance",
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        height=340,
        margin=dict(l=20, r=20, t=45, b=25),
        coloraxis_showscale=False,
    )
    return fig
