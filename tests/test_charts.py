"""測試 core/charts.py 圖表生成與中文洞察產生函式。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from core.charts import (
    chart_amount_tier,
    chart_category_distribution,
    chart_frequency_type,
    chart_impulse_by_dimension,
    chart_impulse_score_hist,
    chart_impulse_trend,
    chart_monthly_trend,
    chart_necessity_split,
    chart_time_weekday_heatmap,
    chart_trigger_breakdown,
    generate_impulse_insights,
)


def _load_sample() -> pd.DataFrame:
    csv_path = Path(__file__).resolve().parent.parent / "data" / "expenses_2024_expenses_only_ml.csv"
    return pd.read_csv(csv_path)


def test_all_charts_build_figures():
    df = _load_sample()
    figs = [
        chart_category_distribution(df, "₹"),
        chart_necessity_split(df, "₹"),
        chart_frequency_type(df, "₹"),
        chart_amount_tier(df, "₹"),
        chart_monthly_trend(df, "₹"),
        chart_time_weekday_heatmap(df, "count"),
        chart_time_weekday_heatmap(df, "amount"),
        chart_time_weekday_heatmap(df, "impulsive_rate"),
        chart_impulse_trend(df, "₹"),
        chart_trigger_breakdown(df),
        chart_impulse_score_hist(df),
        chart_impulse_by_dimension(df, "time_of_day"),
        chart_impulse_by_dimension(df, "day_of_week"),
        chart_impulse_by_dimension(df, "clean_category"),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) > 0


def test_generate_impulse_insights():
    df = _load_sample()
    insights = generate_impulse_insights(df, "₹")
    assert len(insights) >= 3
    assert any("衝動消費" in s for s in insights)
