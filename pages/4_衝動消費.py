"""衝動消費頁面（核心分析頁）。"""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from core.charts import (
    chart_impulse_by_dimension,
    chart_impulse_score_hist,
    chart_impulse_trend,
    chart_trigger_breakdown,
    generate_impulse_insights,
)
from core.storage import DEFAULT_DB_PATH, get_all_transactions
from core.ui import (
    format_transactions_for_display,
    init_page,
    prepare_display_df,
    style_ledger_table,
)

currency = init_page("衝動消費")

st.title("衝動消費")

raw_df = get_all_transactions(DEFAULT_DB_PATH)
if raw_df.empty:
    st.markdown("還沒有資料。記一筆，或先載入範例資料看看。")
    st.stop()

df = prepare_display_df(raw_df, currency_symbol=currency)
df["date_dt"] = pd.to_datetime(df["date_ist"], errors="coerce")
min_date = df["date_dt"].min().date()
max_date = df["date_dt"].max().date()

col_date, _ = st.columns([1.4, 2.6])
with col_date:
    date_range = st.date_input(
        "日期區間",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
    start_d = end_d = date_range[0]
else:
    start_d = end_d = date_range

filtered = df[(df["date_dt"].dt.date >= start_d) & (df["date_dt"].dt.date <= end_d)].copy()
if filtered.empty:
    st.warning("這段期間沒有紀錄。")
    st.stop()

imp_df = filtered[filtered["is_impulsive"] == 1].copy()
total_cnt = len(filtered)
imp_cnt = len(imp_df)
total_amt = float(filtered["amount_clean"].sum())
imp_amt = float(imp_df["amount_clean"].sum())
imp_amt_pct = (imp_amt / total_amt * 100.0) if total_amt > 0 else 0.0
avg_imp_score = float(imp_df["impulse_score"].mean()) if imp_cnt > 0 else 0.0

if imp_cnt == 0:
    hero_html = (
        f'<div class="ledger-hero">這 {total_cnt} 筆裡沒有衝動消費。'
        f'<div class="ledger-hero-sub">總支出 {currency}{total_amt:,.0f}</div></div>'
    )
else:
    wn_df = imp_df[
        (imp_df["is_weekend"] == 1)
        | (imp_df["hour_ist"] >= 21)
        | (imp_df["hour_ist"] <= 4)
    ]
    wn_amt_pct = (float(wn_df["amount_clean"].sum()) / imp_amt * 100.0) if imp_amt > 0 else 0.0
    if not wn_df.empty and wn_amt_pct >= 40.0:
        hero_html = (
            f'<div class="ledger-hero">'
            f'週末或晚上九點後最容易衝動，佔了衝動金額的 <span class="red-pen">{wn_amt_pct:.0f}%</span><br>'
            f'共有 <span class="red-pen">{imp_cnt} 筆</span>衝動消費，花了 <span class="red-pen">{currency}{imp_amt:,.0f}</span>（{imp_amt_pct:.0f}%）'
            f'<div class="ledger-hero-sub">平均衝動分數 {avg_imp_score:.0f} 分・全部共 {total_cnt:,} 筆</div>'
            f'</div>'
        )
    else:
        hero_html = (
            f'<div class="ledger-hero">'
            f'共有 <span class="red-pen">{imp_cnt} 筆</span>衝動消費，花了 <span class="red-pen">{currency}{imp_amt:,.0f}</span>（{imp_amt_pct:.0f}%）'
            f'<div class="ledger-hero-sub">平均衝動分數 {avg_imp_score:.0f} 分・全部共 {total_cnt:,} 筆</div>'
            f'</div>'
        )

st.markdown(hero_html, unsafe_allow_html=True)

# 朋友口吻短句提醒
insights = generate_impulse_insights(filtered, currency=currency)
insight_items = "".join(f"<div>{html.escape(line)}</div>" for line in insights)
st.markdown(f'<div class="ledger-insight-list">{insight_items}</div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(chart_impulse_trend(filtered, currency=currency), width="stretch")
with c2:
    st.plotly_chart(chart_trigger_breakdown(filtered), width="stretch")

c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(chart_impulse_score_hist(filtered), width="stretch")
with c4:
    dim_choice = st.radio(
        "從哪裡看衝動比例",
        options=["time_of_day", "day_of_week", "clean_category"],
        format_func=lambda d: {
            "time_of_day": "時段",
            "day_of_week": "星期",
            "clean_category": "類別",
        }[d],
        horizontal=True,
    )
    st.plotly_chart(chart_impulse_by_dimension(filtered, dim=dim_choice), width="stretch")

st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
st.subheader("衝動消費紀錄")
if imp_df.empty:
    st.markdown("這段期間沒有衝動消費。")
else:
    top_n = st.slider("顯示幾筆", min_value=5, max_value=50, value=min(20, len(imp_df)), step=5)
    top_imp = imp_df.sort_values(
        by=["impulse_score", "amount_clean"], ascending=[False, False]
    ).head(top_n)
    disp = format_transactions_for_display(top_imp, currency=currency)
    amt_col = f"金額 ({currency})"
    table_view = disp[
        [
            "消費時間",
            "品項",
            amt_col,
            "原幣金額",
            "付款方式",
            "類別",
            "衝動分數",
            "原因",
            "時段",
        ]
    ]
    st.dataframe(
        style_ledger_table(table_view),
        width="stretch",
        hide_index=True,
    )
