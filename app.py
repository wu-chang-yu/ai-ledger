"""記帳本首頁（總覽）。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.charts import chart_necessity_split
from core.labels_zh import IMPULSE_CLASS_ZH, to_zh
from core.storage import (
    DEFAULT_DB_PATH,
    get_all_transactions,
    load_sample_csv,
)
from core.ui import (
    format_transactions_for_display,
    init_page,
    prepare_display_df,
    style_ledger_table,
)

currency = init_page("總覽")

st.title("總覽")

raw_df = get_all_transactions(DEFAULT_DB_PATH)

if raw_df.empty:
    st.markdown(
        '<div class="ledger-hero">還沒有資料。<br>記一筆，或先載入範例資料看看。</div>',
        unsafe_allow_html=True,
    )
    col1, _ = st.columns([1, 3])
    with col1:
        if st.button("載入範例資料", type="primary", width="stretch"):
            inserted = load_sample_csv(db_path=DEFAULT_DB_PATH)
            st.session_state["currency_symbol"] = "₹"
            st.success(f"已匯入 {inserted} 筆範例資料。")
            st.rerun()
    st.stop()

df = prepare_display_df(raw_df, currency_symbol=currency)
df["date_dt"] = pd.to_datetime(df["date_ist"], errors="coerce")
df["ym"] = df["date_dt"].dt.strftime("%Y-%m")
available_months = sorted(df["ym"].dropna().unique().tolist(), reverse=True)

now_ym = pd.Timestamp.now().strftime("%Y-%m")
default_month = now_ym if now_ym in available_months else available_months[0]
month_options = available_months + ["全部期間"]

col_hero, col_month = st.columns([3.5, 1])
with col_month:
    selected_ym = st.selectbox(
        "統計月份",
        options=month_options,
        index=month_options.index(default_month),
        help="預設顯示目前或最新有記帳紀錄的月份。",
    )

if selected_ym == "全部期間":
    period_df = df
    period_prefix = "這段期間"
else:
    period_df = df[df["ym"] == selected_ym]
    period_prefix = f"{selected_ym} "

total_amount = float(period_df["amount_clean"].sum())
total_count = int(len(period_df))
imp_df = period_df[period_df["is_impulsive"] == 1]
imp_count = int(len(imp_df))
imp_amount = float(imp_df["amount_clean"].sum())
imp_amt_ratio = (imp_amount / total_amount * 100.0) if total_amount > 0 else 0.0

with col_hero:
    st.markdown(
        f"""
        <div class="ledger-hero">
            {period_prefix}花了 {currency}{total_amount:,.0f}<br>
            其中 <span class="red-pen">{currency}{imp_amount:,.0f}</span> 是衝動消費（<span class="red-pen">{imp_amt_ratio:.0f}%</span>）
            <div class="ledger-hero-sub">共 {total_count:,} 筆紀錄，衝動消費 {imp_count} 筆</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

col_recent, col_chart = st.columns([1.7, 1])
with col_recent:
    st.subheader("最近 10 筆")
    recent_10 = df.head(10).copy()
    display_df = format_transactions_for_display(recent_10, currency=currency)
    amt_col = f"金額 ({currency})"
    table_view = display_df[
        [
            "消費時間",
            "品項",
            amt_col,
            "原幣金額",
            "類別",
            "必要／想要",
            "分類",
            "衝動分數",
            "原因",
        ]
    ]
    st.dataframe(
        style_ledger_table(table_view),
        width="stretch",
        hide_index=True,
    )

with col_chart:
    st.subheader("支出結構")
    if not period_df.empty:
        fig = chart_necessity_split(period_df, currency=currency)
        st.plotly_chart(fig, width="stretch")
        imp_summary = (
            period_df.groupby("impulse_class")["amount_clean"]
            .agg(["count", "sum"])
            .reset_index()
        )
        for _, row in imp_summary.iterrows():
            cls_zh = to_zh(IMPULSE_CLASS_ZH, row["impulse_class"])
            st.markdown(
                f"- {cls_zh}：{int(row['count'])} 筆（{currency}{float(row['sum']):,.0f}）"
            )
