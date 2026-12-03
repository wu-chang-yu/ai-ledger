"""消費分析頁面（篩選、五大維度圖表、時段×星期熱力圖、基準準確率）。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.charts import (
    chart_amount_tier,
    chart_category_distribution,
    chart_frequency_type,
    chart_monthly_trend,
    chart_necessity_split,
    chart_time_weekday_heatmap,
)
from core.labels_zh import CLEAN_CATEGORY_ZH, NECESSITY_TIER_ZH, to_zh
from core.storage import DEFAULT_DB_PATH, SAMPLE_CSV_PATH, get_all_transactions
from core.ui import init_page, prepare_display_df
from integrations.classifier import evaluate_baseline, evaluate_time_split

currency = init_page("分析")

st.title("分析")

raw_df = get_all_transactions(DEFAULT_DB_PATH)
if raw_df.empty:
    st.markdown("還沒有資料。記一筆，或先載入範例資料看看。")
    st.stop()

df = prepare_display_df(raw_df, currency_symbol=currency)
df["date_dt"] = pd.to_datetime(df["date_ist"], errors="coerce")
min_date = df["date_dt"].min().date()
max_date = df["date_dt"].max().date()

f1, f2, f3 = st.columns([1.4, 1.3, 1])
with f1:
    date_range = st.date_input(
        "日期區間",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
with f2:
    all_cats = sorted(df["clean_category"].dropna().unique().tolist())
    selected_cats = st.multiselect(
        "類別",
        options=all_cats,
        format_func=lambda v: to_zh(CLEAN_CATEGORY_ZH, v),
        placeholder="全部類別",
    )
with f3:
    selected_need = st.multiselect(
        "必要／想要",
        options=["Need", "Want"],
        format_func=lambda v: to_zh(NECESSITY_TIER_ZH, v),
        placeholder="全部",
    )

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_d, end_d = date_range
elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
    start_d = end_d = date_range[0]
else:
    start_d = end_d = date_range

mask = (df["date_dt"].dt.date >= start_d) & (df["date_dt"].dt.date <= end_d)
if selected_cats:
    mask &= df["clean_category"].isin(selected_cats)
if selected_need:
    mask &= df["necessity_tier"].isin(selected_need)

filtered = df.loc[mask].copy()

if filtered.empty:
    st.warning("這段條件下沒有符合的紀錄。")
    st.stop()

st.markdown(
    f'<div class="pencil-note">篩選 {len(filtered):,} 筆・合計 {currency}{filtered["amount_clean"].sum():,.0f}'
    f'・平均 {currency}{filtered["amount_clean"].mean():,.0f}'
    f'・中位數 {currency}{filtered["amount_clean"].median():,.0f}</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)

row1_col1, row1_col2 = st.columns(2)
with row1_col1:
    st.plotly_chart(chart_category_distribution(filtered, currency=currency), width="stretch")
with row1_col2:
    st.plotly_chart(chart_necessity_split(filtered, currency=currency), width="stretch")

row2_col1, row2_col2 = st.columns(2)
with row2_col1:
    st.plotly_chart(chart_frequency_type(filtered, currency=currency), width="stretch")
with row2_col2:
    st.plotly_chart(chart_amount_tier(filtered, currency=currency), width="stretch")

st.plotly_chart(chart_monthly_trend(filtered, currency=currency), width="stretch")

st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
st.subheader("時段與星期分布")
heat_metric = st.radio(
    "顯示數值",
    options=["count", "amount", "impulsive_rate"],
    format_func=lambda m: {
        "count": "筆數",
        "amount": f"金額 ({currency})",
        "impulsive_rate": "衝動比例 (%)",
    }[m],
    horizontal=True,
)
st.plotly_chart(chart_time_weekday_heatmap(filtered, metric=heat_metric), width="stretch")


@st.cache_data(show_spinner=False)
def _cached_baseline_eval():
    if not SAMPLE_CSV_PATH.exists():
        return None
    return {
        "full": evaluate_baseline(SAMPLE_CSV_PATH),
        "split": evaluate_time_split(SAMPLE_CSV_PATH),
    }


st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
if st.checkbox("查看分類基準準確率（模型組參考）", value=False):
    eval_bundle = _cached_baseline_eval()
    if eval_bundle is None:
        st.info("找不到範例 CSV 檔案。")
    else:
        eval_res = eval_bundle["full"]
        split_res = eval_bundle["split"]
        acc = eval_res["accuracies"]
        ml_acc = split_res["ml_time_split"]
        rule_test_acc = split_res["rule_on_test"]

        st.markdown(
            "規則式 baseline 約 95% 的數字，是由同一份 2024 CSV 的品項關鍵字反推出來的規則，"
            "屬於「在訓練資料上的準確率」，不代表對新資料的泛化能力。模型組請以時間切分（前 80% 訓練、後 20% 測試）作為比較基準。"
        )

        bench_rows = [
            {
                "項目": "衝動分類 (impulse_class)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['impulse_class'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['impulse_class'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['impulse_class'] * 100:.1f}%",
            },
            {
                "項目": "是否衝動 (is_impulsive)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['is_impulsive'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['is_impulsive'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['is_impulsive'] * 100:.1f}%",
            },
            {
                "項目": "品項類別 (clean_category)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['clean_category'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['clean_category'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['clean_category'] * 100:.1f}%",
            },
            {
                "項目": "必要／想要 (necessity_tier)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['necessity_tier'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['necessity_tier'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['necessity_tier'] * 100:.1f}%",
            },
            {
                "項目": "規律型態 (spending_frequency_type)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['spending_frequency_type'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['spending_frequency_type'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['spending_frequency_type'] * 100:.1f}%",
            },
            {
                "項目": "金額區間 (amount_tier)",
                "時間切分 ML（前80%訓／後20%測）": f"{ml_acc['amount_tier'] * 100:.1f}%",
                "規則式於後20%測試集": f"{rule_test_acc['amount_tier'] * 100:.1f}%",
                "規則式全資料集擬合": f"{acc['amount_tier'] * 100:.1f}%",
            },
        ]
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)
        st.markdown(
            f'<div class="pencil-note">切分時間點：{split_res["split_date"]}（訓練 {split_res["train_rows"]} 筆／測試 {split_res["test_rows"]} 筆）；'
            f'全資料集衝動分數 MAE：{eval_res["impulse_score_mae"]:.2f} 分</div>',
            unsafe_allow_html=True,
        )
