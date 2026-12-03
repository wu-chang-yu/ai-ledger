"""共用介面樣式（帳本字體、色票 CSS）、側邊欄設定與表格中文化格式化。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.currency import (
    CODE_TO_SYMBOL,
    DEFAULT_TWD_TO_INR_RATE,
    convert_df_amounts,
    normalize_currency_code,
)
from core.labels_zh import (
    AMOUNT_TIER_ZH,
    CLEAN_CATEGORY_ZH,
    CURRENCY_OPTIONS,
    IMPULSE_CLASS_ZH,
    NECESSITY_TIER_ZH,
    PAYMENT_CHANNEL_ZH,
    SPENDING_FREQUENCY_ZH,
    TIME_OF_DAY_ZH,
    format_triggers_zh,
    to_zh,
)
from core.storage import (
    DEFAULT_DB_PATH,
    clear_transactions,
    ensure_sample_seeded,
    get_db_count,
    get_setting,
    get_twd_to_inr_rate,
    load_sample_csv,
    set_setting,
)

_LEDGER_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Huninn&family=Noto+Sans+TC:wght@400;500;600&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Noto Sans TC', 'Microsoft JhengHei', sans-serif;
    color: #1F2A44;
    background-color: #F7F8F6;
}

h1, h2, h3, .ledger-hero, .ledger-big-num {
    font-family: 'Huninn', 'Noto Sans TC', sans-serif !important;
    color: #1F2A44;
    letter-spacing: 0.01em;
}

h1 {
    font-size: 1.95rem !important;
    font-weight: 400 !important;
    padding-bottom: 0.45rem;
    border-bottom: 1px solid #DDE2E8;
    margin-bottom: 1.1rem !important;
}

h2, h3 {
    font-size: 1.25rem !important;
    font-weight: 400 !important;
}

section[data-testid="stSidebar"] {
    background-color: #EEF1F4;
    border-right: 1px solid #DDE2E8;
}

.ledger-sidebar-title {
    font-family: 'Huninn', 'Noto Sans TC', sans-serif;
    font-size: 1.55rem;
    color: #1F2A44;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #DDE2E8;
    margin-bottom: 0.8rem;
}

.ledger-hero {
    font-size: 2.05rem;
    line-height: 1.48;
    color: #1F2A44;
    padding: 0.6rem 0 0.8rem 0;
    border-bottom: 1px solid #DDE2E8;
    margin-bottom: 1.35rem;
}

.ledger-hero-sub {
    font-family: 'Noto Sans TC', sans-serif;
    font-size: 0.92rem;
    color: #8A8F98;
    margin-top: 0.45rem;
}

.red-pen {
    color: #C8102E;
}

.pencil-note {
    color: #8A8F98;
    font-size: 0.9rem;
}

.ledger-entry-line {
    font-family: 'Huninn', 'Noto Sans TC', sans-serif;
    font-size: 1.35rem;
    color: #1F2A44;
    padding: 0.65rem 0;
    border-top: 1px solid #DDE2E8;
    border-bottom: 1px solid #DDE2E8;
    margin: 0.8rem 0 0.5rem 0;
}

.ledger-impulse-line {
    font-size: 1.02rem;
    color: #C8102E;
    font-weight: 500;
    margin-bottom: 0.9rem;
}

.ledger-normal-line {
    font-size: 0.96rem;
    color: #8A8F98;
    margin-bottom: 0.9rem;
}

.ledger-insight-list {
    border-left: 2px solid #DDE2E8;
    padding-left: 1rem;
    margin: 0.5rem 0 1.2rem 0;
    line-height: 1.85;
    color: #1F2A44;
}

.ledger-spacer {
    height: 1.15rem;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #DDE2E8;
    border-radius: 4px;
    background-color: #FFFFFF;
}
</style>
"""


def inject_ledger_css() -> None:
    """注入帳本風格字體與極簡 CSS。"""
    st.markdown(_LEDGER_CSS, unsafe_allow_html=True)


def init_page(page_title: str) -> str:
    """設定頁面組態、帳本樣式與側邊欄控制項，回傳目前顯示幣別符號。"""
    st.set_page_config(
        page_title=f"{page_title}｜記帳本",
        layout="wide",
    )
    inject_ledger_css()

    if ensure_sample_seeded(DEFAULT_DB_PATH):
        st.session_state["currency_symbol"] = "₹"

    if "currency_symbol" not in st.session_state:
        saved = get_setting("currency_symbol", default="NT$", db_path=DEFAULT_DB_PATH)
        st.session_state["currency_symbol"] = saved or "NT$"

    if "twd_to_inr_rate" not in st.session_state:
        st.session_state["twd_to_inr_rate"] = get_twd_to_inr_rate(DEFAULT_DB_PATH)

    with st.sidebar:
        st.markdown('<div class="ledger-sidebar-title">記帳本</div>', unsafe_allow_html=True)

        option_labels = list(CURRENCY_OPTIONS.keys())
        option_symbols = list(CURRENCY_OPTIONS.values())
        current_sym = st.session_state["currency_symbol"]
        default_idx = option_symbols.index(current_sym) if current_sym in option_symbols else 0

        selected_label = st.selectbox(
            "顯示幣別",
            options=option_labels,
            index=default_idx,
            help="總覽與圖表會把所有紀錄換算成這個幣別來顯示。",
        )
        new_sym = CURRENCY_OPTIONS[selected_label]
        if new_sym != st.session_state["currency_symbol"]:
            st.session_state["currency_symbol"] = new_sym
            set_setting("currency_symbol", new_sym, db_path=DEFAULT_DB_PATH)

        new_rate = st.number_input(
            "匯率（1 TWD = ? INR）",
            min_value=0.1,
            max_value=20.0,
            step=0.1,
            value=float(st.session_state["twd_to_inr_rate"]),
            format="%.2f",
            help="用來把台幣支出換算成 INR 套用分類門檻，也用於跨幣別加總。",
        )
        if abs(float(new_rate) - float(st.session_state["twd_to_inr_rate"])) > 1e-6:
            st.session_state["twd_to_inr_rate"] = float(new_rate)
            set_setting("twd_to_inr_rate", f"{float(new_rate):.4f}", db_path=DEFAULT_DB_PATH)

        st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
        tx_count = get_db_count(DEFAULT_DB_PATH)
        st.markdown(
            f'<div class="pencil-note">目前共有 {tx_count:,} 筆紀錄</div>',
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("載入範例資料", width="stretch", key="sidebar_load_sample"):
                inserted = load_sample_csv(db_path=DEFAULT_DB_PATH)
                st.session_state["currency_symbol"] = "₹"
                st.success(f"已載入 {inserted} 筆範例資料")
                st.rerun()
        with col_b:
            if st.button("清空資料", width="stretch", key="sidebar_clear_db"):
                deleted = clear_transactions(db_path=DEFAULT_DB_PATH)
                set_setting("currency_symbol", "NT$", db_path=DEFAULT_DB_PATH)
                st.session_state["currency_symbol"] = "NT$"
                st.warning(f"已清除 {deleted} 筆資料")
                st.rerun()

    return str(st.session_state["currency_symbol"])


def get_active_rate() -> float:
    """取得目前側邊欄設定的 1 TWD -> INR 匯率。"""
    return float(st.session_state.get("twd_to_inr_rate", DEFAULT_TWD_TO_INR_RATE))


def prepare_display_df(df: pd.DataFrame, currency_symbol: str) -> pd.DataFrame:
    """依側邊欄選擇的顯示幣別與匯率，將 DataFrame 金額統一換算為顯示幣別。"""
    rate = get_active_rate()
    target_code = normalize_currency_code(currency_symbol, default="TWD")
    return convert_df_amounts(df, target_currency=target_code, twd_to_inr=rate)


def format_transactions_for_display(df: pd.DataFrame, currency: str = "NT$") -> pd.DataFrame:
    """將交易 DataFrame 轉為適合前端表格展示的繁體中文欄位。"""
    if df.empty:
        return pd.DataFrame()

    if "original_currency" in df.columns and "original_amount" in df.columns:
        orig_series = [
            f"{CODE_TO_SYMBOL.get(str(c), str(c))}{float(a):,.1f}"
            for c, a in zip(df["original_currency"], df["original_amount"])
        ]
    elif "currency" in df.columns:
        orig_series = [
            f"{CODE_TO_SYMBOL.get(str(c), str(c))}{float(a):,.1f}"
            for c, a in zip(df["currency"], df["amount_clean"])
        ]
    else:
        orig_series = [f"{currency}{float(a):,.1f}" for a in df["amount_clean"]]

    display = pd.DataFrame(
        {
            "消費時間": df["date_ist"].astype(str),
            "品項": df["title_clean"].astype(str),
            f"金額 ({currency})": df["amount_clean"].astype(float).map(lambda v: f"{currency}{v:,.1f}"),
            "原幣金額": orig_series,
            "帳戶": df["account"].astype(str),
            "付款方式": df["payment_channel_type"].map(lambda v: to_zh(PAYMENT_CHANNEL_ZH, v)),
            "類別": df["clean_category"].map(lambda v: to_zh(CLEAN_CATEGORY_ZH, v)),
            "必要／想要": df["necessity_tier"].map(lambda v: to_zh(NECESSITY_TIER_ZH, v)),
            "分類": df["impulse_class"].map(lambda v: to_zh(IMPULSE_CLASS_ZH, v)),
            "衝動分數": df["impulse_score"].astype(int),
            "原因": df["impulse_triggers"].map(format_triggers_zh),
            "規律性": df["spending_frequency_type"].map(
                lambda v: to_zh(SPENDING_FREQUENCY_ZH, v)
            ),
            "金額區間": df["amount_tier"].map(lambda v: to_zh(AMOUNT_TIER_ZH, v)),
            "時段": df["time_of_day"].map(lambda v: to_zh(TIME_OF_DAY_ZH, v)),
            "人工修正": df["user_corrected"].map(lambda v: "是" if int(v or 0) == 1 else "否"),
        }
    )
    return display


def style_ledger_table(table_df: pd.DataFrame):
    """將衝動消費分數標成紅筆色，其餘不加底色或徽章。"""
    if "衝動分數" not in table_df.columns or table_df.empty:
        return table_df

    def _red_score(val: object) -> str:
        try:
            if int(val) >= 55:
                return "color: #C8102E; font-weight: 600;"
        except (TypeError, ValueError):
            pass
        return ""

    return table_df.style.map(_red_score, subset=["衝動分數"])
