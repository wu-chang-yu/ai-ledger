"""記一筆頁面（含收據照片帶入、同日脈絡自動分類、幣別換算與人工修正）。"""

from __future__ import annotations

import html
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

from core.currency import CODE_TO_SYMBOL, SUPPORTED_CURRENCY_CODES, convert_amount
from core.labels_zh import (
    AMOUNT_TIER_ORDER,
    AMOUNT_TIER_ZH,
    CLEAN_CATEGORY_ORDER,
    CLEAN_CATEGORY_ZH,
    IMPULSE_CLASS_ORDER,
    IMPULSE_CLASS_ZH,
    NECESSITY_TIER_ORDER,
    NECESSITY_TIER_ZH,
    PAYMENT_CHANNEL_VALUES,
    PAYMENT_CHANNEL_ZH,
    SPENDING_FREQUENCY_ORDER,
    SPENDING_FREQUENCY_ZH,
    format_triggers_zh,
    to_zh,
)
from core.storage import (
    DEFAULT_DB_PATH,
    get_all_transactions,
    get_transaction_by_id,
    insert_transaction,
    update_transaction,
)
from core.ui import get_active_rate, init_page
from integrations.classifier import classify
from integrations.recognizer import recognize

init_page("記一筆")
rate = get_active_rate()

st.title("記一筆")

if "prefill_title" not in st.session_state:
    st.session_state["prefill_title"] = ""
if "prefill_amount" not in st.session_state:
    st.session_state["prefill_amount"] = 0.0
if "last_ocr_signature" not in st.session_state:
    st.session_state["last_ocr_signature"] = None

# 1. 照片帶入（選填）
uploaded_img = st.file_uploader(
    "從收據或發票照片帶入（選填）",
    type=["jpg", "jpeg", "png", "webp"],
    key="receipt_uploader",
)
if uploaded_img is not None:
    img_bytes = uploaded_img.getvalue()
    col_img, col_ocr = st.columns([1, 2.5])
    with col_img:
        st.image(img_bytes, caption=uploaded_img.name, width="stretch")
    with col_ocr:
        ocr_sig = f"{uploaded_img.name}:{len(img_bytes)}"
        ocr_result = recognize(img_bytes)
        is_stub_empty = (
            float(ocr_result.get("confidence", 0.0) or 0.0) == 0.0
            and not ocr_result.get("title")
            and ocr_result.get("amount") is None
        )
        if is_stub_empty:
            st.markdown(
                '<div class="pencil-note">圖像辨識模組尚未接上，請直接填寫下方欄位。</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="pencil-note">已帶入照片內容（信心度 {float(ocr_result.get("confidence", 0.0)) * 100:.0f}%）</div>',
                unsafe_allow_html=True,
            )
            if ocr_sig != st.session_state["last_ocr_signature"]:
                st.session_state["prefill_title"] = str(ocr_result.get("title") or "")
                if ocr_result.get("amount") is not None:
                    st.session_state["prefill_amount"] = float(ocr_result["amount"])
                st.session_state["last_ocr_signature"] = ocr_sig

st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)

# 2. 記帳表單
with st.form("add_expense_form", clear_on_submit=False):
    c1, c2 = st.columns(2)
    with c1:
        exp_date = st.date_input("日期", value=datetime.now().date())
        title = st.text_input(
            "品項",
            value=st.session_state["prefill_title"],
            placeholder="例如：珍珠奶茶、公車、早餐、Netflix",
        )
        account = st.text_input("帳戶", value="現金錢包", placeholder="例如：現金錢包、銀行帳戶、悠遊卡")
    with c2:
        exp_time = st.time_input("時間", value=datetime.now().time().replace(microsecond=0))
        amt_col, cur_col = st.columns([2, 1])
        with amt_col:
            amount = st.number_input(
                "金額",
                min_value=0.0,
                step=10.0,
                value=float(st.session_state["prefill_amount"]),
                format="%.1f",
            )
        with cur_col:
            input_currency = st.selectbox(
                "幣別",
                options=SUPPORTED_CURRENCY_CODES,
                index=0,
                help=f"存檔後會依目前匯率（1 TWD = {rate:.2f} INR）換算後判斷分類門檻。",
            )
        payment_channel = st.selectbox(
            "付款方式",
            options=PAYMENT_CHANNEL_VALUES,
            format_func=lambda v: to_zh(PAYMENT_CHANNEL_ZH, v),
        )

    submitted = st.form_submit_button("存檔", type="primary", width="stretch")

if submitted:
    if not title.strip():
        st.warning("請輸入品項名稱。")
    elif amount <= 0:
        st.warning("金額必須大於 0。")
    else:
        dt_str = f"{exp_date.strftime('%Y-%m-%d')} {exp_time.strftime('%H:%M:%S')}"
        target_day_str = exp_date.strftime("%Y-%m-%d")
        new_tx_id = str(uuid.uuid4())

        new_raw_df = pd.DataFrame(
            [
                {
                    "id": new_tx_id,
                    "date_ist": dt_str,
                    "title_clean": title.strip(),
                    "account": account.strip() or "Cash",
                    "payment_channel_type": payment_channel,
                    "amount_clean": float(amount),
                    "currency": input_currency,
                    "twd_to_inr_rate": rate,
                    "user_corrected": 0,
                }
            ]
        )

        existing_df = get_all_transactions(DEFAULT_DB_PATH)
        if not existing_df.empty:
            existing_dates = pd.to_datetime(existing_df["date_ist"], errors="coerce").dt.strftime("%Y-%m-%d")
            same_day_existing = existing_df[existing_dates == target_day_str].copy()
        else:
            same_day_existing = pd.DataFrame()

        if not same_day_existing.empty:
            same_day_existing["twd_to_inr_rate"] = rate
            combined_df = pd.concat([same_day_existing, new_raw_df], ignore_index=True)
        else:
            combined_df = new_raw_df

        classified_all = classify(combined_df)
        matched_rows = classified_all[classified_all["id"].astype(str) == new_tx_id]
        row_dict = (matched_rows.iloc[0] if not matched_rows.empty else classified_all.iloc[-1]).to_dict()
        row_dict["id"] = new_tx_id
        row_dict["currency"] = input_currency
        row_dict["source"] = "manual"
        row_dict["user_corrected"] = 0

        insert_transaction(row_dict, db_path=DEFAULT_DB_PATH)
        st.session_state["last_created_tx_id"] = new_tx_id
        st.session_state["prefill_title"] = ""
        st.session_state["prefill_amount"] = 0.0

# 3. 存檔後文字呈現分類結果與手動修正
tx_id = st.session_state.get("last_created_tx_id")
if tx_id:
    tx = get_transaction_by_id(tx_id, db_path=DEFAULT_DB_PATH)
    if tx is not None:
        tx_cur = str(tx.get("currency") or "TWD")
        tx_sym = CODE_TO_SYMBOL.get(tx_cur, tx_cur)
        tx_amt = float(tx["amount_clean"])
        inr_eq = convert_amount(tx_amt, tx_cur, "INR", twd_to_inr=rate)

        cat_zh = to_zh(CLEAN_CATEGORY_ZH, tx["clean_category"])
        need_zh = to_zh(NECESSITY_TIER_ZH, tx["necessity_tier"])
        freq_zh = to_zh(SPENDING_FREQUENCY_ZH, tx["spending_frequency_type"])
        tier_zh = to_zh(AMOUNT_TIER_ZH, tx["amount_tier"])
        safe_title = html.escape(str(tx["title_clean"]))

        st.markdown(
            f'<div class="ledger-entry-line">{safe_title} {tx_sym}{tx_amt:,.0f}｜{cat_zh}・{need_zh}・{freq_zh}・{tier_zh}</div>',
            unsafe_allow_html=True,
        )

        imp_cls = str(tx["impulse_class"])
        imp_score = int(tx["impulse_score"])
        triggers_zh = html.escape(format_triggers_zh(tx["impulse_triggers"]))

        if imp_cls == "Impulsive":
            st.markdown(
                f'<div class="ledger-impulse-line">衝動分數 {imp_score}：{triggers_zh}</div>',
                unsafe_allow_html=True,
            )
        elif imp_cls == "Discretionary_Planned":
            st.markdown(
                f'<div class="ledger-normal-line">計畫中的想要（衝動分數 {imp_score}）：{triggers_zh}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ledger-normal-line">日常必要支出（衝動分數 0）</div>',
                unsafe_allow_html=True,
            )

        if tx_cur != "INR":
            st.markdown(
                f'<div class="pencil-note">已存檔（換算約 ₹{inr_eq:,.1f} INR 進行分類判斷）</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
        if st.checkbox("分類有誤，手動修改", key="toggle_manual_fix"):
            with st.form("manual_correction_form"):
                e1, e2, e3 = st.columns(3)
                with e1:
                    corr_impulse = st.selectbox(
                        "衝動分類",
                        options=IMPULSE_CLASS_ORDER,
                        index=IMPULSE_CLASS_ORDER.index(tx["impulse_class"])
                        if tx["impulse_class"] in IMPULSE_CLASS_ORDER
                        else 0,
                        format_func=lambda v: to_zh(IMPULSE_CLASS_ZH, v),
                    )
                    corr_category = st.selectbox(
                        "類別",
                        options=CLEAN_CATEGORY_ORDER,
                        index=CLEAN_CATEGORY_ORDER.index(tx["clean_category"])
                        if tx["clean_category"] in CLEAN_CATEGORY_ORDER
                        else 0,
                        format_func=lambda v: to_zh(CLEAN_CATEGORY_ZH, v),
                    )
                with e2:
                    corr_necessity = st.selectbox(
                        "必要／想要",
                        options=NECESSITY_TIER_ORDER,
                        index=NECESSITY_TIER_ORDER.index(tx["necessity_tier"])
                        if tx["necessity_tier"] in NECESSITY_TIER_ORDER
                        else 0,
                        format_func=lambda v: to_zh(NECESSITY_TIER_ZH, v),
                    )
                    corr_freq = st.selectbox(
                        "頻率型態",
                        options=SPENDING_FREQUENCY_ORDER,
                        index=SPENDING_FREQUENCY_ORDER.index(tx["spending_frequency_type"])
                        if tx["spending_frequency_type"] in SPENDING_FREQUENCY_ORDER
                        else 0,
                        format_func=lambda v: to_zh(SPENDING_FREQUENCY_ZH, v),
                    )
                with e3:
                    corr_amount_tier = st.selectbox(
                        "金額區間",
                        options=AMOUNT_TIER_ORDER,
                        index=AMOUNT_TIER_ORDER.index(tx["amount_tier"])
                        if tx["amount_tier"] in AMOUNT_TIER_ORDER
                        else 0,
                        format_func=lambda v: to_zh(AMOUNT_TIER_ZH, v),
                    )
                    corr_score = st.slider(
                        "衝動分數",
                        min_value=0,
                        max_value=100,
                        value=int(tx["impulse_score"]),
                    )

                save_corr = st.form_submit_button("儲存修正", type="secondary")

            if save_corr:
                update_transaction(
                    tx_id,
                    {
                        "impulse_class": corr_impulse,
                        "is_impulsive": 1 if corr_impulse == "Impulsive" else 0,
                        "impulse_score": int(corr_score),
                        "clean_category": corr_category,
                        "necessity_tier": corr_necessity,
                        "spending_frequency_type": corr_freq,
                        "amount_tier": corr_amount_tier,
                        "user_corrected": 1,
                    },
                    db_path=DEFAULT_DB_PATH,
                )
                st.success("已更新分類。")
                st.rerun()
