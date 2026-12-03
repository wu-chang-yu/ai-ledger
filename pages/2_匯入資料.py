"""匯入資料頁面（CSV / Excel 欄位對應與 CSV 匯出）。"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from core.currency import SUPPORTED_CURRENCY_CODES, convert_df_amounts, normalize_currency_code
from core.features import infer_payment_channel
from core.labels_zh import PAYMENT_CHANNEL_VALUES, PAYMENT_CHANNEL_ZH, to_zh
from core.storage import DEFAULT_DB_PATH, get_all_transactions, insert_transactions_df
from core.ui import (
    format_transactions_for_display,
    get_active_rate,
    init_page,
    style_ledger_table,
)
from integrations.classifier import classify

currency = init_page("匯入資料")
rate = get_active_rate()

st.title("匯入資料")


def _read_uploaded_table(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw_bytes))

    for enc in ("utf-8-sig", "utf-8", "cp950", "big5"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw_bytes), encoding="latin1")


def _guess_column(columns: list[str], candidates: tuple[str, ...]) -> int:
    lower_cols = [c.lower() for c in columns]
    for cand in candidates:
        for i, c in enumerate(lower_cols):
            if cand in c:
                return i
    return 0


tab_import, tab_export = st.tabs(["匯入 CSV / Excel", "匯出 CSV"])

with tab_import:
    uploaded = st.file_uploader(
        "選擇 CSV 或 Excel 檔案",
        type=["csv", "xlsx", "xls"],
        help="支援電子發票載具匯出的消費明細或一般記帳表格。",
    )

    if uploaded is not None:
        try:
            raw_df = _read_uploaded_table(uploaded)
        except Exception as exc:
            st.error(f"讀取檔案失敗：{exc}")
            st.stop()

        if raw_df.empty:
            st.warning("這個檔案裡沒有資料。")
            st.stop()

        st.subheader("原始內容（前 5 筆）")
        st.dataframe(raw_df.head(5), width="stretch", hide_index=True)

        cols = raw_df.columns.astype(str).tolist()
        optional_cols = ["（不使用，套用預設值）"] + cols

        st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
        st.subheader("對應欄位")
        m1, m2, m3 = st.columns(3)
        with m1:
            col_date = st.selectbox(
                "日期／時間欄",
                options=cols,
                index=_guess_column(cols, ("date_ist", "date", "日期", "消費時間", "發票日期", "時間")),
            )
            col_title = st.selectbox(
                "品項／店家欄",
                options=cols,
                index=_guess_column(cols, ("title_clean", "title", "品名", "品項", "店家", "商店", "摘要", "item")),
            )
        with m2:
            col_amount = st.selectbox(
                "金額欄",
                options=cols,
                index=_guess_column(cols, ("amount_clean", "amount", "金額", "總金額", "小計", "price")),
            )
            col_account = st.selectbox(
                "帳戶欄（選填）",
                options=optional_cols,
                index=(
                    _guess_column(cols, ("account", "帳戶", "載具", "卡別")) + 1
                    if any(k in c.lower() for c in cols for k in ("account", "帳戶", "載具", "卡別"))
                    else 0
                ),
            )
        with m3:
            col_channel = st.selectbox(
                "付款方式欄（選填）",
                options=optional_cols,
                index=(
                    _guess_column(cols, ("payment_channel", "payment", "付款", "支付")) + 1
                    if any(k in c.lower() for c in cols for k in ("payment", "付款", "支付"))
                    else 0
                ),
            )
            default_channel = st.selectbox(
                "預設付款方式",
                options=PAYMENT_CHANNEL_VALUES,
                format_func=lambda v: to_zh(PAYMENT_CHANNEL_ZH, v),
                help="當檔案沒有付款方式欄時會套用此設定。",
            )
            import_currency = st.selectbox(
                "檔案原幣別",
                options=SUPPORTED_CURRENCY_CODES,
                index=0,
                help="一般載具與台灣銀行明細預設為 TWD；分類時會自動換算成 INR 比對門檻。",
            )

        mapped_df = pd.DataFrame(
            {
                "date_ist": raw_df[col_date],
                "title_clean": raw_df[col_title].fillna("").astype(str),
                "amount_clean": pd.to_numeric(
                    raw_df[col_amount].astype(str).str.replace(",", "", regex=False),
                    errors="coerce",
                ).fillna(0.0),
                "currency": import_currency,
                "twd_to_inr_rate": rate,
                "account": (
                    raw_df[col_account].fillna("匯入帳戶").astype(str)
                    if col_account != optional_cols[0]
                    else "匯入帳戶"
                ),
                "payment_channel_type": (
                    [
                        infer_payment_channel(acc, ch)
                        for acc, ch in zip(
                            raw_df[col_account] if col_account != optional_cols[0] else ["匯入帳戶"] * len(raw_df),
                            raw_df[col_channel],
                        )
                    ]
                    if col_channel != optional_cols[0]
                    else default_channel
                ),
            }
        )
        mapped_df = mapped_df[mapped_df["amount_clean"] > 0].reset_index(drop=True)

        st.markdown(
            f'<div class="pencil-note">共有 {len(mapped_df)} 筆有效支出（原幣別：{import_currency}）</div>',
            unsafe_allow_html=True,
        )

        if st.button("先看分類結果", type="secondary"):
            with st.spinner("分類中..."):
                classified_preview = classify(mapped_df)
                st.session_state["import_classified_df"] = classified_preview

        preview_df = st.session_state.get("import_classified_df")
        if isinstance(preview_df, pd.DataFrame) and not preview_df.empty:
            st.markdown('<div class="ledger-spacer"></div>', unsafe_allow_html=True)
            st.subheader("分類結果預覽")
            imp_cnt = int((preview_df["is_impulsive"] == 1).sum())
            st.markdown(
                f'共 {len(preview_df)} 筆，其中 <span class="red-pen">{imp_cnt} 筆衝動消費</span>（{imp_cnt / len(preview_df) * 100:.0f}%）。',
                unsafe_allow_html=True,
            )
            preview_disp = convert_df_amounts(
                preview_df.head(20),
                target_currency=normalize_currency_code(currency, default="TWD"),
                twd_to_inr=rate,
            )
            preview_disp["user_corrected"] = 0
            st.dataframe(
                style_ledger_table(format_transactions_for_display(preview_disp, currency=currency)),
                width="stretch",
                hide_index=True,
            )

            if st.button(f"匯入 {len(preview_df)} 筆", type="primary"):
                inserted = insert_transactions_df(
                    preview_df,
                    source="import",
                    db_path=DEFAULT_DB_PATH,
                )
                st.session_state.pop("import_classified_df", None)
                st.success(f"已匯入 {inserted} 筆。")

with tab_export:
    all_df = get_all_transactions(DEFAULT_DB_PATH)
    if all_df.empty:
        st.markdown("還沒有資料。記一筆，或先載入範例資料看看。")
    else:
        st.write(f"目前共有 {len(all_df):,} 筆紀錄可以下載。")
        csv_bytes = all_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="下載 CSV",
            data=csv_bytes,
            file_name="ledger_export.csv",
            mime="text/csv",
            type="primary",
        )
