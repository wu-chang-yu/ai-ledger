"""幣別與匯率換算工具模組。

統一處理資料庫原始幣別（如 INR / TWD）與前端顯示／分類模型基準幣別（INR）之間的換算。
"""

from __future__ import annotations

import pandas as pd

DEFAULT_TWD_TO_INR_RATE = 2.6

# 各幣別相對於新台幣 (TWD) 的預設匯率（供顯示切換使用）
DEFAULT_TO_TWD_RATES: dict[str, float] = {
    "TWD": 1.0,
    "USD": 32.0,
    "JPY": 1.0 / 4.8,
}

SYMBOL_TO_CODE: dict[str, str] = {
    "NT$": "TWD",
    "₹": "INR",
    "US$": "USD",
    "¥": "JPY",
}

CODE_TO_SYMBOL: dict[str, str] = {v: k for k, v in SYMBOL_TO_CODE.items()}

SUPPORTED_CURRENCY_CODES: list[str] = ["TWD", "INR", "USD", "JPY"]


def normalize_currency_code(currency: object, default: str = "TWD") -> str:
    """將幣別符號或代碼標準化為 3 碼大寫代碼（如 NT$ -> TWD, ₹ -> INR）。"""
    if currency is None:
        return default
    raw = str(currency).strip()
    if not raw or raw.lower() == "nan":
        return default
    if raw in SYMBOL_TO_CODE:
        return SYMBOL_TO_CODE[raw]
    upper = raw.upper()
    if upper in {"NTD", "TW$", "NT"}:
        return "TWD"
    if upper in {"RS", "INR", "RUPEE"}:
        return "INR"
    if upper in SUPPORTED_CURRENCY_CODES:
        return upper
    return default


def convert_amount(
    amount: float,
    from_currency: object,
    to_currency: object,
    twd_to_inr: float = DEFAULT_TWD_TO_INR_RATE,
) -> float:
    """將金額由 `from_currency` 依匯率換算為 `to_currency`。"""
    val = float(amount)
    src = normalize_currency_code(from_currency, default="TWD")
    dst = normalize_currency_code(to_currency, default="TWD")
    if src == dst:
        return val

    rate = float(twd_to_inr) if twd_to_inr and twd_to_inr > 0 else DEFAULT_TWD_TO_INR_RATE

    # 先統一換算為 TWD
    if src == "INR":
        in_twd = val / rate
    else:
        in_twd = val * DEFAULT_TO_TWD_RATES.get(src, 1.0)

    # 再由 TWD 換算為目標幣別
    if dst == "INR":
        return in_twd * rate
    return in_twd / DEFAULT_TO_TWD_RATES.get(dst, 1.0)


def convert_df_amounts(
    df: pd.DataFrame,
    target_currency: object,
    twd_to_inr: float = DEFAULT_TWD_TO_INR_RATE,
    amount_col: str = "amount_clean",
    currency_col: str = "currency",
) -> pd.DataFrame:
    """將 DataFrame 的金額欄位依每筆資料的原幣別統一換算為目標顯示幣別（回傳複本）。"""
    if df.empty:
        return df.copy()

    out = df.copy()
    dst = normalize_currency_code(target_currency, default="TWD")
    if currency_col not in out.columns:
        out[currency_col] = "INR"

    orig_amounts = pd.to_numeric(out[amount_col], errors="coerce").fillna(0.0)
    src_codes = out[currency_col].map(lambda c: normalize_currency_code(c, default="INR"))

    out["original_amount"] = orig_amounts
    out["original_currency"] = src_codes
    out[amount_col] = [
        round(convert_amount(amt, src, dst, twd_to_inr=twd_to_inr), 2)
        for amt, src in zip(orig_amounts, src_codes)
    ]
    return out
