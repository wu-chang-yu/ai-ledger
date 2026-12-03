"""特徵工程模組：由原始記帳欄位計算模型所需的 17 個行為與時間特徵。"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "log_amount",
    "year",
    "month",
    "day",
    "day_of_week",
    "hour_ist",
    "time_of_day",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "days_since_last_salary",
    "is_payday_window",
    "daily_expense_count",
    "daily_expense_sum",
    "amount_vs_cat_median",
]

# 由測試資料集 (data/expenses_2024_expenses_only_ml.csv) 統計之各類別基準中位數
DEFAULT_CATEGORY_MEDIANS: dict[str, float] = {
    "Commute_Transport": 20.0,
    "Daily_Meals_Groceries": 30.0,
    "Education_Career": 86.0,
    "Entertainment_Social": 199.5,
    "Health_PersonalCare": 56.635,
    "Housing_Utilities": 259.0,
    "Shopping_Apparel": 799.0,
    "Treats_Snacks_Drinks": 55.0,
    "Uncategorized_Other": 25.0,
}

# 預設發薪日窗期（每月 1~5 日視為發薪日後高流動性窗口）
PAYDAY_WINDOW_DAYS = 5.0


def infer_payment_channel(account: object, payment_channel: object = None) -> str:
    """由付款方式或帳戶名稱推斷標準化 `payment_channel_type`。"""
    if payment_channel is not None and pd.notna(payment_channel):
        val = str(payment_channel).strip()
        if val in {"Digital_Bank_UPI", "Physical_Cash", "Transit_Prepaid"}:
            return val
        lower = val.lower()
        if any(k in lower for k in ("cash", "現金")):
            return "Physical_Cash"
        if any(k in lower for k in ("transit", "metro", "悠遊", "一卡通", "icash", "預付", "交通卡")):
            return "Transit_Prepaid"
        if any(k in lower for k in ("upi", "bank", "card", "credit", "line pay", "街口", "刷卡", "數位", "轉帳", "行動")):
            return "Digital_Bank_UPI"

    if account is not None and pd.notna(account):
        acc = str(account).strip().lower()
        if any(k in acc for k in ("cash", "現金", "錢包")):
            return "Physical_Cash"
        if any(k in acc for k in ("metro", "transit", "悠遊", "一卡通", "交通")):
            return "Transit_Prepaid"

    return "Digital_Bank_UPI"


def map_time_of_day(hour: int) -> str:
    """將小時 (0~23) 對應至標準化時段標籤。"""
    h = int(hour) % 24
    if 0 <= h <= 4:
        return "LateNight_00_04"
    if 5 <= h <= 11:
        return "Morning_05_11"
    if 12 <= h <= 16:
        return "Afternoon_12_16"
    if 17 <= h <= 20:
        return "Evening_17_20"
    return "Night_21_23"


def normalize_raw_columns(df: pd.DataFrame) -> pd.DataFrame:
    """統一原始欄位名稱 (`date_ist`, `title_clean`, `amount_clean`, `account`, `payment_channel_type`)。"""
    out = df.copy()

    if "date_ist" not in out.columns:
        for cand in ("date", "datetime", "timestamp", "消費時間", "日期"):
            if cand in out.columns:
                out["date_ist"] = out[cand]
                break
        else:
            out["date_ist"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")

    if "title_clean" not in out.columns:
        for cand in ("title", "item", "description", "品項", "名稱", "備註"):
            if cand in out.columns:
                out["title_clean"] = out[cand]
                break
        else:
            out["title_clean"] = ""

    if "amount_clean" not in out.columns:
        for cand in ("amount", "price", "cost", "金額"):
            if cand in out.columns:
                out["amount_clean"] = out[cand]
                break
        else:
            out["amount_clean"] = 0.0

    if "account" not in out.columns:
        out["account"] = "Cash"

    out["title_clean"] = out["title_clean"].fillna("").astype(str).str.strip()
    out["amount_clean"] = pd.to_numeric(out["amount_clean"], errors="coerce").fillna(0.0).clip(lower=0.0)
    out["account"] = out["account"].fillna("Cash").astype(str).str.strip()

    if "payment_channel_type" not in out.columns:
        out["payment_channel_type"] = [
            infer_payment_channel(acc, None) for acc in out["account"]
        ]
    else:
        out["payment_channel_type"] = [
            infer_payment_channel(acc, ch)
            for acc, ch in zip(out["account"], out["payment_channel_type"])
        ]

    parsed_dt = pd.to_datetime(out["date_ist"], errors="coerce")
    if parsed_dt.isna().any():
        parsed_dt = parsed_dt.fillna(pd.Timestamp.now())
    out["date_ist"] = parsed_dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    return out


def compute_amount_vs_cat_median(
    df: pd.DataFrame,
    category_medians: dict[str, float] | None = None,
) -> pd.Series:
    """依據消費類別中位數計算 `amount_vs_cat_median`。"""
    medians = dict(DEFAULT_CATEGORY_MEDIANS)
    if category_medians:
        medians.update(category_medians)

    amounts = pd.to_numeric(df["amount_clean"], errors="coerce").fillna(0.0)
    if "clean_category" not in df.columns:
        return pd.Series(np.ones(len(df), dtype=float), index=df.index)

    cats = df["clean_category"].fillna("Uncategorized_Other").astype(str)
    cat_med = cats.map(lambda c: medians.get(c, 50.0)).replace(0.0, 50.0)
    return (amounts / cat_med).round(4)


def compute_features(
    df: pd.DataFrame,
    context_df: pd.DataFrame | None = None,
    salary_dates: Iterable[str | pd.Timestamp] | None = None,
    category_medians: dict[str, float] | None = None,
) -> pd.DataFrame:
    """由原始記帳 DataFrame 算出所有 17 個特徵欄位並回傳複本。

    接受欄位：`date` 或 `date_ist`、`title` 或 `title_clean`、`amount` 或 `amount_clean`、
    `account`（選填）、`payment_channel_type`（選填）。
    """
    if df.empty:
        out = normalize_raw_columns(df)
        for col in FEATURE_COLUMNS:
            if col not in out.columns:
                out[col] = pd.Series(dtype=float if col not in {"year", "month", "day", "day_of_week", "hour_ist", "is_weekend", "is_payday_window", "daily_expense_count"} else int)
        return out

    out = normalize_raw_columns(df)
    dt = pd.to_datetime(out["date_ist"])

    amounts = out["amount_clean"].astype(float)
    out["log_amount"] = np.log1p(amounts).round(6)
    out["year"] = dt.dt.year.astype(int)
    out["month"] = dt.dt.month.astype(int)
    out["day"] = dt.dt.day.astype(int)
    out["day_of_week"] = dt.dt.day_of_week.astype(int)
    out["hour_ist"] = dt.dt.hour.astype(int)
    out["time_of_day"] = out["hour_ist"].map(map_time_of_day)

    hour_rad = 2.0 * math.pi * out["hour_ist"] / 24.0
    dow_rad = 2.0 * math.pi * out["day_of_week"] / 7.0
    out["hour_sin"] = np.sin(hour_rad).round(6)
    out["hour_cos"] = np.cos(hour_rad).round(6)
    out["dow_sin"] = np.sin(dow_rad).round(6)
    out["dow_cos"] = np.cos(dow_rad).round(6)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # 發薪日距離與窗口計算
    if salary_dates is not None:
        sal_ts = sorted(pd.to_datetime(list(salary_dates)).dropna().tolist())
    else:
        sal_ts = []

    if sal_ts:
        days_since: list[float] = []
        for ts in dt:
            prev = [s for s in sal_ts if s <= ts]
            if not prev:
                days_since.append(-1.0)
            else:
                diff = (ts - prev[-1]).total_seconds() / 86400.0
                days_since.append(round(diff, 2))
        out["days_since_last_salary"] = days_since
        out["is_payday_window"] = [
            1 if 0.0 <= d <= PAYDAY_WINDOW_DAYS else 0 for d in days_since
        ]
    else:
        if "days_since_last_salary" not in out.columns:
            out["days_since_last_salary"] = (out["day"] - 1).astype(float)
        else:
            out["days_since_last_salary"] = pd.to_numeric(
                out["days_since_last_salary"], errors="coerce"
            ).fillna(-1.0)

        if "is_payday_window" not in out.columns:
            out["is_payday_window"] = (
                (out["days_since_last_salary"] >= 0.0)
                & (out["days_since_last_salary"] <= PAYDAY_WINDOW_DAYS)
            ).astype(int)
        else:
            out["is_payday_window"] = pd.to_numeric(
                out["is_payday_window"], errors="coerce"
            ).fillna(0).astype(int)

    # 同日筆數與同日總額（若有提供歷史資料庫 context_df，則一併計入同日累計）
    date_keys = dt.dt.strftime("%Y-%m-%d")
    base_frame = pd.DataFrame({"_d": date_keys, "_amt": amounts})
    if context_df is not None and not context_df.empty:
        ctx_norm = normalize_raw_columns(context_df)
        ctx_dates = pd.to_datetime(ctx_norm["date_ist"]).dt.strftime("%Y-%m-%d")
        ctx_frame = pd.DataFrame({"_d": ctx_dates, "_amt": ctx_norm["amount_clean"].astype(float)})
        if "id" in out.columns and "id" in context_df.columns:
            existing_ids = set(out["id"].dropna().astype(str))
            keep_mask = ~context_df["id"].astype(str).isin(existing_ids)
            ctx_frame = ctx_frame.loc[keep_mask.values]
        combined = pd.concat([ctx_frame, base_frame], ignore_index=True)
    else:
        combined = base_frame

    daily_stats = combined.groupby("_d", as_index=True).agg(
        _cnt=("_amt", "count"),
        _sum=("_amt", "sum"),
    )
    out["daily_expense_count"] = date_keys.map(daily_stats["_cnt"]).astype(int)
    out["daily_expense_sum"] = date_keys.map(daily_stats["_sum"]).round(2)

    out["amount_vs_cat_median"] = compute_amount_vs_cat_median(out, category_medians)
    return out
