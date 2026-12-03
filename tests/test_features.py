"""測試 core/features.py 特徵計算邏輯。"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from core.features import FEATURE_COLUMNS, compute_features


def test_compute_features_all_columns_and_values():
    df = pd.DataFrame(
        [
            {
                "date": "2024-05-04 22:15:00",  # 2024-05-04 是星期六 (day_of_week=5, weekend=1)
                "title": "ice cream",
                "amount": 100.0,
                "account": "Savings Bank",
                "payment_channel_type": "Digital_Bank_UPI",
            },
            {
                "date": "2024-05-04 10:00:00",
                "title": "bus",
                "amount": 20.0,
                "account": "Cash",
                "payment_channel_type": "Physical_Cash",
            },
        ]
    )

    out = compute_features(df)
    for col in FEATURE_COLUMNS:
        assert col in out.columns, f"缺少特徵欄位 {col}"

    row0 = out.iloc[0]
    assert row0["year"] == 2024
    assert row0["month"] == 5
    assert row0["day"] == 4
    assert row0["day_of_week"] == 5
    assert row0["is_weekend"] == 1
    assert row0["hour_ist"] == 22
    assert row0["time_of_day"] == "Night_21_23"
    assert row0["log_amount"] == pytest.approx(math.log1p(100.0), rel=1e-5)
    assert row0["daily_expense_count"] == 2
    assert row0["daily_expense_sum"] == pytest.approx(120.0)
    assert row0["is_payday_window"] == 1  # day=4 <= 5


def test_compute_features_context_daily_aggregation():
    context_df = pd.DataFrame(
        [
            {
                "id": "ctx-1",
                "date_ist": "2024-06-10 09:00:00",
                "title_clean": "breakfast",
                "account": "Cash",
                "payment_channel_type": "Physical_Cash",
                "amount_clean": 50.0,
            }
        ]
    )
    new_df = pd.DataFrame(
        [
            {
                "date": "2024-06-10 19:30:00",
                "title": "珍珠奶茶",
                "amount": 65.0,
                "account": "LINE Pay",
            }
        ]
    )

    out = compute_features(new_df, context_df=context_df)
    assert out.iloc[0]["payment_channel_type"] == "Digital_Bank_UPI"
    assert out.iloc[0]["daily_expense_count"] == 2
    assert out.iloc[0]["daily_expense_sum"] == pytest.approx(115.0)


def test_compute_features_empty_dataframe():
    out = compute_features(pd.DataFrame(columns=["date", "title", "amount", "payment_channel_type"]))
    assert out.empty
    for col in FEATURE_COLUMNS:
        assert col in out.columns
