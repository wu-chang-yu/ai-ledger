"""測試 core/currency.py 跨幣別換算與 DataFrame 統一顯示換算。"""

from __future__ import annotations

import pandas as pd
import pytest

from core.currency import convert_amount, convert_df_amounts, normalize_currency_code


def test_convert_amount_twd_inr_roundtrip():
    assert normalize_currency_code("NT$") == "TWD"
    assert normalize_currency_code("₹") == "INR"
    assert convert_amount(100.0, "TWD", "INR", twd_to_inr=2.6) == pytest.approx(260.0)
    assert convert_amount(260.0, "INR", "TWD", twd_to_inr=2.6) == pytest.approx(100.0)
    assert convert_amount(50.0, "TWD", "TWD", twd_to_inr=2.6) == pytest.approx(50.0)


def test_convert_df_amounts_mixed_currencies():
    df = pd.DataFrame(
        [
            {"title_clean": "bus", "amount_clean": 26.0, "currency": "INR"},
            {"title_clean": "珍珠奶茶", "amount_clean": 65.0, "currency": "TWD"},
        ]
    )
    out_twd = convert_df_amounts(df, target_currency="TWD", twd_to_inr=2.6)
    assert out_twd["amount_clean"].iloc[0] == pytest.approx(10.0)
    assert out_twd["amount_clean"].iloc[1] == pytest.approx(65.0)
    assert out_twd["original_currency"].tolist() == ["INR", "TWD"]

    out_inr = convert_df_amounts(df, target_currency="INR", twd_to_inr=2.6)
    assert out_inr["amount_clean"].iloc[0] == pytest.approx(26.0)
    assert out_inr["amount_clean"].iloc[1] == pytest.approx(169.0)
