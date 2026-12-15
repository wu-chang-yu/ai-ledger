"""測試 integrations/classifier.py 的輸出格式、同日脈絡觸發、幣別換算、mtime 快取與時間切分評估。"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import pandas as pd
import pytest

import integrations.classifier as classifier_mod
from core.storage import get_all_transactions, insert_transaction, load_sample_csv
from integrations.classifier import (
    REQUIRED_OUTPUT_COLUMNS,
    VALID_AMOUNT_TIERS,
    VALID_CATEGORIES,
    VALID_FREQUENCY_TYPES,
    VALID_IMPULSE_CLASSES,
    VALID_NECESSITY_TIERS,
    classify,
    evaluate_baseline,
    evaluate_time_split,
)


class _DummyExternalModel:
    """供測試 mtime 快取用的極簡外部模型。"""

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        return pd.DataFrame(
            {
                "impulse_class": ["Essential_Routine"] * n,
                "is_impulsive": [0] * n,
                "impulse_score": [0] * n,
                "impulse_triggers": ["Essential_Need"] * n,
                "clean_category": ["Commute_Transport"] * n,
                "necessity_tier": ["Need"] * n,
                "spending_frequency_type": ["Recurring_Commute_Habit"] * n,
                "amount_tier": ["Micro_<=30"] * n,
            }
        )


def test_classify_output_columns_and_valid_sets():
    sample = pd.DataFrame(
        [
            {
                "date": "2024-11-16 22:30:00",  # 週六夜間
                "title": "ice cream",
                "amount": 180.0,
                "payment_channel_type": "Digital_Bank_UPI",
            },
            {
                "date": "2024-11-18 08:15:00",  # 週一上午
                "title": "bus",
                "amount": 20.0,
                "payment_channel_type": "Physical_Cash",
            },
            {
                "date": "2024-11-18 19:00:00",
                "title": "珍珠奶茶",
                "amount": 75.0,
                "payment_channel_type": "Digital_Bank_UPI",
            },
            {
                "date": "2024-11-19 12:10:00",
                "title": "房租",
                "amount": 8500.0,
                "payment_channel_type": "Digital_Bank_UPI",
            },
        ]
    )

    result = classify(sample)
    assert len(result) == len(sample)

    for col in REQUIRED_OUTPUT_COLUMNS:
        assert col in result.columns, f"缺少輸出欄位 {col}"

    assert set(result["impulse_class"]).issubset(VALID_IMPULSE_CLASSES)
    assert set(result["is_impulsive"]).issubset({0, 1})
    assert (result["impulse_score"] >= 0).all() and (result["impulse_score"] <= 100).all()
    assert result["impulse_triggers"].astype(str).str.len().gt(0).all()
    assert set(result["clean_category"]).issubset(VALID_CATEGORIES)
    assert set(result["necessity_tier"]).issubset(VALID_NECESSITY_TIERS)
    assert set(result["spending_frequency_type"]).issubset(VALID_FREQUENCY_TYPES)
    assert set(result["amount_tier"]).issubset(VALID_AMOUNT_TIERS)

    assert result.iloc[0]["impulse_class"] == "Impulsive"
    assert result.iloc[1]["impulse_class"] == "Essential_Routine"
    assert result.iloc[1]["clean_category"] == "Commute_Transport"
    assert result.iloc[3]["clean_category"] == "Housing_Utilities"
    assert result.iloc[3]["amount_tier"] == "Mega_>2000"


def test_same_day_want_burst_with_existing_db_record(tmp_path: Path):
    """2024-08-10 資料庫已有 juice（想要），再新增珍珠奶茶並與同日既有紀錄一起送進 classify() 時必須觸發 Same_Day_Want_Burst。"""
    db_path = tmp_path / "burst_test.db"
    csv_path = Path(__file__).resolve().parent.parent / "data" / "expenses_2024_expenses_only_ml.csv"
    load_sample_csv(csv_path=csv_path, db_path=db_path)

    existing_df = get_all_transactions(db_path=db_path)
    same_day = existing_df[
        pd.to_datetime(existing_df["date_ist"]).dt.strftime("%Y-%m-%d") == "2024-08-10"
    ].copy()
    assert not same_day.empty, "2024-08-10 在範例資料中應有既有消費（如 juice）"
    assert "Want" in same_day["necessity_tier"].values

    new_id = "new-boba-20240810"
    new_row = pd.DataFrame(
        [
            {
                "id": new_id,
                "date_ist": "2024-08-10 15:30:00",
                "title_clean": "珍珠奶茶",
                "account": "現金錢包",
                "payment_channel_type": "Physical_Cash",
                "amount_clean": 65.0,
                "currency": "TWD",
                "twd_to_inr_rate": 2.6,
            }
        ]
    )
    combined = pd.concat([same_day, new_row], ignore_index=True)
    classified = classify(combined)

    target = classified[classified["id"] == new_id].iloc[0]
    assert "Same_Day_Want_Burst" in str(target["impulse_triggers"])
    assert "Above_Baseline_Amount" in str(target["impulse_triggers"])  # 65*2.6=169 > 55*1.5
    assert target["amount_tier"] == "Medium_101_500"
    assert target["amount_clean"] == pytest.approx(65.0)
    assert target["currency"] == "TWD"

    # 只把新那筆存回資料庫，既有紀錄筆數維持不變
    before_cnt = len(existing_df)
    insert_transaction(target.to_dict(), db_path=db_path)
    after_df = get_all_transactions(db_path=db_path)
    assert len(after_df) == before_cnt + 1


def test_twd_to_inr_conversion_for_classification():
    twd_df = pd.DataFrame(
        [
            {
                "date": "2024-11-18 14:00:00",
                "title": "珍珠奶茶",
                "amount": 65.0,
                "currency": "TWD",
                "twd_to_inr_rate": 2.6,
                "payment_channel_type": "Digital_Bank_UPI",
            }
        ]
    )
    res = classify(twd_df).iloc[0]
    # 65 TWD * 2.6 = 169 INR -> Medium_101_500，但回傳保留原金額 65.0 與 TWD
    assert res["amount_tier"] == "Medium_101_500"
    assert res["amount_clean"] == pytest.approx(65.0)
    assert res["currency"] == "TWD"


def test_external_model_mtime_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_file = tmp_path / "model.pkl"
    with model_file.open("wb") as f:
        pickle.dump(_DummyExternalModel(), f)

    monkeypatch.setattr(classifier_mod, "MODEL_PATH", model_file)
    classifier_mod._MODEL_CACHE.update({"path": None, "mtime": None, "model": None})

    load_calls = {"count": 0}
    real_pickle_load = pickle.load

    def counting_load(fh):
        load_calls["count"] += 1
        return real_pickle_load(fh)

    monkeypatch.setattr(classifier_mod.pickle, "load", counting_load)

    sample = pd.DataFrame(
        [{"date": "2024-11-01 09:00:00", "title": "bus", "amount": 20.0, "payment_channel_type": "Physical_Cash"}]
    )
    classify(sample)
    classify(sample)
    assert load_calls["count"] == 1, "同一 mtime 應命中快取，不可重複 pickle.load"

    # 更新 mtime 後應重新載入一次
    new_mtime = model_file.stat().st_mtime + 5.0
    os.utime(model_file, (new_mtime, new_mtime))
    classify(sample)
    assert load_calls["count"] == 2


def test_evaluate_baseline_and_time_split_on_sample_csv():
    csv_path = Path(__file__).resolve().parent.parent / "data" / "expenses_2024_expenses_only_ml.csv"
    res = evaluate_baseline(csv_path)
    assert res["total_rows"] == 865
    assert res["accuracies"]["impulse_class"] >= 0.75
    assert res["accuracies"]["amount_tier"] >= 0.99

    split_res = evaluate_time_split(csv_path)
    assert split_res["train_rows"] == 692
    assert split_res["test_rows"] == 173
    assert 0.5 <= split_res["ml_time_split"]["impulse_class"] <= 1.0
    assert 0.5 <= split_res["ml_time_split"]["clean_category"] <= 1.0


def test_trained_model_is_used_and_explains():
    """網站預設使用自己訓練的模型（integrations/model.pkl），且輸出合法、帶判斷依據。"""
    from integrations.classifier import MODEL_PATH, _load_external_model
    from core.features import compute_features

    model = _load_external_model(MODEL_PATH)
    assert model is not None, "model.pkl 應該存在"
    raw = pd.DataFrame(
        {
            "date_ist": ["2026-12-12 23:10:00", "2026-12-12 08:00:00"],
            "title_clean": ["炸雞", "公車"],
            "account": ["行動支付", "現金"],
            "payment_channel_type": ["Digital_Bank_UPI", "Physical_Cash"],
            "amount_clean": [400.0, 20.0],
        }
    )
    out = model.predict(compute_features(raw), return_reasons=True)
    assert out.iloc[0]["necessity_tier"] == "Want"
    assert out.iloc[1]["impulse_class"] == "Essential_Routine"
    assert 0 <= int(out.iloc[0]["impulse_score"]) <= 100
    assert out.iloc[0]["impulse_reason"]
