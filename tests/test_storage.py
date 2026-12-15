"""測試 core/storage.py SQLite CRUD 與範例資料匯入。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from core.storage import (
    clear_transactions,
    delete_transaction,
    ensure_sample_seeded,
    get_all_transactions,
    get_db_count,
    get_setting,
    get_transaction_by_id,
    get_twd_to_inr_rate,
    init_db,
    insert_transaction,
    insert_transactions_df,
    load_sample_csv,
    set_setting,
    update_transaction,
)
from integrations.classifier import classify


def test_storage_crud_lifecycle(tmp_path: Path):
    db_path = tmp_path / "test_ledger.db"
    init_db(db_path)
    assert get_db_count(db_path) == 0

    raw = pd.DataFrame(
        [
            {
                "date_ist": "2024-12-01 21:45:00",
                "title_clean": "pizza",
                "account": "Savings Bank",
                "payment_channel_type": "Digital_Bank_UPI",
                "amount_clean": 320.0,
            }
        ]
    )
    classified = classify(raw).iloc[0].to_dict()
    tx_id = insert_transaction(classified, db_path=db_path)
    assert get_db_count(db_path) == 1

    fetched = get_transaction_by_id(tx_id, db_path=db_path)
    assert fetched is not None
    assert fetched["title_clean"] == "pizza"
    assert fetched["user_corrected"] == 0

    # 更新分類並標記人工修正
    updated = update_transaction(
        tx_id,
        {
            "clean_category": "Daily_Meals_Groceries",
            "necessity_tier": "Need",
            "impulse_class": "Essential_Routine",
            "is_impulsive": 0,
            "impulse_score": 0,
            "user_corrected": 1,
        },
        db_path=db_path,
    )
    assert updated is True
    after_update = get_transaction_by_id(tx_id, db_path=db_path)
    assert after_update is not None
    assert after_update["user_corrected"] == 1
    assert after_update["clean_category"] == "Daily_Meals_Groceries"

    # 讀取全部
    all_df = get_all_transactions(db_path=db_path)
    assert len(all_df) == 1

    # 刪除單筆
    assert delete_transaction(tx_id, db_path=db_path) is True
    assert get_db_count(db_path) == 0


def test_storage_batch_insert_and_settings(tmp_path: Path):
    db_path = tmp_path / "batch.db"
    set_setting("currency_symbol", "NT$", db_path=db_path)
    assert get_setting("currency_symbol", db_path=db_path) == "NT$"

    df = classify(
        pd.DataFrame(
            [
                {
                    "date": "2024-10-01 08:30:00",
                    "title": "bus",
                    "amount": 20.0,
                    "payment_channel_type": "Physical_Cash",
                },
                {
                    "date": "2024-10-01 22:00:00",
                    "title": "snacks",
                    "amount": 80.0,
                    "payment_channel_type": "Digital_Bank_UPI",
                },
            ]
        )
    )
    inserted = insert_transactions_df(df, source="import", db_path=db_path)
    assert inserted == 2
    assert clear_transactions(db_path=db_path) == 2


def test_load_sample_csv(tmp_path: Path):
    db_path = tmp_path / "sample.db"
    csv_path = Path(__file__).resolve().parent.parent / "data" / "expenses_2024_expenses_only_ml.csv"
    inserted = load_sample_csv(csv_path=csv_path, db_path=db_path)
    assert inserted == 865
    # 重複匯入不會產生重複資料
    inserted_again = load_sample_csv(csv_path=csv_path, db_path=db_path)
    assert inserted_again == 0
    assert get_setting("currency_symbol", db_path=db_path) == "NT$"
    all_df = get_all_transactions(db_path=db_path)
    assert (all_df["currency"] == "INR").all()


def test_legacy_db_migration_adds_currency_column(tmp_path: Path):
    """舊版 ledger.db 沒有 currency 欄位時，init_db() 應自動補上並依 source 回填 INR/TWD。"""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE transactions (
            id TEXT PRIMARY KEY,
            date_ist TEXT NOT NULL,
            title_clean TEXT NOT NULL,
            account TEXT NOT NULL,
            payment_channel_type TEXT NOT NULL,
            amount_clean REAL NOT NULL,
            is_impulsive INTEGER NOT NULL,
            impulse_class TEXT NOT NULL,
            impulse_score INTEGER NOT NULL,
            impulse_triggers TEXT NOT NULL,
            clean_category TEXT NOT NULL,
            necessity_tier TEXT NOT NULL,
            spending_frequency_type TEXT NOT NULL,
            amount_tier TEXT NOT NULL,
            user_corrected INTEGER NOT NULL DEFAULT 0,
            source TEXT NOT NULL DEFAULT 'manual',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO transactions VALUES (
            'old-sample-1', '2024-01-01 10:00:00', 'bus', 'Cash', 'Physical_Cash', 20.0,
            0, 'Essential_Routine', 0, 'Essential_Need', 'Commute_Transport', 'Need',
            'Recurring_Commute_Habit', 'Micro_<=30', 0, 'sample_csv', '2024-01-01 10:00:00'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO transactions VALUES (
            'old-manual-1', '2024-12-01 18:00:00', '珍奶', 'Cash', 'Physical_Cash', 65.0,
            1, 'Impulsive', 65, 'Hedonic_Craving_Or_Splurge', 'Treats_Snacks_Drinks', 'Want',
            'Episodic_Adhoc', 'Medium_101_500', 0, 'manual', '2024-12-01 18:00:00'
        )
        """
    )
    conn.commit()
    conn.close()

    init_db(db_path)
    df = get_all_transactions(db_path=db_path)
    by_id = df.set_index("id")
    assert by_id.loc["old-sample-1", "currency"] == "INR"
    assert by_id.loc["old-manual-1", "currency"] == "TWD"
    assert get_twd_to_inr_rate(db_path) == 2.6


def test_ensure_sample_seeded_creates_dir_and_loads_once(tmp_path: Path):
    """資料庫與 data/ 目錄不存在時，ensure_sample_seeded 應自動建目錄、建表並載入範例資料。"""
    db_path = tmp_path / "nested_data" / "ledger.db"
    csv_path = Path(__file__).resolve().parent.parent / "data" / "expenses_2024_expenses_only_ml.csv"

    assert not db_path.exists()
    did_seed = ensure_sample_seeded(db_path=db_path, csv_path=csv_path)
    assert did_seed is True
    assert db_path.exists()
    assert get_db_count(db_path) == 865
    assert get_setting("currency_symbol", db_path=db_path) == "NT$"

    # 若使用者主動清空資料，不可再次自動塞回範例資料
    clear_transactions(db_path=db_path)
    assert get_db_count(db_path) == 0
    did_seed_again = ensure_sample_seeded(db_path=db_path, csv_path=csv_path)
    assert did_seed_again is False
    assert get_db_count(db_path) == 0
