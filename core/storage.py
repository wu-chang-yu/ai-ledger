"""SQLite 資料持久化模組（`data/ledger.db`）與 CRUD 操作。"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from core.currency import DEFAULT_TWD_TO_INR_RATE, normalize_currency_code
from core.features import FEATURE_COLUMNS, compute_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ledger.db"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "expenses_2024_expenses_only_ml.csv"

CLASSIFICATION_COLUMNS: list[str] = [
    "is_impulsive",
    "impulse_class",
    "impulse_score",
    "impulse_triggers",
    "clean_category",
    "necessity_tier",
    "spending_frequency_type",
    "amount_tier",
]

RAW_COLUMNS: list[str] = [
    "id",
    "date_ist",
    "title_clean",
    "account",
    "payment_channel_type",
    "amount_clean",
    "currency",
]

ALL_TRANSACTION_COLUMNS: list[str] = (
    RAW_COLUMNS
    + FEATURE_COLUMNS
    + CLASSIFICATION_COLUMNS
    + ["user_corrected", "source", "created_at"]
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS transactions (
    id TEXT PRIMARY KEY,
    date_ist TEXT NOT NULL,
    title_clean TEXT NOT NULL,
    account TEXT NOT NULL,
    payment_channel_type TEXT NOT NULL,
    amount_clean REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'TWD',
    log_amount REAL,
    year INTEGER,
    month INTEGER,
    day INTEGER,
    day_of_week INTEGER,
    hour_ist INTEGER,
    time_of_day TEXT,
    hour_sin REAL,
    hour_cos REAL,
    dow_sin REAL,
    dow_cos REAL,
    is_weekend INTEGER,
    days_since_last_salary REAL,
    is_payday_window INTEGER,
    daily_expense_count INTEGER,
    daily_expense_sum REAL,
    amount_vs_cat_median REAL,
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
);

CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date_ist);
CREATE INDEX IF NOT EXISTS idx_transactions_impulse ON transactions(impulse_class);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@contextmanager
def _get_conn(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """初始化資料庫資料表與索引，並自動執行舊版資料庫欄位遷移。"""
    with _get_conn(db_path) as conn:
        conn.executescript(_SCHEMA_SQL)
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(transactions)").fetchall()
        }
        if "currency" not in cols:
            conn.execute(
                "ALTER TABLE transactions ADD COLUMN currency TEXT NOT NULL DEFAULT 'TWD'"
            )
            conn.execute(
                "UPDATE transactions SET currency = 'INR' WHERE source = 'sample_csv'"
            )


def get_twd_to_inr_rate(db_path: str | Path = DEFAULT_DB_PATH) -> float:
    """取得目前設定的 TWD -> INR 匯率（預設 2.6）。"""
    raw = get_setting("twd_to_inr_rate", default=str(DEFAULT_TWD_TO_INR_RATE), db_path=db_path)
    try:
        val = float(raw) if raw is not None else DEFAULT_TWD_TO_INR_RATE
        return val if val > 0 else DEFAULT_TWD_TO_INR_RATE
    except (TypeError, ValueError):
        return DEFAULT_TWD_TO_INR_RATE


def get_setting(
    key: str,
    default: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str | None:
    """讀取應用設定值。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?",
            (key,),
        ).fetchone()
    return row["value"] if row is not None else default


def set_setting(
    key: str,
    value: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """寫入或更新應用設定值。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )


def get_db_count(db_path: str | Path = DEFAULT_DB_PATH) -> int:
    """回傳目前資料庫中的記帳總筆數。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM transactions").fetchone()
    return int(row["cnt"]) if row is not None else 0


def insert_transaction(
    record: dict[str, Any],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """新增單筆記帳資料並回傳其 `id`。"""
    init_db(db_path)
    tx_id = str(record.get("id") or uuid.uuid4())
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    row = dict(record)
    row["id"] = tx_id
    if pd.isna(row.get("account")) or not str(row.get("account", "")).strip():
        row["account"] = "Cash"
    if pd.isna(row.get("payment_channel_type")) or not str(row.get("payment_channel_type", "")).strip():
        row["payment_channel_type"] = "Digital_Bank_UPI"
    row["user_corrected"] = (
        0 if pd.isna(row.get("user_corrected")) else int(row["user_corrected"])
    )
    if pd.isna(row.get("source")) or not str(row.get("source", "")).strip():
        row["source"] = "manual"
    row["currency"] = normalize_currency_code(
        None if pd.isna(row.get("currency")) else row.get("currency"),
        default="INR" if row.get("source") == "sample_csv" else "TWD",
    )
    if pd.isna(row.get("created_at")) or not str(row.get("created_at", "")).strip():
        row["created_at"] = now_iso

    # 補齊任何缺少的特徵欄位
    if any(col not in row or pd.isna(row.get(col)) for col in FEATURE_COLUMNS):
        featured = compute_features(pd.DataFrame([row])).iloc[0].to_dict()
        for col in FEATURE_COLUMNS:
            if col not in row or pd.isna(row.get(col)):
                row[col] = featured[col]

    placeholders = ", ".join(["?"] * len(ALL_TRANSACTION_COLUMNS))
    col_names = ", ".join(ALL_TRANSACTION_COLUMNS)
    values = [None if pd.isna(row.get(col)) else row.get(col) for col in ALL_TRANSACTION_COLUMNS]

    with _get_conn(db_path) as conn:
        conn.execute(
            f"INSERT OR REPLACE INTO transactions ({col_names}) VALUES ({placeholders})",
            values,
        )
    return tx_id


def insert_transactions_df(
    df: pd.DataFrame,
    source: str = "import",
    db_path: str | Path = DEFAULT_DB_PATH,
    skip_existing: bool = True,
) -> int:
    """批次寫入 DataFrame 至資料庫，回傳成功寫入筆數。"""
    init_db(db_path)
    if df.empty:
        return 0

    work = df.copy()
    if "id" not in work.columns:
        work["id"] = [str(uuid.uuid4()) for _ in range(len(work))]
    else:
        work["id"] = work["id"].fillna("").astype(str)
        empty_mask = work["id"].str.strip() == ""
        if empty_mask.any():
            work.loc[empty_mask, "id"] = [str(uuid.uuid4()) for _ in range(int(empty_mask.sum()))]

    if "user_corrected" not in work.columns:
        work["user_corrected"] = 0
    if "source" not in work.columns:
        work["source"] = source
    default_cur = "INR" if source == "sample_csv" else "TWD"
    if "currency" not in work.columns:
        work["currency"] = default_cur
    else:
        work["currency"] = work["currency"].map(
            lambda c: normalize_currency_code(c, default=default_cur)
        )
    if "created_at" not in work.columns:
        work["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if any(col not in work.columns for col in FEATURE_COLUMNS):
        work = compute_features(work)

    for col in ALL_TRANSACTION_COLUMNS:
        if col not in work.columns:
            work[col] = None

    records = work[ALL_TRANSACTION_COLUMNS].where(pd.notna(work[ALL_TRANSACTION_COLUMNS]), None)
    rows_to_insert = [tuple(r) for r in records.itertuples(index=False, name=None)]

    placeholders = ", ".join(["?"] * len(ALL_TRANSACTION_COLUMNS))
    col_names = ", ".join(ALL_TRANSACTION_COLUMNS)
    verb = "INSERT OR IGNORE" if skip_existing else "INSERT OR REPLACE"

    with _get_conn(db_path) as conn:
        before = conn.total_changes
        conn.executemany(
            f"{verb} INTO transactions ({col_names}) VALUES ({placeholders})",
            rows_to_insert,
        )
        inserted = conn.total_changes - before
    return int(inserted)


def get_all_transactions(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """讀取全部記帳紀錄（依時間新到舊排序）。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM transactions ORDER BY date_ist DESC, created_at DESC",
            conn,
        )
    return df


def get_transaction_by_id(
    tx_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """依 ID 取得單筆記帳紀錄。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM transactions WHERE id = ?",
            (tx_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_transaction(
    tx_id: str,
    updates: dict[str, Any],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """更新單筆記帳欄位（例如使用者手動修正分類並標記 `user_corrected=1`）。"""
    init_db(db_path)
    allowed = set(ALL_TRANSACTION_COLUMNS) - {"id", "created_at"}
    clean_updates = {k: v for k, v in updates.items() if k in allowed}
    if not clean_updates:
        return False

    set_clause = ", ".join(f"{col} = ?" for col in clean_updates)
    params = list(clean_updates.values()) + [tx_id]

    with _get_conn(db_path) as conn:
        cur = conn.execute(
            f"UPDATE transactions SET {set_clause} WHERE id = ?",
            params,
        )
        return cur.rowcount > 0


def delete_transaction(
    tx_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """刪除單筆記帳紀錄。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM transactions WHERE id = ?", (tx_id,))
        return cur.rowcount > 0


def clear_transactions(db_path: str | Path = DEFAULT_DB_PATH) -> int:
    """清空所有記帳紀錄並回傳刪除筆數。"""
    init_db(db_path)
    with _get_conn(db_path) as conn:
        cur = conn.execute("DELETE FROM transactions")
        return int(cur.rowcount)


def load_sample_csv(
    csv_path: str | Path = SAMPLE_CSV_PATH,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """將 2024 測試範例 CSV 匯入資料庫（保留原本的標註與特徵，幣別標記為 INR）。"""
    path = Path(csv_path)
    df = pd.read_csv(path)
    df["currency"] = "INR"
    inserted = insert_transactions_df(
        df,
        source="sample_csv",
        db_path=db_path,
        skip_existing=True,
    )
    set_setting("currency_symbol", "NT$", db_path=db_path)
    set_setting("auto_seeded", "1", db_path=db_path)
    return inserted


def ensure_sample_seeded(
    db_path: str | Path = DEFAULT_DB_PATH,
    csv_path: str | Path = SAMPLE_CSV_PATH,
) -> bool:
    """啟動時若資料庫不存在或尚未初始化過且為空，自動建表並載入範例資料。

    回傳 True 代表本次執行了自動匯入；若使用者主動點過「清空資料」，因 `auto_seeded` 已為 `1`，
    不會重複塞回範例資料。
    """
    init_db(db_path)
    if get_db_count(db_path) == 0 and get_setting("auto_seeded", db_path=db_path) != "1":
        if Path(csv_path).exists():
            load_sample_csv(csv_path=csv_path, db_path=db_path)
            return True
        set_setting("auto_seeded", "1", db_path=db_path)
    return False
