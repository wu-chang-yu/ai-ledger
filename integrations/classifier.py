"""記帳機器人／分類模型組嵌入介面與 Baseline 實作。

使用方式（給分類模型組）：
方法一（最簡單，不需改程式碼）：
    將訓練好的模型儲存為 `integrations/model.pkl`。
    程式啟動時會自動偵測 `MODEL_PATH`：
    - 若 `integrations/model.pkl` 存在，將載入並呼叫該模型進行推論。
    - 支援的模型物件格式：
      1. 具備 `.predict(df)` 方法，且回傳含所有 8 個目標欄位的 `pd.DataFrame`（或 `dict`）。
      2. 字典 `{欄位名稱: sklearn Estimator / Pipeline}`，對每個欄位分別呼叫 `.predict(X)`。
    若模型載入失敗或格式不符，會自動紀錄警告並退回 baseline。

方法二（直接替換實作）：
    直接修改本檔案的 `classify(df: pd.DataFrame) -> pd.DataFrame`，在函式內呼叫你們的推論管線。

重要規定：
1. **絕對不要修改** `classify(df: pd.DataFrame) -> pd.DataFrame` 的函式名稱與參數／回傳簽名。
2. 輸入 `df` 至少包含 `date`（或 `date_ist`）、`title`（或 `title_clean`）、
   `amount`（或 `amount_clean`）、`payment_channel_type`（若無則由 `account` 推斷）。
3. 回傳 `df` 必須包含以下 8 個分類欄位，且值必須落在合法集合內：
   - `impulse_class`: {"Essential_Routine", "Discretionary_Planned", "Impulsive"}
   - `is_impulsive`: {0, 1}
   - `impulse_score`: 0 ~ 100 的整數
   - `impulse_triggers`: 以 `|` 分隔的觸發原因標籤字串
   - `clean_category`: 9 類英文代碼之一（見 `core/labels_zh.py`）
   - `necessity_tier`: {"Need", "Want"}
   - `spending_frequency_type`: {"Recurring_Commute_Habit", "Episodic_Adhoc", "Periodic_Fixed_Bill"}
   - `amount_tier`: {"Micro_<=30", "Small_31_100", "Medium_101_500", "Large_501_2000", "Mega_>2000"}
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import pandas as pd

from core.currency import DEFAULT_TWD_TO_INR_RATE, convert_amount, normalize_currency_code
from core.features import (
    DEFAULT_CATEGORY_MEDIANS,
    compute_amount_vs_cat_median,
    compute_features,
    normalize_raw_columns,
)

logger = logging.getLogger(__name__)

# 分類模型組可將訓練完成的模型放到此路徑
MODEL_PATH: Path = Path(__file__).resolve().parent / "model.pkl"

# 依檔案路徑與 mtime 快取已載入的外部模型，避免每次 classify() 都重複 pickle.load
_MODEL_CACHE: dict[str, Any] = {
    "path": None,
    "mtime": None,
    "model": None,
}

REQUIRED_OUTPUT_COLUMNS: list[str] = [
    "impulse_class",
    "is_impulsive",
    "impulse_score",
    "impulse_triggers",
    "clean_category",
    "necessity_tier",
    "spending_frequency_type",
    "amount_tier",
]

VALID_IMPULSE_CLASSES = {
    "Essential_Routine",
    "Discretionary_Planned",
    "Impulsive",
}
VALID_CATEGORIES = set(DEFAULT_CATEGORY_MEDIANS.keys())
VALID_NECESSITY_TIERS = {"Need", "Want"}
VALID_FREQUENCY_TYPES = {
    "Recurring_Commute_Habit",
    "Episodic_Adhoc",
    "Periodic_Fixed_Bill",
}
VALID_AMOUNT_TIERS = {
    "Micro_<=30",
    "Small_31_100",
    "Medium_101_500",
    "Large_501_2000",
    "Mega_>2000",
}

# 規則式關鍵字對照（同時涵蓋 2024 英文資料集與繁體中文日常消費詞彙）
_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    (
        "Commute_Transport",
        (
            "bus",
            "auto",
            "atr",
            "atrr",
            "rta",
            "btr",
            "petrol",
            "diesel",
            "fuel",
            "cab",
            "metro",
            "rapido",
            "uber",
            "ola",
            "parking",
            "toll",
            "train",
            "ticket bus",
            "公車",
            "捷運",
            "計程車",
            "高鐵",
            "台鐵",
            "火車",
            "客運",
            "機車",
            "加油",
            "停車",
            "通行費",
            "悠遊卡",
            "一卡通",
            "通勤",
            "交通",
            "車資",
        ),
    ),
    (
        "Housing_Utilities",
        (
            "recharge",
            "rent",
            "mobile",
            "electricity",
            "dishtv",
            "internet",
            "wifi",
            "broadband",
            "maintenance",
            "decline charge",
            "insufficient bal",
            "gas bill",
            "water bill",
            "房租",
            "租金",
            "水費",
            "電費",
            "水電",
            "瓦斯",
            "網路",
            "寬頻",
            "手機費",
            "電話費",
            "電信",
            "管理費",
            "房貸",
        ),
    ),
    (
        "Education_Career",
        (
            "stationary",
            "stationery",
            "printout",
            "print",
            "exam",
            "book",
            "pen",
            "xerox",
            "seminar",
            "scholarship",
            "tuition",
            "course",
            "notebook",
            "文具",
            "列印",
            "影印",
            "書籍",
            "買書",
            "課本",
            "講義",
            "學費",
            "報名費",
            "考試",
            "課程",
            "補習",
            "證照",
        ),
    ),
    (
        "Health_PersonalCare",
        (
            "shampoo",
            "haircut",
            "gym",
            "medic",
            "medicine",
            "doc",
            "doctor",
            "bandage",
            "shave",
            "clinic",
            "hospital",
            "pharmacy",
            "dentist",
            "soap",
            "toothpaste",
            "剪髮",
            "理髮",
            "健身",
            "醫療",
            "看診",
            "掛號",
            "診所",
            "醫院",
            "藥局",
            "買藥",
            "牙醫",
            "洗髮",
            "沐浴",
            "刮鬍",
            "保健",
        ),
    ),
    (
        "Entertainment_Social",
        (
            "netflix",
            "ticket",
            "sticker",
            "gift",
            "party",
            "gala",
            "birthday",
            "entry fee",
            "play store",
            "fancode",
            "fest",
            "museum",
            "shaka pola",
            "movie",
            "cinema",
            "spotify",
            "concert",
            "game",
            "steam",
            "電影",
            "遊戲",
            "課金",
            "禮物",
            "送禮",
            "聚餐",
            "派對",
            "生日",
            "門票",
            "展覽",
            "訂閱",
            "ktv",
            "唱歌",
            "演唱會",
            "娛樂",
        ),
    ),
    (
        "Shopping_Apparel",
        (
            "shirt",
            "clothes",
            "clothing",
            "pant",
            "shoes",
            "glasses",
            "sq bands",
            "suit",
            "computer stuff",
            "amazon",
            "flipkart",
            "saman",
            "screen",
            "maa stuff",
            "bag",
            "watch",
            "jacket",
            "衣服",
            "上衣",
            "褲子",
            "鞋子",
            "球鞋",
            "眼鏡",
            "包包",
            "手錶",
            "網購",
            "蝦皮",
            "momo",
            "pchome",
            "購物",
            "服飾",
            "配件",
            "電腦",
            "耳機",
            "滑鼠",
            "鍵盤",
            "手機殼",
        ),
    ),
    (
        "Daily_Meals_Groceries",
        (
            "breakfast",
            "lunch",
            "dinner",
            "water",
            "grocery",
            "groceries",
            "curd",
            "milk",
            "maida",
            "bread",
            "oil",
            "rice",
            "egg",
            "vegetable",
            "fruit",
            "早餐",
            "午餐",
            "晚餐",
            "正餐",
            "便當",
            "自助餐",
            "麵食",
            "買菜",
            "生鮮",
            "超市",
            "全聯",
            "家樂福",
            "牛奶",
            "鮮奶",
            "吐司",
            "麵包",
            "礦泉水",
            "白飯",
        ),
    ),
    (
        "Treats_Snacks_Drinks",
        (
            "snacks",
            "snack",
            "juice",
            "shawarma",
            "ice cream",
            "biryani",
            "jalebi",
            "pizza",
            "burger",
            "bonda",
            "drink",
            "egg roll",
            "frooti",
            "goli soda",
            "fried rice",
            "cake",
            "noodles",
            "coffee",
            "tea",
            "chai",
            "chocolate",
            "chips",
            "samosa",
            "momos",
            "dessert",
            "soda",
            "cola",
            "零食",
            "點心",
            "飲料",
            "手搖",
            "珍奶",
            "珍珠奶茶",
            "咖啡",
            "星巴克",
            "奶茶",
            "紅茶",
            "綠茶",
            "宵夜",
            "炸雞",
            "鹹酥雞",
            "雞排",
            "蛋糕",
            "甜點",
            "冰淇淋",
            "披薩",
            "漢堡",
            "餅乾",
            "巧克力",
            "果汁",
            "炒飯",
        ),
    ),
]

_HEDONIC_KEYWORDS = (
    "shawarma",
    "ice cream",
    "biryani",
    "shirt",
    "jalebi",
    "clothes",
    "pizza",
    "burger",
    "egg roll",
    "cake",
    "noodles",
    "frooti",
    "goli soda",
    "fried rice",
    "suit",
    "pant",
    "shoes",
    "amazon",
    "flipkart",
    "saman",
    "chocolate",
    "手搖",
    "珍奶",
    "珍珠奶茶",
    "炸雞",
    "鹹酥雞",
    "雞排",
    "宵夜",
    "冰淇淋",
    "蛋糕",
    "甜點",
    "披薩",
    "漢堡",
    "網購",
    "蝦皮",
    "衣服",
    "球鞋",
    "服飾",
    "課金",
    "零食",
)

_PLANNED_LEISURE_KEYWORDS = (
    "netflix",
    "gift",
    "birthday",
    "entry fee",
    "museum",
    "victoria",
    "spotify",
    "禮物",
    "生日",
    "門票",
    "展覽",
    "訂閱",
    "博物館",
)

_PERIODIC_BILL_KEYWORDS = (
    "recharge",
    "rent",
    "mobile",
    "electricity",
    "dishtv",
    "internet",
    "wifi",
    "broadband",
    "maintenance",
    "bus pass",
    "netflix",
    "gym",
    "spotify",
    "房租",
    "租金",
    "水費",
    "電費",
    "水電",
    "瓦斯",
    "網路",
    "手機費",
    "電話費",
    "電信",
    "管理費",
    "訂閱",
    "月票",
    "定期",
)

_ROUTINE_SNACK_KEYWORDS = (
    "snacks",
    "juice",
    "coffee",
    "tea",
    "chai",
    "drink",
    "咖啡",
    "紅茶",
    "綠茶",
    "飲料",
)


def _predict_category(title: str) -> str:
    text = title.strip().lower()
    if not text or text in {"missing", "something", "smthng", "fac", "bb", "can", "wow", "無", "未知"}:
        return "Uncategorized_Other"
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in text for kw in keywords):
            return category
    return "Uncategorized_Other"


def _predict_necessity(title: str, category: str) -> str:
    text = title.strip().lower()
    if category == "Commute_Transport":
        if any(k in text for k in ("cab", "rapido", "uber", "ola", "計程車", "uber")):
            return "Want"
        return "Need"
    if category in {
        "Daily_Meals_Groceries",
        "Housing_Utilities",
        "Education_Career",
        "Health_PersonalCare",
    }:
        return "Need"
    if category == "Shopping_Apparel" and any(k in text for k in ("screen", "maa stuff", "維修", "螢幕")):
        return "Need"
    return "Want"


def _predict_frequency(title: str, category: str) -> str:
    text = title.strip().lower()
    if any(k in text for k in _PERIODIC_BILL_KEYWORDS):
        return "Periodic_Fixed_Bill"
    if category == "Housing_Utilities" and "decline charge" not in text:
        return "Periodic_Fixed_Bill"
    if category == "Commute_Transport":
        if any(k in text for k in ("cab", "rapido", "uber", "ola", "parking", "計程車", "停車")):
            return "Episodic_Adhoc"
        return "Recurring_Commute_Habit"
    if category == "Daily_Meals_Groceries":
        if any(k in text for k in ("grocery", "groceries", "oil", "maida", "買菜", "超市", "全聯", "家樂福")):
            return "Episodic_Adhoc"
        return "Recurring_Commute_Habit"
    if category == "Treats_Snacks_Drinks":
        if any(k in text for k in _ROUTINE_SNACK_KEYWORDS) and not any(
            h in text for h in ("shawarma", "ice cream", "pizza", "burger", "biryani", "cake")
        ):
            return "Recurring_Commute_Habit"
        return "Episodic_Adhoc"
    return "Episodic_Adhoc"


def _predict_amount_tier(amount: float) -> str:
    if amount <= 30.0:
        return "Micro_<=30"
    if amount <= 100.0:
        return "Small_31_100"
    if amount <= 500.0:
        return "Medium_101_500"
    if amount <= 2000.0:
        return "Large_501_2000"
    return "Mega_>2000"


def _resolve_twd_to_inr(df: pd.DataFrame) -> float:
    if "twd_to_inr_rate" in df.columns:
        vals = pd.to_numeric(df["twd_to_inr_rate"], errors="coerce").dropna()
        if not vals.empty and float(vals.iloc[0]) > 0:
            return float(vals.iloc[0])
    try:
        from core.storage import DEFAULT_DB_PATH, get_twd_to_inr_rate

        if DEFAULT_DB_PATH.exists():
            return get_twd_to_inr_rate(DEFAULT_DB_PATH)
    except Exception:
        pass
    return DEFAULT_TWD_TO_INR_RATE


def _prepare_inr_featured_df(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """將金額依幣別換算為 INR 後計算特徵，並回傳 (featured_inr_df, original_amounts, currencies)。"""
    norm = normalize_raw_columns(df)
    orig_amounts = norm["amount_clean"].astype(float).copy()
    if "currency" in norm.columns:
        currencies = norm["currency"].map(lambda c: normalize_currency_code(c, default="INR"))
    else:
        currencies = pd.Series(["INR"] * len(norm), index=norm.index)

    rate = _resolve_twd_to_inr(norm)
    inr_amounts = pd.Series(
        [
            convert_amount(amt, cur, "INR", twd_to_inr=rate)
            for amt, cur in zip(orig_amounts, currencies)
        ],
        index=norm.index,
        dtype=float,
    )
    work = norm.copy()
    work["amount_clean"] = inr_amounts
    work["currency"] = currencies
    featured = compute_features(work)
    return featured, orig_amounts, currencies


def _classify_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """規則式 baseline 分類器（會先將 TWD 等幣別依設定匯率換算為 INR 後再套門檻）。"""
    if df.empty:
        out = compute_features(df)
        for col in REQUIRED_OUTPUT_COLUMNS:
            if col not in out.columns:
                out[col] = pd.Series(dtype=int if col in {"is_impulsive", "impulse_score"} else object)
        return out

    out, orig_amounts, currencies = _prepare_inr_featured_df(df)
    titles = out["title_clean"].astype(str).tolist()
    inr_amounts = out["amount_clean"].astype(float).tolist()

    categories = [_predict_category(t) for t in titles]
    out["clean_category"] = categories
    out["amount_vs_cat_median"] = compute_amount_vs_cat_median(out)

    necessities = [_predict_necessity(t, c) for t, c in zip(titles, categories)]
    if "user_corrected" in out.columns and "necessity_tier" in df.columns:
        corrected_flags = (
            pd.to_numeric(out["user_corrected"], errors="coerce").fillna(0).astype(int).tolist()
        )
        raw_necessities = df["necessity_tier"].tolist()
        for pos, (flag, raw_val) in enumerate(zip(corrected_flags, raw_necessities)):
            if flag == 1 and str(raw_val).strip() in VALID_NECESSITY_TIERS:
                necessities[pos] = str(raw_val).strip()

    out["necessity_tier"] = necessities
    out["spending_frequency_type"] = [
        _predict_frequency(t, c) for t, c in zip(titles, categories)
    ]
    out["amount_tier"] = [_predict_amount_tier(a) for a in inr_amounts]

    # 計算同日「想要」消費筆數以判斷 Same_Day_Want_Burst
    date_keys = pd.to_datetime(out["date_ist"]).dt.strftime("%Y-%m-%d")
    want_series = pd.Series([1 if n == "Want" else 0 for n in necessities], index=out.index)
    same_day_want_counts = want_series.groupby(date_keys).transform("sum").tolist()

    impulse_classes: list[str] = []
    is_impulsive_list: list[int] = []
    impulse_scores: list[int] = []
    impulse_triggers_list: list[str] = []

    for idx in range(len(out)):
        need_or_want = necessities[idx]
        if need_or_want == "Need":
            impulse_classes.append("Essential_Routine")
            is_impulsive_list.append(0)
            impulse_scores.append(0)
            impulse_triggers_list.append("Essential_Need")
            continue

        title_lower = titles[idx].lower()
        amt_ratio = float(out["amount_vs_cat_median"].iloc[idx])
        channel = str(out["payment_channel_type"].iloc[idx])
        is_weekend = int(out["is_weekend"].iloc[idx])
        is_payday = int(out["is_payday_window"].iloc[idx])
        hour = int(out["hour_ist"].iloc[idx])
        day_want_cnt = int(same_day_want_counts[idx])

        triggers: list[str] = []
        score = 0

        if any(k in title_lower for k in _HEDONIC_KEYWORDS):
            triggers.append("Hedonic_Craving_Or_Splurge")
            score += 45
        elif any(k in title_lower for k in _PLANNED_LEISURE_KEYWORDS):
            triggers.append("Planned_Leisure_Or_Gift")
            score += 15
        else:
            triggers.append("Discretionary_Purchase")
            score += 25

        if amt_ratio > 1.5:
            triggers.append("Above_Baseline_Amount")
            score += 20

        if channel == "Digital_Bank_UPI":
            triggers.append("Digital_Frictionless_Pay")
            score += 10

        if is_weekend == 1:
            triggers.append("Weekend_Spend")
            score += 10

        if hour >= 21 or hour <= 4:
            triggers.append("Late_Night_IST")
            score += 15

        if is_payday == 1:
            triggers.append("Post_Payday_Window")
            score += 10

        if day_want_cnt >= 2:
            triggers.append("Same_Day_Want_Burst")
            score += 10

        score = max(0, min(100, int(score)))
        imp_flag = 1 if score >= 55 else 0
        imp_cls = "Impulsive" if imp_flag == 1 else "Discretionary_Planned"

        impulse_classes.append(imp_cls)
        is_impulsive_list.append(imp_flag)
        impulse_scores.append(score)
        impulse_triggers_list.append("|".join(triggers))

    out["impulse_class"] = impulse_classes
    out["is_impulsive"] = is_impulsive_list
    out["impulse_score"] = impulse_scores
    out["impulse_triggers"] = impulse_triggers_list
    # 還原原始幣別金額供資料庫儲存與前端顯示，分類特徵與級距已依 INR 基準判定
    out["amount_clean"] = orig_amounts.values
    out["currency"] = currencies.values
    return out


def _load_external_model(model_path: Path) -> Any | None:
    """嘗試載入外部模型檔案 (`model.pkl`)，並依檔案 mtime 快取避免重複讀取。"""
    if not model_path.exists():
        _MODEL_CACHE["path"] = None
        _MODEL_CACHE["mtime"] = None
        _MODEL_CACHE["model"] = None
        return None
    try:
        mtime = model_path.stat().st_mtime
        path_str = str(model_path.resolve())
        if (
            _MODEL_CACHE["path"] == path_str
            and _MODEL_CACHE["mtime"] == mtime
            and _MODEL_CACHE["model"] is not None
        ):
            return _MODEL_CACHE["model"]

        with model_path.open("rb") as f:
            loaded = pickle.load(f)
        _MODEL_CACHE["path"] = path_str
        _MODEL_CACHE["mtime"] = mtime
        _MODEL_CACHE["model"] = loaded
        return loaded
    except Exception as exc:  # pragma: no cover - fallback guard
        logger.warning("載入外部模型 %s 失敗，退回規則式 baseline：%s", model_path, exc)
        return None


def _run_external_model(model: Any, features_df: pd.DataFrame) -> pd.DataFrame | None:
    """執行外部模型推論並驗證輸出欄位。"""
    try:
        out = features_df.copy()
        if hasattr(model, "predict") and not isinstance(model, dict):
            preds = model.predict(out)
            if isinstance(preds, pd.DataFrame):
                for col in REQUIRED_OUTPUT_COLUMNS:
                    if col in preds.columns:
                        out[col] = preds[col].values
            elif isinstance(preds, dict):
                for col in REQUIRED_OUTPUT_COLUMNS:
                    if col in preds:
                        out[col] = preds[col]
            else:
                return None
        elif isinstance(model, dict):
            for col, est in model.items():
                if col in REQUIRED_OUTPUT_COLUMNS and hasattr(est, "predict"):
                    out[col] = est.predict(out)
        else:
            return None

        if all(col in out.columns for col in REQUIRED_OUTPUT_COLUMNS):
            return out
    except Exception as exc:  # pragma: no cover - fallback guard
        logger.warning("外部模型推論失敗，退回規則式 baseline：%s", exc)
    return None


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """輸入至少含 date, title, amount, payment_channel_type 的 DataFrame，
    回傳加上 impulse_class, is_impulsive, impulse_score, impulse_triggers,
    clean_category, necessity_tier, spending_frequency_type, amount_tier 的 DataFrame。
    """
    model = _load_external_model(MODEL_PATH)
    if model is not None and not df.empty:
        featured, orig_amounts, currencies = _prepare_inr_featured_df(df)
        predicted = _run_external_model(model, featured)
        if predicted is not None:
            predicted["amount_clean"] = orig_amounts.values
            predicted["currency"] = currencies.values
            return predicted

    return _classify_baseline(df)


def evaluate_baseline(csv_path: str | Path) -> dict[str, Any]:
    """使用 CSV 的標註計算規則式 baseline 的準確率（只輸入原始欄位，不偷看答案）。

    注意：此規則集係參考同一份 CSV 的品項關鍵字整理而來，屬於「訓練資料集上的擬合準確率」，
    不代表對未來未知資料的泛化能力。請搭配 `evaluate_time_split()` 的時間切分測試結果一併評估。
    """
    path = Path(csv_path)
    ground_truth = pd.read_csv(path)
    raw_input = ground_truth[
        ["date_ist", "title_clean", "account", "payment_channel_type", "amount_clean"]
    ].copy()
    preds = classify(raw_input)

    metrics: dict[str, float] = {}
    for col in [
        "impulse_class",
        "is_impulsive",
        "clean_category",
        "necessity_tier",
        "spending_frequency_type",
        "amount_tier",
    ]:
        metrics[col] = float((preds[col].astype(str) == ground_truth[col].astype(str)).mean())

    mae_score = float(
        (pd.to_numeric(preds["impulse_score"]) - pd.to_numeric(ground_truth["impulse_score"]))
        .abs()
        .mean()
    )
    return {
        "total_rows": int(len(ground_truth)),
        "accuracies": metrics,
        "impulse_score_mae": mae_score,
        "using_external_model": MODEL_PATH.exists(),
    }


def evaluate_time_split(
    csv_path: str | Path,
    train_ratio: float = 0.8,
) -> dict[str, Any]:
    """依消費時間排序切分（預設前 80% 訓練、後 20% 測試），評估真正未洩漏測試集的基準準確率。

    同時回傳：
    1. `ml_time_split`: 以 TF-IDF + LogisticRegression 僅用前 80% 訓練後在後 20% 測試的無洩漏監督式基準。
    2. `rule_on_test`: 現行規則式 baseline 在同一批後 20% 資料上的表現（僅供對照，因規則曾參考全資料集關鍵字）。
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    path = Path(csv_path)
    df = pd.read_csv(path)
    df["_dt"] = pd.to_datetime(df["date_ist"])
    df = df.sort_values("_dt").reset_index(drop=True)

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    # 1. 規則式 baseline 在後 20% 測試集之表現
    test_raw = test_df[
        ["date_ist", "title_clean", "account", "payment_channel_type", "amount_clean"]
    ].copy()
    rule_preds = classify(test_raw)
    rule_on_test: dict[str, float] = {}
    for col in [
        "impulse_class",
        "is_impulsive",
        "clean_category",
        "necessity_tier",
        "spending_frequency_type",
        "amount_tier",
    ]:
        rule_on_test[col] = float((rule_preds[col].astype(str) == test_df[col].astype(str)).mean())

    # 2. 無資料洩漏監督式 ML baseline（嚴格只用前 80% 計算特徵與訓練）
    train_feat = compute_features(
        train_df[["date_ist", "title_clean", "account", "payment_channel_type", "amount_clean"]]
    )
    test_feat = compute_features(
        test_df[["date_ist", "title_clean", "account", "payment_channel_type", "amount_clean"]]
    )

    num_cols = [
        "log_amount",
        "hour_ist",
        "day_of_week",
        "is_weekend",
        "is_payday_window",
        "daily_expense_count",
        "daily_expense_sum",
    ]
    cat_cols = ["payment_channel_type", "time_of_day"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("title", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=400), "title_clean"),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )

    ml_time_split: dict[str, float] = {}
    for target in [
        "impulse_class",
        "is_impulsive",
        "clean_category",
        "necessity_tier",
        "spending_frequency_type",
        "amount_tier",
    ]:
        y_train = train_df[target].astype(str)
        y_test = test_df[target].astype(str)
        pipe = Pipeline(
            steps=[
                ("prep", preprocessor),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(train_feat, y_train)
        preds = pipe.predict(test_feat)
        ml_time_split[target] = float((preds == y_test.values).mean())

    return {
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_date": str(test_df["date_ist"].iloc[0]) if not test_df.empty else "",
        "ml_time_split": ml_time_split,
        "rule_on_test": rule_on_test,
    }
