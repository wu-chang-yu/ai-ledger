"""英文分類標籤與介面欄位對照繁體中文表。"""

from __future__ import annotations

IMPULSE_CLASS_ZH: dict[str, str] = {
    "Essential_Routine": "日常必要",
    "Discretionary_Planned": "計畫中的想要",
    "Impulsive": "衝動消費",
}

CLEAN_CATEGORY_ZH: dict[str, str] = {
    "Commute_Transport": "通勤交通",
    "Treats_Snacks_Drinks": "零食飲料點心",
    "Daily_Meals_Groceries": "日常餐食與採買",
    "Housing_Utilities": "居住與水電通訊",
    "Education_Career": "教育與職涯",
    "Entertainment_Social": "娛樂與社交",
    "Shopping_Apparel": "購物與服飾",
    "Health_PersonalCare": "健康與個人護理",
    "Uncategorized_Other": "其他未分類",
}

NECESSITY_TIER_ZH: dict[str, str] = {
    "Need": "必要",
    "Want": "想要",
}

SPENDING_FREQUENCY_ZH: dict[str, str] = {
    "Recurring_Commute_Habit": "通勤日常",
    "Episodic_Adhoc": "偶爾一次",
    "Periodic_Fixed_Bill": "固定帳單",
}

AMOUNT_TIER_ZH: dict[str, str] = {
    "Micro_<=30": "微小額 (≤30)",
    "Small_31_100": "小額 (31–100)",
    "Medium_101_500": "中額 (101–500)",
    "Large_501_2000": "大額 (501–2000)",
    "Mega_>2000": "超大額 (>2000)",
}

TIME_OF_DAY_ZH: dict[str, str] = {
    "LateNight_00_04": "深夜 (00–04)",
    "Morning_05_11": "上午 (05–11)",
    "Afternoon_12_16": "下午 (12–16)",
    "Evening_17_20": "傍晚 (17–20)",
    "Night_21_23": "夜間 (21–23)",
}

PAYMENT_CHANNEL_ZH: dict[str, str] = {
    "Digital_Bank_UPI": "數位／行動支付",
    "Physical_Cash": "現金",
    "Transit_Prepaid": "交通卡",
}

IMPULSE_TRIGGER_ZH: dict[str, str] = {
    "Essential_Need": "基本必要支出",
    "Discretionary_Purchase": "彈性消費",
    "Above_Baseline_Amount": "金額比平常高",
    "Digital_Frictionless_Pay": "數位支付太順手",
    "Weekend_Spend": "週末",
    "Same_Day_Want_Burst": "同一天已經買過別的想要的東西",
    "Hedonic_Craving_Or_Splurge": "嘴饞或犒賞自己",
    "Post_Payday_Window": "剛發薪不久",
    "Late_Night_IST": "深夜或晚上九點後",
    "Planned_Leisure_Or_Gift": "休閒或送禮",
}

WEEKDAY_ZH: dict[int, str] = {
    0: "週一",
    1: "週二",
    2: "週三",
    3: "週四",
    4: "週五",
    5: "週六",
    6: "週日",
}

TIME_OF_DAY_ORDER: list[str] = [
    "Morning_05_11",
    "Afternoon_12_16",
    "Evening_17_20",
    "Night_21_23",
    "LateNight_00_04",
]

AMOUNT_TIER_ORDER: list[str] = [
    "Micro_<=30",
    "Small_31_100",
    "Medium_101_500",
    "Large_501_2000",
    "Mega_>2000",
]

IMPULSE_CLASS_ORDER: list[str] = [
    "Essential_Routine",
    "Discretionary_Planned",
    "Impulsive",
]

NECESSITY_TIER_ORDER: list[str] = ["Need", "Want"]

SPENDING_FREQUENCY_ORDER: list[str] = [
    "Recurring_Commute_Habit",
    "Episodic_Adhoc",
    "Periodic_Fixed_Bill",
]

CLEAN_CATEGORY_ORDER: list[str] = list(CLEAN_CATEGORY_ZH.keys())

PAYMENT_CHANNEL_VALUES: list[str] = list(PAYMENT_CHANNEL_ZH.keys())

CURRENCY_OPTIONS: dict[str, str] = {
    "NT$（新台幣）": "NT$",
    "₹（印度盧比／範例資料）": "₹",
    "US$（美元）": "US$",
    "JP¥（日圓）": "¥",
}


def to_zh(mapping: dict[str, str], value: object, default: str = "未知") -> str:
    """將單一英文代碼轉為繁體中文；若找不到則回傳原值或預設值。"""
    if value is None:
        return default
    key = str(value).strip()
    if not key or key.lower() == "nan":
        return default
    return mapping.get(key, key)


def translate_triggers(triggers_str: object) -> list[str]:
    """將以 `|` 分隔的觸發原因字串轉成繁體中文清單。"""
    if triggers_str is None:
        return []
    raw = str(triggers_str).strip()
    if not raw or raw.lower() == "nan":
        return []
    parts = [p.strip() for p in raw.split("|") if p.strip()]
    return [IMPULSE_TRIGGER_ZH.get(p, p) for p in parts]


def format_triggers_zh(triggers_str: object, sep: str = "、") -> str:
    """將觸發原因字串格式化為繁體中文說明文字。"""
    items = translate_triggers(triggers_str)
    return sep.join(items) if items else "無"
