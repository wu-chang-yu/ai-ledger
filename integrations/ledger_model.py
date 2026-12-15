"""我們自己訓練的消費判斷模型（取代 baseline 的手寫分數公式）。

模型分兩層，全部用 scikit-learn 在標註資料上訓練，沒有呼叫任何現成的 AI 服務：

第一層：看懂這筆消費是什麼（文字特徵 = 字元 n-gram + 品項詞表比對，後者讓中文品項也有線索）
    - 品項類別、必要性、消費頻率：品項文字（字元 n-gram TF-IDF）+ 金額 + 付款方式 → Logistic Regression
    - 品項型態（嘴饞/犒賞、計畫性休閒、一般選購）：同樣的文字特徵 → Logistic Regression
    - 金額級距：決策樹

第二層：判斷是不是衝動消費（只針對「想要」的消費）
    - 決策樹（深度有限、可以畫成樹狀圖）使用：品項型態機率、金額是否高於同類中位數、
      付款是否無摩擦、週末、深夜、發薪日後、同日想要筆數
    - 決策樹回歸：衝動分數 0~100

決策樹的判斷路徑會被記錄下來，所以每一筆消費都能說出「為什麼」。

訓練腳本：integrations/train_model.py，產出 integrations/model.pkl。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

ITEM_TYPES = ["Hedonic", "Planned", "Plain"]

# 第二層決策樹使用的特徵（順序固定）
IMPULSE_FEATURES = [
    "p_hedonic",
    "p_planned",
    "amount_ratio",
    "is_digital",
    "is_weekend",
    "late_night",
    "payday_window",
    "same_day_want",
]

# 特徵 → 中文說明與英文觸發標籤（沿用網站既有標籤，前端可直接翻成中文）
FEATURE_TEXT = {
    "p_hedonic": ("品項偏嘴饞或犒賞型", "Hedonic_Craving_Or_Splurge"),
    "p_planned": ("品項偏計畫性休閒或送禮", "Planned_Leisure_Or_Gift"),
    "amount_ratio": ("金額高於同類消費的一般水準", "Above_Baseline_Amount"),
    "is_digital": ("用行動支付，花錢沒有手感", "Digital_Frictionless_Pay"),
    "is_weekend": ("發生在週末", "Weekend_Spend"),
    "late_night": ("發生在深夜", "Late_Night_IST"),
    "payday_window": ("發薪日後幾天", "Post_Payday_Window"),
    "same_day_want": ("同一天已有多筆想要的消費", "Same_Day_Want_Burst"),
}


KW_CATEGORIES = [
    "Commute_Transport", "Housing_Utilities", "Education_Career", "Health_PersonalCare",
    "Entertainment_Social", "Shopping_Apparel", "Daily_Meals_Groceries",
    "Treats_Snacks_Drinks", "Uncategorized_Other",
]


def keyword_features(titles: pd.Series) -> np.ndarray:
    """品項詞表比對（含繁體中文詞），當成文字特徵的一部分交給模型學權重。

    詞表只負責「這個字出現了沒」，每個特徵對結果的影響多大是模型從資料學來的。
    """
    from integrations.classifier import (
        _HEDONIC_KEYWORDS,
        _PERIODIC_BILL_KEYWORDS,
        _PLANNED_LEISURE_KEYWORDS,
        _predict_category,
    )

    low = titles.astype(str).str.lower()
    cats = low.map(_predict_category)
    cols = [(cats == c).astype(float).to_numpy() for c in KW_CATEGORIES]
    cols.append(low.map(lambda t: any(k in t for k in _HEDONIC_KEYWORDS)).astype(float).to_numpy())
    cols.append(low.map(lambda t: any(k in t for k in _PLANNED_LEISURE_KEYWORDS)).astype(float).to_numpy())
    cols.append(low.map(lambda t: any(k in t for k in _PERIODIC_BILL_KEYWORDS)).astype(float).to_numpy())
    return np.column_stack(cols)


NEG_TEXT = {
    "is_digital": "不是行動支付",
    "is_weekend": "不是週末",
    "late_night": "不是深夜",
    "payday_window": "不在發薪日後幾天",
}


@dataclass
class LedgerModel:
    """可被 pickle 的模型物件，`predict(featured_df)` 回傳 8 個目標欄位。"""

    text_vec: TfidfVectorizer
    cat_enc: OneHotEncoder
    scaler: StandardScaler
    clf_category: LogisticRegression
    clf_necessity: LogisticRegression
    clf_frequency: LogisticRegression
    clf_item_type: LogisticRegression
    clf_amount_tier: DecisionTreeClassifier
    tree_impulse: DecisionTreeClassifier
    tree_score: DecisionTreeRegressor
    meta: dict[str, Any] = field(default_factory=dict)

    # ---------- 特徵 ----------
    def _text_matrix(self, df: pd.DataFrame):
        titles = df["title_clean"].astype(str).str.lower()
        cats = df[["payment_channel_type", "time_of_day"]].astype(str)
        num = np.column_stack(
            [
                df["log_amount"].astype(float),
                df["hour_ist"].astype(float),
                df["is_weekend"].astype(float),
                df["is_payday_window"].astype(float),
            ]
        )
        return sparse.hstack(
            [
                self.text_vec.transform(titles),
                self.cat_enc.transform(cats),
                sparse.csr_matrix(self.scaler.transform(num)),
                sparse.csr_matrix(keyword_features(df["title_clean"])),
            ],
            format="csr",
        )

    def _impulse_matrix(self, df: pd.DataFrame, probs: np.ndarray, want: np.ndarray) -> pd.DataFrame:
        classes = list(self.clf_item_type.classes_)
        p_h = probs[:, classes.index("Hedonic")]
        p_p = probs[:, classes.index("Planned")]
        dates = pd.to_datetime(df["date_ist"]).dt.strftime("%Y-%m-%d").to_numpy()
        want_s = pd.Series(want.astype(int), index=range(len(df)))
        same_day = want_s.groupby(dates).transform("sum").to_numpy()
        hour = df["hour_ist"].astype(int).to_numpy()
        return pd.DataFrame(
            {
                "p_hedonic": p_h,
                "p_planned": p_p,
                "amount_ratio": df["amount_vs_cat_median"].astype(float).to_numpy(),
                "is_digital": (df["payment_channel_type"].astype(str) == "Digital_Bank_UPI").astype(int).to_numpy(),
                "is_weekend": df["is_weekend"].astype(int).to_numpy(),
                "late_night": ((hour >= 21) | (hour <= 4)).astype(int),
                "payday_window": df["is_payday_window"].astype(int).to_numpy(),
                "same_day_want": same_day,
            },
            columns=IMPULSE_FEATURES,
        )

    # ---------- 推論 ----------
    def _run(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        X = self._text_matrix(df)
        category = self.clf_category.predict(X)
        necessity = self.clf_necessity.predict(X)
        frequency = self.clf_frequency.predict(X)
        item_probs = self.clf_item_type.predict_proba(X)
        amount_inr = np.expm1(df["log_amount"].astype(float).to_numpy())
        tier = self.clf_amount_tier.predict(amount_inr.reshape(-1, 1))

        # 金額對同類中位數的比值要用「模型預測的類別」重算
        from core.features import compute_amount_vs_cat_median

        tmp = df.copy()
        tmp["amount_clean"] = amount_inr
        tmp["clean_category"] = category
        tmp["amount_vs_cat_median"] = compute_amount_vs_cat_median(tmp)

        want = necessity == "Want"
        F = self._impulse_matrix(tmp, item_probs, want)
        stage1 = pd.DataFrame(
            {
                "clean_category": category,
                "necessity_tier": necessity,
                "spending_frequency_type": frequency,
                "amount_tier": tier,
                "amount_vs_cat_median": tmp["amount_vs_cat_median"].to_numpy(),
            },
            index=df.index,
        )
        return stage1, F, want

    def predict(self, df: pd.DataFrame, return_reasons: bool = False):
        stage1, F, want = self._run(df)
        n = len(df)
        imp_flag = np.zeros(n, dtype=int)
        score = np.zeros(n, dtype=int)
        triggers = ["Essential_Need"] * n
        reasons: list[str] = [""] * n

        if want.any():
            Fw = F[want]
            flag = self.tree_impulse.predict(Fw.to_numpy())
            raw_score = np.clip(np.rint(self.tree_score.predict(Fw.to_numpy())), 0, 100).astype(int)
            # 讓分數與分類一致：衝動至少 55 分，非衝動最多 54 分
            raw_score = np.where(flag == 1, np.maximum(raw_score, 55), np.minimum(raw_score, 54))
            imp_flag[want] = flag
            score[want] = raw_score
            path_texts, _ = self._paths(Fw)
            idx = np.flatnonzero(want)
            fw = Fw.reset_index(drop=True)
            for k, i in enumerate(idx):
                row = fw.iloc[k]
                tags: list[str] = []
                if row["p_hedonic"] >= 0.5:
                    tags.append(FEATURE_TEXT["p_hedonic"][1])
                elif row["p_planned"] >= 0.5:
                    tags.append(FEATURE_TEXT["p_planned"][1])
                else:
                    tags.append("Discretionary_Purchase")
                if row["amount_ratio"] > 1.5:
                    tags.append(FEATURE_TEXT["amount_ratio"][1])
                for f in ("is_digital", "is_weekend", "late_night", "payday_window"):
                    if row[f] >= 1:
                        tags.append(FEATURE_TEXT[f][1])
                if row["same_day_want"] >= 2:
                    tags.append(FEATURE_TEXT["same_day_want"][1])
                triggers[i] = "|".join(tags)
                reasons[i] = path_texts[k]

        out = stage1.drop(columns=["amount_vs_cat_median"]).copy()
        out["impulse_class"] = np.where(
            ~want, "Essential_Routine", np.where(imp_flag == 1, "Impulsive", "Discretionary_Planned")
        )
        out["is_impulsive"] = imp_flag
        out["impulse_score"] = score
        out["impulse_triggers"] = triggers
        if return_reasons:
            out["impulse_reason"] = reasons
        return out

    # ---------- 解釋 ----------
    def _paths(self, Fw: pd.DataFrame) -> tuple[list[str], list[list[str]]]:
        """每一筆「想要」消費在衝動決策樹上走過的條件。"""
        tree = self.tree_impulse.tree_
        node_ind = self.tree_impulse.decision_path(Fw.to_numpy())
        texts: list[str] = []
        tags: list[list[str]] = []
        values = Fw.to_numpy()
        for r in range(len(Fw)):
            nodes = node_ind.indices[node_ind.indptr[r] : node_ind.indptr[r + 1]]
            steps: list[str] = []
            row_tags: list[str] = []
            for nd in nodes:
                if tree.children_left[nd] == tree.children_right[nd]:
                    continue
                f = IMPULSE_FEATURES[tree.feature[nd]]
                thr = float(tree.threshold[nd])
                val = float(values[r, tree.feature[nd]])
                goes_right = val > thr
                label, tag = FEATURE_TEXT[f]
                if f in {"p_hedonic", "p_planned"}:
                    steps.append(f"{label}（可能性 {val:.0%}）" if goes_right else f"{label}的可能性偏低（{val:.0%}）")
                elif f == "amount_ratio":
                    steps.append(f"{label}（約為 {val:.1f} 倍）" if goes_right else f"金額沒有特別高（約為同類的 {val:.1f} 倍）")
                elif f == "same_day_want":
                    steps.append(f"同天已有 {int(val)} 筆想要的消費" if goes_right else "同天沒有多筆想要的消費")
                else:
                    steps.append(label if goes_right else NEG_TEXT[f])
                if goes_right and tag not in row_tags:
                    row_tags.append(tag)
            texts.append("；".join(steps))
            tags.append(row_tags)
        return texts, tags

    def impulse_tree_rules(self) -> str:
        from sklearn.tree import export_text

        return export_text(self.tree_impulse, feature_names=IMPULSE_FEATURES, decimals=2)

    def feature_importance(self) -> dict[str, float]:
        imp = self.tree_impulse.feature_importances_
        return {f: float(v) for f, v in sorted(zip(IMPULSE_FEATURES, imp), key=lambda x: -x[1])}
