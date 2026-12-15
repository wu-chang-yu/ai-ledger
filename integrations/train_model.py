"""訓練「記帳本」自己的消費判斷模型。

用法（在專案根目錄）：
    python -m integrations.train_model data/expenses_2024_expenses_only_ml.csv

做的事：
1. 前 80%（依時間）訓練、後 20% 測試，印出沒有偷看答案的準確率，並存成 docs/model_report.md。
2. 用全部資料重新訓練，存成 integrations/model.pkl（網站啟動時自動載入）。
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.features import compute_amount_vs_cat_median, compute_features
from integrations.ledger_model import IMPULSE_FEATURES, LedgerModel, keyword_features

RAW_COLS = ["date_ist", "title_clean", "account", "payment_channel_type", "amount_clean"]
SEED = 42


def _item_type(triggers: str) -> str:
    if "Hedonic_Craving_Or_Splurge" in triggers:
        return "Hedonic"
    if "Planned_Leisure_Or_Gift" in triggers:
        return "Planned"
    return "Plain"


def _lr() -> LogisticRegression:
    return LogisticRegression(max_iter=2000, C=5.0, random_state=SEED)


def fit(raw: pd.DataFrame) -> LedgerModel:
    """raw 含 RAW_COLS 與 CSV 的標註欄位。"""
    feat = compute_features(raw[RAW_COLS])
    y = raw.reset_index(drop=True)
    feat = feat.reset_index(drop=True)

    text_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=1, sublinear_tf=True)
    cat_enc = OneHotEncoder(handle_unknown="ignore")
    scaler = StandardScaler()
    titles = feat["title_clean"].astype(str).str.lower()
    num = np.column_stack(
        [feat["log_amount"], feat["hour_ist"], feat["is_weekend"], feat["is_payday_window"]]
    ).astype(float)
    X = sparse.hstack(
        [
            text_vec.fit_transform(titles),
            cat_enc.fit_transform(feat[["payment_channel_type", "time_of_day"]].astype(str)),
            sparse.csr_matrix(scaler.fit_transform(num)),
            sparse.csr_matrix(keyword_features(feat["title_clean"])),
        ],
        format="csr",
    )

    clf_category = _lr().fit(X, y["clean_category"].astype(str))
    clf_necessity = _lr().fit(X, y["necessity_tier"].astype(str))
    clf_frequency = _lr().fit(X, y["spending_frequency_type"].astype(str))

    amount_inr = np.expm1(feat["log_amount"].to_numpy()).reshape(-1, 1)
    clf_amount = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(
        amount_inr, y["amount_tier"].astype(str)
    )

    want_mask = (y["necessity_tier"] == "Want").to_numpy()
    item_y = y["impulse_triggers"].astype(str).map(_item_type)
    clf_item = _lr().fit(X[want_mask], item_y[want_mask])

    # 第二層用「沒看過這筆答案」的預測值訓練（5 折 out-of-fold），避免第一層過度自信
    kf = KFold(5, shuffle=True, random_state=SEED)
    oof_nec = cross_val_predict(_lr(), X, y["necessity_tier"].astype(str), cv=kf)
    oof_cat = cross_val_predict(_lr(), X, y["clean_category"].astype(str), cv=kf)
    oof_item = np.zeros((X.shape[0], len(clf_item.classes_)))
    idx_want = np.flatnonzero(want_mask)
    oof_item[idx_want] = cross_val_predict(
        _lr(), X[want_mask], item_y[want_mask], cv=kf, method="predict_proba"
    )

    tmp = feat.copy()
    tmp["amount_clean"] = amount_inr.ravel()
    tmp["clean_category"] = oof_cat
    tmp["amount_vs_cat_median"] = compute_amount_vs_cat_median(tmp)

    shell = LedgerModel(
        text_vec, cat_enc, scaler, clf_category, clf_necessity, clf_frequency, clf_item,
        clf_amount, None, None,  # type: ignore[arg-type]
    )
    F = shell._impulse_matrix(tmp, oof_item, oof_nec == "Want")
    Fw = F[want_mask]
    tree_imp = DecisionTreeClassifier(max_depth=5, min_samples_leaf=8, ccp_alpha=0.004, random_state=SEED).fit(
        Fw.to_numpy(), y.loc[want_mask, "is_impulsive"].astype(int)
    )
    tree_score = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=SEED).fit(
        Fw.to_numpy(), y.loc[want_mask, "impulse_score"].astype(float)
    )
    shell.tree_impulse = tree_imp
    shell.tree_score = tree_score
    shell.meta = {"rows": int(len(y)), "features": IMPULSE_FEATURES}
    return shell


def evaluate(model: LedgerModel, raw: pd.DataFrame) -> dict[str, float]:
    feat = compute_features(raw[RAW_COLS])
    pred = model.predict(feat)
    out: dict[str, float] = {}
    for col in [
        "impulse_class", "is_impulsive", "clean_category",
        "necessity_tier", "spending_frequency_type", "amount_tier",
    ]:
        out[col] = float(accuracy_score(raw[col].astype(str), pred[col].astype(str)))
    out["impulse_score_mae"] = float(
        mean_absolute_error(raw["impulse_score"].astype(float), pred["impulse_score"].astype(float))
    )
    return out


def main(csv_path: str) -> None:
    raw = pd.read_csv(csv_path)
    raw["_dt"] = pd.to_datetime(raw["date_ist"])
    raw = raw.sort_values("_dt").reset_index(drop=True)
    cut = int(len(raw) * 0.8)
    train, test = raw.iloc[:cut].reset_index(drop=True), raw.iloc[cut:].reset_index(drop=True)

    m_split = fit(train)
    test_scores = evaluate(m_split, test)
    train_scores = evaluate(m_split, train)

    # 對照：舊的手寫規則在同一批測試資料上的表現
    from integrations.classifier import _classify_baseline

    base = _classify_baseline(test[RAW_COLS])
    base_scores = {
        c: float((base[c].astype(str) == test[c].astype(str)).mean())
        for c in ["impulse_class", "is_impulsive", "clean_category", "necessity_tier",
                  "spending_frequency_type", "amount_tier"]
    }
    base_scores["impulse_score_mae"] = float(
        (base["impulse_score"].astype(float) - test["impulse_score"].astype(float)).abs().mean()
    )

    final = fit(raw)
    out_dir = Path(__file__).resolve().parent
    with (out_dir / "model.pkl").open("wb") as f:
        pickle.dump(final, f)

    names = {
        "impulse_class": "衝動分類（三類）",
        "is_impulsive": "是否衝動",
        "clean_category": "消費類別",
        "necessity_tier": "需要／想要",
        "spending_frequency_type": "消費頻率型態",
        "amount_tier": "金額級距",
    }
    lines = [
        "# 模型成效報告",
        "",
        f"資料：{len(raw)} 筆標註消費；依時間切分，前 {len(train)} 筆訓練、後 {len(test)} 筆測試"
        f"（測試從 {test['date_ist'].iloc[0]} 開始）。",
        "",
        "| 項目 | 訓練集 | 測試集（模型沒看過） | 舊規則公式（測試集） |",
        "|---|---|---|---|",
    ]
    for k, label in names.items():
        lines.append(f"| {label} | {train_scores[k]:.1%} | {test_scores[k]:.1%} | {base_scores[k]:.1%} |")
    lines.append(
        f"| 衝動分數平均誤差（分） | {train_scores['impulse_score_mae']:.1f} | "
        f"{test_scores['impulse_score_mae']:.1f} | {base_scores['impulse_score_mae']:.1f} |"
    )
    lines += [
        "",
        "## 衝動判斷決策樹（用全部資料訓練）",
        "",
        "```",
        final.impulse_tree_rules().rstrip(),
        "```",
        "",
        "## 各因素的重要程度",
        "",
    ]
    for f, v in final.feature_importance().items():
        lines.append(f"- {f}：{v:.1%}")
    lines += [
        "",
        "## 要注意的地方",
        "",
        "- 標註資料本身是用一套規則產生的，模型學到的是這套標準；準確率高代表模型學得會，不代表這套標準等於真實的衝動。",
        "- 資料是印度盧比的英文品項；中文品項沒有訓練資料，判斷會比較弱，累積實際記帳資料再重新訓練會更準。",
    ]
    docs = out_dir.parent / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/expenses_2024_expenses_only_ml.csv")
