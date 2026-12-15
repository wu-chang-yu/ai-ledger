"""模型說明頁：介紹我們自己訓練的判斷模型，並可現場試算一筆消費。"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import streamlit as st

from core.currency import DEFAULT_TWD_TO_INR_RATE
from core.features import compute_features
from core.labels_zh import format_triggers_zh
from integrations.classifier import MODEL_PATH, _load_external_model

from core.ui import init_page  # noqa: E402

init_page("模型說明")
st.title("模型說明")

model = _load_external_model(MODEL_PATH)
if model is None:
    st.warning("找不到訓練好的模型（integrations/model.pkl），目前使用的是規則式替代方案。")
    st.stop()

st.markdown(
    "判斷一筆消費是不是衝動消費，用的是我們用標註資料自己訓練的模型，"
    "不是現成的 AI 服務，也不是手寫的分數公式。訓練程式在 `integrations/train_model.py`，"
    "任何人都能重跑一次得到同樣的結果。"
)

st.header("它怎麼判斷")
st.markdown(
    """
**第一層，看懂這筆消費是什麼。** 用品項文字、金額、時間與付款方式，
分別判斷消費類別、需要或想要、消費頻率，以及品項偏「嘴饞犒賞」、「計畫性休閒」還是「一般選購」。
使用的是 Logistic Regression。

**第二層，判斷是不是衝動消費。** 只看「想要」的消費。
用一棵決策樹，依據品項型態、金額相對同類的高低、是否用行動支付、是否週末或深夜、
是否在發薪日後、同一天已經有幾筆想要的消費，一路問下去，走到的葉子就是答案。
決策樹的每個問題都看得到，所以每一筆都說得出為什麼。
"""
)

st.header("試一筆看看")
c1, c2, c3 = st.columns(3)
with c1:
    title = st.text_input("品項", value="珍珠奶茶")
    amount = st.number_input("金額（台幣）", min_value=1, value=75, step=5)
with c2:
    d = st.date_input("日期", value=dt.date.today())
    t = st.time_input("時間", value=dt.time(22, 30))
with c3:
    channel_label = st.selectbox("付款方式", ["行動支付", "現金"])
    same_day = st.number_input("同一天其他想要的消費筆數", min_value=0, value=0, step=1)

rows = [
    {
        "date_ist": f"{d} {t.strftime('%H:%M:%S')}",
        "title_clean": title,
        "account": "現金" if channel_label == "現金" else "行動支付",
        "payment_channel_type": "Physical_Cash" if channel_label == "現金" else "Digital_Bank_UPI",
        "amount_clean": float(amount) * DEFAULT_TWD_TO_INR_RATE,
    }
]
# 同日其他想要的消費：用同一天、金額相近的佔位紀錄讓模型看得到「當天已經花了幾筆」
for i in range(int(same_day)):
    rows.append({**rows[0], "title_clean": "飲料", "date_ist": f"{d} 12:{i:02d}:00"})
feat = compute_features(pd.DataFrame(rows))
pred = model.predict(feat, return_reasons=True).iloc[0]

if pred["necessity_tier"] == "Need":
    st.markdown(f"判斷：**屬於必要支出**（類別：{pred['clean_category']}），不計入衝動消費。")
else:
    verdict = "衝動消費" if int(pred["is_impulsive"]) == 1 else "有計畫的想要消費"
    st.markdown(f"判斷：**{verdict}**，衝動分數 **{int(pred['impulse_score'])}** / 100")
    st.markdown("決策樹走過的路：" + str(pred["impulse_reason"]))
    st.markdown("成立的情境：" + format_triggers_zh(pred["impulse_triggers"]))

st.header("準確率")
report = Path(__file__).resolve().parent.parent / "docs" / "model_report.md"
if report.exists():
    text = report.read_text(encoding="utf-8")
    start = text.index("| 項目")
    end = text.index("## 衝動判斷決策樹")
    st.markdown(text[start:end])
    st.caption("資料依時間切開，前 80% 訓練，後 20% 是模型完全沒看過的測試資料。")

st.header("決策樹長什麼樣子")
st.code(model.impulse_tree_rules(), language="text")
st.caption(
    "amount_ratio：金額是同類消費中位數的幾倍；p_hedonic／p_planned：品項偏犒賞或偏計畫性的機率；"
    "same_day_want：當天想要的消費筆數；其餘為 0/1。"
)

st.header("限制")
st.markdown(
    """
- 標註資料是別人用一套規則產生的，模型學到的是這套標準，準確率高不代表這套標準就是真實的衝動。
- 訓練資料是印度盧比、英文品項。中文品項主要靠詞表線索，判斷會比較弱，累積實際記帳資料後重新訓練會更準。
- 資料只有 865 筆，結果要當成參考。
"""
)
