# DEV_NOTES — AI 記帳網站（前端網站組開發紀錄）

## 1. 實作內容摘要

依照專題規格與驗收標準，已完成整套以 **Streamlit + SQLite + Plotly** 建置的 AI 智慧記帳網站（全介面繁體中文）：

### 核心模組 (`core/`)
- `core/currency.py`：統一幣別代碼標準化與跨幣別換算工具（支援 `TWD`、`INR`、`USD`、`JPY`，預設 `1 TWD = 2.60 INR`）。
- `core/labels_zh.py`：集中維護所有英文列舉代碼對照繁體中文表（`impulse_class`、`clean_category`、`necessity_tier`、`spending_frequency_type`、`amount_tier`、`time_of_day`、`payment_channel_type`、`impulse_triggers`、星期與幣別符號）。
- `core/features.py`：從原始記帳欄位計算完整 17 個時間與行為特徵（含對數金額、週期 sin/cos 編碼、週末與發薪窗口、同日筆數／總額累計，以及相對於類別中位數倍率 `amount_vs_cat_median`）。
- `core/storage.py`：管理 `data/ledger.db` SQLite 資料庫，包含 `currency` 欄位與自動舊版資料庫遷移（`PRAGMA table_info` 檢查缺欄即 `ALTER TABLE` 並依 `source` 回填 `INR`／`TWD`），提供完整 CRUD、匯率／幣別設定儲存與 `load_sample_csv()`。
- `core/charts.py`：封裝所有 Plotly 互動圖表及自動繁體中文消費建議產生器 `generate_impulse_insights()`。
- `core/ui.py`：共用側邊欄（顯示幣別切換、可調式 `1 TWD = ? INR` 匯率設定、資料庫筆數監控、一鍵載入／清空）與統一幣別換算 `prepare_display_df()`。

### 跨組固定嵌入介面 (`integrations/`)
- `integrations/recognizer.py`：保留固定簽名 `recognize(image_bytes: bytes) -> dict` stub 與圖像辨識組說明註解。
- `integrations/classifier.py`：保留固定簽名 `classify(df: pd.DataFrame) -> pd.DataFrame`：
  - 預留 `MODEL_PATH = integrations/model.pkl` 自動載入機制，並依檔案路徑與 `mtime` 快取，避免重複 `pickle.load`。
  - 分類前會先將 `TWD` 等非 `INR` 金額依側邊欄設定匯率換算為 `INR` 再套用類別中位數與金額級距門檻，並於回傳時保留原幣金額與 `currency`。
  - 同時提供 `evaluate_baseline()`（全資料集擬合參考）與 `evaluate_time_split()`（前 80% 訓練、後 20% 測試）。

### 5 個 Streamlit 頁面
1. `app.py`（首頁總覽）：空庫時提供一鍵載入範例資料；統計 KPI 與表格皆依側邊欄選擇的顯示幣別與匯率統一換算（不再把 `INR` 與 `TWD` 直接相加），表格並同步顯示「換算金額」與「原幣金額」。
2. `pages/1_新增記帳.py`：可選填記帳幣別（預設 `TWD`），送出時將**同一天的既有資料庫紀錄與新紀錄一併送入 `classify()`**（確保 `Same_Day_Want_Burst` 等同日脈絡特徵正確觸發），再僅取出新紀錄存檔；支援收據預填與手動修正（`user_corrected=1`）。
3. `pages/2_匯入資料.py`：支援 CSV / Excel（相容載具匯出與多種編碼）欄位對應、指定檔案原幣別（預設 `TWD`）、AI 分類預覽與存檔，並可一鍵匯出全部資料為 CSV。
4. `pages/3_消費分析.py`：依統一換算幣別呈現日期篩選、5 維度圖表、時段 × 星期熱力圖，並於底部摺疊區同時展示「時間切分 (80/20)」與「全資料集規則式擬合」準確率及過擬合提醒。
5. `pages/4_衝動消費洞察.py`：專題核心頁，依統一換算幣別呈現衝動 KPI、個人化繁體中文建議、每月趨勢、觸發原因拆解統計、分數分布、高風險維度與 Top 衝動消費清單。

---

## 2. 分類準確率評估（訓練集擬合 vs 時間切分外推測試）

> **⚠️ 重要說明**：規則式 baseline 的約 95% 準確率，是**參考同一份 `data/expenses_2024_expenses_only_ml.csv` 的品項關鍵字反推規則**而得，屬於 **「在訓練資料上的擬合準確率」**，**不代表對新資料的泛化能力**。模型組應以 **Train / Test 切分** 作為真實比較基準。

### A. 時間切分基準（前 80% 訓練 = 692 筆 → 後 20% 測試 = 173 筆，切分點 `2024-04-27 19:47:00`）

| 評估維度 | 監督式 ML Baseline（TF-IDF + LogisticRegression，嚴格僅用前 80% 訓練） | 現行規則式 Baseline（於同批後 20% 測試集對照） |
|---|---|---|
| `impulse_class`（衝動分類，核心） | **86.71%** | 93.64% |
| `is_impulsive`（衝動二元判定） | **86.71%** | 95.38% |
| `clean_category`（品項類別） | **79.19%** | 94.22% |
| `necessity_tier`（必要 vs 想要） | **91.33%** | 95.95% |
| `spending_frequency_type`（規律型態） | **98.27%** | 98.27% |
| `amount_tier`（金額級距） | **91.33%** | 100.00% |

### B. 規則式 Baseline 全資料集擬合表現（865 筆，僅供對照關鍵字覆蓋率）

| 評估維度 | 準確率 / 誤差 |
|---|---|
| `impulse_class` | 94.68% |
| `is_impulsive` | 95.72% |
| `clean_category` | 95.26% |
| `necessity_tier` | 96.88% |
| `spending_frequency_type` | 97.34% |
| `amount_tier` | 100.00% |
| `impulse_score` 平均絕對誤差 (MAE) | 2.82 分 |

---

## 3. 測試與啟動驗證結果

- `pytest`：共 **17 項測試全數通過**（涵蓋同日 `Same_Day_Want_Burst` 跨資料庫脈絡觸發、`TWD -> INR` 分類換算、舊版 `ledger.db` 自動 migration、`model.pkl` `mtime` 快取、80/20 時間切分評估、`features.py`、`storage.py`、`recognizer.py` 與 `charts.py`）。
- `streamlit run app.py`：實際啟動並於瀏覽器驗證 5 個頁面、範例資料載入、同日衝動觸發與跨幣別換算均無錯誤。

---

## 4. 已知問題與注意事項

1. **規則式關鍵字泛化限制**：未出現在 `_CATEGORY_KEYWORDS` 的台灣新品牌或簡寫品項，會落入 `Uncategorized_Other`；建議使用者透過「新增記帳」頁手動修正（`user_corrected=1`），並由模型組以真實訓練集／測試集訓練泛化模型。
2. **固定匯率簡化**：目前 `USD` / `JPY` 換算採內建靜態常數（主要針對 `TWD <-> INR` 提供側邊欄即時可調匯率），且未接入即時外匯 API。
3. **發薪日窗口推估**：缺乏真實薪資入帳歷史時，`core/features.py` 以每月 1–5 日推估 `is_payday_window=1`。

---

## 5. 尚未實作／待整合項目

- **圖像辨識真實模型**：`integrations/recognizer.py` 目前仍為 stub，待圖像辨識組接上。
- **正式 ML／DL 分類模型**：`integrations/model.pkl` 待模型組提供並以時間切分基準驗證超越 `86.7%`（`impulse_class`）與 `79.2%`（`clean_category`）。
- **收入記帳功能**：依專題規劃，本期僅實作支出。

---

## 6. 視覺改版（「帳本」風格與去 AI 模板化）

完成全站外觀與文案重整（未更動功能、資料庫、`integrations/` 介面及 `data/` 範例資料）：

1. **色票與字體**：
   - 新增 `.streamlit/config.toml` 設定偏冷紙白背景 `#F7F8F6`、墨水主色 `#1F2A44` 與側邊欄 `#EEF1F4`。
   - 於 `core/ui.py` 載入 Google Fonts：**jf open 粉圓（Huninn）**（標題與大數字）搭配 **Noto Sans TC**（內文、表單、表格），並以 `#DDE2E8` 細格線取代發光／漸層／陰影卡片。
   - 紅筆 `#C8102E` 僅用於衝動消費金額、衝動分數、衝動原因長條與衝動提示；綠格 `#4E7A5A` 僅用於「必要」對比。
2. **共用 Plotly Template (`core/charts.py`)**：
   - 註冊 `pio.templates["ledger"]`（白底、`#DDE2E8` 細格線、`#8A8F98` 鉛筆色座標字、無外框），並統一將一般圖表改為墨水單色深淺、熱力圖改為「紙→墨水」與「紙→紅筆」。
3. **版面與文案去模板化**：
   - 網站更名為「**記帳本**」，頁面調整為「總覽」、「記一筆」（`pages/1_記一筆.py`）、「匯入資料」（`pages/2_匯入資料.py`）、「分析」（`pages/3_分析.py`）、「衝動消費」（`pages/4_衝動消費.py`）。
   - 全站移除所有 emoji（含 `page_icon`）及禁用詞彙（「AI」「智慧」「深度」「多維度」「洞察」「平台」「個人化」），刪除每頁標題下方解釋用 `st.caption`，將分類標籤與衝動提醒改寫為口語短句。
   - 首頁「總覽」與「衝動消費」改用大字粉圓句子開場；「記一筆」存檔結果改為單行帳本文字搭配紅筆衝動說明；表格僅將衝動分數上紅筆色，不加底色或徽章。
4. **改版後驗收**：
   - `grep` 檢查 `app.py`、`core/*.py`、`pages/*.py`：emoji 命中 `0` 筆、禁用字詞命中 `0` 筆。
   - `pytest` 全數 17 項測試通過；重新啟動 `streamlit run app.py` 確認 5 頁無錯誤，截圖已存至 `docs/screenshots/`（`1_總覽.png` ～ `5_衝動消費.png`）。
