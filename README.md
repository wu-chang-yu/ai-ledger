# AI 記帳網站（AI 專題・前端網站組）

以 **Streamlit + SQLite + Plotly** 建置的智慧記帳與衝動消費分析平台，專為三組整合設計：

- **圖像辨識組**：辨識收據／發票／商品照片 → 回傳品項與金額
- **記帳機器人／分類模型組**：針對每筆消費產出 5 個行為維度分類與衝動分數
- **前端網站組**：提供記帳總覽、表單、批次匯入／匯出與多維度視覺化分析介面

---

## 快速開始（Windows / macOS / Linux）

### 1. 建立虛擬環境並安裝套件

需求：**Python 3.10+**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. 啟動網站

```powershell
streamlit run app.py
```

首次開啟若資料庫 `data/ledger.db` 為空，首頁與左側欄皆提供 **「載入範例資料」** 按鈕，可一鍵匯入 `data/expenses_2024_expenses_only_ml.csv`（865 筆 2023–2024 年消費標註資料，幣別自動切換為 `₹`）。

### 3. 執行自動化測試

```powershell
pytest
```

---

## 專案資料夾結構

```text
ai-ledger/
├─ app.py                      # Streamlit 入口（首頁＝總覽）
├─ pages/
│  ├─ 1_記一筆.py               # 手動記帳、上傳照片預填、自動分類與人工修正
│  ├─ 2_匯入資料.py             # CSV / Excel（含載具匯出）欄位對應匯入與匯出
│  ├─ 3_分析.py                 # 日期篩選、五大維度圖表、時段×星期熱力圖、基準準確率
│  └─ 4_衝動消費.py             # 核心頁：衝動趨勢、原因統計、分數分布與短句提醒
├─ core/
│  ├─ storage.py               # SQLite（data/ledger.db）CRUD 與範例匯入
│  ├─ features.py              # 由原始欄位算出 17 個時間與行為特徵
│  ├─ labels_zh.py             # 英文列舉標籤 → 繁體中文對照表
│  ├─ charts.py                # Plotly 圖表函式與自動中文建議產生器
│  └─ ui.py                    # 共用側邊欄（幣別切換、資料庫狀態）與表格格式化
├─ integrations/               # ★ 其他組別的固定嵌入介面（勿改函式簽名）
│  ├─ recognizer.py            # 圖像辨識組嵌入點
│  ├─ classifier.py            # 分類嵌入點（載入 model.pkl；找不到時退回規則式 Baseline）
│  ├─ ledger_model.py          # 我們自己訓練的兩層判斷模型（Logistic Regression + 決策樹）
│  ├─ train_model.py           # 訓練腳本，產出 model.pkl 與 docs/model_report.md
│  └─ model.pkl                # 訓練好的模型
├─ data/
│  └─ expenses_2024_expenses_only_ml.csv
├─ tests/
├─ requirements.txt
├─ README.md
└─ DEV_NOTES.md
```

---

## 給其他組別的嵌入說明（免問人直接接上）

### 1. 圖像辨識組（修改 `integrations/recognizer.py`）

- **要改的檔案**：`integrations/recognizer.py`
- **固定函式簽名**（請勿更改）：
  ```python
  def recognize(image_bytes: bytes) -> dict:
      """回傳 {"title": str, "amount": float | None, "category": str | None, "confidence": float}"""
  ```
- **實作方式**：
  1. 在 `recognize(image_bytes)` 中呼叫你們的 OCR / VLM 模型解析 `image_bytes`。
  2. 回傳格式範例：
     ```python
     return {
         "title": "珍珠奶茶",
         "amount": 65.0,
         "category": "Treats_Snacks_Drinks",  # 若無可回傳 None
         "confidence": 0.92,
     }
     ```
  3. 前端 `pages/1_新增記帳.py` 會在 `confidence > 0` 或 `title`/`amount` 非空時自動預填表單；目前 stub 回傳空值與 `0.0`，UI 會顯示「圖像辨識模組尚未接上」。

---

### 2. 分類模型組（修改或放模型到 `integrations/`）

> 目前網站使用的是自己訓練的模型：`python -m integrations.train_model data/expenses_2024_expenses_only_ml.csv` 會重新訓練並覆寫 `integrations/model.pkl`，成效見 `docs/model_report.md`，網站內有「模型說明」頁。

- **方法一（放模型檔，零改碼）**：
  將訓練完成的模型儲存為 **`integrations/model.pkl`**。`integrations/classifier.py` 會自動偵測 `MODEL_PATH`，支援以下兩種格式：
  1. 具有 `.predict(df)` 方法的整合模型物件，回傳包含 8 個目標欄位的 `pd.DataFrame` 或 `dict`。
  2. 字典 `{欄位名稱: sklearn Estimator / Pipeline}`，逐欄呼叫 `.predict(df)`。
- **方法二（改程式碼）**：
  直接修改 `integrations/classifier.py` 內的 `classify(df: pd.DataFrame) -> pd.DataFrame`。
- **固定函式簽名**（請勿更改）：
  ```python
  def classify(df: pd.DataFrame) -> pd.DataFrame:
  ```
- **輸入 `df` 欄位**：
  - `date`（或 `date_ist`）、`title`（或 `title_clean`）、`amount`（或 `amount_clean`）、`payment_channel_type`（或 `account`）。
  - 若需要特徵工程欄位，可直接呼叫 `core.features.compute_features(df)` 取得完整的 17 個特徵。
- **輸出 `df` 必須新增的 8 個欄位與合法值域**：
  | 欄位 | 型別 | 合法值 |
  |---|---|---|
  | `impulse_class` | str | `Essential_Routine`, `Discretionary_Planned`, `Impulsive` |
  | `is_impulsive` | int | `0`, `1` |
  | `impulse_score` | int | `0` ~ `100` |
  | `impulse_triggers` | str | 以 `\|` 分隔的觸發標籤（詳見 `core/labels_zh.py`） |
  | `clean_category` | str | 9 類品項代碼（詳見 `core/labels_zh.py`） |
  | `necessity_tier` | str | `Need`, `Want` |
  | `spending_frequency_type` | str | `Recurring_Commute_Habit`, `Episodic_Adhoc`, `Periodic_Fixed_Bill` |
  | `amount_tier` | str | `Micro_<=30`, `Small_31_100`, `Medium_101_500`, `Large_501_2000`, `Mega_>2000` |

- **人工修正資料回饋**：使用者在「新增記帳」頁手動修正分類後，資料表 `transactions` 會標記 `user_corrected = 1`，分類模型組可直接從 `data/ledger.db` 或匯出的 CSV 撈取這些紀錄做為微調訓練資料。
