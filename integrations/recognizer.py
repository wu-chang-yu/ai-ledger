"""圖像辨識組嵌入介面。

使用方式：
請圖像辨識組將收據／發票／商品照片辨識的實作放入下方 `recognize(image_bytes)` 函式中
（或在此檔案開頭 import 你們的辨識模組後於 `recognize()` 呼叫）。

重要規定：
1. 請勿修改 `recognize(image_bytes: bytes) -> dict` 的函式名稱與參數／回傳型別簽名。
2. 回傳 dict 必須包含以下 4 個鍵：
   - `"title"`: str — 辨識出的品項名稱（若無法辨識請回傳 `""`）
   - `"amount"`: float | None — 辨識出的消費金額（若無法辨識請回傳 `None`）
   - `"category"`: str | None — 建議類別英文代碼（可為 `None`，或對應 `core/labels_zh.py` 中 `CLEAN_CATEGORY_ZH` 的鍵名，例如 `"Treats_Snacks_Drinks"`）
   - `"confidence"`: float — 辨識信心分數（0.0 ~ 1.0；未接上模型時為 `0.0`）
3. 前端 `pages/1_新增記帳.py` 會檢查當 `confidence == 0.0` 且 `title == ""`、`amount is None` 時，
   顯示「圖像辨識模組尚未接上」提示；一旦你們回傳有效結果，前端就會自動預填表單欄位！
"""

from __future__ import annotations

# 之後接上模型時，請將此常數改為 False（或回傳 confidence > 0 的結果）
IS_STUB = True


def recognize(image_bytes: bytes) -> dict:
    """辨識收據／發票／商品照片中的品項與金額。

    Args:
        image_bytes: 上傳圖片的原始二進位位元組。

    Returns:
        dict: {"title": str, "amount": float | None, "category": str | None, "confidence": float}
    """
    # TODO（圖像辨識組）：將 stub 替換為實際 OCR / VLM / 影像辨識邏輯
    # 範例：
    # from my_ocr_module import predict_receipt
    # result = predict_receipt(image_bytes)
    # return {
    #     "title": str(result.get("title", "")),
    #     "amount": float(result["amount"]) if result.get("amount") is not None else None,
    #     "category": result.get("category"),
    #     "confidence": float(result.get("confidence", 0.0)),
    # }
    _ = image_bytes
    return {
        "title": "",
        "amount": None,
        "category": None,
        "confidence": 0.0,
    }
