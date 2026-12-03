"""測試 integrations/recognizer.py stub 介面格式。"""

from __future__ import annotations

from integrations.recognizer import recognize


def test_recognizer_stub_contract():
    res = recognize(b"fake-image-bytes")
    assert isinstance(res, dict)
    assert set(["title", "amount", "category", "confidence"]).issubset(res.keys())
    assert isinstance(res["title"], str)
    assert res["amount"] is None or isinstance(res["amount"], (int, float))
    assert res["category"] is None or isinstance(res["category"], str)
    assert isinstance(res["confidence"], float)
