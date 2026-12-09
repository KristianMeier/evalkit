"""Rule-based invoice field extractor (example 2). Returns a JSON string.

Deliberately imperfect: it assumes "Invoice from X dated ..." phrasing for the vendor
and takes the last amount in the text as the total.
"""

import json
import re

CURRENCIES = ("DKK", "EUR", "USD", "GBP")


def _amount(text: str) -> float | None:
    nums = re.findall(r"\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?|\d+", text)
    if not nums:
        return None
    raw = nums[-1]
    if re.search(r"[.,]\d{2}$", raw):
        whole, dec = raw[:-3], raw[-2:]
        return float(re.sub(r"[.,]", "", whole) + "." + dec)
    return float(re.sub(r"[.,]", "", raw))


def extract(text: str) -> str:
    date = re.search(r"\d{4}-\d{2}-\d{2}", text)
    currency = next((c for c in CURRENCIES if c in text), None)
    vendor = re.search(r"Invoice from (.+?) dated", text)
    # amounts after the date, so the date's digits are not taken as the total
    tail = text[date.end():] if date else text
    return json.dumps({
        "vendor": vendor.group(1) if vendor else None,
        "total": _amount(re.sub(r"#\d+", "", tail)),
        "currency": currency,
        "date": date.group(0) if date else None,
    }, ensure_ascii=False)
