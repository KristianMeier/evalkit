"""Fill a database with a realistic run history for the dashboard demo.

    uv run python examples/seed_dashboard.py .evalkit/demo.db
    uv run evalkit --db .evalkit/demo.db serve

It runs several versions of the two example targets (the ticket classifier and the invoice
extractor) as you would while iterating on them. The runs are real, but their timestamps are
spread over past days so the "over time" chart has a time axis; that backdating is the only
thing that is staged.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evalkit import Dataset, FunctionTarget, Runner, SQLiteStore
from evalkit.core.config import import_object
from evalkit.scorers import ExactMatch, JSONSchema

HERE = Path(__file__).parent

# ---- ticket classifier versions ---------------------------------------------------------
FULL = {
    "billing": ["charged", "refund", "invoice", "vat", "card", "price", "plan", "cancel", "payment"],
    "bug": ["crash", "error", "not clickable", "freezes", "stopped working", "broken", "bug"],
    "account": ["password", "log in", "login", "email on my account", "delete my account", "two-factor"],
    "feature_request": ["please add", "would be great", "could you add", "is it possible", "support"],
}


def classifier(rules):
    def classify(text: str) -> str:
        t = text.lower()
        best, best_hits = "other", 0
        for label, kws in rules.items():
            hits = sum(1 for k in kws if k in t)
            if hits > best_hits:
                best, best_hits = label, hits
        return best
    return classify


TICKET_VERSIONS = [
    ("first rules", {k: v[:2] for k, v in FULL.items()}),
    ("more keywords", {k: v[:5] for k, v in FULL.items()}),
    ("full keyword lists", FULL),
    ("trimmed lists (regression)", {k: v[:3] for k, v in FULL.items()}),
    ("restored + 2FA/sign in", {**FULL, "account": FULL["account"] + ["2fa", "sign in"]}),
]

# ---- invoice extractor versions ---------------------------------------------------------
base_extract = import_object("extraction/extractor.py:extract", HERE)


def with_vendor_fallback(text: str) -> str:
    out = json.loads(base_extract(text))
    if not out["vendor"]:
        m = (re.search(r"(?:Bill|Statement [\d-]+) from ([^,:]+)", text)
             or re.search(r"^Receipt: ([^,]+),", text)
             or re.search(r"^(.+?)\s+(?:-|\||invoice)", text))
        out["vendor"] = m.group(1).strip() if m else None
    return json.dumps(out, ensure_ascii=False)


def without_currency(text: str) -> str:
    out = json.loads(base_extract(text))
    out["currency"] = None
    return json.dumps(out, ensure_ascii=False)


EXTRACT_VERSIONS = [
    ("no currency yet", without_currency),
    ("regex extractor", base_extract),
    ("vendor fallbacks", with_vendor_fallback),
]


async def main(db: str) -> None:
    store = SQLiteStore(db)
    tickets = Dataset.from_jsonl(HERE / "quickstart" / "tickets.jsonl")
    invoices = Dataset.from_jsonl(HERE / "extraction" / "invoices.jsonl")
    fields = import_object("extraction/scorers.py:fields_correct", HERE)
    total = import_object("extraction/scorers.py:total_correct", HERE)
    start = datetime.now(timezone.utc) - timedelta(days=12)
    created = []
    for i, (label, rules) in enumerate(TICKET_VERSIONS):
        t = FunctionTarget(classifier(rules), name="ticket-classifier", version=f"tickets-v{i + 1}")
        r = await Runner(t, tickets, [ExactMatch()], store).run(name=f"tickets v{i + 1}: {label}", experiment="ticket-classifier")
        created.append((r.run_id, start + timedelta(days=2 * i, hours=3)))
    for i, (label, fn) in enumerate(EXTRACT_VERSIONS):
        t = FunctionTarget(fn, name="invoice-extractor", version=f"extract-v{i + 1}")
        scorers = [JSONSchema(HERE / "extraction" / "schema.json"), fields, total]
        r = await Runner(t, invoices, scorers, store).run(name=f"extract v{i + 1}: {label}", experiment="invoice-extraction")
        created.append((r.run_id, start + timedelta(days=3 * i + 1, hours=5)))
    for run_id, ts in created:  # demo only: spread the runs over past days
        store.conn.execute("UPDATE runs SET created_at=? WHERE id=?", (ts.isoformat(timespec="seconds"), run_id))
    store.conn.commit()
    print(f"Seeded {len(created)} runs into {db}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else ".evalkit/demo.db"))
