"""A small rule-based ticket classifier, used as the system under test in the quickstart.

No API key needed, so the eval runs in CI for free.
"""

RULES = {
    "billing": ["charged", "refund", "invoice", "vat", "card", "price", "plan", "cancel", "payment"],
    "bug": ["crash", "error", "not clickable", "freezes", "stopped working", "broken", "bug"],
    "account": ["password", "log in", "login", "email on my account", "delete my account", "two-factor"],
    "feature_request": ["please add", "would be great", "could you add", "is it possible", "support"],
}


def classify(text: str) -> str:
    t = text.lower()
    best, best_hits = "other", 0
    for label, keywords in RULES.items():
        hits = sum(1 for k in keywords if k in t)
        if hits > best_hits:
            best, best_hits = label, hits
    return best
