"""A small rule-based ticket classifier, used as the system under test in the quickstart.

No API key needed. `classify` is the baseline; `classify_v2` is a "cleanup" that drops rules
and is meant to be caught as a regression by `evalkit compare`.
"""

RULES = {
    "billing": ["charged", "refund", "invoice", "vat", "card", "price", "plan", "cancel", "payment"],
    "bug": ["crash", "error", "not clickable", "freezes", "stopped working", "broken", "bug"],
    "account": ["password", "log in", "login", "email on my account", "delete my account", "two-factor"],
    "feature_request": ["please add", "would be great", "could you add", "is it possible", "support"],
}


def _classify(text: str, rules: dict[str, list[str]]) -> str:
    t = text.lower()
    best, best_hits = "other", 0
    for label, keywords in rules.items():
        hits = sum(1 for k in keywords if k in t)
        if hits > best_hits:
            best, best_hits = label, hits
    return best


def classify(text: str) -> str:
    return _classify(text, RULES)


def classify_v2(text: str) -> str:
    # "Simplified" rules: fewer keywords per label. Looks harmless in review.
    slim = {label: words[:3] for label, words in RULES.items()}
    return _classify(text, slim)
