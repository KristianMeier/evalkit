from evalkit.scorers import scorer


@scorer
def facts_mentioned(output, expected):
    """Share of required facts the answer states. Each fact is a list of acceptable phrasings."""
    text = output.lower()
    hits = sum(1 for alternatives in expected if any(a.lower() in text for a in alternatives))
    return hits / len(expected), f"{hits}/{len(expected)} facts"


@scorer
def concise(output):
    """1 up to 80 words, falling linearly to 0 at 200."""
    words = len(output.split())
    return 1.0 if words <= 80 else max(0.0, 1 - (words - 80) / 120)
