import json

from evalkit.scorers import scorer
from evalkit.scorers.exact import parse_number


def _parsed(output):
    try:
        return json.loads(output) if isinstance(output, str) else output
    except json.JSONDecodeError:
        return {}


@scorer
def total_correct(output, expected):
    got = parse_number(_parsed(output).get("total"))
    ok = got is not None and abs(got - expected["total"]) < 0.005
    return ok, f"total {got} vs {expected['total']}"


@scorer
def fields_correct(output, expected):
    """Share of the four fields that are exactly right (vendor case-insensitive)."""
    got = _parsed(output)
    right = []
    for k in ("vendor", "currency", "date"):
        g, e = got.get(k), expected[k]
        right.append(isinstance(g, str) and g.casefold() == e.casefold())
    g = parse_number(got.get("total"))
    right.append(g is not None and abs(g - expected["total"]) < 0.005)
    wrong = [k for k, ok in zip(("vendor", "currency", "date", "total"), right) if not ok]
    return sum(right) / 4, "all fields right" if not wrong else f"wrong: {', '.join(wrong)}"
