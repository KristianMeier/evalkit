"""Build the calibration report shared by `evalkit judge-calibrate report` and the dashboard."""

from __future__ import annotations

from typing import Any

from evalkit.calibration.agreement import agreement_report, kappa_difference
from evalkit.calibration.store import CalibrationStore, categories

MIN_RATINGS = 30


def build_report(cs: CalibrationStore, set_name: str, rater: str | None = None) -> dict[str, Any]:
    s = cs.get_set(set_name)
    items = {it["id"]: it for it in cs.items(set_name)}
    raters = cs.raters(set_name)
    human_all = cs.human(set_name)
    if rater is None and raters:
        rater = max(raters, key=lambda r: sum(1 for v in human_all.values() if r in v))
    human = {i: v[rater][0] for i, v in human_all.items() if rater in v}
    versions = cs.rubric_versions(set_name)
    order = {h: n for n, (h, _) in enumerate(versions, start=1)}
    configs = []
    results = cs.judge_results(set_name)
    for (h, judge), res in sorted(results.items(), key=lambda kv: (order.get(kv[0][0], 0), kv[0][1])):
        rub = cs.rubric(set_name, h)
        cats = categories(rub)
        ids = [i for i in items if i in human and res.get(i, {}).get("raw") is not None]
        rep = agreement_report([human[i] for i in ids], [res[i]["raw"] for i in ids], cats)
        disagreements = sorted(
            ({"id": i, "human": human[i], "judge": res[i]["raw"], "diff": res[i]["raw"] - human[i],
              "reasoning": res[i]["reasoning"], "details": res[i]["details"], "item": items[i],
              "note": human_all[i][rater][1]} for i in ids if res[i]["raw"] != human[i]),
            key=lambda d: (-abs(d["diff"]), items[d["id"]]["position"]))
        configs.append({"rubric_hash": h, "version": order.get(h), "judge": judge, "rubric": rub, "ids": ids,
                        "report": rep, "disagreements": disagreements,
                        "errors": sum(1 for v in res.values() if v["raw"] is None)})
    # Did a rubric change help? Compare consecutive versions of the same judge on shared items.
    changes = []
    by_judge: dict[str, list[dict[str, Any]]] = {}
    for c in configs:
        by_judge.setdefault(c["judge"], []).append(c)
    for judge, cs_ in by_judge.items():
        for old, new in zip(cs_, cs_[1:]):
            ids = [i for i in old["ids"] if i in set(new["ids"])]
            if len(ids) < 5:
                continue
            cats = categories(new["rubric"])
            r_old, r_new = results[(old["rubric_hash"], judge)], results[(new["rubric_hash"], judge)]
            changes.append({"judge": judge, "from": old["version"], "to": new["version"],
                            **kappa_difference([human[i] for i in ids], [r_old[i]["raw"] for i in ids],
                                               [r_new[i]["raw"] for i in ids], cats)})
    inter = None
    if len(raters) >= 2:
        a, b = raters[:2]
        both = [i for i, v in human_all.items() if a in v and b in v]
        if both:
            inter = {"raters": (a, b), **agreement_report([human_all[i][a][0] for i in both],
                                                          [human_all[i][b][0] for i in both], categories(s["rubric"]))}
    return {"set": s, "item_map": items, "rater": rater, "raters": raters, "rated": len(human), "human": human,
            "configs": configs, "changes": changes, "inter_rater": inter, "min_ratings": MIN_RATINGS,
            "versions": versions}


def _ci(d: dict[str, float] | None, signed: bool = False) -> str:
    if not d or d.get("value") is None or d["value"] != d["value"]:
        return "n/a"
    f = "{:+.2f}" if signed else "{:.2f}"
    if d.get("low") is None or d["low"] != d["low"]:
        return f.format(d["value"]) + " [CI n/a]"
    return f"{f.format(d['value'])} [{f.format(d['low'])}, {f.format(d['high'])}]"


def format_report(rep: dict[str, Any]) -> str:
    s = rep["set"]
    lines = [f"Calibration set {s['name']}: {len(rep['item_map'])} items, {rep['rated']} rated by {rep['rater'] or 'nobody yet'}"]
    if rep["rated"] < rep["min_ratings"]:
        lines.append(f"! Only {rep['rated']} human ratings; {rep['min_ratings']} or more are needed before trusting these numbers.")
    if not rep["configs"]:
        lines.append("No judge results yet: run `evalkit judge-calibrate judge NAME --judge provider:model`.")
    for c in rep["configs"]:
        r = c["report"]
        lines.append("")
        lines.append(f"Rubric v{c['version']} ({c['rubric_hash']}) · judge {c['judge']} · n={r['n']}"
                     + (f" · {c['errors']} judge errors" if c["errors"] else ""))
        if not r["n"]:
            continue
        kname = "quadratic-weighted kappa" if r["weights"] == "quadratic" else "Cohen's kappa"
        lines.append(f"  {kname:<26} {_ci(r.get('kappa'))}")
        if "kappa_unweighted" in r:
            lines.append(f"  {'unweighted kappa':<26} {_ci(r['kappa_unweighted'])}")
            lines.append(f"  {'Spearman correlation':<26} {_ci(r['spearman'])}")
            lines.append(f"  {'within one point':<26} {r['within_one']:.0%}")
        lines.append(f"  {'exact agreement':<26} {_ci(r['exact'])}")
        lines.append(f"  {'judge minus human (bias)':<26} {_ci(r['bias'], signed=True)}")
        lines.append(f"  {len(c['disagreements'])} disagreements; largest:")
        for d in c["disagreements"][:5]:
            lines.append(f"    {d['id']}: human {d['human']:g}, judge {d['judge']:g}. {(d['reasoning'] or '')[:110]}")
    for ch in rep["changes"]:
        lines.append("")
        lines.append(f"Rubric v{ch['from']} -> v{ch['to']} ({ch['judge']}, n={ch['n']}): kappa change {_ci(ch, signed=True)}"
                     + ("  (CI excludes 0)" if ch["low"] == ch["low"] and (ch["low"] > 0 or ch["high"] < 0) else "  (not significant)"))
    if rep["inter_rater"]:
        ir = rep["inter_rater"]
        lines.append("")
        lines.append(f"Human vs human ({ir['raters'][0]} vs {ir['raters'][1]}, n={ir['n']}): kappa {_ci(ir.get('kappa'))}")
    return "\n".join(lines)
