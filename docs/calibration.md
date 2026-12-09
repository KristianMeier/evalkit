# Judge calibration

**Not measured yet.** The tool is built and tested; the numbers need two things that only the repo owner can supply: their own ratings of at least 30 items, and an `ANTHROPIC_API_KEY` for the judge (Claude Haiku 5.5). No human ratings have been made up, so the table is empty on purpose:

| Judge | Rubric | Items rated | Quadratic-weighted kappa [95% CI] | Spearman [95% CI] | Judge − human bias [95% CI] |
|---|---|---|---|---|---|
| claude-haiku-5-5 | support_quality v1 | pending (0 / 40) | pending | pending | pending |

How to fill it in:

```bash
uv run evalkit judge-calibrate import support --items examples/calibration/support_items.jsonl --rubric examples/rubrics/support_quality.yaml
uv run evalkit serve          # rate blind at http://127.0.0.1:8765/calibration/support/rate (keys 1-5)
uv run evalkit judge-calibrate judge support --judge anthropic:claude-haiku-5-5
uv run evalkit judge-calibrate report support
