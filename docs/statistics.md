# Statistics and the CI gate

## Regression caught in CI (demo PR)

A PR that "tidies up" the quickstart classifier by trimming its keyword lists to three per label looks harmless in review. `evalkit compare` on the 20-example ticket dataset:

| Scorer | Baseline [95% CI] | PR [95% CI] | Difference [95% CI] | p | Verdict |
|---|---|---|---|---|---|
| exact | 0.900 [0.750, 1.000] | 0.550 [0.350, 0.750] | **−0.350 [−0.550, −0.150]** | 0.016 | REGRESSION, check fails |

7 of 20 tickets went from correct to `other`. The [GitHub Action](https://github.com/KristianMeier/evalkit/blob/main/action.yml) posts this table and the list of broken examples as a PR comment and fails the check. Demo PR: see [Pull requests](https://github.com/KristianMeier/evalkit/pulls?q=is%3Apr).

## Are the statistics honest?

[`examples/stats_check.py`](https://github.com/KristianMeier/evalkit/blob/main/examples/stats_check.py) simulates 1000 evals per row (binary scores, per-example difficulty so the two runs are correlated, like real evals) and checks what `compare` reports:

| Examples | 95% CI contains the true accuracy | False regression alarms (no real change) | 10-point drop (70% → 60%) caught |
|---|---|---|---|
| 20 | 94.2% | 0.2% | 3.0% |
| 50 | 95.8% | 0.4% | 25.7% |
| 200 | 96.2% | 1.5% | **89.5%** |

How to read it: the 95% intervals cover the truth about 95% of the time, and `compare` almost never cries wolf. But **20 examples cannot detect a 10-point drop**; you need on the order of 200. The quickstart regression above was caught only because it was a 35-point drop.

## CI in other repositories

```yaml
