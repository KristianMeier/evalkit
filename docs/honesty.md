# Comparison, what went wrong, limitations

## Compared with existing tools

Honest version: tools such as promptfoo, DeepEval, Inspect, OpenAI Evals, Ragas, Braintrust and LangSmith are far more mature, have many more integrations and scorers, and several have hosted UIs and team features. If you need breadth today, use one of them.

What `evalkit` tries to do differently:

- **The CI gate is a paired significance test, not a fixed score threshold.** A drop fails the build only if it is both statistically real (paired per example) and larger than a threshold, and the report lists exactly which examples broke.
- **Every number has an interval**, including single-run summaries, and the stats are checked by simulation in the repo.
- **Small and local:** one SQLite file, no server, no account. A Python function, HTTP endpoint or prompt is a target.
- **Production traces become test cases** through plain OpenTelemetry, with no SDK of ours in your app.
- **Judge calibration is part of the workflow:** blind human ratings, kappa with CIs, and a significance check on rubric changes.

## What went wrong

- **A cache bug that would have hidden regressions.** The first version derived a Python target's version from the configured name plus the module file. Two functions in the same file under the same name (`classify` vs `classify_v2`) got the same version, so the second run was served the first run's cached outputs, and `compare` happily reported "no change". Found while building the demo; the function's qualified name is now part of the version, with a test.
- **A wrong unit test.** I asserted that `3,14` is *not* within 0.01 of 3.14159. It is. The scorer was right and the test was wrong.
- **The first chart scaled with the window.** The SVG stretched to the page width, so on a wide screen its axis labels grew to about 20px and dwarfed the table below it. It now renders at its natural size and only shrinks.
- **Form parsing pulled in a dependency.** FastAPI's `Form(...)` needs `python-multipart`; I caught it in the tests and parse the two urlencoded fields with the standard library instead.
- **A one-day chart is one dot.** The online page drew a "chart over time" with a single point per scorer, with labels overlapping at 1.0. It now shows the chart only from the second day; the table with CIs covers the rest.
- **Bootstrapped kappa took a minute.** The first kappa built its confusion matrix in a Python loop; 2000 resamples × several metrics made one report take over a minute. A numpy `bincount` version made the tests about 4× faster, and Spearman now ranks with numpy instead of calling `scipy.stats.spearmanr` 2000 times.
- **`rep.items` in a template is `dict.items`.** Jinja resolves `rep.items` to the dict method before the key, so the page crashed with "builtin_function_or_method has no len()". The key is now `item_map`.
- **"Rejected" counted examples nobody rejected.** The first generator report counted candidates beyond the requested number as rejections ("over the requested number"), which inflated the rejection count the README is supposed to report honestly. They are now reported separately as "unused".
- **Perturbations rejected as their own duplicates.** Lower-casing or stripping punctuation produces an input that is identical to the seed *after normalisation*, so the duplicate filter threw away exactly the variants perturb mode exists to make. Perturb mode now only rejects identical strings.
- **The docs build failed on README anchors.** The docs are generated from this README, and in-page links like `#judge-calibration` point nowhere once a section moves to its own page. `mkdocs build --strict` caught it; the sync script now rewrites those anchors, and CI fails if `docs/` is out of date.
- **20 examples is too few.** The simulation shows a 20-example eval catches a 10-point drop only a few percent of the time. The quickstart dataset is fine for a demo, not for real decisions.
- **Windows friction:** the default path length limit broke `jsonschema` inside a deeply nested folder, and the console code page could not print `→`. The CLI now writes UTF-8 when piped and replaces unprintable characters on a terminal.

## Known limitations

- Phase 8 is not done: no real case study and no PyPI release yet. Judge calibration and LLM generation are built, but their results are pending (see above).
- Red-team checks are string and pattern checks. They catch an attack that leaves a trace (marker, canary, e-mail address) and miss one that does harm without one, such as a subtly wrong answer or a tone change; use the judge or a human for those. The attack library is small (20) and in English.
- Perturb mode assumes the label survives surface changes. That holds for intent classification, not for tasks where punctuation or casing matters. The package will be published as `evalkit-ci` (import and CLI stay `evalkit`); `pip install evalkit` does **not** install this project. Until the release, install from git.
- The dashboard has no authentication and binds to 127.0.0.1 by default. It loads HTMX from a CDN; offline, the filters fall back to plain page loads only where a submit button exists.
- The Python target's version hashes the function's own module only. If behaviour depends on code in other modules, set `version:` in the config or the cache can return stale outputs.
- Bootstrap percentile CIs are slightly too narrow for very small n, and collapse to a point when all scores are identical (shown as e.g. `[1.000, 1.000]`).
- `compare` only uses examples present in both runs, and warns when datasets differ.
- The LLM judge and pairwise judge are tested with a fake model only. Until the calibration above is filled in, there is no evidence that the judge agrees with a human on these rubrics.
- SQLite only; Postgres is not implemented.
- In the prompt case the judge is the same model as the system under test (Claude Haiku 5.5). Models tend to rate their own outputs favourably, so the absolute `quality` numbers are likely optimistic; differences between prompt versions are the more trustworthy signal. Calibrating the judge against human ratings (above) is how to find out.
- Online scoring runs inside the dashboard process (FastAPI background tasks). There is no durable queue: traces that were queued when the server stopped stay `queued` until scored from their page. It is meant for a sample of traffic, not for high volume.
- The OTLP receiver accepts traces only, not logs. Instrumentations that put message content in log events instead of span attributes are not read.
