"""`evalkit serve`: FastAPI + Jinja + HTMX dashboard over the SQLite store."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from evalkit.dashboard.charts import ci_bar, line_chart, series_var
from evalkit.stats.bootstrap import bootstrap_ci
from evalkit.store.sqlite import RunRecord, SQLiteStore

TEMPLATES = Path(__file__).parent / "templates"


# ---- formatting helpers ------------------------------------------------------------

def to_text(v: Any) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=2, default=str)


def pretty(v: Any) -> str:
    """Like to_text, but JSON inside a string is indented too."""
    if isinstance(v, str) and v.strip()[:1] in ("{", "["):
        try:
            return json.dumps(json.loads(v), ensure_ascii=False, indent=2)
        except ValueError:
            pass
    return to_text(v)


def short(v: Any, n: int = 80) -> str:
    s = " ".join(to_text(v).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def word_diff(a: Any, b: Any) -> tuple[Markup, Markup]:
    """Word-level diff of two outputs: removed words marked in A, added words in B."""
    ta, tb = re.findall(r"\S+|\s+", to_text(a)), re.findall(r"\S+|\s+", to_text(b))
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    oa, ob = [], []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        sa, sb = escape("".join(ta[i1:i2])), escape("".join(tb[j1:j2]))
        if op == "equal":
            oa.append(sa)
            ob.append(sb)
        else:
            if sa:
                oa.append(Markup('<del>') + sa + Markup('</del>'))
            if sb:
                ob.append(Markup('<ins>') + sb + Markup('</ins>'))
    return Markup("").join(oa), Markup("").join(ob)


def fmt_ci(st: dict | None) -> str:
    if not st or st.get("n", 0) == 0:
        return "-"
    return f"{st['mean']:.3f} [{st['low']:.3f}, {st['high']:.3f}]"


class Dashboard:
    def __init__(self, db: str | Path | None):
        self.store = SQLiteStore(db)

    def summaries(self, runs: list[RunRecord]) -> dict[str, dict[str, Any]]:
        ids = [r.id for r in runs]
        values = self.store.score_values(ids)
        counts = self.store.result_counts(ids)
        out = {}
        for r in runs:
            out[r.id] = {
                "n": counts[r.id][0], "errors": counts[r.id][1],
                "scores": {s: bootstrap_ci(values[r.id].get(s, []), n_resamples=2000) for s in r.scorers},
            }
        return out


def create_app(db: str | Path | None = None, online=None) -> FastAPI:
    """`online`: an OnlineConfig (sampling, scorers, dataset). The OTLP receiver is always on."""
    app = FastAPI(title="evalkit", docs_url=None, redoc_url=None)
    dash = Dashboard(db)
    store = dash.store
    templates = Jinja2Templates(directory=str(TEMPLATES))
    templates.env.globals.update(fmt_ci=fmt_ci, short=short, to_text=to_text, pretty=pretty, ci_bar=ci_bar, series_var=series_var)
    app.state.dashboard = dash
    app.state.templates = templates

    def page(request: Request, name: str, **ctx) -> HTMLResponse:
        return templates.TemplateResponse(request, name, ctx)

    def get_run(run_id: str) -> RunRecord:
        try:
            return store.resolve_run(run_id)
        except KeyError:
            raise HTTPException(404, f"No run {run_id}")

    @app.get("/", response_class=HTMLResponse)
    def runs(request: Request, experiment: str = "", target: str = "", status: str = "", name: str = ""):
        rs = store.list_runs(experiment=experiment or None, target=target or None, status=status or None, name=name or None)
        return page(request, "runs.html", runs=rs, summaries=dash.summaries(rs),
                    filters={"experiment": experiment, "target": target, "status": status, "name": name},
                    options={"experiment": store.distinct("experiment"), "target": store.distinct("target_name"),
                             "status": store.distinct("status"), "name": store.distinct("name")})

    @app.get("/experiments", response_class=HTMLResponse)
    def experiments(request: Request):
        exps = store.experiments()
        latest = {}
        for e in exps:
            rs = store.list_runs(experiment=e["experiment"], limit=1)
            latest[e["experiment"]] = (rs[0], dash.summaries(rs)[rs[0].id]) if rs else None
        return page(request, "experiments.html", experiments=exps, latest=latest)

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_detail(request: Request, run_id: str, show: str = "all", sort: str = ""):
        run = get_run(run_id)
        results = store.load_results(run.id)
        if show == "imperfect":
            results = [r for r in results if r.error or any(v is not None and v < 1 for v, _, _ in r.scores.values())]
        elif show == "errors":
            results = [r for r in results if r.error]
        if sort in run.scorers:
            results.sort(key=lambda r: (r.score(sort) is None, r.score(sort) if r.score(sort) is not None else 0))
        return page(request, "run.html", run=run, summary=dash.summaries([run])[run.id], results=results, show=show, sort=sort)

    @app.get("/runs/{run_id}/examples/{example_id}", response_class=HTMLResponse)
    def example_detail(request: Request, run_id: str, example_id: str):
        run = get_run(run_id)
        results = store.load_results(run.id)
        ids = [r.example_id for r in results]
        if example_id not in ids:
            raise HTTPException(404, f"No example {example_id} in run {run.id}")
        i = ids.index(example_id)
        return page(request, "example.html", run=run, r=results[i],
                    prev_id=ids[i - 1] if i > 0 else None, next_id=ids[i + 1] if i + 1 < len(ids) else None)

    @app.get("/compare", response_class=HTMLResponse)
    def compare(request: Request, a: str = "", b: str = "", show: str = "changed"):
        all_runs = store.list_runs(limit=500)
        ctx: dict[str, Any] = {"all_runs": all_runs, "a": a, "b": b, "show": show, "cmp": None}
        if a and b:
            from evalkit.compare import compare_runs

            cmp = compare_runs(store, a, b)
            ra = {r.example_id: r for r in store.load_results(cmp.run_a.id)}
            rb = {r.example_id: r for r in store.load_results(cmp.run_b.id)}
            names = [s.scorer for s in cmp.scorers]
            rows = []
            for eid in [e for e in ra if e in rb]:
                x, y = ra[eid], rb[eid]
                deltas = {s: (x.score(s), y.score(s)) for s in names}
                changed = any(p != q for p, q in deltas.values()) or to_text(x.output) != to_text(y.output)
                if show == "changed" and not changed:
                    continue
                da, db_ = word_diff(x.output, y.output)
                worst = min((q - p for p, q in deltas.values() if p is not None and q is not None), default=0)
                rows.append({"id": eid, "input": x.input, "expected": y.expected, "a": da, "b": db_, "scores": deltas,
                             "changed": changed, "worst": worst})
            rows.sort(key=lambda r: r["worst"])
            ctx.update(cmp=cmp, rows=rows, names=names)
        return page(request, "compare.html", **ctx)

    @app.get("/targets/{target_name}", response_class=HTMLResponse)
    def target_history(request: Request, target_name: str):
        rs = list(reversed(store.list_runs(target=target_name, limit=100)))  # oldest first
        if not rs:
            raise HTTPException(404, f"No runs for target {target_name}")
        sums = dash.summaries(rs)
        scorer_names: list[str] = []
        for r in rs:
            scorer_names += [s for s in r.scorers if s not in scorer_names]
        slots = {s: i for i, s in enumerate(scorer_names)}
        labels = [r.created_at[5:16].replace("T", " ") for r in rs]
        series = {}
        for s in scorer_names:
            pts = []
            for r in rs:
                st = sums[r.id]["scores"].get(s)
                if not st or st["n"] == 0:
                    pts.append(None)
                    continue
                pts.append({"mean": st["mean"], "low": st["low"], "high": st["high"], "href": f"/runs/{r.id}",
                            "tip": f"{s} · {r.name or r.id} · {r.created_at[:16]}: {fmt_ci(st)} (n={st['n']})"})
            series[s] = pts
        chart = line_chart(series, labels, slots=slots)
        return page(request, "target.html", target=target_name, runs=rs, sums=sums, scorers=scorer_names, slots=slots, chart=chart)

    @app.get("/targets", response_class=HTMLResponse)
    def targets(request: Request):
        names = store.distinct("target_name")
        return page(request, "targets.html", targets=[(t, store.list_runs(target=t, limit=1)[0]) for t in names])

    from evalkit.online.evaluator import OnlineEvaluator
    from evalkit.online.routes import mount as mount_online

    mount_online(app, dash, page, OnlineEvaluator(store, online))

    from evalkit.calibration.routes import mount as mount_calibration

    mount_calibration(app, dash, page)

    for extra in _extra_routes:
        extra(app, dash, page)
    return app


# Later phases (online eval, calibration) register their pages here.
_extra_routes: list = []


def register_routes(fn):
    _extra_routes.append(fn)
    return fn
