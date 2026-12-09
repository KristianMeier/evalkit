"""Dashboard pages and the OTLP receiver for online eval."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import parse_qs, urlparse

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from markupsafe import escape

from evalkit.dashboard.charts import line_chart
from evalkit.online.evaluator import OnlineEvaluator, append_to_dataset
from evalkit.online.otlp import OTLPDecodeError, parse_otlp
from evalkit.stats.bootstrap import bootstrap_ci

MAX_BODY = 20 * 1024 * 1024


def _ago(**kw) -> str:
    return (datetime.now(timezone.utc) - timedelta(**kw)).isoformat(timespec="seconds")


def _same_origin(request: Request) -> bool:
    """Reject cross-site form posts: the dashboard has no auth, so a page elsewhere must not write files."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    return urlparse(origin).netloc == request.headers.get("host")


def mount(app: FastAPI, dash, page, evaluator: OnlineEvaluator) -> None:
    store = dash.store
    cfg = evaluator.config
    app.state.online = evaluator

    @app.post("/v1/traces")
    async def receive_traces(request: Request, background: BackgroundTasks):
        body = await request.body()
        if len(body) > MAX_BODY:
            raise HTTPException(413, "OTLP request too large")
        ctype = request.headers.get("content-type", "application/json")
        try:
            spans = parse_otlp(body, ctype, request.headers.get("content-encoding"))
        except OTLPDecodeError as e:
            raise HTTPException(400, str(e))
        new, to_score = evaluator.ingest(spans)
        if to_score:
            background.add_task(evaluator.score_all, to_score)
        if ctype.startswith("application/x-protobuf") or ctype.startswith("application/protobuf"):
            return Response(b"", media_type="application/x-protobuf")  # empty ExportTraceServiceResponse
        return JSONResponse({})

    @app.get("/traces", response_class=HTMLResponse)
    def traces(request: Request, service: str = "", status: str = "", below: str = ""):
        rows = store.list_traces(service=service or None, status=status or None, limit=300)
        if below:
            rows = [r for r in rows if any(v[0] is not None and v[0] < 1 for v in r["scores"].values())]
        values = store.online_score_values(since=_ago(days=30))
        scorer_names = sorted(values)
        windows = {}
        for s in scorer_names:
            vals = values[s]
            windows[s] = {
                "24h": bootstrap_ci([v for t, v in vals if t >= _ago(hours=24)], n_resamples=2000),
                "7d": bootstrap_ci([v for t, v in vals if t >= _ago(days=7)], n_resamples=2000),
            }
        days = sorted({t[:10] for vals in values.values() for t, _ in vals})
        chart = None
        if len(days) >= 2:
            series = {}
            for s in scorer_names:
                pts = []
                for d in days:
                    vs = [v for t, v in values[s] if t[:10] == d]
                    if not vs:
                        pts.append(None)
                        continue
                    st = bootstrap_ci(vs, n_resamples=2000)
                    pts.append({**st, "tip": f"{s} · {d}: {st['mean']:.3f} [{st['low']:.3f}, {st['high']:.3f}] (n={st['n']})",
                                "href": None})
                series[s] = pts
            chart = line_chart(series, [d[5:] for d in days], slots={s: i for i, s in enumerate(scorer_names)})
        counts = store.trace_counts()
        services = sorted({r["service"] for r in store.list_traces(limit=1000) if r["service"]})
        return page(request, "traces.html", rows=rows, scorers=scorer_names, windows=windows, chart=chart,
                    counts=counts, total=sum(counts.values()), cfg=cfg, services=services,
                    filters={"service": service, "status": status, "below": below},
                    statuses=["scored", "queued", "not_sampled", "no_content", "error"])

    def get_trace(row_id: int) -> dict[str, Any]:
        try:
            return store.get_trace(row_id)
        except KeyError:
            raise HTTPException(404, f"No trace {row_id}")

    @app.get("/traces/{row_id}", response_class=HTMLResponse)
    def trace_detail(request: Request, row_id: int):
        t = get_trace(row_id)
        default_id = f"trace-{t['span_id'][:12]}"
        return page(request, "trace.html", t=t, cfg=cfg, default_id=default_id)

    @app.post("/traces/{row_id}/score", response_class=HTMLResponse)
    async def score_now(request: Request, row_id: int):
        if not _same_origin(request):
            raise HTTPException(403, "cross-origin request refused")
        t = get_trace(row_id)
        if not cfg.scorers:
            raise HTTPException(400, "no online scorers configured (evalkit serve --online config.yaml)")
        if t["output"] is None:
            raise HTTPException(400, "trace has no captured content")
        await evaluator.score_trace_row(row_id)
        return HTMLResponse(f'<span class="good">Scored. <a href="/traces/{row_id}">Reload</a> to see the scores.</span>')

    @app.post("/traces/{row_id}/add", response_class=HTMLResponse)
    async def add_to_dataset(request: Request, row_id: int):
        form = parse_qs((await request.body()).decode("utf-8", "replace"))  # urlencoded; avoids python-multipart
        example_id = form.get("example_id", [""])[0]
        expected = form.get("expected", [""])[0]
        if not _same_origin(request):
            raise HTTPException(403, "cross-origin request refused")
        if cfg.dataset is None:
            raise HTTPException(400, "no dataset configured (set `dataset:` in the online config)")
        t = get_trace(row_id)
        example = {
            "id": example_id.strip(),
            "input": t["input"],
            "metadata": {
                "source": "online-trace", "trace_id": t["trace_id"], "span_id": t["span_id"],
                "service": t["service"], "model": t["model"], "received_at": t["received_at"],
                "output_at_capture": t["output"],
                "online_scores": {k: v[0] for k, v in t["scores"].items()},
            },
        }
        if expected.strip():
            example["expected"] = expected.strip()
        if not example["id"]:
            return HTMLResponse('<span class="bad">The example needs an id.</span>', status_code=400)
        try:
            append_to_dataset(cfg.dataset, example)
        except ValueError as e:
            return HTMLResponse(f'<span class="bad">{escape(str(e))}</span>', status_code=409)
        store.mark_trace_added(row_id, cfg.dataset.name)
        return HTMLResponse(f'<span class="good">Added to {escape(cfg.dataset.name)} as '
                            f'<span class="mono">{escape(example["id"])}</span>.</span>')
