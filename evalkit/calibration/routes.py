"""Dashboard pages: rate items blind, then see how the judge agrees with you."""

from __future__ import annotations

from urllib.parse import parse_qs, quote, urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from evalkit.calibration.report import build_report
from evalkit.calibration.store import CalibrationStore, categories


def mount(app: FastAPI, dash, page) -> None:
    cs = CalibrationStore(dash.store)

    def get_set(name: str):
        try:
            return cs.get_set(name)
        except KeyError:
            raise HTTPException(404, f"No calibration set {name}")

    @app.get("/calibration", response_class=HTMLResponse)
    def calibration_sets(request: Request):
        return page(request, "calibration_sets.html", sets=cs.sets())

    @app.get("/calibration/{name}", response_class=HTMLResponse)
    def calibration_report(request: Request, name: str, rater: str = ""):
        get_set(name)
        rep = build_report(cs, name, rater=rater or None)
        return page(request, "calibration.html", rep=rep, cats=categories(rep["set"]["rubric"]))

    @app.get("/calibration/{name}/rate", response_class=HTMLResponse)
    def rate_page(request: Request, name: str, item: str = "", after: int = -1, rater: str = "me"):
        s = get_set(name)
        items = cs.items(name)
        mine = cs.human(name, rater)
        if item:
            it = next((x for x in items if x["id"] == item), None)
            if it is None:
                raise HTTPException(404, f"No item {item}")
        else:
            it = cs.next_unrated(name, rater, after)
        return page(request, "calibration_rate.html", s=s, it=it, rubric=s["rubric"], cats=categories(s["rubric"]),
                    done=len(mine), total=len(items), current=mine.get(it["id"]) if it else None, rater=rater)

    @app.post("/calibration/{name}/rate/{item_id}")
    async def rate_item(request: Request, name: str, item_id: str):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "cross-origin request refused")
        get_set(name)
        form = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items()}
        rater = form.get("rater") or "me"
        try:
            cs.rate(name, item_id, float(form["raw"]), rater=rater, note=form.get("note", ""))
        except (KeyError, ValueError) as e:
            raise HTTPException(400, f"bad rating: {e}")
        pos = next((x["position"] for x in cs.items(name) if x["id"] == item_id), -1)
        return RedirectResponse(f"/calibration/{quote(name)}/rate?after={pos}&rater={quote(rater)}", status_code=303)
