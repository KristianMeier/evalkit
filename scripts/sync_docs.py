"""Regenerate docs/*.md (except examples.md) from README.md, so the two never drift.

    uv run python scripts/sync_docs.py && uv run --group docs mkdocs build --strict
"""
import re
from pathlib import Path
REPO = "https://github.com/KristianMeier/evalkit/blob/main/"
readme = Path("README.md").read_text(encoding="utf-8")

def sections(level):
    pat = re.compile(rf"^{'#'*level} (.+)$", re.M)
    out = {}
    ms = list(pat.finditer(readme))
    for i, m in enumerate(ms):
        end = len(readme)
        nxt = re.compile(rf"^#{{1,{level}}} ", re.M).search(readme, m.end())
        if nxt: end = nxt.start()
        out[m.group(1).strip()] = readme[m.end():end].strip()
    return out

h2, h3 = sections(2), sections(3)

ANCHORS = {"#judge-calibration": "calibration.md", "#growing-a-dataset": "generate.md#growing-a-dataset",
           "#roadmap": "https://github.com/KristianMeier/evalkit#roadmap",
           "#red-teaming-your-own-system": "generate.md#red-teaming-your-own-system",
           "#real-case-a-support-prompt-on-claude-haiku-55": "examples.md#3-support-prompt-on-claude-haiku-55-the-real-case"}


def fix(md):
    md = md.replace("](docs/", "](")
    for k, v in ANCHORS.items():
        md = md.replace(f"]({k})", f"]({v})")
    md = re.sub(r"\]\((?!https?://|#|[\w-]+\.png)([^)]+)\)", lambda m: f"]({REPO}{m.group(1)})", md)
    return md

def page(name, title, *parts):
    Path("docs", name).write_text(fix(f"# {title}\n\n" + "\n\n".join(p for p in parts if p)) + "\n", encoding="utf-8", newline="\n")

how = h2["How it works"]
concepts_end = how.find("### Scorers")
first = readme.split("## Quickstart")[0].replace("# evalkit", "").strip()
page("index.md", "evalkit", first, "## Quickstart\n\n" + h2["Quickstart"].strip(),
     "## Where to go next\n\n- [Concepts and configuration](concepts.md)\n- [Scorers](scorers.md)\n- [Statistics and the CI gate](statistics.md)\n"
     "- [Dashboard](dashboard.md) · [Online eval](online.md) · [Judge calibration](calibration.md)\n"
     "- [Generating data and red-teaming](generate.md)\n- [Examples](examples.md) · [Python API](python-api.md)\n- [Comparison, what went wrong, limitations](honesty.md)")
page("concepts.md", "Concepts and configuration", how[:concepts_end].strip())
page("scorers.md", "Scorers", h3["Scorers"])
page("statistics.md", "Statistics and the CI gate", "## Regression caught in CI (demo PR)\n\n" + h3["Regression caught in CI (demo PR)"],
     "## Are the statistics honest?\n\n" + h3["Are the statistics honest?"], "## CI in other repositories\n\n" + h3["CI in other repositories"])
page("dashboard.md", "Dashboard", h3["Dashboard"])
page("online.md", "Online eval from production traces", h3["Online eval from production traces"])
page("calibration.md", "Judge calibration", h3["Judge calibration"])
page("generate.md", "Generating data and red-teaming", "## Growing a dataset\n\n" + h3["Growing a dataset"],
     "## Red-teaming your own system\n\n" + h3["Red-teaming your own system"])
page("python-api.md", "Python API", h3["Python API"])
page("honesty.md", "Comparison, what went wrong, limitations", "## Compared with existing tools\n\n" + h2["Compared with existing tools"],
     "## What went wrong\n\n" + h2["What went wrong"], "## Known limitations\n\n" + h2["Known limitations"])
print(sorted(p.name for p in Path("docs").glob("*.md")))
