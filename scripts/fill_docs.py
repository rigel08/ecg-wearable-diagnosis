"""Render docs from templates: every {{ expression }} is evaluated against results/*.json.

    python scripts/fill_docs.py            # docs/templates/X.md -> X.md (repo root)

Numbers in the published docs therefore come straight from the saved results; nothing is typed by
hand. Templates live in docs/templates/.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

R = ROOT / "results"


def load(n):
    p = R / n
    return json.loads(p.read_text()) if p.exists() else {}


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def ci(c):
    return f"{c[0]:.3f}-{c[1]:.3f}"


def d3(x):
    return f"{x:+.3f}"


def dci(d):
    return f"{d['delta']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"


def pct(x, nd=0):
    return f"{x * 100:.{nd}f}%"


def table(section):
    """Copy one '## ' or '### ' section body from results/TABLES.md."""
    t = (R / "TABLES.md").read_text()
    m = re.search(r"^#{2,3} " + re.escape(section) + r".*?\n(.*?)(?=^#{2,3} |\Z)", t, re.S | re.M)
    return m.group(1).strip() if m else f"(table '{section}' not available)"


def cond(name, key="1-leadI"):
    a = load("lead_ablation.json")
    return next(r for r in a["conditions_dedicated"] if r["condition"] == name)


CTX = dict(m=load("main_results.json"), a=load("lead_ablation.json"), cf=load("calibration_fairness.json"),
           rb=load("robustness.json"), ex=load("explainability.json"), g=load("external_georgia.json"),
           s=load("data_stats.json"), C=C, f3=f3, f2=f2, ci=ci, d3=d3, dci=dci, pct=pct, table=table, cond=cond,
           round=round, len=len, max=max, min=min, sorted=sorted)


def render(text):
    return re.sub(r"\{\{(.+?)\}\}", lambda mt: str(eval(mt.group(1), CTX)), text, flags=re.S)


def main():
    tdir = ROOT / "docs" / "templates"
    for t in sorted(tdir.glob("*.md")):
        (ROOT / t.name).write_text(render(t.read_text()))
        print("rendered", t.name)


if __name__ == "__main__":
    main()
