"""Guards on the saved results: internal consistency, and "no invented numbers" in the docs.

Every 3-decimal number (0.xxx) written in README.md, REPORT.md and MODEL_CARD.md must appear,
after rounding, somewhere in results/*.json. Skipped until the experiments have been run.
"""
import json
import re

import numpy as np
import pytest

from src import config as C

MAIN = C.RESULTS / "main_results.json"
pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="run the experiments first")


def all_numbers():
    vals = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            vals.add(round(float(o), 3))
            vals.add(round(abs(float(o)), 3))
    for p in C.RESULTS.glob("*.json"):
        walk(json.loads(p.read_text()))
    for p in (C.RESULTS / "runs").glob("*.json"):
        walk(json.loads(p.read_text()))
    return vals


@pytest.mark.parametrize("doc", ["README.md", "REPORT.md", "MODEL_CARD.md"])
def test_every_three_decimal_number_in_docs_comes_from_results(doc):
    path = C.ROOT / doc
    if not path.exists():
        pytest.skip(f"{doc} not written yet")
    known = all_numbers()
    text = path.read_text()
    found = [float(x) for x in re.findall(r"(?<![\d.])(0\.\d{3})(?!\d)", text)]
    missing = sorted({x for x in found if round(x, 3) not in known})
    assert not missing, f"{doc} contains numbers not found in results/*.json: {missing}"


def test_main_model_chosen_on_validation_not_test():
    m = json.loads(MAIN.read_text())
    v = m["val_macro_auc_by_arch"]
    assert m["main_arch"] == max(v, key=v.get)


def test_confidence_intervals_contain_point_estimates():
    m = json.loads(MAIN.read_text())
    t = m["main"]["test"]
    assert t["macro_ci"][0] <= t["macro"] <= t["macro_ci"][1]
    for c, r in t["per_class"].items():
        assert r["ci"][0] <= r["auc"] <= r["ci"][1], c


def test_ablation_has_every_lead_set():
    p = C.RESULTS / "lead_ablation.json"
    if not p.exists():
        pytest.skip("ablation not run")
    a = json.loads(p.read_text())
    assert set(a["configs"]) == set(C.LEAD_SET_ORDER)
    # zeroing leads on the full-lead config must reproduce the reference exactly
    assert a["configs"]["12"]["zero_out"]["delta_vs_12"]["delta"] == pytest.approx(0, abs=1e-9)


def test_temperature_scaling_reported_and_positive():
    p = C.RESULTS / "calibration_fairness.json"
    if not p.exists():
        pytest.skip("calibration not run")
    cf = json.loads(p.read_text())
    assert cf["temperature"] > 0
    assert 0.05 <= cf["selective_prediction"]["referred_fraction"] <= 0.2
