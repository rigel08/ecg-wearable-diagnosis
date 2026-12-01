"""Unit tests that need no downloaded data (fast, run anywhere)."""
import numpy as np
import pytest
import torch

from src import config as C
from src import metrics as M
from src import models
from src.data import age_band, label_matrix, patient_overlap, split_indices, superclasses
from src.noise import add_noise, baseline_wander, emg, powerline, snr_db, disconnect_leads, swap_arm_leads
from src.train import windows


# ---------- labels and splits ----------
def test_superclass_mapping_ignores_nondiagnostic():
    code2class = {"IMI": "MI", "NDT": "STTC", "NORM": "NORM"}
    assert superclasses({"IMI": 100.0, "SR": 0.0, "NDT": 50.0}, code2class) == ["MI", "STTC"]
    assert superclasses({"SR": 0.0, "LVOLT": 0.0}, code2class) == []


def test_label_matrix_multilabel():
    y = label_matrix([["NORM"], ["MI", "CD"], []])
    assert y.shape == (3, 5)
    assert y[1].tolist() == [0, 1, 0, 1, 0]
    assert y[2].sum() == 0


def test_split_indices_use_official_folds():
    folds = np.array([1, 2, 8, 9, 10, 10, 3])
    tr, va, te = split_indices(folds)
    assert set(folds[tr]) <= set(C.TRAIN_FOLDS)
    assert (folds[va] == 9).all() and (folds[te] == 10).all()
    assert len(tr) + len(va) + len(te) == len(folds)


def test_patient_overlap_detects_leak():
    patients = np.array([1, 2, 3, 3])
    assert patient_overlap(patients, [0, 2], [3]) == {3}
    assert patient_overlap(patients, [0, 1], [2, 3]) == set()


def test_age_band_handles_anonymised_ages():
    assert age_band(25) == "0-39"
    assert age_band(65) == "60-79"
    assert age_band(300) == "80+"   # PTB-XL codes > 89 as 300


def test_lead_sets_are_subsets_and_ordered():
    for name, leads in C.LEAD_SETS.items():
        assert set(leads) <= set(C.LEADS)
    sizes = [len(C.LEAD_SETS[k]) for k in C.LEAD_SET_ORDER]
    assert sizes == sorted(sizes, reverse=True)
    assert C.LEAD_SETS["1-leadI"] == ["I"]


# ---------- models ----------
@pytest.mark.parametrize("name", ["resnet1d_wang", "inception1d", "xresnet1d50"])
def test_models_output_shape_any_length(name):
    m = models.build(name, n_in=12).eval()
    for T in (250, 1000):
        assert m(torch.randn(2, 12, T)).shape == (2, 5)


def test_model_accepts_one_lead():
    m = models.build("resnet1d_wang", n_in=1).eval()
    assert m(torch.randn(3, 1, 250)).shape == (3, 5)


def test_windows_cover_record():
    x = np.arange(1000, dtype=np.float32)[None, :, None]
    w = windows(x, 250, 125)
    assert w.shape == (1, 7, 250, 1)
    assert w[0, -1, -1, 0] == 999 and w[0, 0, 0, 0] == 0


# ---------- metrics ----------
def test_perfect_and_random_auc():
    y = np.array([[0], [0], [1], [1]])
    assert M.macro_auc(y, np.array([[0.1], [0.2], [0.8], [0.9]])) == 1.0
    assert M.macro_auc(y, np.array([[0.9], [0.8], [0.2], [0.1]])) == 0.0


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 5))
    p = np.clip(y * 0.3 + rng.random((400, 5)) * 0.7, 0, 1)
    r = M.auc_with_ci(y, p, n_boot=200)
    assert r["macro_ci"][0] <= r["macro"] <= r["macro_ci"][1]


def test_youden_threshold_separates():
    y = np.array([[0], [0], [0], [1], [1]])
    p = np.array([[0.1], [0.2], [0.3], [0.7], [0.8]])
    th = M.youden_thresholds(y, p)
    s, sp = M.sens_spec(y, p, th)
    assert s[0] == 1 and sp[0] == 1


def test_ece_zero_when_calibrated_and_brier():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.5)
    assert M.ece(y, p) == pytest.approx(0.0)
    assert M.brier(y, p) == pytest.approx(0.25)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 5000)
    y = (rng.random(5000) < M.sigmoid(z)).astype(float)
    T = M.fit_temperature(y, z * 3)          # logits made 3x too confident
    assert 2.5 < T < 3.5


def test_temperature_does_not_change_auc():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, (300, 5))
    z = rng.normal(size=(300, 5)) + y
    assert M.macro_auc(y, M.sigmoid(z)) == pytest.approx(M.macro_auc(y, M.sigmoid(z / 2.7)))


def test_record_uncertainty_max_at_half():
    p = np.array([[0.5] * 5, [0.01] * 5])
    u = M.record_uncertainty(p)
    assert u[0] == pytest.approx(1.0) and u[1] < 0.1


# ---------- noise ----------
def test_noise_hits_requested_snr():
    rng = np.random.default_rng(0)
    t = np.arange(1000) / 100
    x = np.stack([np.sin(2 * np.pi * 1.2 * t)] * 12, axis=1)[None].astype(np.float32)
    for kind in C.NOISE_TYPES:
        for snr in (0, 12):
            xn = add_noise(x, kind, snr, rng)
            assert snr_db(x, xn - x) == pytest.approx(snr, abs=0.3)


def test_noise_generators_have_expected_spectrum():
    rng = np.random.default_rng(0)
    bw, mus, pl = baseline_wander(1, rng)[0, :, 0], emg(1, rng)[0, :, 0], powerline(1, rng)[0, :, 0]
    f = np.fft.rfftfreq(1000, 1 / 100)
    def dom(s):
        return f[np.argmax(np.abs(np.fft.rfft(s - s.mean())))]
    assert dom(bw) < 1.0            # baseline wander lives below 1 Hz
    assert dom(pl) > 39             # mains (aliased) near the top of the band
    spec = np.abs(np.fft.rfft(mus)) ** 2
    assert spec[f > 5].sum() > 0.8 * spec.sum()   # EMG is broadband, not low-frequency


def test_disconnect_and_arm_swap():
    x = np.random.default_rng(0).normal(size=(2, 1000, 12)).astype(np.float32)
    d = disconnect_leads(x, ["V1", "V2"])
    assert np.all(d[..., 6:8] == 0) and np.allclose(d[..., :6], x[..., :6])
    s = swap_arm_leads(x)
    L = {n: i for i, n in enumerate(C.LEADS)}
    assert np.allclose(s[..., L["I"]], -x[..., L["I"]])
    assert np.allclose(s[..., L["II"]], x[..., L["III"]])
    assert np.allclose(s[..., L["aVR"]], x[..., L["aVL"]])
