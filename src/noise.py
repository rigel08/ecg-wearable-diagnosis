"""Synthetic, physiologically motivated ECG corruptions. All work on raw signals in mV, shape (N, T, 12).

* baseline wander: slow drift from breathing and body movement (0.05-0.5 Hz)
* EMG: muscle tremor, broadband noise (here 5-50 Hz, the band visible at 100 Hz sampling)
* powerline: mains hum at 50 Hz (+-0.5 Hz). At 100 Hz sampling 50 Hz sits exactly at the Nyquist
  frequency, so this is the worst case of hum that leaked past the recorder's filter.
* lead disconnection: an electrode falls off and the lead reads a flat 0 mV line
* arm-lead reversal: left and right arm electrodes swapped, a common real-world error
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import config as C


def snr_db(signal, noise):
    s = signal - signal.mean(axis=1, keepdims=True)
    return 10 * np.log10(np.mean(s ** 2) / np.mean(noise ** 2))


def baseline_wander(n, rng, T=C.SIG_LEN, fs=C.FS, leads=12):
    t = np.arange(T) / fs
    out = np.zeros((n, T, leads), dtype=np.float32)
    for _ in range(3):
        f = rng.uniform(0.05, 0.5, size=(n, 1, 1))
        ph = rng.uniform(0, 2 * np.pi, size=(n, 1, leads))   # each lead drifts with its own phase
        a = rng.uniform(0.5, 1.0, size=(n, 1, leads))
        out += a * np.sin(2 * np.pi * f * t[None, :, None] + ph)
    return out


_SOS_EMG = butter(4, 5, btype="highpass", fs=C.FS, output="sos")


def emg(n, rng, T=C.SIG_LEN, leads=12):
    return sosfiltfilt(_SOS_EMG, rng.normal(size=(n, T, leads)), axis=1).astype(np.float32)


def powerline(n, rng, T=C.SIG_LEN, fs=C.FS, leads=12):
    t = np.arange(T) / fs
    f = rng.uniform(49.5, 50.5, size=(n, 1, 1))
    ph = rng.uniform(0, 2 * np.pi, size=(n, 1, 1))
    gain = rng.uniform(0.5, 1.0, size=(n, 1, leads))           # coupling differs per lead
    return (gain * np.sin(2 * np.pi * f * t[None, :, None] + ph)).astype(np.float32)


GENERATORS = {"baseline_wander": baseline_wander, "emg": emg, "powerline": powerline}


def add_noise(x, kind, snr, rng):
    """Add noise of one kind, scaled per record so that the record's SNR equals `snr` dB."""
    noise = GENERATORS[kind](len(x), rng, T=x.shape[1], leads=x.shape[2])
    out = np.empty_like(x)
    for i in range(len(x)):
        s = x[i] - x[i].mean(axis=0, keepdims=True)
        ps, pn = np.mean(s ** 2), np.mean(noise[i] ** 2)
        out[i] = x[i] + noise[i] * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    return out


def disconnect_leads(x, leads):
    out = x.copy()
    out[..., [C.LEADS.index(l) for l in leads]] = 0.0
    return out


def swap_arm_leads(x):
    """Left/right arm electrode reversal: I -> -I, II <-> III, aVR <-> aVL; aVF and V1-V6 unchanged."""
    L = {n: i for i, n in enumerate(C.LEADS)}
    out = x.copy()
    out[..., L["I"]] = -x[..., L["I"]]
    out[..., L["II"]], out[..., L["III"]] = x[..., L["III"]], x[..., L["II"]]
    out[..., L["aVR"]], out[..., L["aVL"]] = x[..., L["aVL"]], x[..., L["aVR"]]
    return out
