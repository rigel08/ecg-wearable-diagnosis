"""Draw a 12-lead ECG with a saliency overlay (used by the explainability figures and the demo)."""
import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def plot_ecg(x, sal=None, fs=100, title="", fig=None, leads=LEADS, cmap="Reds"):
    """x: (T, n_leads) in mV. sal: (T, n_leads) non-negative saliency, or (T,) for a time-only map
    such as 1D Grad-CAM. Layout: limb leads left column, chest leads right column (as on paper)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    n = x.shape[1]
    rows = int(np.ceil(n / 2)) if n > 1 else 1
    cols = 2 if n > 1 else 1
    if fig is None:
        fig = plt.figure(figsize=(12, 1.25 * rows + 0.6))
    axes = fig.subplots(rows, cols, squeeze=False, sharex=True)
    t = np.arange(x.shape[0]) / fs
    if sal is not None:
        s = np.asarray(sal, dtype=float)
        s = s / (np.percentile(s, 99.5) + 1e-9)
        s = np.clip(s, 0, 1)
    for i in range(rows * cols):
        ax = axes[i % rows, i // rows]
        if i >= n:
            ax.axis("off")
            continue
        y = x[:, i]
        # ECG paper grid: 0.2 s and 0.5 mV major lines
        ax.set_xticks(np.arange(0, t[-1] + 0.01, 0.2), minor=False)
        ax.grid(True, which="major", color="#f4c7c3", lw=0.5)
        ax.tick_params(labelbottom=(i % rows == rows - 1), labelleft=False, length=0)
        if sal is not None:
            w = s if s.ndim == 1 else s[:, i]
            pts = np.stack([t, y], 1)
            segs = np.stack([pts[:-1], pts[1:]], 1)
            ax.plot(t, y, color="#bbbbbb", lw=0.7)
            lc = LineCollection(segs, cmap=cmap, norm=plt.Normalize(0, 1), lw=2.2)
            lc.set_array((w[:-1] + w[1:]) / 2)
            lc.set_alpha(np.clip((w[:-1] + w[1:]) / 2 * 1.5, 0.05, 1))
            ax.add_collection(lc)
        else:
            ax.plot(t, y, color="k", lw=0.8)
        ax.text(0.005, 0.85, leads[i], transform=ax.transAxes, fontsize=9, fontweight="bold")
        lo, hi = np.percentile(y, [0.5, 99.5])
        pad = max(0.3, 0.15 * (hi - lo))
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, t[-1])
    for ax in axes[-1]:
        ax.set_xticks(np.arange(0, t[-1] + 0.01, 1.0))
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("seconds", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
