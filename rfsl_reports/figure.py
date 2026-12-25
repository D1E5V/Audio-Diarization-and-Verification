"""Three-panel question/control comparison in the organization's reference layout."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from matplotlib.patheffects import Normal, Stroke

from .audio import SR_LPC
from .formants import analyse

INK = "#222222"
TRACKS = ["#00e5ff", "#ffffff", "#7cfc00", "#ff8cff"]      # drawn over the dark spectrogram


def _panel(axes, y, title, anchor, rows, band):
    dense = analyse(y, step_samples=5)          # fine step for drawing only
    dur = len(y) / SR_LPC
    wave, spec, energy = axes
    wave.plot(np.arange(len(y)) / SR_LPC, y, color="#1f7a8c", lw=0.5)
    wave.set_title(f"{title}: {dense['frames']} frames", loc="left", fontsize=8, color=INK, weight="bold")
    lim = max(0.05, 1.1 * np.abs(y).max())
    wave.set_ylim(-lim, lim)

    win = 55                                    # 5 ms window = wideband
    pad = np.pad(y, win // 2)
    fr = np.lib.stride_tricks.sliding_window_view(pad, win)[::11] * np.hamming(win)
    db = 20 * np.log10(np.abs(np.fft.rfft(fr, 512, axis=1)) + 1e-6)
    top = np.percentile(db, 99.5)
    spec.imshow(db.T, origin="lower", aspect="auto", cmap="inferno", vmin=top - 60, vmax=top,
                extent=[0, dur, 0, SR_LPC / 2], interpolation="bilinear")
    spec.set_ylim(0, 5000)
    for k in range(4):
        f = np.where(dense["F"][:, k] < 0.92 * band, dense["F"][:, k], np.nan)
        spec.plot(dense["time"], f, color=TRACKS[k], lw=1.2, label=f"F{k + 1}",
                  path_effects=[Stroke(linewidth=2.2, foreground="black"), Normal()])
        if rows[k]["hz"]:
            spec.axhline(rows[k]["hz"], color="white", lw=0.5, ls="--", alpha=0.6)
    spec.legend(fontsize=5, loc="upper right", facecolor="black", labelcolor="white", framealpha=0.6)

    e = dense["energy"] / (dense["energy"].max() + 1e-12)
    bw = np.nanmean(np.where(np.isnan(dense["B"]).all(1)[:, None], 0, dense["B"]), axis=1)
    bw = bw / (np.percentile(bw, 99) + 1e-9)
    energy.fill_between(dense["time"], e, color="#2e9e55", alpha=0.35)
    energy.plot(dense["time"], e, color="#1b7a3a", lw=1.1, label="Energy")
    energy.plot(dense["time"], bw.clip(0, 1), color="#d2691e", lw=0.8, ls="--", label="BW Mean")
    energy.set_ylim(0, 1.1)
    energy.set_xlabel("Time (s) - Anchor Centered", fontsize=7, color=INK)
    energy.legend(fontsize=5, loc="upper right", facecolor="white", labelcolor=INK, framealpha=0.8)
    for ax, label in zip(axes, ("Amplitude", "Hz (0-5k)", "Energy / BW")):
        ax.axvline(anchor, color="white" if ax is spec else INK, lw=1.2)
        ax.set_xlim(0, dur)
        ax.set_ylabel(label, fontsize=7, color=INK)
        ax.tick_params(colors=INK, labelsize=6)
        for s in ax.spines.values():
            s.set_color("#999999")


def draw(path, yq, yc, result, band_q, band_c):
    fig, axes = plt.subplots(3, 2, figsize=(10, 4.4), facecolor="white", gridspec_kw={"hspace": 0.38, "wspace": 0.16})
    _panel(axes[:, 0], yq, "QUESTION", result["anchor_question_s"], result["question"], band_q)
    _panel(axes[:, 1], yc, "CONTROL", result["anchor_control_s"], result["control"], band_c)
    fig.savefig(path, dpi=170, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
