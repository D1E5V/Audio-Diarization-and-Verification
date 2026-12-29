"""LPC formant and bandwidth measurement at 11,025 Hz (spec step 10)."""
from itertools import combinations

import numpy as np

from .audio import SR_LPC

SETTINGS = {
    "sample_rate_hz": SR_LPC,
    "lpc_order": 12,              # spec: 10-12-14
    "pre_emphasis": 0.97,
    "window_ms": 25,
    "step_ms": 10,
    "nucleus_half_width_ms": 50,  # frames measured either side of the anchor
    "min_presence": 0.75,         # share of nucleus frames in which the formant must be found
    "max_spread": 0.10,           # median absolute deviation / frequency
    "max_bandwidth_hz": 500,
    "match_tolerance": [0.12, 0.08, 0.08, 0.08],     # F1 to F4: largest question/control difference, as a share of the mean
}
REFERENCE = np.array([500.0, 1550.0, 2550.0, 3650.0])
MAX_CAND = 6


def lpc_coefficients(frames, order):
    """Autocorrelation LPC (Levinson-Durbin) on many frames at once."""
    n = frames.shape[1]
    spec = np.fft.rfft(frames, 2 * n, axis=1)
    r = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :order + 1]
    r[:, 0] = r[:, 0] * (1 + 1e-9) + 1e-12
    a = np.zeros((len(frames), order + 1))
    a[:, 0] = 1
    err = r[:, 0].copy()
    for i in range(1, order + 1):
        k = -(a[:, :i] * r[:, i:0:-1]).sum(1) / err
        prev = a[:, :i + 1].copy()
        a[:, 1:i + 1] = prev[:, 1:i + 1] + k[:, None] * prev[:, i - 1::-1][:, :i]
        err *= 1 - k ** 2
    return a


def _candidates(a):
    order = a.shape[1] - 1
    comp = np.zeros((len(a), order, order))
    comp[:, 0] = -a[:, 1:]
    comp[:, np.arange(1, order), np.arange(order - 1)] = 1
    roots = np.linalg.eigvals(comp)
    freq = np.angle(roots) * SR_LPC / (2 * np.pi)
    bw = -np.log(np.abs(roots) + 1e-12) * SR_LPC / np.pi
    bad = (freq < 150) | (freq > 5200) | (bw > 900) | (bw <= 0)
    freq[bad] = np.inf
    idx = np.argsort(freq, axis=1)[:, :MAX_CAND]
    f = np.take_along_axis(freq, idx, 1)
    b = np.take_along_axis(bw, idx, 1)
    f[~np.isfinite(f)] = np.nan
    b[np.isnan(f)] = np.nan
    return f, b


def _assignments():
    """Every way to give up to 6 ordered peaks to F1..F4, any of which may be missing (-1)."""
    out = []
    for k in range(5):
        for slots in combinations(range(4), k):
            for cands in combinations(range(MAX_CAND), k):
                row = [-1] * 4
                for s, c in zip(slots, cands):
                    row[s] = c
                out.append(row)
    return np.array(out)


ASSIGN = _assignments()


def _track(f, b, scale, step_s):
    """Smoothest plausible F1-F4 path through the LPC peaks (Viterbi)."""
    ref = REFERENCE * scale
    n, keep = len(f), 24
    pick = np.where(ASSIGN[None] >= 0, f[:, ASSIGN.clip(0)], np.nan)          # frame x state x 4
    band = np.where(ASSIGN[None] >= 0, b[:, ASSIGN.clip(0)], np.nan)
    invalid = ((ASSIGN[None] >= 0) & np.isnan(pick)).any(2)
    local = np.where(np.isnan(pick), 1.1, np.abs(pick - ref) / 1000 + 0.8 * band / np.where(np.isnan(pick), 1, pick))
    local = local.sum(2)
    local[invalid] = np.inf
    top = np.argsort(local, axis=1)[:, :keep]
    weight = 1.0 * min(1.0, np.sqrt(step_s / 0.010)) * (0.010 / step_s) ** 0.5
    cost = local[0, top[0]]
    back = np.zeros((n, keep), int)
    lg = np.log2(np.where(np.isnan(pick), 1, pick))
    for t in range(1, n):
        p, c = pick[t - 1, top[t - 1]], pick[t, top[t]]
        both = ~np.isnan(p)[:, None] & ~np.isnan(c)[None]
        one = np.isnan(p)[:, None] ^ np.isnan(c)[None]
        jump = np.abs(lg[t - 1, top[t - 1]][:, None] - lg[t, top[t]][None])
        trans = (np.where(both, jump, 0) + 0.15 * one).sum(2) * weight
        total = cost[:, None] + trans
        back[t] = total.argmin(0)
        cost = total.min(0) + local[t, top[t]]
    path = np.empty(n, int)
    j = int(np.argmin(cost))
    for t in range(n - 1, -1, -1):
        path[t] = top[t, j]
        j = back[t, j]
    rows = np.arange(n)
    return pick[rows, path], band[rows, path]


def _voicing(y, centres):
    """Normalised autocorrelation peak (75-400 Hz) and energy at each frame centre."""
    half = int(0.020 * SR_LPC)
    pad = np.pad(y, half)
    fr = np.stack([pad[c:c + 2 * half] for c in centres])
    energy = np.sqrt((fr ** 2).mean(1))
    fr = (fr - fr.mean(1, keepdims=True)) * np.hanning(2 * half)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 4 * half, axis=1)) ** 2, axis=1)
    w = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(2 * half), 4 * half)) ** 2)
    lo, hi = SR_LPC // 400, SR_LPC // 75
    r = ac[:, lo:hi] / w[lo:hi] * w[0] / (ac[:, :1] + 1e-12)
    lag = lo + r.argmax(1)
    return r.max(1), SR_LPC / lag, energy


def analyse(y, step_samples=None, order=None):
    """Formant tracks of one clue word sampled at 11,025 Hz."""
    win = round(SETTINGS["window_ms"] / 1000 * SR_LPC)
    step = step_samples or round(SETTINGS["step_ms"] / 1000 * SR_LPC)
    if len(y) < win + step:
        y = np.pad(y, (0, win + step - len(y)))
    pre = np.append(y[0], y[1:] - SETTINGS["pre_emphasis"] * y[:-1])
    frames = np.lib.stride_tricks.sliding_window_view(pre, win)[::step] * np.hamming(win)
    f, b = _candidates(lpc_coefficients(frames, order or SETTINGS["lpc_order"]))
    centres = np.arange(len(frames)) * step + win // 2
    voicing, f0, energy = _voicing(y, centres)
    # Vocal tract length differs between speakers; use the scale that fits this word best.
    best = None
    for scale in (0.95, 1.03, 1.12):
        F, B = _track(f[::max(1, len(f) // 60)], b[::max(1, len(f) // 60)], scale, 0.010)
        misfit = np.nansum(np.abs(F - REFERENCE * scale) / 1000) + 1.1 * np.isnan(F).sum()
        if best is None or misfit < best[0]:
            best = (misfit, scale)
    F, B = _track(f, b, best[1], step / SR_LPC)
    return {"time": centres / SR_LPC, "F": F, "B": B, "energy": energy, "voicing": voicing, "f0": f0,
            "voiced": (voicing > 0.35) & (energy > 0.1 * energy.max()), "frames": len(frames)}


def _shape_features(y, centres):
    """Coarse spectral shape used only to line the two words up in time."""
    win = 276
    pad = np.pad(y, win // 2)
    fr = np.stack([pad[c:c + win] for c in centres]) * np.hamming(win)
    p = np.abs(np.fft.rfft(fr, 512, axis=1)) ** 2
    mel = lambda x: 2595 * np.log10(1 + x / 700)
    edges = 700 * (10 ** (np.linspace(mel(100), mel(3400), 22) / 2595) - 1)
    bins = np.fft.rfftfreq(512, 1 / SR_LPC)
    bank = np.stack([np.clip(np.minimum((bins - a) / (b - a), (c - bins) / (c - b)), 0, None)
                     for a, b, c in zip(edges, edges[1:], edges[2:])])
    logmel = np.log(p @ bank.T + 1e-10)
    k = np.arange(20)
    dct = np.cos(np.pi / 20 * (k + 0.5)[None] * np.arange(1, 13)[:, None])
    c = logmel @ dct.T
    return (c - c.mean(0)) / (c.std(0) + 1e-6)


def anchor_pair(yq, q, yc, c):
    """The same vowel in both words: align them, then take the strongest voiced aligned point."""
    cent = lambda a: np.round(a["time"] * SR_LPC).astype(int)
    loud = lambda a: np.log(a["energy"] / (a["energy"].max() + 1e-12) + 0.03)[:, None]
    A = np.hstack([_shape_features(yq, cent(q)), 1.5 * loud(q), 2.0 * q["voiced"][:, None]])
    B = np.hstack([_shape_features(yc, cent(c)), 1.5 * loud(c), 2.0 * c["voiced"][:, None]])
    D = np.sqrt(((A[:, None] - B[None]) ** 2).sum(2))
    n, m = D.shape
    C = np.full((n + 1, m + 1), np.inf)
    C[0, 0] = 0
    for i in range(n):
        for j in range(m):
            C[i + 1, j + 1] = D[i, j] + min(C[i, j], C[i, j + 1], C[i + 1, j])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda ij: C[ij])
    smooth = lambda x: np.convolve(x / (x.max() + 1e-12), np.ones(5) / 5, "same")
    eq, ec = smooth(q["energy"] * q["voiced"]), smooth(c["energy"] * c["voiced"])
    i, j = max(path, key=lambda ij: min(eq[ij[0]], ec[ij[1]]))
    return i, j


def measure(track, anchor, band_limit_hz):
    """F1-F4 and B1-B4 at the vowel nucleus, with a verdict on whether each is reliable."""
    half = round(SETTINGS["nucleus_half_width_ms"] / SETTINGS["step_ms"])
    lo, hi = max(0, anchor - half), min(len(track["F"]), anchor + half + 1)
    use = np.arange(lo, hi)[track["voiced"][lo:hi]]
    rows = []
    for k in range(4):
        f, b = track["F"][use, k], track["B"][use, k]
        ok = ~np.isnan(f)
        row = {"formant": f"F{k + 1}", "hz": None, "bandwidth_hz": None, "stable": False, "reason": ""}
        if len(use) < 3:
            row["reason"] = "too little voiced sound"
        elif ok.mean() < 0.5:
            row["reason"] = "not found"
        elif np.median(f[ok]) > 0.92 * band_limit_hz:
            row["reason"] = f"above the recording's usable band ({band_limit_hz:.0f} Hz)"
        else:
            hz, bw = float(np.median(f[ok])), float(np.median(b[ok]))
            row.update(hz=round(hz), bandwidth_hz=round(bw))
            spread = float(np.median(np.abs(f[ok] - hz))) / hz
            if ok.mean() < SETTINGS["min_presence"]:
                row["reason"] = "track is broken"
            elif spread > SETTINGS["max_spread"]:
                row["reason"] = "track is unsteady"
            elif bw > SETTINGS["max_bandwidth_hz"]:
                row["reason"] = "bandwidth too wide"
            else:
                row["stable"] = True
        rows.append(row)
    return rows


def compare(question, control):
    """Tick rule for the formant history sheet: stable in both, and close in frequency."""
    out = []
    for q, c, most in zip(question, control, SETTINGS["match_tolerance"]):
        reason, tick = "", False
        if not q["stable"]:
            reason = "question: " + q["reason"]
        elif not c["stable"]:
            reason = "control: " + c["reason"]
        else:
            diff = abs(q["hz"] - c["hz"]) / ((q["hz"] + c["hz"]) / 2)
            tick = diff <= most
            reason = "" if tick else f"differs by {diff:.0%}"
        out.append({"formant": q["formant"], "tick": tick, "reason": reason})
    return out


def compare_word(yq, yc, band_q, band_c):
    q, c = analyse(yq), analyse(yc)
    i, j = anchor_pair(yq, q, yc, c)
    mq, mc = measure(q, i, band_q), measure(c, j, band_c)
    return {"question": mq, "control": mc, "history": compare(mq, mc),
            "anchor_question_s": float(q["time"][i]), "anchor_control_s": float(c["time"][j])}
