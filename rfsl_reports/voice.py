"""Cosine similarity between two voices with the project's ECAPA-TDNN model (ONNX copy, no PyTorch needed)."""
import numpy as np

MATCH = 0.60                # this or more is a match; both limits are starting values, not calibrated on case recordings
NO_MATCH = 0.45             # below this is no match; between the two the examiner decides
MIN_SECONDS = 2.0           # with less speech than this the voices are not compared
N_FFT, HOP, MELS = 400, 160, 80


def _mel_bank():
    to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = 700 * (10 ** (np.linspace(to_mel(0), to_mel(8000), MELS + 2) / 2595) - 1)
    band = np.diff(hz)[:-1, None]
    slope = (np.linspace(0, 8000, N_FFT // 2 + 1)[None] - hz[1:-1, None]) / band
    return np.maximum(0, np.minimum(slope + 1, 1 - slope))


def features(y16):
    """80 log-mel energies per 10 ms, the same as the SpeechBrain front end the model was trained with."""
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y16, N_FFT // 2), N_FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    db = 10 * np.log10(np.maximum(power @ _mel_bank().T, 1e-10))
    db = np.maximum(db, db.max() - 80)
    return (db - db.mean(0)).astype(np.float32)


class VoiceModel:
    def __init__(self, path):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def embed(self, y16):
        e = self.session.run(None, {"features": features(y16)[None]})[0].ravel()
        return e / np.linalg.norm(e)


def cosine(a, b):
    return float(np.dot(a, b))
