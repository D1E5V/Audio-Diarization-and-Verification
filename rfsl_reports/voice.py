"""Cosine similarity between voices with the project's ECAPA-TDNN model (ONNX copy, no PyTorch needed).

Three more models (WeSpeaker ResNet34, 3D-Speaker ERes2Net and ERes2NetV2) help to tell the speakers of one recording apart.
"""
import numpy as np

MIN_SECONDS = 2.0           # with less speech than this the voices are not compared
PART = 20.0                 # seconds; longer speech is measured in parts, so that memory does not grow with its length
MOST = 30                   # parts (10 minutes) are enough for a voice print; from longer speech they are taken evenly
N_FFT, HOP, MELS = 400, 160, 80


def _mel_bank():
    to_mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = 700 * (10 ** (np.linspace(to_mel(0), to_mel(8000), MELS + 2) / 2595) - 1)
    band = np.diff(hz)[:-1, None]
    slope = (np.linspace(0, 8000, N_FFT // 2 + 1)[None] - hz[1:-1, None]) / band
    return np.maximum(0, np.minimum(slope + 1, 1 - slope))


BANK = _mel_bank().T
WINDOW = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)


def features(y16):
    """80 log-mel energies per 10 ms, the same as the SpeechBrain front end the model was trained with."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y16, N_FFT // 2), N_FFT)[::HOP]
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    db = 10 * np.log10(np.maximum(power @ BANK, 1e-10))
    db = np.maximum(db, db.max() - 80)
    return (db - db.mean(0)).astype(np.float32)


class VoiceModel:
    def __init__(self, path, others=()):
        import onnxruntime as ort
        one_thread = ort.SessionOptions()                       # several pieces are measured at once instead
        one_thread.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), one_thread if others else None, providers=["CPUExecutionProvider"])
        self.others = []
        if others:
            import sherpa_onnx
            self.others = [sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(p), num_threads=1))
                           for p in others]

    def _one(self, y16):
        e = self.session.run(None, {"features": features(y16)[None]})[0].ravel()
        return e / np.linalg.norm(e)

    def embed(self, y16):
        """The ECAPA voice print, used for the match score."""
        return self._over_parts(y16, lambda part: [self._one(part)])[0]

    def prints(self, y16):
        """The voice prints of ECAPA, ResNet34 and ERes2Net, for the likelihood ratio. The first is the one of `embed`."""
        return self._over_parts(y16, lambda part: [self._one(part)] + [self._other(m, part) for m in self.others[:2]])

    @staticmethod
    def _over_parts(y16, measure):
        n = max(1, round(len(y16) / 16000 / PART))
        parts = np.array_split(y16, n)[::-(-n // MOST)]
        found = [measure(part) for part in parts]
        sums = [sum(f[m] * len(part) for f, part in zip(found, parts)) for m in range(len(found[0]))]
        return [e / np.linalg.norm(e) for e in sums]

    @staticmethod
    def _other(model, y16):
        s = model.create_stream()
        s.accept_waveform(16000, np.asarray(y16, np.float32))
        s.input_finished()
        e = np.array(model.compute(s))
        return e / np.linalg.norm(e)

    def together(self, y16):
        """The voice prints of all models side by side, used to tell the speakers of one recording apart."""
        prints = [self._one(y16)]
        prints += [self._other(model, y16) for model in self.others]
        return np.concatenate(prints) / len(prints) ** 0.5

    def quick(self, y16):
        """The voice prints of ResNet34 and ERes2Net side by side, for the many small steps of the second pass."""
        return np.concatenate([self._other(model, y16) for model in self.others[:2]]) / 2 ** 0.5


def cosine(a, b):
    return float(np.dot(a, b))
