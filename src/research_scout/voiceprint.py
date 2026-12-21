"""The voice check for jail mode: a voiceprint of the owner from his own calls (docs/guardian.md).

the owner asked (2026-12-21): "Can we add voice recognition?" Yes, as a second check beside the
code phrase, never as the key: cloned voices pass speaker verifiers far too often now. In one
2026 preprint, clones fooled an ECAPA-TDNN verifier set to 0.01% false accepts 43-83% of the
time, and clone detectors that scored under 1% error on familiar fakes rose to about 25% on
unseen synthesisers (arXiv 2601.02914). So a match labels a relay "verified" and a miss labels
it "voice not confirmed"; neither opens or closes anything.

**Model.** WeSpeaker's ResNet34 r-vector trained on VoxCeleb2 (CC-BY-4.0), as ONNX, run on the
phone service's CPU with onnxruntime: 80 log-mel filterbank features at 16 kHz, mean
normalised, in; a 256-number embedding out. Phone audio is 8 kHz, so it is upsampled; the
model was trained on wider-band speech, so scores run lower than on its benchmark, which is
why the threshold comes from the owner's own phone calls and not from the paper.

**Enrollment.** Only from calls that are the owner's: a talk call from his number, and only while
his `avatar-guardian` secret says `voice: true` and he has not sent /forgetvoice. Telnyx
records his side of the call as WAV (`recording_track: inbound`); the service downloads it into
memory, computes the embedding, deletes the recording at Telnyx, and keeps no audio. What is
kept: the last 20 embeddings and their mean, encrypted (AES-GCM, key derived from the Telnyx
key) at `guardian/voiceprint.bin` in the phone bucket.

**Threshold.** Each enrolled embedding scored against the mean of the others gives the spread
of the owner's own scores on phone audio; the threshold is their 5th percentile minus 0.05, clamped
to [0.30, 0.70]. It needs at least `MIN_ENROLL` calls with enough speech before it decides
anything.

**Other people.** A caller is compared only after saying the code phrase, that is, only when
claiming to be the owner, and the caller's embedding is discarded after one cosine. No stranger's
voice is ever enrolled or kept (Illinois BIPA, California's sensitive-personal-information
rules).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import math
import os
import wave
from dataclasses import dataclass, field
from typing import Any, Protocol

MODEL_PATH_ENV = "AVATAR_VOICE_MODEL"
DEFAULT_MODEL_PATH = "/app/models/voxceleb_resnet34_LM.onnx"
SAMPLE_RATE = 16000
MIN_SPEECH_SECONDS = 8.0  # less than this and the check says "too_short"
MIN_ENROLL = 3
KEEP = 20
THRESHOLD_FLOOR, THRESHOLD_CEIL = 0.30, 0.70


class Embedder(Protocol):
    def embed(self, samples: Any, rate: int) -> list[float]: ...


# ---- audio -----------------------------------------------------------------------------------


def read_wav(raw: bytes) -> tuple[Any, int]:
    """Mono float samples in int16 range, and the sample rate. Stereo is averaged."""
    import numpy as np

    with wave.open(io.BytesIO(raw)) as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        frames = w.readframes(n)
    if width == 2:
        x = np.frombuffer(frames, dtype="<i2").astype(np.float32)
    elif width == 1:  # 8-bit WAV is unsigned
        x = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) * 256.0
    else:
        raise ValueError(f"{width * 8}-bit WAV not supported")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def upsample(x: Any, rate: int, target: int = SAMPLE_RATE) -> Any:
    """Integer-factor upsampling (8 -> 16 kHz) with a windowed-sinc low-pass. Other rates fall
    back to linear interpolation, which is enough for a speaker embedding."""
    import numpy as np

    if rate == target:
        return x
    if target % rate == 0:
        f = target // rate
        up = np.zeros(len(x) * f, dtype=np.float32)
        up[::f] = x * f
        taps = 63
        n = np.arange(taps) - (taps - 1) / 2
        h = np.sinc(n / f) / f * np.hamming(taps)
        h /= h.sum() / 1.0
        return np.convolve(up, h * 1.0, mode="same").astype(np.float32)
    t_old = np.arange(len(x)) / rate
    t_new = np.arange(int(len(x) * target / rate)) / target
    return np.interp(t_new, t_old, x).astype(np.float32)


def _mel(hz: Any) -> Any:
    import numpy as np

    return 1127.0 * np.log(1.0 + hz / 700.0)


def mel_banks(n_mels: int = 80, n_fft: int = 512, rate: int = SAMPLE_RATE) -> Any:
    """Kaldi's triangular mel filters (low 20 Hz, high Nyquist), on the power spectrum bins."""
    import numpy as np

    lo, hi = _mel(np.array(20.0)), _mel(np.array(rate / 2))
    centers = np.linspace(lo, hi, n_mels + 2)
    bins = _mel(np.arange(n_fft // 2 + 1) * rate / n_fft)
    banks = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, mid, right = centers[m], centers[m + 1], centers[m + 2]
        up = (bins - left) / (mid - left)
        down = (right - bins) / (right - mid)
        banks[m] = np.maximum(0.0, np.minimum(up, down))
    return banks


def fbank(x: Any, rate: int = SAMPLE_RATE, n_mels: int = 80) -> Any:
    """Kaldi-style log mel filterbank: 25 ms frames every 10 ms, DC removed, pre-emphasis
    0.97, Povey window, 512-point power spectrum, no dither. Shape (frames, n_mels)."""
    import numpy as np

    flen, shift, n_fft = int(0.025 * rate), int(0.010 * rate), 512
    if len(x) < flen:
        return np.zeros((0, n_mels), dtype=np.float32)
    n = 1 + (len(x) - flen) // shift
    idx = np.arange(flen)[None, :] + shift * np.arange(n)[:, None]
    frames = x[idx].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] -= 0.97 * frames[:, 0]
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(flen) / (flen - 1))) ** 0.85
    spec = np.abs(np.fft.rfft(frames * window, n=n_fft)) ** 2
    feats = np.log(np.maximum(spec @ mel_banks(n_mels, n_fft, rate).T, np.finfo(float).eps))
    return feats.astype(np.float32)


def speech_frames(feats: Any) -> Any:
    """A simple energy gate: frames well above the quietest fifth. Telephone silence and the
    line's hiss stay out of the embedding."""
    import numpy as np

    if len(feats) == 0:
        return feats
    energy = feats.mean(axis=1)
    floor = np.percentile(energy, 20)
    keep = energy > floor + 1.5
    return feats[keep]


class OnnxEmbedder:
    """WeSpeaker ResNet34 (ONNX). Loaded once, on first use."""

    def __init__(self, path: str | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self._sess = ort.InferenceSession(
            path or os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._input = self._sess.get_inputs()[0].name

    def embed(self, samples: Any, rate: int) -> list[float]:
        import numpy as np

        feats = speech_frames(fbank(upsample(samples, rate)))
        feats = feats - feats.mean(axis=0, keepdims=True)
        out = self._sess.run(None, {self._input: feats[None, :, :].astype(np.float32)})[0]
        return [float(v) for v in np.asarray(out).reshape(-1)]


def model_available() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return os.path.exists(os.environ.get(MODEL_PATH_ENV, DEFAULT_MODEL_PATH))


def speech_seconds(samples: Any, rate: int) -> float:
    return len(speech_frames(fbank(upsample(samples, rate)))) * 0.010


# ---- the voiceprint --------------------------------------------------------------------------


def _unit(v: list[float]) -> list[float]:
    n = math.sqrt(sum(a * a for a in v)) or 1.0
    return [a / n for a in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(_unit(a), _unit(b), strict=True))


def _mean(vs: list[list[float]]) -> list[float]:
    return [sum(col) / len(vs) for col in zip(*vs, strict=True)]


def quantile(values: list[float], q: float) -> float:
    xs = sorted(values)
    h = (len(xs) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


@dataclass
class Voiceprint:
    embeddings: list[list[float]] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def enrolled(self) -> bool:
        return len(self.embeddings) >= MIN_ENROLL

    def mean(self) -> list[float]:
        return _mean([_unit(e) for e in self.embeddings])

    def add(self, emb: list[float], seconds: float) -> None:
        self.embeddings = [*self.embeddings, emb][-KEEP:]
        self.seconds += seconds

    def genuine_scores(self) -> list[float]:
        """Leave one out: each enrolled call against the mean of the others."""
        out = []
        for i, e in enumerate(self.embeddings):
            rest = [_unit(x) for j, x in enumerate(self.embeddings) if j != i]
            if rest:
                out.append(cosine(e, _mean(rest)))
        return out

    def threshold(self) -> float:
        scores = self.genuine_scores()
        if not scores:
            return THRESHOLD_CEIL
        return min(max(quantile(scores, 0.05) - 0.05, THRESHOLD_FLOOR), THRESHOLD_CEIL)

    def verify(self, emb: list[float]) -> tuple[str, float, float]:
        if not self.enrolled:
            return "not_enrolled", 0.0, 0.0
        score, thr = cosine(emb, self.mean()), self.threshold()
        return ("match" if score >= thr else "no_match"), round(score, 3), round(thr, 3)


def _key(secret: str) -> bytes:
    return hmac.new(secret.encode(), b"avatar-voiceprint", hashlib.sha256).digest()


def seal(vp: Voiceprint, secret: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    nonce = os.urandom(12)
    data = json.dumps({"embeddings": vp.embeddings, "seconds": vp.seconds}).encode()
    return base64.b64encode(nonce + AESGCM(_key(secret)).encrypt(nonce, data, b"voiceprint"))


def unseal(raw: bytes | None, secret: str) -> Voiceprint:
    """The voiceprint, or an empty one if there is none or it cannot be read (a rotated
    Telnyx key means enrolling again)."""
    if not raw:
        return Voiceprint()
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        blob = base64.b64decode(raw)
        data = json.loads(AESGCM(_key(secret)).decrypt(blob[:12], blob[12:], b"voiceprint"))
        return Voiceprint([list(map(float, e)) for e in data["embeddings"]], float(data["seconds"]))
    except Exception:  # noqa: BLE001 - unreadable is the same as none
        return Voiceprint()


def check(raw_wav: bytes, vp: Voiceprint, embedder: Embedder) -> dict[str, Any]:
    """Compare one recording of a caller with the voiceprint. The embedding is not returned."""
    samples, rate = read_wav(raw_wav)
    secs = speech_seconds(samples, rate)
    if secs < MIN_SPEECH_SECONDS:
        return {"result": "too_short", "speech_s": round(secs, 1)}
    if not vp.enrolled:
        return {"result": "not_enrolled", "speech_s": round(secs, 1)}
    result, score, thr = vp.verify(embedder.embed(samples, rate))
    return {"result": result, "score": score, "threshold": thr, "speech_s": round(secs, 1)}


def enroll(raw_wav: bytes, vp: Voiceprint, embedder: Embedder) -> tuple[bool, str]:
    samples, rate = read_wav(raw_wav)
    secs = speech_seconds(samples, rate)
    if secs < MIN_SPEECH_SECONDS:
        return False, f"too little speech ({secs:.0f} s)"
    vp.add(embedder.embed(samples, rate), secs)
    return True, f"enrolled ({len(vp.embeddings)} calls, {vp.seconds:.0f} s)"
