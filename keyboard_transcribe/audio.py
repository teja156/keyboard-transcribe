"""Audio loading, keystroke (onset) detection and feature extraction."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal
from scipy.io import wavfile

SR = 44100

# Feature window around each keystroke onset. Stored in the model file so that
# decoding always uses the settings the model was trained with.
# The window is short on purpose: 40 ms holds the press click itself, while a
# longer one also catches room echo and the next key in fast typing, which
# differ between recordings (same accuracy held-out, far better on OBS video).
FEAT = dict(pre=0.005, post=0.040, n_fft=512, hop=128, n_mels=48, fmin=100.0, fmax=16000.0)

_ONSET_FFT = 256
_ONSET_HOP = 64


def load_audio(path, sr: int = SR) -> np.ndarray:
    """Decode any audio/video file to mono float32 at `sr` using ffmpeg."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {path}: {out.stderr.decode(errors='replace').strip()}")
    x = np.frombuffer(out.stdout, dtype=np.float32).copy()
    if len(x) == 0:
        raise RuntimeError(f"No audio stream found in {path}")
    return x


def save_wav(path, x: np.ndarray, sr: int = SR) -> None:
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def highpass(x: np.ndarray, sr: int, fc: float = 300.0) -> np.ndarray:
    sos = signal.butter(4, fc, btype="highpass", fs=sr, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def _band_power(x: np.ndarray, sr: int, n_bands: int = 20) -> np.ndarray:
    """Power in log-spaced bands, shape (bands, frames). Chunked to bound memory."""
    n_fft, hop = _ONSET_FFT, _ONSET_HOP
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    edges = np.geomspace(300.0, min(16000.0, sr / 2), n_bands + 1)
    bands = [np.where((freqs >= lo) & (freqs < hi))[0] for lo, hi in zip(edges[:-1], edges[1:])]
    bands = [b for b in bands if len(b)]
    win = signal.get_window("hann", n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    out = np.empty((len(bands), max(n_frames, 0)), np.float32)
    for a in range(0, n_frames, 20000):
        b = min(a + 20000, n_frames)
        seg = x[a * hop:(b - 1) * hop + n_fft]
        frames = sliding_window_view(seg, n_fft)[::hop]
        power = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
        for j, idx in enumerate(bands):
            out[j, a:b] = power[:, idx].sum(1)
    return out


def onset_envelope(x: np.ndarray, sr: int):
    """Spectral-flux style envelope (mean dB rise across bands) and frame times."""
    bp = _band_power(x, sr)
    if bp.shape[1] < 8:
        return np.zeros(0, np.float32), np.zeros(0)
    # Floor 40 dB under the loud transients so quiet background does not flicker.
    floor = 1e-4 * np.percentile(bp, 99.9, axis=1, keepdims=True) + 1e-12
    db = 10 * np.log10(bp + floor)
    lag = 3
    flux = np.maximum(db[:, lag:] - db[:, :-lag], 0).mean(0)
    flux = np.concatenate([np.zeros(lag, np.float32), flux])
    times = (np.arange(len(flux)) * _ONSET_HOP + _ONSET_FFT / 2) / sr
    return flux, times


def _refine(xh: np.ndarray, sr: int, t: float) -> int:
    """Snap a coarse onset time to the sample where the transient starts."""
    c = int(t * sr)
    a, b = max(0, c - int(0.008 * sr)), min(len(xh), c + int(0.008 * sr))
    seg = np.abs(xh[a:b])
    if len(seg) == 0 or seg.max() <= 0:
        return c
    return a + int(np.argmax(seg >= 0.5 * seg.max()))


def detect_onsets(x: np.ndarray, sr: int = SR, sensitivity: float = 1.0,
                  min_gap: float = 0.045, top_n: int | None = None):
    """Find keystroke-like transients.

    Returns (onset_samples, strengths). With `top_n`, returns the N strongest
    candidates instead of thresholding (used when the keystroke count is known).
    """
    flux, times = onset_envelope(x, sr)
    if len(flux) == 0:
        return np.zeros(0, int), np.zeros(0)
    # With a known count, loudness does the ranking, so allow closer candidates.
    dist = max(1, int((0.02 if top_n is not None else min_gap) * sr / _ONSET_HOP))
    med = float(np.median(flux))
    mad = float(np.median(np.abs(flux - med))) * 1.4826 + 1e-9
    low = max(med + 3 * mad, 0.5)
    peaks, props = signal.find_peaks(flux, height=low, distance=dist)
    heights = props["peak_heights"]
    if len(peaks) == 0:
        return np.zeros(0, int), np.zeros(0)
    xh = highpass(x, sr)
    if top_n is not None:
        # Flux says "something started"; loudness separates a key press from
        # its quieter release, so rank by peak level when the count is known.
        cand = np.array([_refine(xh, sr, times[p]) for p in peaks], dtype=int)
        span = int(0.010 * sr)
        loud = np.array([np.abs(xh[c:c + span]).max() if c < len(xh) else 0.0 for c in cand])
        keep = np.sort(np.argsort(loud)[::-1][:top_n])
        return cand[keep], loud[keep]
    strong = np.sort(heights)[::-1][:max(3, len(heights) // 10)]
    thr = max(med + 6 * mad, 1.0, 0.2 * float(np.median(strong))) / sensitivity
    keep = np.where(heights >= thr)[0]
    onsets = np.array([_refine(xh, sr, times[p]) for p in peaks[keep]], dtype=int)
    return onsets, heights[keep]


def _mel_filterbank(sr, n_fft, n_mels, fmin, fmax) -> np.ndarray:
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    fmax = min(fmax, sr / 2)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    fb = np.zeros((n_mels, len(freqs)), np.float32)
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(mid - lo, 1e-9)
        down = (hi - freqs) / max(hi - mid, 1e-9)
        fb[i] = np.maximum(0, np.minimum(up, down))
        s = fb[i].sum()
        if s > 0:
            fb[i] /= s
    return fb


def featurize(x: np.ndarray, sr: int, onsets, shift: int = 0, cfg: dict = FEAT,
              noise_snr_db: float | None = None, seed: int = 0, clip: float | None = None) -> np.ndarray:
    """Gain-normalised log-mel patch around each onset, flattened to one row each.

    `noise_snr_db` mixes in hiss at that signal-to-noise ratio (training-time
    augmentation, so the model copes with a noisier room than it was trained in).
    `clip` simulates a recording that is too hot: the click is scaled so its
    peak would be `clip` times full scale, then cut off at full scale.
    """
    rng = np.random.default_rng(seed)
    pre, post = int(cfg["pre"] * sr), int(cfg["post"] * sr)
    n_fft, hop = cfg["n_fft"], cfg["hop"]
    fb = _mel_filterbank(sr, n_fft, cfg["n_mels"], cfg["fmin"], cfg["fmax"])
    win = signal.get_window("hann", n_fft).astype(np.float32)
    onsets = np.asarray(onsets, dtype=int)
    rows = []
    for start in range(0, len(onsets), 1000):
        chunk = onsets[start:start + 1000]
        segs = np.zeros((len(chunk), pre + post), np.float32)
        for i, o in enumerate(chunk):
            a = o + shift - pre
            b = a + pre + post
            sa, sb = max(a, 0), min(b, len(x))
            if sb > sa:
                segs[i, sa - a:sb - a] = x[sa:sb]
        if clip is not None:
            segs = np.clip(segs * (clip / (np.abs(segs).max(1, keepdims=True) + 1e-8)), -1, 1)
        segs /= np.sqrt((segs ** 2).mean(1, keepdims=True)) + 1e-8
        if noise_snr_db is not None:
            segs += rng.normal(0, 10 ** (-noise_snr_db / 20), segs.shape).astype(np.float32)
            segs /= np.sqrt((segs ** 2).mean(1, keepdims=True)) + 1e-8
        frames = sliding_window_view(segs, n_fft, axis=1)[:, ::hop]
        power = np.abs(np.fft.rfft(frames * win, axis=2)) ** 2
        mel = power @ fb.T
        rows.append(np.log(mel + 1e-3).reshape(len(chunk), -1))
    if not rows:
        t = 1 + (pre + post - n_fft) // hop
        return np.zeros((0, t * cfg["n_mels"]), np.float32)
    return np.concatenate(rows).astype(np.float32)


def onset_context(x: np.ndarray, sr: int, onsets) -> np.ndarray:
    """Loudness and timing of each sound relative to its neighbours.

    A key release is quieter than the presses around it and follows one closely;
    these cues survive changes in gain and tone that fool the spectrum alone.
    Columns: loudness vs local median, loudness vs previous sound, gap before,
    gap after (seconds, capped).
    """
    onsets = np.asarray(onsets, dtype=int)
    if len(onsets) == 0:
        return np.zeros((0, 4), np.float32)
    xh = highpass(x, sr)
    span = int(0.010 * sr)
    la = np.log(np.array([np.abs(xh[o:o + span]).max() if o < len(xh) else 0.0 for o in onsets]) + 1e-6)
    t = onsets / sr
    ref = np.array([np.median(la[(t > tt - 2.0) & (t < tt + 2.0)]) for tt in t])
    prev_la = np.r_[la[0], la[:-1]]
    gap_prev = np.clip(np.r_[0.5, np.diff(t)], 0, 0.5)
    gap_next = np.clip(np.r_[np.diff(t), 0.5], 0, 0.5)
    return np.c_[la - ref, la - prev_la, gap_prev, gap_next].astype(np.float32)
