"""Training sessions on disk: audio.wav + events.json, and key <-> text mapping.

A session is a folder holding the recorded audio and the list of keys that were
pressed with their times. Labels are *physical keys*: 'a' and 'A' are the same
key, '!' is the '1' key.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .audio import SR, detect_onsets, load_audio, save_wav

NOISE = "noise"
_SPECIAL = {" ": "space", "\r": "enter", "\n": "enter", "\x08": "backspace", "\t": "tab"}
_SPECIAL_INV = {"space": " ", "enter": "\n", "tab": "\t"}
_SHIFT = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
SEPARATORS = {"space", "enter", "tab"}


def char_to_key(ch: str) -> str | None:
    """Map a typed character to the physical key that produced it (US layout)."""
    if ch in _SPECIAL:
        return _SPECIAL[ch]
    ch = _SHIFT.get(ch, ch).lower()
    if len(ch) == 1 and 32 < ord(ch) < 127:
        return ch
    return None


SHIFT = "shift"                 # the Shift key itself: a sound, but no character
SHIFTED = {v: k for k, v in _SHIFT.items()}      # physical key -> character with Shift held


def shifted(key: str) -> str:
    """The character a key gives with Shift held (US layout)."""
    return SHIFTED.get(key, key.upper() if len(key) == 1 else key)


def key_to_text(key: str) -> str:
    return _SPECIAL_INV.get(key, key if len(key) == 1 else "")


def text_to_keys(text: str) -> list[str]:
    return [k for k in (char_to_key(c) for c in text) if k]


def write_session(folder, x: np.ndarray, events: list[dict], sr: int = SR, exact: bool = False) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_wav(folder / "audio.wav", x, sr)
    meta = {"sr": sr, "exact": exact, "events": events}
    (folder / "events.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return folder


def align(event_t: np.ndarray, onset_t: np.ndarray, max_offset: float = 0.4, tol: float = 0.035):
    """Match logged key times to detected onsets.

    Key events reach the logger with an unknown, roughly constant delay relative
    to the sound, so first find the global offset that lines up the most events,
    then pair each event with its nearest onset one-to-one.
    Returns (match, offset) where match[i] is an onset index or -1.
    """
    match = np.full(len(event_t), -1, dtype=int)
    if len(event_t) == 0 or len(onset_t) == 0:
        return match, 0.0

    def residual(off):
        t = event_t + off
        j = np.clip(np.searchsorted(onset_t, t), 1, len(onset_t) - 1) if len(onset_t) > 1 else np.zeros(len(t), int)
        left = onset_t[np.maximum(j - 1, 0)]
        right = onset_t[j]
        pick_left = np.abs(t - left) <= np.abs(t - right)
        return np.where(pick_left, left, right) - t, np.where(pick_left, np.maximum(j - 1, 0), j)

    best = (-1, 0.0, 0.0)
    for off in np.arange(-max_offset, max_offset, 0.002):
        d, _ = residual(off)
        hit = np.abs(d) < 0.012
        score = (int(hit.sum()), -float(np.abs(d[hit]).sum()) if hit.any() else 0.0)
        if score > best[:2]:
            best = (score[0], score[1], float(off))
    offset = best[2]
    d, _ = residual(offset)
    close = np.abs(d) < 0.012
    if close.any():
        offset += float(np.median(d[close]))
    d, j = residual(offset)
    taken: dict[int, int] = {}
    for i in np.argsort(np.abs(d)):
        if abs(d[i]) <= tol and int(j[i]) not in taken:
            taken[int(j[i])] = int(i)
            match[i] = int(j[i])
    return match, offset


def retime(event_t: np.ndarray, onset_t: np.ndarray, window: float = 20.0, tol: float = 0.015):
    """Remove clock drift between logged key times and the audio.

    A browser's key clock and its audio clock are different clocks, and dropped
    audio blocks shift everything after them. This follows the offset through
    the recording in overlapping windows and returns (corrected times, share of
    presses that land on a sound).
    """
    event_t, onset_t = np.asarray(event_t, float), np.asarray(onset_t, float)
    if len(event_t) < 10 or len(onset_t) < 10:
        return event_t, 0.0

    def score(times, off):
        j = np.clip(np.searchsorted(onset_t, times + off), 1, len(onset_t) - 1)
        d = np.minimum(np.abs(onset_t[j] - times - off), np.abs(onset_t[j - 1] - times - off))
        return float((d < tol).mean())

    centres, offsets = [], []
    prev, span = 0.0, 0.6
    start = event_t[0]
    while start <= event_t[-1]:
        m = (event_t >= start) & (event_t < start + window)
        if m.sum() >= 8:
            grid = np.arange(prev - span, prev + span + 1e-9, 0.004)
            sc = [score(event_t[m], o) for o in grid]
            best = int(np.argmax(sc))
            if sc[best] >= 0.35:
                prev, span = float(grid[best]), 0.15
                centres.append(start + window / 2)
                offsets.append(prev)
        start += window / 2
    if not centres:
        return event_t, score(event_t, 0.0)
    fixed = event_t + np.interp(event_t, centres, offsets)
    return fixed, score(fixed, 0.0)


def load_session(folder, sensitivity: float = 1.0):
    """Return (audio, sr, onsets, labels, stats) for one session folder."""
    folder = Path(folder)
    meta = json.loads((folder / "events.json").read_text(encoding="utf-8"))
    sr = meta["sr"]
    x = load_audio(folder / "audio.wav", sr)
    events = [e for e in meta["events"] if e.get("key")]
    keys = [e["key"] for e in events]
    t = np.array([e["t"] for e in events], dtype=float)
    if meta.get("exact"):
        onsets = np.round(t * sr).astype(int)
        det, _ = detect_onsets(x, sr, sensitivity=sensitivity)
        # Any other transient in the recording (key releases etc.) is "noise".
        srt = np.sort(onsets)
        pos = np.clip(np.searchsorted(srt, det), 1, max(len(srt) - 1, 1))
        near = np.minimum(np.abs(det - srt[pos - 1]), np.abs(det - srt[np.minimum(pos, len(srt) - 1)]))
        extra = det[near > int(0.02 * sr)]
        stats = {"events": len(keys), "matched": len(keys), "noise": len(extra), "offset": 0.0}
        both, labs = np.concatenate([onsets, extra]), keys + [NOISE] * len(extra)
        order = np.argsort(both)
        return x, sr, both[order], [labs[i] for i in order], stats
    det, _ = detect_onsets(x, sr, sensitivity=sensitivity)
    match, offset = align(t, det / sr)
    onsets, labels = [], []
    for i, m in enumerate(match):
        if m >= 0:
            onsets.append(int(det[m]))
            labels.append(keys[i])
    used = set(int(m) for m in match if m >= 0)
    # Transients that no logged key explains (key releases, bumps) teach the
    # model what to ignore.
    extra = [int(o) for k, o in enumerate(det) if k not in used]
    onsets += extra
    labels += [NOISE] * len(extra)
    stats = {"events": len(keys), "matched": len(used), "noise": len(extra), "offset": offset}
    order = np.argsort(onsets)
    return x, sr, np.array(onsets, dtype=int)[order], [labels[i] for i in order], stats


def find_sessions(data_dir) -> list[Path]:
    return sorted(p.parent for p in Path(data_dir).glob("*/events.json"))
