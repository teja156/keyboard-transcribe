"""Simulated keyboard audio, used only to test the pipeline end to end.

Every key gets its own slightly different click (as on a real keyboard, where
position on the plate colours the sound), plus a quieter release click, random
press-to-press variation and background hiss. Real recordings are harder than
this; the simulator proves the code works, not how accurate it is on your desk.
"""
from __future__ import annotations

import zlib

import numpy as np

from .audio import SR
from .dataset import text_to_keys


def _click(rng, sr, freqs, amps, decay, jitter=0.015):
    n = int(0.06 * sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for f, a in zip(freqs, amps):
        f = f * (1 + rng.normal(0, jitter))
        y += a * rng.uniform(0.8, 1.2) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) * np.exp(-t / decay)
    burst = int(0.002 * sr)
    y[:burst] += rng.normal(0, 0.5, burst) * np.linspace(1, 0, burst)
    return y


def _key_voice(key: str):
    r = np.random.default_rng(zlib.crc32(key.encode()))
    # Two body resonances shared by all keys, three that depend on the key.
    freqs = np.concatenate([[700, 2400], r.uniform(900, 9000, 3)])
    amps = np.concatenate([[0.6, 0.5], r.uniform(0.3, 0.9, 3)])
    return freqs, amps, r.uniform(0.004, 0.010), r.uniform(1500, 7000, 2), r.uniform(0.2, 0.5, 2)


def synth_typing(text: str, seed: int = 0, sr: int = SR, wpm_gap=(0.13, 0.28), clock_offset: float = 0.0):
    """Return (audio, events) for `text` typed with human-like timing.

    `clock_offset` shifts the logged key times relative to the sound, like the
    delay a real key logger has.
    """
    rng = np.random.default_rng(seed)
    keys = text_to_keys(text)
    gaps = rng.uniform(*wpm_gap, len(keys))
    times = 0.5 + np.cumsum(gaps)
    x = rng.normal(0, 0.003, int((times[-1] + 1.0) * sr)) if len(keys) else np.zeros(sr)
    events = []
    for key, t in zip(keys, times):
        freqs, amps, decay, rel_f, rel_a = _key_voice(key)
        press = _click(rng, sr, freqs, amps, decay) * rng.uniform(0.25, 0.45)
        a = int(t * sr)
        x[a:a + len(press)] += press
        rel = _click(rng, sr, rel_f, rel_a, 0.004) * rng.uniform(0.08, 0.15)
        b = int((t + rng.uniform(0.07, 0.13)) * sr)
        x[b:b + len(rel)] += rel[:len(x) - b]
        events.append({"key": key, "t": round(float(t + clock_offset + rng.normal(0, 0.004)), 4)})
    return x.astype(np.float32), events


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def selftest(workdir: str) -> dict:
    """Simulate recording, training and decoding; report character accuracy."""
    import random
    from pathlib import Path

    from .audio import save_wav
    from .collect import PANGRAMS, _prompt_lines
    from .dataset import write_session
    from .decode import decode
    from .train import train

    work = Path(workdir)
    lines = [l for l in _prompt_lines("letters", random.Random(1)) * 3 if not l.startswith("[")]
    train_text = "\n".join(lines) + "\nabcdef\b\b\b\b\b\b\nqwerty\b\b\b\b\b\b\nzxcvbn\b\b\b\b\b\b\n"
    x, events = synth_typing(train_text, seed=1, clock_offset=0.085)
    write_session(work / "data" / "sim", x, events)
    result = train(str(work / "data"), str(work / "model.joblib"))

    tests = {
        "prose": "the weather was quite nice today so we walked over to the market\n"
                 "and bought some fresh breadd\b and a jar of honey\n",
        "random": "x7q2 mzp9k4 vb81w jr5t0y\n",
    }
    report = dict(result)
    for name, text in tests.items():
        audio, _ = synth_typing(text, seed=99)
        save_wav(work / f"{name}.wav", audio)
        truth = "".join(_apply_backspaces(text))
        for label, lm in (("raw", False), ("with dictionary", True)):
            got = decode(str(work / f"{name}.wav"), str(work / "model.joblib"),
                         out=str(work / f"{name}_{'lm' if lm else 'raw'}"), use_lm=lm, quiet=True)["text"]
            acc = 1 - edit_distance(got, truth) / max(len(truth), 1)
            report[f"{name} / {label}"] = acc
            print(f"[{name} / {label}] character accuracy {acc:.1%}\n   got:   {got!r}\n   truth: {truth!r}")
    return report


def _apply_backspaces(text: str) -> list[str]:
    out: list[str] = []
    for ch in text:
        if ch == "\b":
            if out:
                out.pop()
        else:
            out.append(ch)
    return out
