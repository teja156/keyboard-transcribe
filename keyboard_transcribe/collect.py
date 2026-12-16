"""Collect labelled training data.

`record`  - records the microphone while you type prompted lines into THIS
            terminal window. Only keys typed into this window are read (no
            system-wide hook), so every keystroke sound gets its label for free.
`label`   - turns an existing recording into training data when you know
            exactly what was typed in it.
"""
from __future__ import annotations

import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .audio import SR, detect_onsets, load_audio
from .dataset import char_to_key, load_session, text_to_keys, write_session

PANGRAMS = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "how vexingly quick daft zebras jump",
    "sphinx of black quartz, judge my vow.",
    "jackdaws love my big sphinx of quartz",
    "the five boxing wizards jump quickly",
    "sudo apt install nmap && nmap -sv 192.168.1.10",
    "ssh root@10.0.0.25 -p 2222; cat /etc/passwd",
    "docker run -d --name web -p 8080:80 nginx",
    "git commit -m 'fix' && git push origin main",
    "curl -s https://example.com/api/v1/users?id=47",
    "grep -r 'error' /var/log | sort | uniq -c",
]
DRILL_KEYS = list("abcdefghijklmnopqrstuvwxyz0123456789-=[];',./\\`")


def _prompt_lines(target: str, rng: random.Random, data_dir=None) -> list[str]:
    """Balanced text for one session, weighted toward keys `data_dir` has least of."""
    from .prompts import for_session
    return for_session(data_dir or "", target, rng)


def list_devices() -> None:
    import sounddevice as sd
    print(sd.query_devices())
    print("\nDefault input device index:", sd.default.device[0])


def record(name: str, data_dir: str = "data", device=None, target: str = "everything", sr: int = SR) -> Path:
    if sys.platform != "win32":
        raise RuntimeError("`record` uses the Windows console; on other systems use `label`.")
    import msvcrt

    import sounddevice as sd

    blocks: list[np.ndarray] = []
    starts: list[float] = []
    frames_seen = [0]

    def callback(indata, frames, time_info, status):
        # Estimate the wall-clock time of sample 0 from every block arrival.
        frames_seen[0] += frames
        starts.append(time.perf_counter() - frames_seen[0] / sr)
        blocks.append(indata[:, 0].copy())

    lines = _prompt_lines(target, random.Random(), data_dir)
    print("Record with the SAME microphone, keyboard and mic position you use for your videos.")
    print("Type each line shown, then press Enter. Typos are fine - whatever you actually")
    print("press is what gets labelled. Type at your normal speed. Ctrl+C finishes early.\n")
    events: list[dict] = []
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=device, callback=callback):
        time.sleep(0.5)
        idx = 0
        print(f"[{idx + 1}/{len(lines)}]  {lines[idx]}\n> ", end="", flush=True)
        done = False
        try:
            while not done:
                if not msvcrt.kbhit():
                    time.sleep(0.001)
                    continue
                t = time.perf_counter()
                ch = msvcrt.getwch()
                if ch == "\x03":
                    break
                if ch in ("\x00", "\xe0"):  # arrows / function keys: a sound, but not text
                    msvcrt.getwch()
                    events.append({"key": "noise", "t": t})
                    continue
                key = char_to_key(ch)
                if key is None:
                    continue
                events.append({"key": key, "t": t, **({"char": ch} if len(ch) == 1 and ch != key and ch.isprintable() and ch != " " else {})})
                if key == "enter":
                    idx += 1
                    if idx >= len(lines):
                        done = True
                        print()
                    else:
                        print(f"\n[{idx + 1}/{len(lines)}]  {lines[idx]}\n> ", end="", flush=True)
                elif key == "backspace":
                    print("\b \b", end="", flush=True)
                else:
                    print(ch, end="", flush=True)
        except KeyboardInterrupt:
            print("\n(stopped early - saving what was recorded)")
        time.sleep(0.5)

    x = np.concatenate(blocks) if blocks else np.zeros(0, np.float32)
    if not events:
        print("Nothing was typed, so nothing was saved.")
        return Path(data_dir) / name
    t0 = float(np.median(starts)) if starts else 0.0
    for e in events:
        e["t"] = round(e["t"] - t0, 4)
    folder = write_session(Path(data_dir) / name, x, events, sr)
    report(folder)
    return folder


def report(folder) -> None:
    _, _, _, labels, stats = load_session(folder)
    counts = Counter(labels)
    print(f"\nSaved session: {folder}")
    print(f"Keys logged: {stats['events']}  matched to a sound: {stats['matched']}  "
          f"other sounds (releases etc.): {stats['noise']}  clock offset: {stats['offset'] * 1000:.0f} ms")
    if stats["events"] and stats["matched"] < 0.9 * stats["events"]:
        print("WARNING: many keys had no matching sound. Check the mic level/device, or the room is too noisy.")
    keys = sorted((k for k in counts if k != "noise"), key=lambda k: counts[k])
    print("Samples per key (fewest first): " + "  ".join(f"{k}:{counts[k]}" for k in keys))
    low = [k for k in keys if counts[k] < 10]
    if low:
        print(f"Keys with under 10 samples (record more for better accuracy): {' '.join(low)}")


def label(media: str, text_file: str, name: str, data_dir: str = "data", sr: int = SR) -> Path:
    """Label an existing recording, given exactly what was typed in it.

    The transcript must list every key pressed, in order (including spaces,
    Enter as a new line, and any typos). The N strongest transients in the audio
    are taken as the N keys.
    """
    text = Path(text_file).read_text(encoding="utf-8").rstrip("\n")
    keys = text_to_keys(text)
    x = load_audio(media, sr)
    onsets, heights = detect_onsets(x, sr, top_n=len(keys) + 1)
    if len(onsets) < len(keys):
        raise SystemExit(f"Transcript has {len(keys)} keys but only {len(onsets)} keystroke sounds were found.")
    order = np.argsort(heights)[::-1]
    if len(onsets) > len(keys):
        nth, nxt = heights[order[len(keys) - 1]], heights[order[len(keys)]]
        if nxt > 0.7 * nth:
            print("WARNING: no clear gap between keystroke sounds and other sounds in this recording;\n"
                  "some labels may be shifted. Spot-check with `decode` after training.")
        keep = np.sort(order[:len(keys)])
        onsets = onsets[keep]
    events = [{"key": k, "t": round(float(o) / sr, 5)} for k, o in zip(keys, onsets)]
    folder = write_session(Path(data_dir) / name, x, events, sr, exact=True)
    print(f"Saved session: {folder}  ({len(keys)} labelled keystrokes)")
    return folder


def use_video(session: str, media: str, name: str, data_dir: str = "data") -> Path:
    """Make a training session from a video that was recording while `record` ran.

    The video's own audio (same capture path as your real videos) replaces the
    session audio; the two recordings are lined up automatically by their sound.
    """
    import json

    from scipy import signal

    from .audio import highpass
    from .evidence import load_channels

    src = Path(data_dir) / session
    meta = json.loads((src / "events.json").read_text(encoding="utf-8"))
    sr = meta["sr"]
    a = load_audio(src / "audio.wav", sr)
    st = load_channels(media, sr)
    hl, hr = highpass(st[:, 0], sr), highpass(st[:, 1], sr)
    same = np.abs(st[:, 0] - st[:, 1]).max() < 1e-4 or np.corrcoef(hl, hr)[0, 1] >= 0.9
    v = st.mean(1) if same else st[:, 0]

    def envelope(x):
        e = np.abs(highpass(x, sr))
        n = len(e) // 44 * 44
        e = e[:n].reshape(-1, 44).mean(1)  # ~1 kHz
        return (e - e.mean()) / (e.std() + 1e-9)

    ea, ev = envelope(a), envelope(v)
    c = signal.correlate(ev, ea, mode="full", method="fft")
    k = int(np.argmax(c))
    lag = (k - (len(ea) - 1)) * 44 / sr
    quality = float(c[k] / (np.sqrt((ea ** 2).sum() * (ev ** 2).sum()) + 1e-9))
    print(f"Video starts {-lag:+.2f}s relative to the session (match quality {quality:.2f})")
    if quality < 0.15:
        print("WARNING: the two recordings do not line up clearly. Was the video recording during this session?")
    dur = len(v) / sr
    events = [{"key": e["key"], "t": round(e["t"] + lag, 4)} for e in meta["events"]
              if e.get("key") and 0 <= e["t"] + lag <= dur]
    print(f"{len(events)} of {len(meta['events'])} key presses fall inside the video")
    folder = write_session(Path(data_dir) / name, v, events, sr)
    report(folder)
    return folder
