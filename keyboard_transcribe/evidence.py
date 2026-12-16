"""Evidence for a human/AI reader: measure everything about each click, decide nothing.

`build` writes, for one audio/video file:
  evidence.txt   one line per detected sound (time, loudness, gaps, candidate keys
                 from the trained model, which other sounds in THIS file sound the
                 same, stereo position)
  evidence.json  the same, machine readable
  spec_*.png     spectrogram strips with every sound numbered
  frame_*.jpg    video frames around each burst of typing

`frames` pulls more frames (exact times, crops, contact sheets).
`captions` turns a decisions file (which sound is which key) into text + SRT.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal

from .audio import FEAT, SR, detect_onsets, featurize, highpass
from .dataset import NOISE

_CLUSTER_FEAT = dict(FEAT, pre=0.005, post=0.070)


def load_channels(path, sr: int = SR) -> np.ndarray:
    """Decode to float32 stereo, shape (n, 2). Mono sources come back duplicated."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0 or not out.stdout:
        raise RuntimeError(f"ffmpeg failed on {path}: {out.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, 2).copy()


def has_video(path) -> bool:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                          "stream=codec_type", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return "video" in out.stdout


def _pooled(x, sr, onsets) -> np.ndarray:
    """Early / middle / late average spectrum of each click (robust to timing jitter)."""
    f = featurize(x, sr, onsets, cfg=_CLUSTER_FEAT)
    f = f.reshape(len(onsets), -1, _CLUSTER_FEAT["n_mels"])
    return np.concatenate([f[:, :3].mean(1), f[:, 3:8].mean(1), f[:, 8:].mean(1)], axis=1)


def similarity(feats: np.ndarray, dims: int = 14) -> np.ndarray:
    """Cosine similarity between clicks after removing what they all have in common."""
    if len(feats) < 3:
        return np.eye(len(feats))
    z = (feats - feats.mean(0)) / (feats.std(0) + 1e-9)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    k = min(dims, len(s))
    z = u[:, :k] * s[:k]
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-9
    return z @ z.T


def _tdoa(left, right, sr, onset):
    """Right-vs-left arrival time difference (samples) and level difference (dB)."""
    sos = signal.butter(4, [1000, 8000], btype="bandpass", fs=sr, output="sos")
    a0 = max(onset - 200, 0)
    a = signal.sosfilt(sos, left[a0:onset + 600])[150:500]
    b = signal.sosfilt(sos, right[a0:onset + 600])[150:500]
    if len(a) < 300 or len(b) < 300:
        return 0.0, 0.0
    a, b = signal.resample(a, len(a) * 8), signal.resample(b, len(b) * 8)
    c = signal.correlate(b, a, "full")
    lags = np.arange(-len(a) + 1, len(a))
    m = np.abs(lags) <= 40
    lag = lags[m][np.argmax(c[m])] / 8
    ild = 20 * np.log10((np.sqrt((b ** 2).mean()) + 1e-9) / (np.sqrt((a ** 2).mean()) + 1e-9))
    return float(lag), float(ild)


def _spectrogram_strips(x, sr, onsets, out_dir: Path, seconds: float = 5.0) -> list[str]:
    from PIL import Image, ImageDraw
    files = []
    total = len(x) / sr
    for n, t0 in enumerate(np.arange(0, total, seconds)):
        t1 = min(t0 + seconds, total)
        seg = x[int(t0 * sr):int(t1 * sr)]
        if len(seg) < 512:
            continue
        _, _, z = signal.stft(seg, sr, nperseg=256, noverlap=224)
        s = 20 * np.log10(np.abs(z[:100]) + 1e-5)
        s = (np.clip((s - s.max() + 70) / 70, 0, 1) * 255).astype(np.uint8)[::-1]
        w, h = int(2000 * (t1 - t0) / seconds), 320
        canvas = Image.new("RGB", (2000, h + 46), "white")
        canvas.paste(Image.fromarray(s).resize((max(w, 1), h)).convert("RGB"), (0, 0))
        d = ImageDraw.Draw(canvas)
        row = 0
        for i, o in enumerate(onsets):
            t = o / sr
            if t0 <= t < t1:
                px = int((t - t0) / seconds * 2000)
                d.line([(px, 0), (px, h)], fill=(255, 60, 60))
                d.text((px + 1, h + 2 + 11 * (row % 3)), str(i), fill=(200, 0, 0))
                row += 1
        for sec in np.arange(np.ceil(t0 * 2) / 2, t1, 0.5):
            px = int((sec - t0) / seconds * 2000)
            d.text((px + 1, h + 35), f"{sec:.1f}s", fill="black")
        name = f"spec_{n:03d}_{t0:05.1f}s.png"
        canvas.save(out_dir / name)
        files.append(name)
    return files


def extract_frames(media, times, out_dir: Path, crop: str | None = None, width: int = 1280,
                   prefix: str = "frame") -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    vf = (f"crop={crop}," if crop else "") + (f"scale={width}:-2" if not crop else "scale=iw*2:-2")
    files = []
    for t in times:
        name = f"{prefix}_{t:07.2f}s.png"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{max(t, 0):.3f}", "-i", str(media),
                            "-frames:v", "1", "-vf", vf, str(out_dir / name)], capture_output=True)
        if r.returncode == 0 and (out_dir / name).exists():
            files.append(name)
    return files


def contact_sheet(media, start: float, end: float, step: float, out_file: Path, crop: str | None = None,
                  cols: int = 3) -> Path:
    """Many small frames on one image, each labelled with its time - for watching
    text appear on screen (characters, password dots, a cursor moving)."""
    from PIL import Image, ImageDraw
    tmp = out_file.parent / "_sheet_tmp"
    times = list(np.arange(start, end + 1e-6, step))
    names = extract_frames(media, times, tmp, crop=crop, width=640, prefix="s")
    tiles = [Image.open(tmp / n).convert("RGB") for n in names]
    if not tiles:
        raise SystemExit("No frames could be extracted.")
    tw, th = tiles[0].size
    label_w = 70
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + label_w), rows * th), "white")
    d = ImageDraw.Draw(sheet)
    for k, (im, t) in enumerate(zip(tiles, times)):
        px, py = (k % cols) * (tw + label_w), (k // cols) * th
        d.text((px + 4, py + th // 2 - 5), f"{t:.2f}s", fill="black")
        sheet.paste(im, (px + label_w, py))
    sheet.save(out_file)
    for n in names:
        (tmp / n).unlink()
    tmp.rmdir()
    return out_file


def build(media: str, model_path: str | None = None, out_dir: str | None = None,
          sensitivity: float = 1.2, frames: bool = True) -> Path:
    media = Path(media)
    out = Path(out_dir) if out_dir else media.with_suffix("").parent / (media.stem + ".evidence")
    out.mkdir(parents=True, exist_ok=True)
    sr = SR
    model = None
    if model_path and Path(model_path).exists():
        import joblib
        model = joblib.load(model_path)
        sr = model["sr"]
    st = load_channels(media, sr)
    left, right = st[:, 0], st[:, 1]
    mix = st.mean(1)
    hl, hr = highpass(left, sr), highpass(right, sr)
    corr = float(np.corrcoef(hl, hr)[0, 1]) if np.abs(left - right).max() > 1e-4 else 1.0
    true_stereo = corr < 0.9
    # A mono-trained model must see one real channel, not a mix of two different ones.
    ref = left if true_stereo else mix

    onsets, strength = detect_onsets(mix, sr, sensitivity=sensitivity)
    xh = highpass(mix, sr)
    amp = np.array([np.abs(xh[o:o + int(0.01 * sr)]).max() if o < len(xh) else 0.0 for o in onsets])
    t = onsets / sr
    loud_ref = float(np.median(np.sort(amp)[len(amp) // 2:])) if len(amp) else 1.0
    weak = amp < 0.25 * loud_ref

    cands, p_noise = [[] for _ in onsets], np.zeros(len(onsets))
    if model is not None and len(onsets):
        classes = list(model["classes"])
        from .train import soft_proba
        proba = soft_proba(model, featurize(ref, sr, onsets, cfg=model["feat"]))
        if NOISE in classes:
            col = classes.index(NOISE)
            p_noise = proba[:, col].copy()
            proba[:, col] = 0
        proba /= proba.sum(1, keepdims=True) + 1e-12
        for i, p in enumerate(proba):
            cands[i] = [[classes[j], round(float(p[j]), 2)] for j in np.argsort(p)[::-1][:5]]

    # Which sounds in this file are the same key? Quiet ones only resemble each
    # other because they are mostly background, so they are left out.
    strong = np.where(~weak)[0]
    peers = [[] for _ in onsets]
    if len(strong) >= 3:
        feats = np.concatenate([_pooled(left, sr, onsets[strong]), _pooled(right, sr, onsets[strong])], axis=1) \
            if true_stereo else _pooled(mix, sr, onsets[strong])
        sim = similarity(feats)
        for a, i in enumerate(strong):
            order = [b for b in np.argsort(sim[a])[::-1] if b != a and sim[a, b] >= 0.70][:4]
            peers[i] = [[int(strong[b]), round(float(sim[a, b]), 2)] for b in order]

    events = []
    for i, o in enumerate(onsets):
        e = {"i": i, "t": round(float(t[i]), 3), "amp": round(float(amp[i]), 3), "weak": bool(weak[i]),
             "gap_prev": round(float(t[i] - t[i - 1]), 3) if i else None,
             "gap_next": round(float(t[i + 1] - t[i]), 3) if i + 1 < len(onsets) else None,
             "p_release": round(float(p_noise[i]), 2), "candidates": cands[i], "same_as": peers[i]}
        if true_stereo:
            lag, ild = _tdoa(left, right, sr, int(o))
            e["stereo_lag"], e["stereo_level_db"] = round(lag, 2), round(ild, 1)
        events.append(e)

    spec_files = _spectrogram_strips(ref, sr, onsets, out)
    frame_files = []
    video = has_video(media)
    if frames and video and len(t):
        # Frames just before and just after every burst of typing: what is on
        # screen after a burst very often shows what was typed.
        times, start = [0.3], t[0]
        for i in range(1, len(t) + 1):
            if i == len(t) or t[i] - t[i - 1] > 0.8:
                times += [max(start - 0.25, 0), t[i - 1] + 0.45]
                if i < len(t):
                    start = t[i]
        times = sorted(set(round(v, 2) for v in times))[:40]
        frame_files = extract_frames(media, times, out)

    meta = {"media": str(media.resolve()), "sr": sr, "duration": round(len(mix) / sr, 2),
            "true_stereo": true_stereo, "channel_correlation": round(corr, 3),
            "model": str(model_path) if model is not None else None,
            "model_holdout_accuracy": model.get("cv_accuracy") if model else None,
            "clipping": bool(np.abs(st).max() >= 0.99), "has_video": video,
            "spectrograms": spec_files, "frames": frame_files, "events": events}
    (out / "evidence.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

    lines = [f"media: {media.name}   duration {meta['duration']}s   sounds {len(events)}   "
             f"stereo {'TRUE (different channels)' if true_stereo else 'no'}   clipping {meta['clipping']}",
             f"model: {meta['model']}   held-out accuracy {meta['model_holdout_accuracy']}",
             "columns: #  time  loud  gap<  gap>  pRel  candidates(key:prob)  | same-sounding (#:similarity)"
             + ("  | lag  level" if true_stereo else ""), ""]
    for e in events:
        c = " ".join(f"{k}:{p:.2f}" for k, p in e["candidates"] if p >= 0.01) or "-"
        s = " ".join(f"#{j}:{v:.2f}" for j, v in e["same_as"]) or "-"
        gp = f"{e['gap_prev']:.2f}" if e["gap_prev"] is not None else "  - "
        gn = f"{e['gap_next']:.2f}" if e["gap_next"] is not None else "  - "
        line = (f"{e['i']:3d} {e['t']:7.2f} {e['amp']:5.2f}{'w' if e['weak'] else ' '} {gp} {gn} "
                f"{e['p_release']:4.2f}  {c:42s} | {s}")
        if true_stereo:
            line += f" | {e['stereo_lag']:+.2f} {e['stereo_level_db']:+.1f}"
        if e["gap_prev"] is not None and e["gap_prev"] > 0.8:
            lines.append("")
        lines.append(line)
    (out / "evidence.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evidence written to {out}")
    print(f"  {len(events)} sounds, {len(spec_files)} spectrogram strips, {len(frame_files)} frames")
    return out


def captions(evidence_dir: str, decisions_file: str, out: str | None = None) -> dict:
    """Write text + SRT from a decisions file.

    Each line: `<sound number> <key>` or `@<seconds> <key>` (for a key press that
    was not detected as a sound). <key> is the literal character to show (case
    and symbols as they should appear) or one of: space enter tab backspace.
    Add ` ?` at the end to mark a guess. Sounds not listed are not key presses.
    Lines starting with # are comments.
    """
    from .decode import _write_srt, line_cues, typewriter_cues

    ev_dir = Path(evidence_dir)
    meta = json.loads((ev_dir / "evidence.json").read_text(encoding="utf-8"))
    times = {e["i"]: e["t"] for e in meta["events"]}
    special = {"space": " ", "enter": "\n", "tab": "\t"}
    presses = []
    for n, raw in enumerate(Path(decisions_file).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        unsure = len(parts) > 2 and parts[-1] == "?"
        ref, key = parts[0], parts[1]
        if ref.startswith("@"):
            t = float(ref[1:])
        elif int(ref) in times:
            t = times[int(ref)]
        else:
            raise SystemExit(f"{decisions_file} line {n}: no sound number {ref}")
        if key != "backspace" and key not in special and len(key) != 1:
            raise SystemExit(f"{decisions_file} line {n}: key must be one character or space/enter/tab/backspace")
        presses.append({"t": t, "key": key, "unsure": unsure})
    presses.sort(key=lambda p: p["t"])
    buf: list[str] = []
    states = []
    for p in presses:
        if p["key"] == "backspace":
            if buf:
                buf.pop()
        else:
            buf.append(special.get(p["key"], p["key"]))
        states.append((p["t"], "".join(buf)))
    text = "".join(buf)
    stem = str(Path(out)) if out else str(Path(meta["media"]).with_suffix(""))
    Path(stem + ".typed.txt").write_text(text, encoding="utf-8")
    Path(stem + ".typed.json").write_text(json.dumps(
        {"media": meta["media"], "text": text, "keystrokes": presses,
         "unsure": sum(p["unsure"] for p in presses)}, indent=1), encoding="utf-8")
    _write_srt(stem + ".typewriter.srt", typewriter_cues(states))
    _write_srt(stem + ".lines.srt", line_cues(states))
    print(f"{len(presses)} keystrokes ({sum(p['unsure'] for p in presses)} marked unsure)")
    print("-" * 60)
    print(text)
    print("-" * 60)
    print(f"Wrote {stem}.typed.txt, .typed.json, .typewriter.srt, .lines.srt")
    return {"text": text, "states": states}
