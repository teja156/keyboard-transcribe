"""Turn a recording into typed text, a per-key JSON timeline and SRT captions."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .audio import detect_onsets, featurize, load_audio, onset_context
from .dataset import NOISE, SEPARATORS, key_to_text

# Punctuation that may hug a word, with a rough log-prior of seeing it there.
_EDGE_PUNCT = {".": -2.0, ",": -2.0, ";": -4.0, "'": -4.0, "/": -4.0, "-": -4.0,
               "=": -6.0, "[": -6.0, "]": -6.0, "\\": -6.0, "`": -6.0}


def classify(x, sr, model, sensitivity=None, min_gap=0.045, noise_threshold=0.5):
    """Detect keystrokes and return one event dict per detected sound."""
    sens = model.get("sensitivity", 1.0) if sensitivity is None else sensitivity
    onsets, _ = detect_onsets(x, sr, sensitivity=sens, min_gap=min_gap)
    classes = list(model["classes"])
    if len(onsets) == 0:
        return [], classes, np.zeros((0, len(classes)))
    from .train import soft_proba
    key_feats = featurize(x, sr, onsets, cfg=model["feat"])
    proba = soft_proba(model, key_feats)
    noise_col = classes.index(NOISE) if NOISE in classes else None
    if model.get("press_model") is not None:
        # Press detector: classifier score plus loudness/timing versus neighbours.
        # It was trained on the classifier's RAW probabilities, so it must be fed
        # raw ones here too - the softened ones above are for naming the key.
        from .train import noise_logit, press_features
        raw = model["pipeline"].predict_proba(key_feats)
        feats = press_features(noise_logit(raw, classes), onset_context(x, sr, onsets))
        p_noise_all = 1.0 - model["press_model"].predict_proba(feats)[:, 1]
    elif noise_col is not None:
        p_noise_all = proba[:, noise_col]
    else:
        p_noise_all = np.zeros(len(onsets))
    events, key_proba = [], []
    for o, p, p_noise in zip(onsets, proba, p_noise_all):
        p_noise = float(p_noise)
        q = p.copy()
        if noise_col is not None:
            q[noise_col] = 0.0
        q = q / max(q.sum(), 1e-12)
        order = np.argsort(q)[::-1][:3]
        events.append({
            "t": round(float(o) / sr, 4),
            "is_key": p_noise <= noise_threshold,
            "key": classes[order[0]],
            "confidence": round(float(q[order[0]]), 3),
            "alternatives": [[classes[j], round(float(q[j]), 3)] for j in order],
            "p_noise": round(p_noise, 3),
        })
        key_proba.append(q)
    return events, classes, np.array(key_proba)


def assemble(events, classes, key_proba, lexicon=None, lm_weight=1.0):
    """Apply backspaces, correct words, and build the on-screen text over time.

    Returns (final_text, states) where states is [(time, text_so_far), ...].
    """
    keys = [i for i, e in enumerate(events) if e["is_key"]]
    # Pass 1: which keystrokes survive (were not erased by a later Backspace)?
    stack: list[int] = []
    for i in keys:
        if events[i]["key"] == "backspace":
            if stack:
                stack.pop()
        else:
            stack.append(i)
    for i in keys:
        events[i]["char"] = key_to_text(events[i]["key"])

    # Pass 2: dictionary correction on each surviving word.
    if lexicon is not None:
        logp = np.log(np.clip(key_proba, 1e-3, 1.0))
        run: list[int] = []
        for i in stack + [None]:
            if i is not None and events[i]["key"] not in SEPARATORS:
                run.append(i)
                continue
            if run:
                _correct_run(events, logp, run, lexicon, lm_weight)
            run = []

    # Pass 3: replay to get the visible text after every keystroke.
    buf: list[str] = []
    states = []
    for i in keys:
        if events[i]["key"] == "backspace":
            if buf:
                buf.pop()
        else:
            buf.append(events[i]["char"])
        states.append((events[i]["t"], "".join(buf)))
    return "".join(buf), states


def _correct_run(events, logp, run, lexicon, lm_weight) -> None:
    """Correct one word in place. Reads it both as a whole word and as a word
    with punctuation attached ("honey," / "-sV"), keeping the likelier reading."""
    core = run[:]
    edge = 0.0
    while core and events[core[0]]["key"] in _EDGE_PUNCT:
        edge += _EDGE_PUNCT[events[core.pop(0)]["key"]]
    while core and events[core[-1]]["key"] in _EDGE_PUNCT:
        edge += _EDGE_PUNCT[events[core.pop()]["key"]]
    word, score = lexicon.correct(logp[run], lm_weight)
    target = run
    if core and len(core) < len(run):
        outside = [j for j in run if j not in core]
        word2, score2 = lexicon.correct(logp[core], lm_weight)
        score2 += edge + float(logp[outside].max(1).sum())
        if score2 >= score:
            word, target = word2, core
    if word is not None:
        for j, ch in zip(target, word):
            events[j]["corrected"] = ch != events[j]["char"]
            events[j]["char"] = ch


def _srt_time(t: float) -> str:
    ms = int(round(max(t, 0) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def _visible_line(text: str) -> str:
    """The line being typed; just after Enter, keep showing the finished line."""
    lines = text.split("\n")
    if lines[-1] == "" and len(lines) > 1:
        return lines[-2]
    return lines[-1]


def _write_srt(path, cues) -> None:
    out = []
    for n, (a, b, text) in enumerate(cues, 1):
        out.append(f"{n}\n{_srt_time(a)} --> {_srt_time(b)}\n{text}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def typewriter_cues(states, hold: float = 2.0):
    """One cue per keystroke: the caption grows as the text is typed."""
    cues = []
    for n, (t, text) in enumerate(states):
        line = _visible_line(text).replace("\t", "    ")
        end = min(states[n + 1][0], t + hold) if n + 1 < len(states) else t + hold
        if line.strip() and end - t > 0.001:
            cues.append((t, end, line))
    return cues


def line_cues(states, hold: float = 1.5):
    """One cue per finished line, spanning the time it took to type."""
    cues, start, prev_text, prev_t = [], None, "", 0.0
    for t, text in list(states) + [(None, None)]:
        ended = t is None or text.count("\n") != prev_text.count("\n")
        if ended and start is not None:
            line = (prev_text.split("\n")[-1]).replace("\t", "    ")
            if line.strip():
                cues.append((start, (t if t is not None else prev_t) + hold, line))
            start = None
        if t is None:
            break
        if start is None and not text.endswith("\n") and text:
            start = t
        prev_text, prev_t = text, t
    # Never let a cue run into the next one.
    return [(a, min(b, cues[n + 1][0]) if n + 1 < len(cues) else b, s) for n, (a, b, s) in enumerate(cues)]


def decode(media: str, model_path: str = "model.joblib", out: str | None = None, use_lm: bool = True,
           vocab: str | None = None, sensitivity: float | None = None, min_gap: float = 0.045,
           lm_weight: float = 1.0, quiet: bool = False) -> dict:
    model = joblib.load(model_path)
    x = load_audio(media, model["sr"])
    events, classes, key_proba = classify(x, model["sr"], model, sensitivity, min_gap)
    lexicon = None
    if use_lm or vocab:
        from .lm import Lexicon
        lexicon = Lexicon(classes, vocab, top_n=50000 if use_lm else 0)
    # key_proba rows line up with events; assemble only reads rows of real keys.
    text, states = assemble(events, classes, key_proba, lexicon, lm_weight)
    n_keys = sum(e["is_key"] for e in events)
    conf = float(np.mean([e["confidence"] for e in events if e["is_key"]])) if n_keys else 0.0

    base = Path(out) if out else Path(media).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    stem = str(base)
    Path(stem + ".typed.txt").write_text(text, encoding="utf-8")
    Path(stem + ".typed.json").write_text(json.dumps(
        {"media": str(media), "text": text, "mean_confidence": round(conf, 3), "events": events},
        indent=1), encoding="utf-8")
    _write_srt(stem + ".typewriter.srt", typewriter_cues(states))
    _write_srt(stem + ".lines.srt", line_cues(states))
    if not quiet:
        print(f"Sounds detected: {len(events)}   keystrokes: {n_keys}   mean confidence: {conf:.0%}")
        print("-" * 60)
        print(text)
        print("-" * 60)
        print(f"Wrote {stem}.typed.txt, .typed.json, .typewriter.srt, .lines.srt")
    return {"text": text, "events": events, "states": states, "mean_confidence": conf}
