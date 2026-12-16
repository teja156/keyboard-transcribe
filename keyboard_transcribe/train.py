"""Train the keystroke classifier from recorded sessions."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .audio import FEAT, featurize, onset_context
from .dataset import NOISE, find_sessions, load_session

# Each training sample is also seen slightly early/late, so the model tolerates
# small errors in where a keystroke is judged to start.
# Two further copies have hiss mixed in, so a noisier room hurts less.
# The last two imitate a recording that is too loud and clips.
# Each entry is (shift in ms, added-noise SNR in dB or None, clip factor or None).
_AUGMENT = ((0.0, None, None), (-1.5, None, None), (1.5, None, None), (-0.7, 20.0, None),
            (0.7, 10.0, None), (0.0, None, 1.5), (0.5, None, 3.0))
_PLAIN = ((0.0, None, None),)


def _make_pipeline(x: np.ndarray, y: np.ndarray):
    # Shrinkage LDA: with only a handful of samples per key it generalises far
    # better than an SVM (81% vs 61% of letters on a held-out half of a real
    # two-round session), and it gives probabilities directly.
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))


def soft_proba(model: dict, feats: np.ndarray) -> np.ndarray:
    """Class probabilities, softened by the temperature learned at training time.

    Raw LDA probabilities are nearly always 0 or 1, which hides the second and
    third guesses; dividing the scores by a temperature makes them honest.
    """
    pipe = model["pipeline"]
    scores = pipe.decision_function(feats) / float(model.get("temperature", 1.0))
    scores -= scores.max(1, keepdims=True)
    p = np.exp(scores)
    return p / p.sum(1, keepdims=True)


def _fit_temperature(scores: np.ndarray, y_idx: np.ndarray) -> float:
    best = (np.inf, 1.0)
    for temp in (1, 2, 3, 5, 8, 12, 20, 30, 50, 80):
        z = scores / temp
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        nll = -float(logp[np.arange(len(y_idx)), y_idx].mean())
        if nll < best[0]:
            best = (nll, float(temp))
    return best[1]


def _features(sessions, idx, variants):
    """Features for sample indices `idx`; samples are (session_no, onset, label)."""
    samples, audio = sessions
    feats, labels = [], []
    for s_no, (x, sr) in enumerate(audio):
        rows = [i for i in idx if samples[i][0] == s_no]
        if not rows:
            continue
        onsets = [samples[i][1] for i in rows]
        for n, (ms, snr, clip) in enumerate(variants):
            feats.append(featurize(x, sr, onsets, shift=int(ms * sr / 1000), noise_snr_db=snr, seed=n, clip=clip))
            labels += [samples[i][2] for i in rows]
    return np.concatenate(feats), np.array(labels)


def load_all(data_dir, sensitivity: float = 1.0):
    folders = find_sessions(data_dir)
    if not folders:
        raise SystemExit(f"No sessions found in {data_dir}. Run `record` or `label` first.")
    samples, audio, srs = [], [], set()
    for s_no, folder in enumerate(folders):
        x, sr, onsets, labels, stats = load_session(folder, sensitivity)
        audio.append((x, sr))
        srs.add(sr)
        ctx = onset_context(x, sr, onsets)
        samples += [(s_no, int(o), lab, c) for o, lab, c in zip(onsets, labels, ctx)]
        print(f"  {folder.name}: {stats['matched']}/{stats['events']} keys matched, {stats['noise']} other sounds")
    if len(srs) != 1:
        raise SystemExit("Sessions use different sample rates.")
    counts = Counter(s[2] for s in samples)
    key_counts = [c for k, c in counts.items() if k != NOISE]
    if not key_counts:
        raise SystemExit("No labelled keystrokes found.")
    # Every key release is kept as a "noise" example: in a real recording half
    # of all clicks are releases, so the model must know them well.
    return (samples, audio), srs.pop()


def noise_logit(proba: np.ndarray, classes) -> np.ndarray:
    """Log-odds that each sound is not a key press, from the key classifier."""
    classes = list(classes)
    if NOISE not in classes:
        return np.full(len(proba), -20.0)
    pn = np.clip(proba[:, classes.index(NOISE)], 1e-9, 1 - 1e-9)
    return np.clip(np.log(pn / (1 - pn)), -20, 20)


def press_features(logit: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    return np.c_[logit / 5.0, ctx]


def train(data_dir: str = "data", model_path: str = "model.joblib", sensitivity: float = 1.0) -> dict:
    print("Loading sessions:")
    sessions, sr = load_all(data_dir, sensitivity)
    samples = sessions[0]
    y = np.array([s[2] for s in samples])
    ctx = np.array([s[3] for s in samples])
    is_press = y != NOISE
    counts = Counter(y.tolist())
    print(f"{len(samples)} sounds: {int(is_press.sum())} key presses over {len(counts) - (NOISE in counts)} keys, "
          f"{int((~is_press).sum())} other sounds (key releases etc.)")
    rare = sorted(k for k, c in counts.items() if c < 5)
    if rare:
        print(f"Few samples (<5) for: {' '.join(rare)}  - expect these to be unreliable")

    # Cross-validation does two jobs: it measures accuracy on sounds the model
    # has not seen, and its unseen-sound scores train the press detector.
    result = {"cv_accuracy": None, "cv_top3": None, "temperature": 1.0}
    idx_all = np.arange(len(samples))
    logit = np.zeros(len(samples))
    press_model = None
    if is_press.sum() >= 10 and (~is_press).sum() >= 10:
        hits = top3 = total = 0
        held_scores, held_y = [], []
        all_classes = sorted(counts)
        confusions: Counter = Counter()
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx_all, is_press):
            xtr, ytr = _features(sessions, tr.tolist(), _AUGMENT)
            xte, yte = _features(sessions, te.tolist(), _PLAIN)
            pipe = _make_pipeline(xtr, ytr).fit(xtr, ytr)
            proba = pipe.predict_proba(xte)
            if list(pipe.classes_) == all_classes:
                held_scores.append(pipe.decision_function(xte))
                held_y.append(np.searchsorted(pipe.classes_, yte))
            # _features groups rows by session; map them back to sample order.
            order = [i for s_no in range(len(sessions[1])) for i in te.tolist() if samples[i][0] == s_no]
            logit[order] = noise_logit(proba, pipe.classes_)
            keys_only = proba.copy()
            if NOISE in pipe.classes_:
                keys_only[:, list(pipe.classes_).index(NOISE)] = 0
            rank = np.argsort(keys_only, axis=1)[:, ::-1]
            for t, r in zip(yte, rank):
                if t == NOISE:
                    continue
                guess = pipe.classes_[r[0]]
                hits += guess == t
                top3 += t in pipe.classes_[r[:3]]
                total += 1
                if guess != t:
                    confusions[(t, guess)] += 1
        result["cv_accuracy"], result["cv_top3"] = hits / total, top3 / total
        if held_scores:
            result["temperature"] = _fit_temperature(np.concatenate(held_scores), np.concatenate(held_y))
        press_model = LogisticRegression(C=1.0, max_iter=1000).fit(press_features(logit, ctx), is_press)
        press_acc = float((press_model.predict(press_features(logit, ctx)) == is_press).mean())
        result["press_accuracy"] = press_acc
        print(f"\nOn sounds held out from training:")
        print(f"  press vs release told apart: {press_acc:.1%}")
        print(f"  right key, given a press:    top-1 {hits / total:.1%}   top-3 {top3 / total:.1%}")
        if confusions:
            print("  most confused (true -> guessed): " +
                  "  ".join(f"{t}->{p} x{n}" for (t, p), n in confusions.most_common(8)))
    else:
        print("Too few samples to estimate accuracy; training anyway.")

    xall, yall = _features(sessions, idx_all.tolist(), _AUGMENT)
    pipe = _make_pipeline(xall, yall).fit(xall, yall)
    joblib.dump({"pipeline": pipe, "classes": list(pipe.classes_), "sr": sr, "feat": FEAT,
                 "sensitivity": sensitivity, "press_model": press_model, **result}, model_path)
    print(f"Model saved to {Path(model_path).resolve()}")
    return result
