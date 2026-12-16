"""First-draft reading of a long stretch of typing, for a human/AI to correct.

Finds the most likely sequence of dictionary words for the sounds in an evidence
folder, deciding at the same time which sounds are presses and which are
releases. It is a draft: it knows word frequencies, not grammar or meaning.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .audio import featurize
from .dataset import NOISE
from .evidence import load_channels

_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]


def _neighbours() -> dict[str, set[str]]:
    pos = {c: (r, i + 0.5 * r) for r, row in enumerate(_ROWS) for i, c in enumerate(row)}
    return {a: {b for b, (r2, x2) in pos.items() if b != a and abs(r2 - r1) <= 1 and abs(x2 - x1) <= 1.1}
            for a, (r1, x1) in pos.items()}


def _emissions(meta: dict, model: dict):
    from .train import soft_proba
    sr = model["sr"]
    st = load_channels(meta["media"], sr)
    ref = st[:, 0] if meta.get("true_stereo") else st.mean(1)
    onsets = np.array([int(round(e["t"] * sr)) for e in meta["events"]])
    proba = soft_proba(model, featurize(ref, sr, onsets, cfg=model["feat"]))
    classes = list(model["classes"])
    p_rel = proba[:, classes.index(NOISE)] if NOISE in classes else np.zeros(len(onsets))
    keys = proba.copy()
    if NOISE in classes:
        keys[:, classes.index(NOISE)] = 0
    keys /= keys.sum(1, keepdims=True) + 1e-12
    col = {k: i for i, k in enumerate(classes)}
    # A wrong guess is most often a physical neighbour of the right key.
    smooth = keys.copy()
    for a, near in _neighbours().items():
        if a in col:
            cols = [col[b] for b in near if b in col]
            if cols:
                smooth[:, col[a]] = 0.75 * keys[:, col[a]] + 0.25 * keys[:, cols].max(1)
    return np.log(np.clip(smooth, 2e-3, 1)), np.clip(p_rel, 0.15, 0.85), col


def suggest(evidence_dir: str, model_path: str = "model.joblib", first: int | None = None,
            last: int | None = None, lm_weight: float = 0.8, beam: int = 4000, top_words: int = 40000,
            press_bonus: float = 3.0, quiet: bool = False) -> str:
    import joblib
    from wordfreq import get_frequency_dict

    meta = json.loads((Path(evidence_dir) / "evidence.json").read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    logp, p_rel, col = _emissions(meta, model)
    lo = first or 0
    hi = (last if last is not None else len(logp) - 1) + 1

    # Trie of words. Node 0 is "between words".
    children: list[dict[int, int]] = [{}]
    word_at: dict[int, tuple[str, float]] = {}
    freq = get_frequency_dict("en")
    for word, f in sorted(freq.items(), key=lambda kv: -kv[1])[:top_words]:
        if not word.isalpha() or not word.isascii() or (len(word) == 1 and word not in "ai"):
            continue
        node = 0
        for ch in word:
            c = col.get(ch)
            if c is None:
                node = -1
                break
            nxt = children[node].get(c)
            if nxt is None:
                nxt = len(children)
                children.append({})
                children[node][c] = nxt
            node = nxt
        if node > 0 and node not in word_at:
            word_at[node] = (word, lm_weight * float(np.log(f)))
    sp, en = col.get("space"), col.get("enter")

    scores = {0: 0.0}
    back: list[dict[int, tuple[int, str]]] = []
    for i in range(lo, hi):
        # The bonus offsets the cost of naming a key, so that about half the
        # sounds end up as presses (every press has a release).
        skip, press = float(np.log(p_rel[i])), float(np.log(1 - p_rel[i])) + press_bonus
        row = logp[i]
        new: dict[int, float] = {}
        bp: dict[int, tuple[int, str]] = {}

        def put(node, score, prev, act):
            if score > new.get(node, -1e18):
                new[node] = score
                bp[node] = (prev, act)

        for node, s in scores.items():
            put(node, s + skip, node, "")
            base = s + press
            for c, nxt in children[node].items():
                put(nxt, base + row[c], node, "k")
            if node in word_at:
                bonus = word_at[node][1]
                if sp is not None:
                    put(0, base + row[sp] + bonus, node, " ")
                if en is not None:
                    put(0, base + row[en] + bonus, node, "\n")
            elif node == 0:
                if sp is not None:
                    put(0, base + row[sp] - 4.0, node, "")   # stray extra space
                if en is not None:
                    put(0, base + row[en], node, "\n")
        if len(new) > beam:
            cut = sorted(new.values(), reverse=True)[beam]
            new = {n: s for n, s in new.items() if s >= cut}
        scores = new
        back.append(bp)

    ends = {n: s + (word_at[n][1] if n in word_at else (0.0 if n == 0 else -30.0)) for n, s in scores.items()}
    node = max(ends, key=ends.get)
    out: list[tuple[int, str]] = []
    tail = word_at[node][0] if node in word_at else ""
    pieces: list[str] = [tail]
    marks: list[tuple[int, str]] = []
    for step in range(len(back) - 1, -1, -1):
        prev, act = back[step][node]
        if act in (" ", "\n"):
            pieces.append(act)
            pieces.append(word_at[prev][0] if prev in word_at else "")
            marks.append((lo + step, "space" if act == " " else "enter"))
        elif act == "k":
            marks.append((lo + step, "k"))
        node = prev
    text = "".join(reversed(pieces))
    # Per-word listing with the sound numbers used, so a reader can check each word.
    marks.reverse()
    lines, cur = [], []
    words = text.replace("\n", " \n ").split(" ")
    words = [w for w in words if w != ""]
    wi = 0
    for idx, kind in marks:
        if kind == "k":
            cur.append(idx)
        else:
            w = words[wi] if wi < len(words) else "?"
            while w == "\n" and wi + 1 < len(words):
                wi += 1
                w = words[wi]
            lines.append(f"{w:14s} sounds {cur}  then {kind} #{idx}")
            cur = []
            wi += 1
    if cur:
        lines.append(f"{tail:14s} sounds {cur}")
    if not quiet:
        print(text)
        print("-" * 60)
        print("\n".join(lines))
    return text
