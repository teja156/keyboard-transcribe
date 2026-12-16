"""Dictionary-based word correction.

The classifier gives a probability for every key at every keystroke. For each
typed word we score every dictionary word of the same length by how well it
fits those probabilities plus how common the word is, and keep it if it beats
the raw guess.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import char_to_key


class Lexicon:
    def __init__(self, classes, vocab_file: str | None = None, top_n: int = 50000,
                 vocab_freq: float = 3e-4):
        self.col = {k: i for i, k in enumerate(classes)}
        entries: dict[tuple, tuple[float, str]] = {}
        try:
            from wordfreq import get_frequency_dict
            freq = get_frequency_dict("en")
            for word, f in sorted(freq.items(), key=lambda kv: -kv[1])[:top_n]:
                self._add(entries, word, f, word)
        except Exception as exc:  # dictionary is optional; the custom vocab still works
            print(f"(English word list unavailable: {exc})")
        if vocab_file:
            for line in Path(vocab_file).read_text(encoding="utf-8").splitlines():
                for word in line.split():
                    self._add(entries, word, vocab_freq, word, override=True)
        by_len: dict[int, list] = {}
        for cols, (f, display) in entries.items():
            by_len.setdefault(len(cols), []).append((cols, f, display))
        self.by_len = {
            n: (np.array([c for c, _, _ in items]),
                np.log(np.array([f for _, f, _ in items])),
                [d for _, _, d in items])
            for n, items in by_len.items()
        }

    def _add(self, entries, word, f, display, override=False):
        keys = [char_to_key(c) for c in word]
        if not keys or any(k is None or len(k) != 1 or k not in self.col for k in keys):
            return
        cols = tuple(self.col[k] for k in keys)
        if override or cols not in entries:
            entries[cols] = (f, display)

    def correct(self, logp: np.ndarray, lm_weight: float = 1.0, oov_freq: float = 1e-8):
        """Best reading of one word's log-probabilities.

        Returns (word, score); word is None when the raw guess beats every
        dictionary word (the raw guess pays the "not a known word" penalty).
        """
        n = len(logp)
        raw = float(logp.max(1).sum() + lm_weight * np.log(oov_freq))
        if n not in self.by_len:
            return None, raw
        idx, logf, display = self.by_len[n]
        scores = logp[np.arange(n), idx].sum(1) + lm_weight * logf
        best = int(np.argmax(scores))
        if scores[best] > raw:
            return display[best], float(scores[best])
        return None, raw
