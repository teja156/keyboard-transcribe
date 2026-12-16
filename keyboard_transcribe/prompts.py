"""Training text that covers the keyboard in as few key presses as it can.

The text is written for the person each time: it counts what the profile's
existing sessions hold and writes lines that give every wanted key its share,
with extra for the keys they have least of. Lines are real words and realistic
number / symbol snippets, so the typing rhythm is natural.

A session has a *target*:
    everything  letters, numbers, punctuation and Shift characters (longest)
    letters     a-z
    numbers     0-9 with the separators that go with them
    special     punctuation and the Shift characters: @ # $ % & * ( ) _ + { } | : " < > ? ! ~ ^

A Shift character is two key presses: Shift, then the key under it (@ is Shift+2).
The key under it sounds the same either way, so what these lines add is samples
of the Shift key itself and of the keys typed while it is held.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from .dataset import SHIFT, char_to_key

LETTERS = list("abcdefghijklmnopqrstuvwxyz")
DIGITS = list("0123456789")
SYMBOLS = list("-=[];',./\\`")
SHIFT_CHARS = list('~!@#$%^&*()_+{}|:"<>?')
CHAR_KEYS = LETTERS + DIGITS + SYMBOLS                 # physical character keys
ALL_KEYS = CHAR_KEYS + ["space", "enter", "backspace", "tab", SHIFT]
TARGETS = {
    "everything": "Everything: letters, numbers and special characters (longest)",
    "letters": "Letters only",
    "numbers": "Numbers",
    "special": "Special characters: @ # $ % & * ( ) { } and other punctuation",
}

SHIFT_GOOD = 8          # Shift-typed samples of one character that count as well covered

BACKSPACE_LINE = "[type any 6 letters, then press Backspace 6 times]"
TAB_LINE = "[press Tab 6 times]"

_BLOCK = {"qaeda", "iraq", "jew", "islam", "muslim", "christ", "isis", "gay", "lesbian", "drug", "dead", "death",
          "holocaust", "kkk", "xxx", "bbw", "milf", "kill", "murder", "suicide", "terror", "hitler", "jihad",
          "fuck", "shit", "bitch", "cunt", "dick", "cock", "pussy", "nigger", "nigga", "fag", "slut", "whore",
          "rape", "porn", "anal", "sexy", "nazi", "piss", "damn", "crap", "ass", "penis", "vagina", "boob"}
_SHORT = ["log", "tmp", "src", "app", "var", "etc", "bin", "home", "data", "main", "test", "user", "file",
          "web", "api", "old", "new", "max", "min", "key", "job", "zip", "fix", "box", "quiz"]


def existing_counts(data_dir) -> Counter:
    """Labelled presses per key across every session already recorded."""
    c: Counter = Counter()
    d = Path(data_dir) if data_dir else None
    if d and d.exists():
        for f in d.glob("*/events.json"):
            try:
                c.update(e["key"] for e in json.loads(f.read_text(encoding="utf-8"))["events"])
            except Exception:
                pass
    return c


def shifted_counts(data_dir) -> Counter:
    """Presses typed with Shift held, per resulting character (@, {, A ...)."""
    c: Counter = Counter()
    d = Path(data_dir) if data_dir else None
    if d and d.exists():
        for f in d.glob("*/events.json"):
            try:
                c.update(e["char"] for e in json.loads(f.read_text(encoding="utf-8"))["events"] if e.get("char"))
            except Exception:
                pass
    return c


def _need(have: Counter, keys: list[str], per_key: int) -> dict[str, int]:
    """New presses wanted per key: `per_key`, plus up to half again for keys that lag behind."""
    counts = sorted(have.get(k, 0) for k in CHAR_KEYS)
    level = counts[len(counts) // 2] if have else 0
    return {k: per_key + min(per_key // 2, max(0, level - have.get(k, 0))) for k in keys}


_WORD_CACHE: list[str] = []


def _words(rng: random.Random) -> list[str]:
    if _WORD_CACHE:
        words = _WORD_CACHE[:]
        rng.shuffle(words)
        return words
    try:
        from wordfreq import top_n_list
        words = [w for w in top_n_list("en", 16000) if w.isascii() and w.isalpha() and 4 <= len(w) <= 9
                 and any(v in w for v in "aeiou") and not any(w[i] == w[i + 1] == w[i + 2] for i in range(len(w) - 2))]
    except Exception:
        words = ("quick brown jumps lazy package wizard vexing sphinx quartz judge example keyboard "
                 "puzzle frozen bakery maximum subject hijack equip waxy zebra").split()
    words = [w for w in words if not any(b in w for b in _BLOCK)]
    _WORD_CACHE[:] = words
    rng.shuffle(words)
    return words


def _picker(rng: random.Random, need: dict[str, int], pool: list[str]):
    """Choose from `pool`, favouring what is still needed."""
    def pick(k: int = 1) -> str:
        weighted = [x for x in pool for _ in range(1 + 2 * max(0, need.get(x, 0)))]
        return "".join(rng.choice(weighted) for _ in range(k))
    return pick


def _number_snippets(rng: random.Random, need: dict[str, int], n: int = 250) -> list[str]:
    d, w = _picker(rng, need, DIGITS), lambda: rng.choice(_SHORT)
    makers = [
        lambda: f"{d(3)}.{d(3)}.{d(2)}.{d(2)}",
        lambda: f"{d(4)}-{d(2)}-{d(2)}",
        lambda: f"{d(2)}.{d(2)}, {d(3)}.{d()}",
        lambda: f"{d(3)} {d(3)} {d(4)}",
        lambda: f"{d(2)}/{d(2)}/{d(4)}",
        lambda: f"{d(5)} {d(5)}",
        lambda: f"{w()}{d(2)} {w()}{d(3)}",
        lambda: f"{d()}, {d()}, {d()}, {d()}, {d()}",
    ]
    return [rng.choice(makers)() for _ in range(n)]


def _symbol_snippets(rng: random.Random, need: dict[str, int], n: int = 250) -> list[str]:
    """Unshifted punctuation in realistic settings."""
    d, w = _picker(rng, need, DIGITS), lambda: rng.choice(_SHORT)
    makers = [
        lambda: f"/{w()}/{w()}-{d(2)}.{w()}",
        lambda: f"\\{w()}\\{w()}{d(2)}",
        lambda: f"[{d()}, {d()}, {d()}];",
        lambda: f"{w()}={d(2)}; {w()}={d(2)}",
        lambda: f"'{w()}' `{w()}`",
        lambda: f"{w()}[{d()}]='{d(2)}'",
        lambda: f"`{w()} -{rng.choice(LETTERS)} {d(3)}`",
        lambda: f"it's {d(2)}; don't",
        lambda: f"{w()}; {w()}; {d(2)}, {d(2)}",
        lambda: f"{w()}, {w()}, {w()};",
        lambda: f"[{d(2)}] [{d(2)}] ={d(2)}",
        lambda: f"{w()}/{d(2)}/{d(2)} \\{d(2)}",
        lambda: f"{w()}\\{d(3)}=[{d()}]",
    ]
    return [rng.choice(makers)() for _ in range(n)]


def _shift_snippets(rng: random.Random, need: dict[str, int], n: int = 300) -> list[str]:
    """Shift characters the way people really type them."""
    d, w = _picker(rng, need, DIGITS), lambda: rng.choice(_SHORT)
    cap = lambda: rng.choice(_SHORT).capitalize()
    makers = [
        lambda: f"{w()}@{w()}.com",
        lambda: f"#{w()} #{w()}{d()}",
        lambda: f"${d(2)}.{d(2)} ${d(3)}",
        lambda: f"{d(2)}% {d(3)}%",
        lambda: f"{w()} && {w()}",
        lambda: f"{w()} * {d()} + {d()}",
        lambda: f"({w()}, {w()})",
        lambda: f"{{{w()}: \"{w()}\"}}",
        lambda: f"{w()} | {w()} | {w()}",
        lambda: f"<{w()}> </{w()}>",
        lambda: f"{w()}? {cap()}!",
        lambda: f"~/{w()}/{w()}_{w()}",
        lambda: f"{d()}^{d()} {w()}_{d(2)}",
        lambda: f"{cap()}: \"{w()}\"",
        lambda: f"{w()}_{w()}({d()}) + {d()}",
        lambda: f"{w()} > {w()} < {w()}",
        lambda: f"~{w()} !{w()} ^{w()}",
        lambda: f"{{{d()}}} {{{d()}}} |{d()}|",
        lambda: f"{cap()} {cap()} {cap()}",
        lambda: f"{w()}:{d(2)} {w()}:{d(2)}?",
    ]
    return [rng.choice(makers)() for _ in range(n)]


def _gain(token: str, need: dict[str, int]) -> float:
    """Still-needed presses covered per keystroke, with a penalty for presses nobody needs."""
    c = Counter(ch for ch in token if ch != " ")
    got = sum(min(n, max(0, need.get(k, 0))) for k, n in c.items())
    waste = sum(c.values()) - got + token.count(" ") + 1     # +1: the space or Enter after it
    return (got - 0.6 * waste) / (len(token) + 1) if got else -1.0


def _fill(pool, keys: list[str], need: dict[str, int], rng: random.Random, limit: int) -> list[str]:
    """Greedy: keep choosing the token that covers the most still-needed presses per keystroke.

    `pool` is a list, or a function returning fresh candidates for the current need.
    """
    chosen: list[str] = []
    fixed = None if callable(pool) else pool[:]
    while any(need.get(k, 0) > 0 for k in keys) and len(chosen) < limit:
        cands = pool() if fixed is None else fixed
        if not cands:
            break
        top = sorted(cands, key=lambda t: _gain(t, need), reverse=True)[:3]
        if _gain(top[0], need) <= -1.0:
            break
        pick = rng.choice([t for t in top if _gain(t, need) >= _gain(top[0], need) - 0.05])
        chosen.append(pick)
        for ch in pick:
            if ch in need:
                need[ch] -= 1
        if fixed is not None:
            fixed.remove(pick)
    return chosen


def _lines(tokens: list[str], width: int = 40) -> list[str]:
    out, cur = [], ""
    for t in tokens:
        if cur and len(cur) + 1 + len(t) > width:
            out.append(cur)
            cur = t
        else:
            cur = f"{cur} {t}" if cur else t
    if cur:
        out.append(cur)
    return out


def _interleave(groups: list[list[str]]) -> list[str]:
    """Mix line groups evenly, so hands keep moving between areas of the keyboard."""
    groups = [g for g in groups if g]
    out: list[tuple[float, int, str]] = []
    for gi, g in enumerate(groups):
        out += [((i + 0.5) / len(g), gi, line) for i, line in enumerate(g)]
    return [line for _, _, line in sorted(out)]


def make_prompts(have: Counter | None = None, target: str = "everything", per_key: int = 10,
                 rng: random.Random | None = None, have_shift: Counter | None = None) -> list[str]:
    """Lines to type. BACKSPACE_LINE and TAB_LINE are tasks, not text to copy."""
    if target not in TARGETS:
        raise SystemExit(f"Unknown target '{target}'. Choose from: {', '.join(TARGETS)}")
    rng = rng or random.Random()
    have = have or Counter()
    groups: list[list[str]] = []
    if target in ("everything", "letters"):
        need = _need(have, LETTERS, per_key)
        groups.append(_lines(_fill(_words(rng), LETTERS, need, rng, limit=400)))
    if target in ("everything", "numbers"):
        need = _need(have, DIGITS, per_key if target == "everything" else per_key + 4)
        groups.append(_lines(_fill(lambda: _number_snippets(rng, need), DIGITS, need, rng, limit=200), width=32))
    if target in ("everything", "special"):
        # Shift characters first: typing them also gives samples of the keys under them.
        quota = 4 if target == "everything" else 6
        have_shift = have_shift or Counter()
        # Characters this profile already has plenty of get a token amount; the rest get the full quota.
        shift_need = {c: (quota if have_shift.get(c, 0) < SHIFT_GOOD else 2) for c in SHIFT_CHARS}
        shift_tokens = _fill(lambda: _shift_snippets(rng, shift_need), SHIFT_CHARS, shift_need, rng, limit=200)
        need = _need(have, SYMBOLS, per_key if target == "everything" else per_key - 2)
        for tok in shift_tokens:
            for ch in tok:
                k = char_to_key(ch)
                if k in need:
                    need[k] -= 1
        symbol_tokens = _fill(lambda: _symbol_snippets(rng, need), SYMBOLS, need, rng, limit=200)
        groups.append(_lines(shift_tokens, width=30))
        groups.append(_lines(symbol_tokens, width=32))
    lines = _interleave(groups)
    tasks = 2 if target == "everything" else 1
    step = max(1, len(lines) // (tasks + 1))
    for n in range(tasks):
        at = min(len(lines), (n + 1) * step + 2 * n)
        lines.insert(at, BACKSPACE_LINE)
        lines.insert(at + 1, TAB_LINE)
    return lines


def summary(lines: list[str]) -> dict:
    """Expected presses per physical key if the lines are typed as shown."""
    c: Counter = Counter()
    for line in lines:
        if line in (BACKSPACE_LINE, TAB_LINE):
            c["backspace" if line == BACKSPACE_LINE else "tab"] += 6
        else:
            for ch in line:
                c[char_to_key(ch)] += 1
                if ch in SHIFT_CHARS or ch.isupper():
                    c[SHIFT] += 1
        c["enter"] += 1
    return {"presses": sum(c.values()), "lines": len(lines), "counts": dict(c),
            "space_share": round(c["space"] / max(1, sum(c.values())), 3)}


def for_session(data_dir, target: str = "everything", rng: random.Random | None = None) -> list[str]:
    """Prompts for one new session, taking into account what `data_dir` already holds."""
    return make_prompts(existing_counts(data_dir), target, 10, rng, shifted_counts(data_dir))
