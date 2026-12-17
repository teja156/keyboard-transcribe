---
name: keyboard-transcribe
description: Proof of concept of an acoustic side-channel attack on keyboards. Works out what was typed in a video or audio recording from the sound of the keys, for security research, demonstration and awareness. Use when the user asks to decode, recover, transcribe or "figure out" typing in a recording of their own or one they are authorized to test, mentions keystroke sounds, acoustic keystroke attacks or keyboard-transcribe, or asks to train/record keyboard samples for this. Scripts measure every click; Claude does the inference.
---

# keyboard-transcribe

A proof of concept of an acoustic side-channel attack: recover typed text from
keyboard sounds in a recording, to show how much typing leaks through a
microphone. The bundled program does the measuring. You do the reasoning. Neither
is enough alone: you cannot hear, and the trained model alone is wrong too often.

**Whose recording.** Work only on recordings of the user's own typing, or ones
they say they are authorized to test (a security assessment, a consenting
participant in a demo). If a request is plainly about someone else's typing
without their knowledge, such as a recording of another person entering a
password, decline and say why.

## Running the program

Everything goes through one launcher in this skill's folder (the folder this
SKILL.md is in):

```
python "<skill folder>/run.py" <command> [options]
```

Use `python3` where `python` is not Python 3. The first run sets itself up (a
private Python environment and packages, about a minute); it needs Python 3.10+
and `ffmpeg` on the PATH and says so if either is missing.

The user's own files are NOT in the skill folder. They live in `~/.keyboard-transcribe`
(or `KEYBOARD_TRANSCRIBE_HOME` if set), and survive updates of the skill:

| What | Where |
| --- | --- |
| Keyboard sound profiles | `~/.keyboard-transcribe/profiles/<id>/` |
| A profile's training sessions | `.../profiles/<id>/data/<session>/` |
| A profile's trained model | `.../profiles/<id>/model.joblib` |
| Web interface results | `~/.keyboard-transcribe/web_data/` |

## Keyboard sound profiles

A profile is one keyboard + microphone + room. Each has its own sessions, coverage
and model; a model from one profile is useless on another. `run.py profiles` lists
them and marks the active one, which every command uses unless you pass
`--profile <id or name>`. Also: `profile-new <name>`, `profile-rename <profile> <new name>`,
`profile-use <profile>`.

### Choosing the profile is the first step of every decode

Do this before `evidence`, every time. Never let the active profile be used silently.

1. Run `profiles`.
2. Decide which applies:
   - **The user named the keyboard or profile** in their request: use it.
   - **Otherwise, ask** (with the question tool if you have one). Offer every profile
     by name, plus **"A different keyboard (not trained)"**. Ask even when there is
     only one profile: the recording may not have been made on it. Mark the active
     profile as the likely answer, but let the user choose.
   - Skip the question only if the user already answered it earlier in this
     conversation for recordings from the same setup.
3. **Say which profile you are using** in one line before you measure, for example:
   "Using the profile *Desk keyboard* (trained, 2,075 key presses)."
4. Pass it explicitly on every command: `--profile <id>`, or `--profile none` for an
   untrained keyboard.

With `--profile none`, or a profile that has no model yet, the program still
measures every sound but gives no key candidates. Decode from the screen,
same-sounding sounds and language only, expect more guesses, and tell the user
that recording a profile for that keyboard would improve it.

If the candidates look wrong for a recording (confident keys that make no sense,
or almost everything called a release), the profile is probably the wrong one. Say
so and ask, rather than pressing on.

## The three jobs

| The user wants | Do this |
| --- | --- |
| To add training data | "Training" below |
| The text typed in a recording | "Decoding" below |
| To know how good it is | Report the accuracy `train` prints, and say what you verified |

## Training

Recording needs the user at the keyboard. The easiest way is the Train tab of the
web interface (`run.py web`). The terminal way, which the user runs themself:

1. `python "<skill folder>/run.py" devices` then `python "<skill folder>/run.py" record <name> --device N --target everything`
   (`--target` is what the session should cover: `everything`, `letters`, `numbers` or `special`;
   the text is written to fill the keys that profile has least of. Only the web
   interface can label the Shift key, so use it for `special`.)
   - types prompted lines into the terminal; every press is labelled automatically.
2. **Best practice:** have their normal recording software (OBS) recording at the
   same time, then run `python "<skill folder>/run.py" use-video <name> <video file> <name>-video`.
   This re-labels the *video's own audio*, so training matches the capture path of
   real videos. A session recorded only by `record` can sound different from the
   same microphone recorded through OBS (gain, filters, noise suppression).
3. `python "<skill folder>/run.py" train --profile <id>` - uses every session in that profile and
   replaces its model (about half a minute). Read out the held-out accuracy it prints.

Sessions go into the active profile unless `--profile` is given. For a different
keyboard or microphone, make a new profile first (`profile-new <name>`); never mix
two keyboards in one profile.

More sessions help more than anything else. Fewer than ~10 samples of a key means
that key is unreliable. The Train tab's keyboard map shows samples per key and,
separately, how often each Shift character was typed.

## Decoding

### 1. Build the evidence

```
python "<skill folder>/run.py" evidence "<media file>" --profile <id or none> --out "<scratch folder>"
```

The first lines of `evidence.txt` name the model that was used. Check it is the
profile you meant.

Put the output folder in your scratchpad, not next to the user's video. It writes:

- `evidence.txt` - one line per detected sound. Read the whole file.
- `spec_*.png` - spectrogram strips with each sound numbered. Look at one or two
  to sanity-check where presses are; they are not precise enough to tell keys apart.
- `frame_*.png` - video frames just before and after each burst of typing.

### 2. Read the evidence columns

| Column | Meaning | How far to trust it |
| --- | --- | --- |
| `loud` (`w` = weak) | peak level of the click | Presses are usually louder than the release that follows. Weak sounds cannot be identified by sound. |
| `gap<` `gap>` | seconds to previous / next sound | A release follows its press by roughly 0.06-0.15 s. |
| `pRel` | model's probability the sound is a release or bump | A hint only. It is often wrong on a recording that differs from training. |
| candidates | top key guesses with calibrated probabilities | Good when one key has >0.5. Otherwise the true key is often 2nd-5th, or a physical neighbour of a listed key. |
| same-sounding | other sounds in this file that match (similarity) | Strong evidence. >=0.85 between two loud presses usually means the same key. Works even when the model fails. |
| `lag` `level` | stereo position (only for true stereo) | Left-to-right position on the keyboard. Calibrate with keys you already know. |

The header says whether the file is true stereo and whether it clips. If true
stereo, the model's candidates come from one channel and are less reliable; lean
on same-sounding and stereo position.

### 3. Look at the screen first

Open the frames. Anything the screen shows is better evidence than any sound:

- **Typed text visible** (terminal, editor, form field): read it. Then the audio's
  only job is timing - match each visible character to a press in order.
- **Partly visible** (a username in clear text, then a masked password): the
  visible part gives known letters. Find their presses, and use "same-sounding"
  to find the same keys elsewhere.
- **Masked field**: count the dots frame by frame to get the exact time of every
  character and every deletion. Make a contact sheet:
  `python "<skill folder>/run.py" frames "<media>" --out sheet.png --range <start>,<end>,0.034 --crop w:h:x:y`
  (crop is in source pixels). Sound lags the picture by a roughly constant amount
  (about 0.1-0.2 s in OBS recordings); measure it on a few clear presses, then
  each dot tells you which sound is its press.
- For specific moments: `python "<skill folder>/run.py" frames "<media>" --out <folder> --times 3.2,4.5`

### 4. Decide which sounds are key presses

Work through one burst of typing at a time (blank lines in `evidence.txt` mark pauses).

- Expect roughly alternating press, release. Presses: louder, low `pRel`, a
  confident candidate. Releases: quieter, 0.06-0.15 s after a press.
- In fast typing the next press can land before the previous release, so do not
  force strict alternation.
- Space and Enter are distinctive and usually right when the model is confident;
  use them to split the stream into words and lines.
- If the count of presses in a word is uncertain, try both counts against step 5.
- For a long passage of ordinary prose, `python "<skill folder>/run.py" suggest "<evidence folder>"`
  prints a rough dictionary-word draft. It is wrong about many words; use it only
  as a hint for where words begin and end.

### 5. Infer the text

Combine, in this order of trust:

1. Screen evidence and known letters.
2. Same-key constraints from "same-sounding" (a word with positions 2 and 3
   equal, repeats of an earlier word, the same word typed twice after a retype).
3. Confident candidates (>0.5).
4. Weaker candidates, allowing physical neighbours on a QWERTY layout.
5. Language and context: what word, command or sentence fits the pattern, what
   the user is doing in the video, what they typed earlier in the same video.
6. Rhythm: a pause inside a string often falls on a word boundary.

Retypes are a gift: if something was typed, deleted and typed again, line the
attempts up - each one checks the other.

**Shift.** If the profile was trained with Shift (web interface sessions), `shift`
appears as a candidate key. It types nothing itself: it changes the next key
(a letter becomes a capital, `2` becomes `@`, `[` becomes `{` and so on, US
layout). In the decisions file write the resulting character (`@`, `A`) on the
key's own sound and leave the shift sound out. If the profile has no `shift`
samples, Shift is not detected: output is lower-case and unshifted unless the
screen or context shows otherwise, and you should say so if case matters.

### 6. Write the result

Write a decisions file, one press per line:

```
# <sound number> <key>   add " ?" when it is a guess
3 h
4 e ?
12 space
38 enter
57 backspace
@12.98 d ?      # a press at 12.98 s that was not detected as a sound
```

`<key>` is the literal character to display (so `A` or `@` are fine), or one of
`space enter tab backspace`. Sounds you leave out are treated as non-keys.

```
python "<skill folder>/run.py" captions "<evidence folder>" decisions.txt
```

This writes `<media>.typed.txt`, `.typed.json`, `.typewriter.srt` (caption grows
key by key) and `.lines.srt` (one caption per line) next to the media file. Use
`--out <prefix>` to write elsewhere.

### 7. Report honestly

Give the recovered text first, and name the keyboard sound profile you used. Then say, per part of the text, what it rests on:
read from the screen, matched by sound to a known key, the model's confident
guess, or inferred from language. A sentence that "fits" is not confirmed; mark
those characters with `?` and tell the user which they are. If the result is
mostly inference, say that plainly and ask them to confirm.

### 8. Give alternatives for unsure parts

The user wants a wordlist, not a single bet, wherever you are unsure. Next to the
captions write `<media>.candidates.txt`:

- one section per unsure span, with its time range and the characters you are
  sure of (use `.` for unknown ones);
- the alternatives one per line, most likely first, each consistent with the
  sure characters and the number of presses (say so if the count itself is unsure);
- for a short unsure line, also list whole-line combinations;
- for a password or random string, build the list from the per-key candidates
  (top 2-3 keys per unsure position) rather than from dictionary words.

The captions use the top alternative. Show the list in your answer too.

### 9. Show it in the web interface

The project has a local web interface (`run.py web`, http://localhost:8765)
where the user watches the video with the text appearing in time, sees which
characters are guesses, reads your alternatives and corrects keys. After decoding,
put your result there:

```
python "<skill folder>/run.py" web-add "<media>" --profile <id or none> --decisions decisions.txt --candidates candidates.txt --source claude
```

Then tell the user to open the interface (start it for them if it is not running).
The interface cannot decode or accept recordings by itself: a recording only
appears there once you add it with `web-add`. Always finish a decode with it.

The interface also has a Train tab that records a training session in the browser
and retrains the model; prefer pointing the user there over the terminal commands.

## What to expect

- Real words, sentences and shell commands: good, because context fills gaps.
- Random strings and strong passwords: only as good as the per-key evidence.
  Report the certain characters and give candidates for the rest; do not invent.
- A recording made on a different microphone or capture path than the training
  data: ignore the model's candidates and work from the screen, same-sounding
  and stereo position.
- Long videos: work in bursts and keep notes; do not try to hold hundreds of
  sounds in your head at once.

Use this only on recordings of the user's own typing, or ones they are authorized to test.
