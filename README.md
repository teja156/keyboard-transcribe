# keyboard-transcribe

Work out what you typed in a video from the **sound of your keyboard**, and get
captions (SRT) timed to the typing, ready to drop on an editing timeline.

It is a [Claude Code](https://claude.com/claude-code) skill plus a small local
program:

- the **program** listens to the recording and measures every click: when it
  happened, how loud, which key your trained model thinks it is, and which other
  clicks in the same recording sound like the same key;
- **Claude** reads those measurements (and the screen, if the video shows one) and
  reasons out the text the way a person would: word shapes, repeated keys,
  context, language. Where it is unsure it says so and gives you a ranked list of
  other readings.

A local web interface shows the result next to the video, lets you correct any
key, and records training data.

> This is a proof of concept. It works best on ordinary words, sentences and
> commands, where context fills the gaps. Random strings are only as good as the
> per-key evidence.

## Requirements

- [Claude Code](https://claude.com/claude-code)
- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/) on your PATH
  (`winget install Gyan.FFmpeg`, `brew install ffmpeg` or `sudo apt install ffmpeg`)

## Install

Clone this repository into your Claude Code skills folder.

macOS / Linux:

```bash
git clone https://github.com/teja156/keyboard-transcribe ~/.claude/skills/keyboard-transcribe
```

Windows (PowerShell):

```powershell
git clone https://github.com/teja156/keyboard-transcribe "$env:USERPROFILE\.claude\skills\keyboard-transcribe"
```

That is all. The first time it runs, it creates its own Python environment and
installs its packages (about a minute). To update later, `git pull` in that folder.

## Use

In Claude Code, just ask:

- "Decode the typing in `C:\videos\demo.mp4`"
- "Make captions for what I type in this recording"
- "I want to add keyboard training data"

The first time you ask for a decode, Claude lists your keyboard sound profiles
and asks which keyboard the recording was made on (or "a different keyboard, not
trained"). It tells you which one it is using before it starts.

Or open the web interface yourself.

macOS / Linux:

```bash
python3 ~/.claude/skills/keyboard-transcribe/run.py web
```

Windows (PowerShell):

```powershell
python "$env:USERPROFILE\.claude\skills\keyboard-transcribe\run.py" web
```

It opens http://localhost:8765.

- **Videos** - every recording Claude Code has decoded for you. The typed text
  fills in as the video plays; guessed characters are amber. Click any character,
  or any bar in the sound timeline, to see what the model heard and to correct it.
  Download the text and SRT captions. You do not add recordings here: ask Claude
  Code to decode one and it appears.
- **Train** - the page listens while you type the lines it shows. It follows your
  real key presses: correct keys turn green, wrong ones red, and you can fix them
  with Backspace or carry on (every press is labelled by the key you actually hit,
  so mistakes are still good data). Then press Train, which takes about half a
  minute. Your browser will ask for microphone permission; the page turns off the
  browser's noise suppression and echo cancellation itself, because they erase
  key clicks.

The page does not decode anything itself. Decoding needs reasoning, and that
happens in Claude Code through the skill.

## Keyboard sound profiles and training

Every keyboard, microphone and room sounds different. A **keyboard sound profile**
is one such combination. Each profile has its own recording sessions, its own
coverage and its own model; all sessions in a profile add up. Make a new profile
when you change keyboard or microphone, and rename profiles whenever you like.

When you start a session you choose what it should cover:

| Target | What you type |
| --- | --- |
| Everything | Letters, numbers, punctuation and Shift characters. The longest. |
| Letters | Real words chosen so rare letters get their share. |
| Numbers | Digits in realistic shapes (addresses, dates, amounts). |
| Special characters | `@ # $ % & * ( ) { } | : " < > ?` and the plain punctuation keys. |

The text is written for you each time, to fill the keys that profile has least of
in as few presses as possible.

The Train tab shows a keyboard map of the profile's coverage. Each key has two
halves: the bottom is the key itself with its number of samples (20 or more is
good), the top is the character it types with Shift (`@`, `{`, capitals) and how
often that was typed (8 or more is good). A character like `@` is Shift + `2`:
it counts on both halves of the `2` key, and the Shift key is learned as a key of
its own.

- Easiest: the **Train** tab of the web interface. It follows your real key
  presses, shows wrong keys in red and lets you fix them with Backspace.
- Terminal (Windows): `run.py devices`, then
  `run.py record my-desk --device N --target everything`, then `run.py train`.
  The terminal cannot see the Shift key, so use the Train tab for special characters.
- Best match for real videos: keep your screen recorder (for example OBS) running
  while you do `record`, then `run.py use-video my-desk recording.mp4 my-desk-video`.
  That trains on the audio your videos actually have.
- Profiles from the terminal: `run.py profiles`, `profile-new`, `profile-rename`,
  `profile-use`; add `--profile <name>` to any command to use a specific one, or
  `--profile none` to measure a recording from a keyboard you have not trained.

Decoding works without any training too, just with more guessing: Claude then
relies on the screen, on which clicks sound alike, and on language.

## Where your files are kept

Nothing personal is stored in the skill folder, and the program itself sends nothing anywhere.

| What | Where |
| --- | --- |
| Keyboard sound profiles | `~/.keyboard-transcribe/profiles/<profile>/` |
| A profile's sessions (audio + key log) | `.../profiles/<profile>/data/` |
| A profile's trained model | `.../profiles/<profile>/model.joblib` |
| Web interface results | `~/.keyboard-transcribe/web_data/` |
| The program's Python environment | `~/.keyboard-transcribe/venv/` |

On Windows `~` is `C:\Users\<you>`. Set the `KEYBOARD_TRANSCRIBE_HOME` environment
variable to keep them somewhere else. Delete the folder to remove everything.

The web interface listens on your own computer only. When you ask Claude Code to
decode a recording, the measurements and video frames go to Claude through your
own Claude Code login, like any other Claude Code request.

## Commands

All through `python run.py <command>`:

| Command | What it does |
| --- | --- |
| `web` | Open the web interface |
| `profiles`, `profile-new`, `profile-rename`, `profile-use` | Manage keyboard sound profiles |
| `devices`, `record`, `use-video`, `label`, `train` | Collect training data and train |
| `evidence <media>` | Measure every sound; writes the evidence sheet, spectrograms and frames |
| `frames <media>` | Pull frames or a contact sheet of part of the screen |
| `captions <evidence> <decisions>` | Turn decisions into text and SRT files |
| `web-add <media>` | Put a finished result into the web interface |
| `decode <media>` | Fully automatic decode with the model only (least accurate) |
| `suggest <evidence>` | Rough dictionary-word draft of a long passage |
| `selftest` | Check the installation on simulated audio |

`demo/password-box.html` is a page to practise on: a fake sign-in form and a
large masked box. Open it in a browser, record yourself typing into it, and
decode the recording. It saves and sends nothing.

## How it works

1. **Detect** every sharp click (key presses and releases) from band-wise spectral flux.
2. **Describe** each click with a log-mel spectrogram of its first 100 ms.
3. **Classify** against your training data (shrinkage LDA, calibrated probabilities)
   and estimate whether it is a press or a release.
4. **Compare** every click with every other click in the same recording. Two clicks
   that sound alike are probably the same key, even when the model is wrong.
5. **Reason**: Claude combines all of that with the screen and with language.

## Limits

- Expect the model alone to be wrong often. On the author's keyboard it names the
  right key for about 85% of held-out training presses, and for about 58% in a
  separate screen recording. The reasoning step is what makes the result usable.
- Capitals and Shift characters are only detected if the profile was trained with
  Shift (Train tab sessions); otherwise output is lower-case.
- The terminal `record` command is Windows-only; the Train tab works everywhere.
- Key positions assume a US keyboard layout.
- A recording made with a different microphone or capture path than the training
  data gets poor model guesses; decoding then leans on the other evidence.
- Music, speech or heavy noise over the typing will break it.

## Responsible use

keyboard-transcribe is for captioning **your own** recordings. Recovering what other
people type from audio without their consent is a privacy violation and may be
illegal where you live. It is also a reminder: if a recording of you typing a
real password is public, treat that password as exposed.

## Licence

MIT. See [LICENSE](LICENSE).
