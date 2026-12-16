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

![The Videos tab: the recording, the text that was typed, every sound on a timeline, and what the model heard for one key](docs/images/videos.png)

*All screenshots here use simulated key sounds typed into the bundled demo page, not a real recording.*

> This is a proof of concept. It works best on ordinary words, sentences and
> commands, where context fills the gaps. Random strings are only as good as the
> per-key evidence.

## Requirements

- [Claude Code](https://claude.com/claude-code)
- Python 3.10 or newer
- [ffmpeg](https://ffmpeg.org/) on your PATH
  (`winget install Gyan.FFmpeg`, `brew install ffmpeg` or `sudo apt install ffmpeg`)

## Install

### Let your agent do it

Paste this into Claude Code:

```text
Install the keyboard-transcribe skill from https://github.com/teja156/keyboard-transcribe

1. Clone it into my Claude Code skills folder: ~/.claude/skills/keyboard-transcribe
   (on Windows: %USERPROFILE%\.claude\skills\keyboard-transcribe).
   If that folder already exists, run "git pull" in it instead.
2. Check that Python 3.10 or newer and ffmpeg are installed. If either is missing,
   tell me the install command for my system and wait. Do not install system
   software without asking me.
3. In that folder, run "python run.py selftest" (use python3 if needed). The first
   run sets up its own Python environment, which takes about a minute. Tell me
   whether the self-test passed.
4. Start the dashboard with "python run.py web" and tell me the address.
5. Tell me to open the Train tab and record my keyboard, and that I may need to
   restart Claude Code before the skill shows up.

Do not record, upload or decode anything yet.
```

### Or by hand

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
- **Train** - record your keyboard and train the model. See
  [Train it on your keyboard](#train-it-on-your-keyboard). The page turns off the
  browser's noise suppression and echo cancellation itself, because they erase
  key clicks.

The page does not decode anything itself. Decoding needs reasoning, and that
happens in Claude Code through the skill.

## Train it on your keyboard

The model has to learn what *your* keys sound like through *your* microphone.
Budget about 15 minutes for a first profile. Everything happens in the **Train**
tab of the dashboard.

![The Train tab: profile, new session, sessions so far, the coverage map and the Train button](docs/images/train.png)

*Simulated key sounds, which are far easier than a real keyboard: expect a lower accuracy figure than the one shown.*

### 1. Make a keyboard sound profile

A profile is one keyboard + microphone + room. Each profile has its own sessions,
coverage map and model, and they never mix. Press **New profile** and name it
after the setup ("Desk keyboard, boom mic"). Make another profile whenever you
change keyboard or microphone. **Rename** changes only the label.

### 2. Set up as you would for a real video

- Use the same microphone, in the same position, that your videos are recorded with.
- Keep the room as it normally is. Do not add noise suppression or a noise gate
  for training if your videos do not have it, and the other way round.
- Type at your normal speed and force. Careful, slow typing sounds different.

### 3. Record a session

Give the session a name, choose what it should **Cover**, and press
**Start recording**. Your browser asks for the microphone once.

| Cover | What you type | Roughly |
| --- | --- | --- |
| Everything | Letters, numbers, punctuation and Shift characters | 1,500 key presses, about 10 minutes |
| Letters | Real words, chosen so rare letters get their share | 450 key presses |
| Numbers | Digits in realistic shapes (addresses, dates, amounts) | 200 key presses |
| Special characters | `@ # $ % & * ( ) { } | : " < > ?` and the punctuation keys | 1,000 key presses |

The text is written fresh each time to fill the keys this profile has least of,
so later sessions are shorter. Start with **Everything**.

![Recording a session: typed characters turn green, a wrong key turns red](docs/images/recording.png)

While recording:

- **Just type.** There is no box to click; the page follows your real key presses.
- **`␣` means press the space bar.** Press **Enter** at the end of each line.
- **Wrong keys turn red.** Fix them with Backspace or carry on. Every press is
  labelled with the key you actually hit, so mistakes are still good data.
- **Capitals and characters like `@` or `{` need Shift**, as usual. The Shift key
  is learned as a key of its own.
- **Some steps are tasks**, such as "type any 6 letters, then press Backspace
  6 times". They teach the model Backspace and Tab.
- **Skip this line** moves on if a line has a character your keyboard lacks.

Press **Finish and save** at the end (or earlier; a part session still counts).
The page tells you what share of your key presses it matched to a sound. If
that is low, the microphone is not hearing the keys clearly: move it closer or
check the browser is using the right one.

### 4. Check the coverage map

Each key on the map has two halves:

- **Bottom half:** the key itself and its number of samples. Under 10 is too few
  (red), 10 to 19 is usable (amber), 20 or more is good (green).
- **Top half:** the character that key types with Shift (`@`, `{`, capitals) and
  how often it was typed. 8 or more is good.

A character like `@` is Shift + `2`, so it counts on both halves of the `2` key
and on the Shift key. Record short **Numbers** or **Special characters** sessions
until the keys you care about are green.

### 5. Train

Press **Train now**. It takes about half a minute and then shows how often the
model names the right key on presses it was not trained on. Train again after
every new session; the button is disabled while the model is up to date.

### Getting better results

- **More sessions beat longer sessions.** Two sessions on different days capture
  more of how your typing really varies than one long one.
- **Train on your video's own audio.** If you record with OBS or similar, keep it
  recording while you do a terminal session, then run
  `run.py use-video my-desk recording.mp4 my-desk-video`. That session is
  labelled from the video's audio track, which is what you will decode later.
- **One keyboard per profile.** Mixing two keyboards makes both worse.

### From the terminal

Windows only, and it cannot see the Shift key, so use the Train tab for capitals
and special characters:

```
python run.py devices
python run.py record my-desk --device N --target everything
python run.py train
```

Profiles: `run.py profiles`, `profile-new <name>`, `profile-rename <profile> <name>`,
`profile-use <profile>`. Add `--profile <name>` to any command to use a specific
one, or `--profile none` to measure a recording from a keyboard you have not trained.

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
