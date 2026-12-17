# keyboard-transcribe

A proof of concept of an **acoustic side-channel attack on keyboards**: recovering
what someone typed, including text hidden behind password dots, from nothing but
the sound of their keys in a recording.

Every key on a keyboard sounds slightly different. A microphone picks that up, so
any recording of typing (a screen recording, a tutorial video, a live stream, a
video call) leaks some of what was typed. This project shows how far that leak
goes with ordinary tools, so the risk can be understood, demonstrated and
defended against. It is for security research, education and awareness, on
recordings you made yourself or are authorized to test.

It is a [Claude Code](https://claude.com/claude-code) skill plus a small local
program:

- the **program** listens to the recording and measures every click: when it
  happened, how loud, which key a trained model thinks it is, and which other
  clicks in the same recording sound like the same key;
- **Claude** reads those measurements (and the screen, if the video shows one) and
  reasons out the text the way an analyst would: word shapes, repeated keys,
  context, language. Where it is unsure it says so and gives a ranked list of
  other readings, the way an attacker would build a wordlist.

A local dashboard shows the recovered text next to the recording, with every
sound on a timeline, and records the training data.

![A masked password being typed into a sign-in form, with the text recovered from the key sounds appearing below it and each sound on a timeline](docs/images/decode-demo.gif)

*A real recording: a test password typed into the bundled demo page. Top: the
screen recording, password masked. Below: the text recovered from the sound,
appearing as each key is pressed (amber = a guess), and every sound on a timeline.*

## What this demonstrates

- **Sound alone carries the keys.** A simple classifier trained on a few thousand
  labelled key presses names the right key most of the time on that keyboard.
- **Reasoning closes the gap.** The classifier alone is wrong often. Combining its
  ranked guesses with which clicks sound alike, typing rhythm, the visible screen
  and language recovers whole sentences. A language model makes this step cheap.
- **Masking the screen does not help.** Password dots hide the characters but
  show exactly when each key was pressed, which makes the sound easier to read.
- **Uncertainty becomes a short wordlist.** Where a key is unclear, the top two
  or three candidates per position give a small set of guesses to try.

### Threat model

| The attacker needs | In this proof of concept |
| --- | --- |
| Audio of the target typing | A video or audio file you supply |
| A model of how that keyboard sounds through that microphone | Trained from sessions where the typed keys are known |
| A way to turn noisy per-key guesses into text | Claude, plus the screen if it is visible |

The second row is the main practical barrier. Here the model is trained on the
same keyboard and microphone, with every key labelled, which is the best case
for the attacker. Published research has shown weaker starting points can work
too (see [Background](#background)), so do not read this as a safe limit.

## How to defend against it

- **Do not type secrets while a microphone is recording.** That includes screen
  recordings, streams, tutorials and calls. Mute first, or cut that part out.
- **Do not type secrets at all where you can avoid it.** A password manager that
  fills or pastes a password makes no per-key sound. Passkeys remove the password.
- **Use a second factor.** A recovered password alone is then not enough.
- **Treat a recorded password as exposed.** If a public recording has you typing
  a real password, change it.
- **Noise helps, but do not rely on it.** Music, speech or noise suppression over
  the typing degrades this attack; it is not a guarantee against a better one.
- **Prefer long random secrets.** Recovery leans heavily on language. Ordinary
  words and sentences are far easier to reconstruct than random strings.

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

## Quick start

1. [Train it on your keyboard](#train-it-on-your-keyboard) (about 15 minutes, once per keyboard).
2. Record yourself typing, with sound.
3. [Decode the recording](#decode-a-recording) by asking Claude Code.
4. Review the result in the dashboard.

The dashboard is a local web page. Start it with:

macOS / Linux:

```bash
python3 ~/.claude/skills/keyboard-transcribe/run.py web
```

Windows (PowerShell):

```powershell
python "$env:USERPROFILE\.claude\skills\keyboard-transcribe\run.py" web
```

It opens http://localhost:8765 with two tabs: **Videos** (decoded recordings) and
**Train** (record your keyboard and train the model). The page does not decode
anything itself. Decoding needs reasoning, and that happens in Claude Code.

## Train it on your keyboard

The model has to learn what *your* keys sound like through *your* microphone.
Budget about 15 minutes for a first profile. Everything happens in the **Train**
tab of the dashboard.

![The Train tab: profile, new session, sessions so far, the coverage map and the Train button](docs/images/train.png)

*This screenshot and the next use simulated key sounds, which are far easier than a real keyboard: expect a lower accuracy figure than the one shown.*

### 1. Make a keyboard sound profile

A profile is one keyboard + microphone + room. Each profile has its own sessions,
coverage map and model, and they never mix. Press **New profile** and name it
after the setup ("Desk keyboard, boom mic"). Make another profile whenever you
change keyboard or microphone. **Rename** changes only the label.

### 2. Set up as the target recording will be made

- Use the same microphone, in the same position, as the recordings you will decode.
- Keep the room as it normally is. Do not add noise suppression or a noise gate
  for training if those recordings do not have it, and the other way round.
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
- **Train on the recording path itself.** If you record with OBS or similar, keep it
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

## Decode a recording

### 1. Make a recording

Record yourself typing with a microphone on: a screen recording (OBS or similar),
a camera video, or audio alone. For a first test, open the bundled
[demo page](demo/password-box.html) and type a made-up username and password
into its sign-in form. It saves and sends nothing.

Use the keyboard and microphone you trained a profile on. A recording from an
untrained keyboard can still be decoded, with far more guessing.

### 2. Ask Claude Code

Give the path to the file and say what you know about it. The more context, the
better the result, exactly as for a real attacker.

A sign-in form with a masked password:

```text
Use the keyboard-transcribe skill to decode the typing in "C:\recordings\typing-a-password.mp4".
I typed a username and then a password into a sign-in form on my desk keyboard.
The password is masked on screen. Recover both, and give me a wordlist for the
parts you are unsure of.
```

Ordinary text, with the screen visible:

```text
Use the keyboard-transcribe skill to decode the typing in "C:\recordings\typing-a-sentence.mp4".
It is English prose typed into a text editor on my desk keyboard.
```

Audio only:

```text
Use the keyboard-transcribe skill to decode "C:\recordings\typing.wav". There is no video.
It is a few sentences of ordinary English, typed on my desk keyboard.
```

Things worth saying in the prompt:

- **Which keyboard.** If you do not say, Claude lists your keyboard sound profiles
  and asks, including "a different keyboard, not trained".
- **What kind of text.** Prose, shell commands, code, a password, a random string.
- **The language**, if it is not English.
- **What is visible.** A masked field still shows when each key landed.

### 3. What Claude does

1. Confirms the keyboard sound profile and tells you which one it is using.
2. Runs the program to measure every sound: time, loudness, the model's ranked
   key guesses, and which other sounds in the recording match it.
3. Looks at video frames. Visible text is read directly; a masked field gives the
   exact moment of each key and each deletion.
4. Decides which sounds are key presses and which are releases, then works out
   the text from the candidates, the matching sounds, rhythm and language.
5. Tells you what it recovered and what each part rests on: read from the screen,
   a confident match by sound, or inferred from context.
6. Writes a wordlist for the unsure parts, most likely first.
7. Adds the result to the dashboard.

A short recording takes a few minutes. Long ones take longer, because every
sound is weighed.

### 4. Read the result

In the dashboard's **Videos** tab the recovered text fills in as the recording
plays. Amber characters are guesses. Click any character, or any bar in the
timeline, to hear that sound, see what the model heard, and correct the key.

![A decoded sign-in: username in clear, password recovered with eight guessed characters, the model's candidates for one key, and a wordlist of other readings](docs/images/decode-password.png)

*A real recording of a test password typed into the demo page. The right-hand
panel is the wordlist: other readings of the password, most likely first.*

![A decoded passage of prose with every key press on the timeline](docs/images/decode-sentence.png)

*A real recording of a paragraph typed into a text editor. The screen was
visible, so the text itself was read from the video and the sound gave the timing.*

The same files are written next to your recording:

| File | What it is |
| --- | --- |
| `<name>.typed.txt` | The recovered text |
| `<name>.candidates.txt` | Other readings of the unsure parts, most likely first |
| `<name>.typed.json` | Every key with its time and whether it was a guess |
| `<name>.typewriter.srt`, `<name>.lines.srt` | Timed text, to overlay on the recording |

### An audio-only example

The paragraph above was also decoded from its audio track alone. That reading
differed from the on-screen text in 5 of 299 characters: `i` for `I`, `gentle`
for `gently`, `plan` for `plans`, and two commas. This is one run on one
keyboard, not a controlled measurement.

### Without Claude

`python run.py decode <recording>` runs the trained model on its own and prints
its best guess per key. It is fast and much less accurate, which is the point of
the comparison: the classifier supplies evidence, the reasoning supplies the text.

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
| `captions <evidence> <decisions>` | Turn decisions into the recovered text, plus timed SRT files for overlaying it on the recording |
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

This is a proof of concept, not a finished attack tool.

- The model alone is wrong often. On the author's keyboard it names the right key
  for about 85% of held-out training presses, and for about 58% in a separate
  screen recording. The reasoning step is what makes the result usable.
- It works best on ordinary words, sentences and commands, where context fills
  the gaps. Random strings are only as good as the per-key evidence.
- It needs labelled training on the same keyboard and microphone. A recording made
  with a different microphone or capture path gets poor model guesses; decoding
  then leans on the other evidence.
- Capitals and Shift characters are only detected if the profile was trained with
  Shift (Train tab sessions); otherwise output is lower-case.
- Music, speech or heavy noise over the typing will break it.
- Key positions assume a US keyboard layout.
- The terminal `record` command is Windows-only; the Train tab works everywhere.

## Background

Recovering keystrokes from sound is a long-studied side channel. Starting points:

- Asonov and Agrawal, "Keyboard Acoustic Emanations" (2004)
- Zhuang, Zhou and Tygar, "Keyboard Acoustic Emanations Revisited" (2005)
- Harrison, Toreini and Mehrnezhad, "A Practical Deep Learning-Based Acoustic
  Side Channel Attack on Keyboards" (2023)

This project is not a reproduction of any of them. It uses a deliberately simple
classifier and puts the weight on reasoning over its output.

## Responsible use

Use keyboard-transcribe only on recordings of your own typing, or where you have
explicit permission to test, such as an authorized security assessment or a
consenting participant in a demonstration.

Recovering what other people type without their consent is a privacy violation
and is illegal in many places. The authors provide this for research, education
and defence, and accept no responsibility for misuse.

## Licence

MIT. See [LICENSE](LICENSE).
