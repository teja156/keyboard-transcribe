"""Command line: python -m keyboard_transcribe <command>"""
from __future__ import annotations

import argparse

from . import paths
import sys


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="keyboard-transcribe", description="Proof of concept of an acoustic side-channel attack: recover typed text from keystroke sounds. For your own or authorized recordings.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("devices", help="list microphones")

    s = sub.add_parser("record", help="record labelled training data by typing prompts in this window")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("name", help="session name, e.g. desk-mic-1")
    s.add_argument("--data", default=None)
    s.add_argument("--device", type=int, default=None, help="microphone index from `devices`")
    s.add_argument("--target", default="everything", choices=["everything", "letters", "numbers", "special"],
                   help="what this session should cover")

    s = sub.add_parser("label", help="make training data from a recording whose typed text you know")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("media", help="audio or video file")
    s.add_argument("text", help="text file with exactly what was typed")
    s.add_argument("name", help="session name")
    s.add_argument("--data", default=None)

    s = sub.add_parser("train", help="train the model from all sessions")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("--data", default=None)
    s.add_argument("--model", default=None)
    s.add_argument("--sensitivity", type=float, default=1.0)

    s = sub.add_parser("decode", help="recover typed text + captions from an audio/video file")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("media")
    s.add_argument("--model", default=None)
    s.add_argument("--out", default=None, help="output path prefix (default: next to the media file)")
    s.add_argument("--no-dictionary", action="store_true",
                   help="no English word correction (use for commands, code, random strings)")
    s.add_argument("--vocab", default=None, help="text file of extra words (tool names, commands, usernames)")
    s.add_argument("--sensitivity", type=float, default=None, help=">1 finds quieter keystrokes, <1 fewer")
    s.add_argument("--min-gap", type=float, default=0.045, help="minimum seconds between keystrokes")
    s.add_argument("--lm-weight", type=float, default=1.0, help="how strongly to trust the dictionary (0.5 = cautious, 1.5 = aggressive)")

    s = sub.add_parser("use-video", help="make a training session from a video recorded while `record` ran")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("session", help="existing session made by `record`")
    s.add_argument("media", help="video/audio recorded at the same time")
    s.add_argument("name", help="name for the new session")
    s.add_argument("--data", default=None)

    s = sub.add_parser("evidence", help="measure every keystroke sound in a file, for manual/AI decoding")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("media")
    s.add_argument("--model", default=None)
    s.add_argument("--out", default=None, help="output folder (default: <media>.evidence next to the file)")
    s.add_argument("--sensitivity", type=float, default=1.2)
    s.add_argument("--no-frames", action="store_true")

    s = sub.add_parser("frames", help="extract video frames, or a contact sheet over a time range")
    s.add_argument("media")
    s.add_argument("--out", required=True, help="output folder (frames) or .png file (sheet)")
    s.add_argument("--times", default=None, help="comma-separated seconds, e.g. 3.2,4.5")
    s.add_argument("--range", default=None, help="start,end,step in seconds for a contact sheet, e.g. 4,9,0.1")
    s.add_argument("--crop", default=None, help="w:h:x:y in source pixels")

    s = sub.add_parser("suggest", help="draft reading of an evidence folder as dictionary words")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("evidence", help="evidence folder")
    s.add_argument("--model", default=None)
    s.add_argument("--first", type=int, default=None, help="first sound number")
    s.add_argument("--last", type=int, default=None, help="last sound number")
    s.add_argument("--lm-weight", type=float, default=0.8)

    s = sub.add_parser("profiles", help="list keyboard sound profiles")
    s = sub.add_parser("profile-new", help="create a keyboard sound profile and make it the active one")
    s.add_argument("name")
    s = sub.add_parser("profile-rename", help="rename a keyboard sound profile")
    s.add_argument("profile", help="id or current name")
    s.add_argument("name", help="new name")
    s = sub.add_parser("profile-use", help="choose the active keyboard sound profile")
    s.add_argument("profile", help="id or name")

    s = sub.add_parser("web", help="open the web interface")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")

    s = sub.add_parser("web-add", help="add a recording (and optionally a finished result) to the web interface")
    s.add_argument("--profile", default=None, help="keyboard sound profile (id or name); default: the active one. `none` = a keyboard that was never trained")
    s.add_argument("media")
    s.add_argument("--decisions", default=None)
    s.add_argument("--candidates", default=None)
    s.add_argument("--source", default=None, choices=["claude", "draft", "edited"])

    s = sub.add_parser("captions", help="write text + SRT from a decisions file")
    s.add_argument("evidence", help="evidence folder")
    s.add_argument("decisions", help="decisions text file")
    s.add_argument("--out", default=None, help="output path prefix (default: next to the media file)")

    s = sub.add_parser("selftest", help="run the whole pipeline on simulated keystrokes")
    s.add_argument("--workdir", default=str(paths.HOME / "selftest_out"))

    a = p.parse_args(argv)
    paths.ensure()
    untrained = getattr(a, "profile", None) == "none"
    if untrained and a.cmd not in ("evidence", "web-add"):
        raise SystemExit("--profile none (a keyboard with no training) only works with `evidence` and `web-add`.")
    if untrained and a.cmd == "evidence":
        a.model = a.model or ""             # measure the sounds without any model
    elif hasattr(a, "profile") and a.cmd not in ("profile-rename", "profile-use", "web-add"):
        prof = paths.get_profile(a.profile)
        if getattr(a, "data", "x") is None:
            a.data = str(prof.data)
        if getattr(a, "model", "x") is None:
            a.model = str(prof.model)
    if a.cmd == "profiles":
        from .prompts import existing_counts
        act = paths.active().id
        for pr in paths.list_profiles():
            n = sum(existing_counts(pr.data).values())
            print(f"{'*' if pr.id == act else ' '} {pr.id:20s} {pr.name:30s} {n:6d} key presses  {'model trained' if pr.model.exists() else 'no model yet'}")
        print("* = active (used when no --profile is given)")
        print("Use --profile none for a recording made on a keyboard that has no profile.")
        return
    if a.cmd == "profile-new":
        pr = paths.create_profile(a.name)
        paths.set_active(pr.id)
        print(f"Created and now using: {pr.id} ({pr.name})")
        return
    if a.cmd == "profile-rename":
        pr = paths.rename_profile(paths.get_profile(a.profile).id, a.name)
        print(f"Renamed {pr.id} to: {pr.name}")
        return
    if a.cmd == "profile-use":
        pr = paths.get_profile(a.profile)
        paths.set_active(pr.id)
        print(f"Now using: {pr.id} ({pr.name})")
        return
    if a.cmd == "devices":
        from .collect import list_devices
        list_devices()
    elif a.cmd == "record":
        from .collect import record
        record(a.name, a.data, a.device, a.target)
    elif a.cmd == "label":
        from .collect import label
        label(a.media, a.text, a.name, a.data)
    elif a.cmd == "train":
        from .train import train
        train(a.data, a.model, a.sensitivity)
    elif a.cmd == "decode":
        from .decode import decode
        decode(a.media, a.model, a.out, not a.no_dictionary, a.vocab, a.sensitivity, a.min_gap, a.lm_weight)
    elif a.cmd == "use-video":
        from .collect import use_video
        use_video(a.session, a.media, a.name, a.data)
    elif a.cmd == "evidence":
        from .evidence import build
        build(a.media, a.model, a.out, a.sensitivity, not a.no_frames)
    elif a.cmd == "frames":
        from pathlib import Path

        from .evidence import contact_sheet, extract_frames
        if a.range:
            start, end, step = (float(v) for v in a.range.split(","))
            print(contact_sheet(a.media, start, end, step, Path(a.out), a.crop))
        else:
            for f in extract_frames(a.media, [float(v) for v in a.times.split(",")], Path(a.out), a.crop):
                print(Path(a.out) / f)
    elif a.cmd == "suggest":
        from .suggest import suggest
        suggest(a.evidence, a.model, a.first, a.last, a.lm_weight)
    elif a.cmd == "web":
        from .web import serve
        serve(a.port, not a.no_browser)
    elif a.cmd == "web-add":
        from .web import add_project
        print("Added:", add_project(a.media, decisions=a.decisions, candidates=a.candidates, source=a.source, wait=True,
                                    profile="none" if untrained else paths.get_profile(a.profile).id))
    elif a.cmd == "captions":
        from .evidence import captions
        captions(a.evidence, a.decisions, a.out)
    elif a.cmd == "selftest":
        from .synth import selftest
        selftest(a.workdir)


if __name__ == "__main__":
    sys.exit(main())
