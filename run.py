#!/usr/bin/env python3
"""keyboard-transcribe launcher. Usage: python run.py <command> [options]

Needs nothing installed beyond Python 3.10+ and ffmpeg. On first use it creates
a private Python environment in the user's keyboard-transcribe folder and installs the
packages listed in requirements.txt there; after that it just runs the command.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("KEYBOARD_TRANSCRIBE_HOME") or Path.home() / ".keyboard-transcribe")
ENV = HOME / "venv"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
STAMP = ENV / "requirements.sha"


def setup() -> None:
    req = HERE / "requirements.txt"
    want = hashlib.sha256(req.read_bytes()).hexdigest()
    if PY.exists() and STAMP.exists() and STAMP.read_text() == want:
        return
    if sys.version_info < (3, 10):
        sys.exit("keyboard-transcribe needs Python 3.10 or newer.")
    print(f"keyboard-transcribe: first-time setup in {HOME} (about a minute) ...", file=sys.stderr)
    HOME.mkdir(parents=True, exist_ok=True)
    if not PY.exists():
        venv.create(ENV, with_pip=True)
    r = subprocess.run([str(PY), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", "-r", str(req)])
    if r.returncode:
        sys.exit("keyboard-transcribe: installing the Python packages failed (see above).")
    STAMP.write_text(want)
    print("keyboard-transcribe: setup done.", file=sys.stderr)


def main() -> None:
    setup()
    if not shutil.which("ffmpeg"):
        print("keyboard-transcribe: ffmpeg was not found. Install it and make sure `ffmpeg` runs in a terminal:\n"
              "  Windows: winget install Gyan.FFmpeg    macOS: brew install ffmpeg    Linux: sudo apt install ffmpeg",
              file=sys.stderr)
        if len(sys.argv) > 1 and sys.argv[1] not in ("devices", "web", "-h", "--help"):
            sys.exit(1)
    env = dict(os.environ, PYTHONPATH=str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1")
    sys.exit(subprocess.call([str(PY), "-m", "keyboard_transcribe", *sys.argv[1:]], env=env))


if __name__ == "__main__":
    main()
