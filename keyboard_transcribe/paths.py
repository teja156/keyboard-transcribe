"""Where a user's own files live, and their keyboard sound profiles.

Kept outside the program folder so updating or reinstalling never touches them.
Default: ~/.keyboard-transcribe   Override with the KEYBOARD_TRANSCRIBE_HOME environment variable.

A *keyboard sound profile* is one keyboard + microphone + room. Each has its own
recording sessions and its own model:

    profiles/<id>/profile.json     {"name": "..."}   (the name can change, the id never does)
    profiles/<id>/data/<session>/  audio.wav + events.json
    profiles/<id>/model.joblib
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

HOME = Path(os.environ.get("KEYBOARD_TRANSCRIBE_HOME") or Path.home() / ".keyboard-transcribe")
PROFILES = HOME / "profiles"
WEB = HOME / "web_data"
CONFIG = HOME / "config.json"


class Profile:
    def __init__(self, pid: str):
        self.id = pid
        self.dir = PROFILES / pid
        self.data = self.dir / "data"
        self.model = self.dir / "model.joblib"

    @property
    def name(self) -> str:
        try:
            return json.loads((self.dir / "profile.json").read_text(encoding="utf-8"))["name"]
        except Exception:
            return self.id

    def exists(self) -> bool:
        return (self.dir / "profile.json").exists()


def _config() -> dict:
    try:
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ensure() -> None:
    """Create the folders; move a pre-profile layout (data/ + model.joblib) into a first profile."""
    PROFILES.mkdir(parents=True, exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    old_data, old_model = HOME / "data", HOME / "model.joblib"
    if not list_profiles():
        p = create_profile("My keyboard")
        if old_data.is_dir() and any(old_data.iterdir()):
            p.data.rmdir()
            shutil.move(str(old_data), str(p.data))
        if old_model.exists():
            shutil.move(str(old_model), str(p.model))
        set_active(p.id)
    if old_data.is_dir() and not any(old_data.iterdir()):
        old_data.rmdir()


def list_profiles() -> list[Profile]:
    if not PROFILES.exists():
        return []
    out = [Profile(d.name) for d in PROFILES.iterdir() if (d / "profile.json").exists()]
    return sorted(out, key=lambda p: json.loads((p.dir / "profile.json").read_text(encoding="utf-8")).get("created", 0))


def create_profile(name: str) -> Profile:
    name = name.strip() or "Keyboard"
    pid = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "keyboard"
    base, n = pid, 2
    while (PROFILES / pid).exists():
        pid, n = f"{base}-{n}", n + 1
    p = Profile(pid)
    p.data.mkdir(parents=True)
    (p.dir / "profile.json").write_text(json.dumps({"name": name, "created": time.time()}, indent=1), encoding="utf-8")
    return p


def rename_profile(pid: str, name: str) -> Profile:
    p = get_profile(pid)
    name = name.strip()
    if not name:
        raise SystemExit("A profile needs a name.")
    f = p.dir / "profile.json"
    meta = json.loads(f.read_text(encoding="utf-8"))
    meta["name"] = name
    f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return p


def set_active(pid: str) -> None:
    cfg = _config()
    cfg["profile"] = get_profile(pid).id
    HOME.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def active() -> Profile:
    profiles = list_profiles()
    want = _config().get("profile")
    for p in profiles:
        if p.id == want:
            return p
    if not profiles:
        ensure()
        profiles = list_profiles()
    return profiles[0]


def get_profile(ref: str | None) -> Profile:
    """Find a profile by id or by name (case-insensitive). None -> the active one."""
    if not ref:
        return active()
    profiles = list_profiles()
    for p in profiles:
        if p.id == ref:
            return p
    for p in profiles:
        if p.name.lower() == ref.lower():
            return p
    names = ", ".join(f"{p.id} ({p.name})" for p in profiles) or "none yet"
    raise SystemExit(f"No keyboard sound profile called '{ref}'. Profiles: {names}")
