"""Local web interface: add a video, see what was typed, fix it, train.

Run with `python -m keyboard_transcribe web` and open http://localhost:8765
Everything stays on this computer. The page does no decoding of its own: Claude
Code decodes a recording through the skill and puts the result here with
`web-add`. The page shows it, lets the user correct it, and records training data.
"""
from __future__ import annotations

import contextlib
import io
import json
import mimetypes
import random
import re
import shutil
import subprocess
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
from . import paths  # noqa: E402
from .paths import WEB as STORE  # noqa: E402
PAGE = Path(__file__).resolve().parent / "web_index.html"

_jobs: dict[str, dict] = {}          # project id -> {"state", "note"}
_train: dict[str, dict] = {}        # profile id -> {"state", "log"}
_lock = threading.Lock()


# ---------------------------------------------------------------- projects

def _slug(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", Path(name).stem).strip("-").lower() or "video"
    base, n = s, 2
    while (STORE / s).exists():
        s, n = f"{base}-{n}", n + 1
    return s


def _meta(pid: str) -> dict:
    return json.loads((STORE / pid / "meta.json").read_text(encoding="utf-8"))


def _save_meta(pid: str, meta: dict) -> None:
    (STORE / pid / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def _read_decisions(pid: str) -> list[dict]:
    f = STORE / pid / "decisions.txt"
    ev = STORE / pid / "evidence" / "evidence.json"
    if not f.exists() or not ev.exists():
        return []
    times = {e["i"]: e["t"] for e in json.loads(ev.read_text(encoding="utf-8"))["events"]}
    out = []
    for raw in f.read_text(encoding="utf-8").splitlines():
        line = raw.split(" #")[0].strip() if not raw.strip().startswith("#") else ""
        if not line:
            continue
        p = line.split()
        if len(p) < 2:
            continue
        unsure = len(p) > 2 and p[-1] == "?"
        if p[0].startswith("@"):
            out.append({"ref": None, "t": float(p[0][1:]), "key": p[1], "unsure": unsure})
        elif p[0].isdigit() and int(p[0]) in times:
            out.append({"ref": int(p[0]), "t": times[int(p[0])], "key": p[1], "unsure": unsure})
    out.sort(key=lambda d: d["t"])
    return out


def _write_decisions(pid: str, decisions: list[dict]) -> None:
    lines = ["# sound number (or @seconds), key, ? = guess"]
    for d in sorted(decisions, key=lambda d: d["t"]):
        ref = str(d["ref"]) if d.get("ref") is not None else f"@{d['t']:.3f}"
        lines.append(f"{ref} {d['key']}{' ?' if d.get('unsure') else ''}")
    (STORE / pid / "decisions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _captions(pid: str) -> None:
    from .evidence import captions
    with contextlib.redirect_stdout(io.StringIO()):
        captions(str(STORE / pid / "evidence"), str(STORE / pid / "decisions.txt"),
                 out=str(STORE / pid / "captions"))


def _model_of(meta: dict) -> Path:
    """The model of the keyboard sound profile a recording is set to (the active one if unset or gone)."""
    if meta.get("profile") == "none":
        return STORE / "no-model"            # never exists: measured without a model
    try:
        return paths.get_profile(meta.get("profile")).model
    except SystemExit:
        return paths.active().model


def _prepare(pid: str) -> None:
    """Background: measure every sound, then make the first draft."""
    from .evidence import build
    try:
        _jobs[pid] = {"state": "working", "note": "Listening for keystrokes"}
        meta = _meta(pid)
        with contextlib.redirect_stdout(io.StringIO()):
            model = _model_of(meta)
            build(meta["media"], str(model) if model.exists() else None, str(STORE / pid / "evidence"))
        if not (STORE / pid / "decisions.txt").exists():
            _write_decisions(pid, [])       # measured only; the skill supplies the decode
        _captions(pid)
        _jobs[pid] = {"state": "ready", "note": ""}
    except BaseException as exc:  # SystemExit from helpers included
        _jobs[pid] = {"state": "error", "note": str(exc) or exc.__class__.__name__}
        traceback.print_exc()


def add_project(media: str, name: str | None = None, decisions: str | None = None,
                candidates: str | None = None, source: str | None = None, wait: bool = False,
                profile: str | None = None) -> str:
    """Register a media file (left where it is). Optionally bring existing decisions."""
    STORE.mkdir(parents=True, exist_ok=True)
    media_path = Path(media).resolve()
    if not media_path.exists():
        raise SystemExit(f"No such file: {media}")
    for d in STORE.iterdir():
        if (d / "meta.json").exists() and _meta(d.name)["media"] == str(media_path):
            pid = d.name
            break
    else:
        pid = _slug(name or media_path.name)
        (STORE / pid).mkdir(parents=True)
        _save_meta(pid, {"name": name or media_path.name, "media": str(media_path),
                         "added": time.time(), "source": "none", "profile": profile or paths.active().id})
    if profile and _meta(pid).get("profile") != profile:
        meta = _meta(pid)
        meta["profile"] = profile
        _save_meta(pid, meta)
    if decisions:
        shutil.copyfile(decisions, STORE / pid / "decisions.txt")
        meta = _meta(pid)
        meta["source"] = source or "claude"
        _save_meta(pid, meta)
    if candidates:
        shutil.copyfile(candidates, STORE / pid / "candidates.txt")
    t = threading.Thread(target=_prepare, args=(pid,), daemon=True)
    t.start()
    if wait:
        t.join()
    return pid


def _project_list() -> list[dict]:
    out = []
    if STORE.exists():
        for d in STORE.iterdir():
            if (d / "meta.json").exists():
                m = _meta(d.name)
                job = _jobs.get(d.name) or {"state": "ready" if (d / "evidence" / "evidence.json").exists() else "error",
                                            "note": ""}
                out.append({"id": d.name, "name": m["name"], "added": m.get("added", 0),
                            "source": m.get("source", "none"), **job})
    return sorted(out, key=lambda p: -p["added"])


def _profile_id(meta: dict) -> str:
    if meta.get("profile") == "none":
        return "none"
    try:
        return paths.get_profile(meta.get("profile")).id
    except SystemExit:
        return paths.active().id


def _set_profile(pid: str, profile: str) -> None:
    """Point a recording at another keyboard sound profile and measure it again with that model."""
    meta = _meta(pid)
    meta["profile"] = "none" if profile == "none" else paths.get_profile(profile).id
    _save_meta(pid, meta)
    threading.Thread(target=_prepare, args=(pid,), daemon=True).start()


def _project(pid: str) -> dict:
    d = STORE / pid
    meta = _meta(pid)
    job = _jobs.get(pid) or {"state": "ready", "note": ""}
    res = {"id": pid, "name": meta["name"], "media": meta["media"], "source": meta.get("source", "none"), **job,
           "has_model": _model_of(meta).exists(), "profile": _profile_id(meta), "events": [], "decisions": [], "alternatives": "", "info": {}}
    ev = d / "evidence" / "evidence.json"
    if ev.exists():
        e = json.loads(ev.read_text(encoding="utf-8"))
        res["events"] = e["events"]
        res["info"] = {k: v for k, v in e.items() if k != "events"}
        res["is_video"] = bool(list((d / "evidence").glob("frame_*.png"))) or \
            Path(meta["media"]).suffix.lower() in {".mp4", ".mkv", ".mov", ".webm"}
        res["decisions"] = _read_decisions(pid)
    c = d / "candidates.txt"
    if c.exists():
        res["alternatives"] = c.read_text(encoding="utf-8")
    return res


# ---------------------------------------------------------------- training

_KEYNAMES = {" ": "space", "Enter": "enter", "Backspace": "backspace", "Tab": "tab", "Shift": "shift"}


def _profiles() -> list[dict]:
    from .prompts import existing_counts
    act = paths.active().id
    out = []
    for p in paths.list_profiles():
        out.append({"id": p.id, "name": p.name, "active": p.id == act, "has_model": p.model.exists(),
                    "keys": sum(existing_counts(p.data).values())})
    return out


def _train_info(prof: paths.Profile) -> dict:
    from .dataset import find_sessions
    from .prompts import TARGETS, existing_counts, shifted_counts
    sessions = []
    for s in (find_sessions(prof.data) if prof.data.exists() else []):
        try:
            head = json.loads((Path(s) / "events.json").read_text(encoding="utf-8"))
            sessions.append({"name": Path(s).name, "keys": len(head["events"]), "target": head.get("target", "")})
        except Exception:
            pass
    acc = None
    if prof.model.exists():
        try:
            import joblib
            acc = joblib.load(prof.model).get("cv_accuracy")
        except Exception:
            pass
    newest = max([(Path(s) / "events.json").stat().st_mtime for s in find_sessions(prof.data)], default=0) \
        if prof.data.exists() else 0
    stale = bool(sessions) and (not prof.model.exists() or prof.model.stat().st_mtime < newest)
    return {"profile": {"id": prof.id, "name": prof.name}, "profiles": _profiles(), "targets": TARGETS,
            "sessions": sessions, "accuracy": acc, "stale": stale, "counts": dict(existing_counts(prof.data)),
            "shifted": dict(shifted_counts(prof.data)),
            "has_model": prof.model.exists(), "now": time.time(),
            **_train.get(prof.id, {"state": "idle", "log": ""})}


def _save_session(prof: paths.Profile, name: str, target: str, body: bytes) -> dict:
    from .audio import SR
    from .dataset import char_to_key, write_session
    n = int.from_bytes(body[:4], "little")
    head = json.loads(body[4:4 + n].decode("utf-8"))
    x = np.frombuffer(body[4 + n:], dtype=np.float32).copy()
    sr = int(head["sr"])
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    events = []
    for e in head["events"]:
        k = _KEYNAMES.get(e["key"]) or (char_to_key(e["key"]) if len(e["key"]) == 1 else None)
        if k:
            ev = {"key": k, "t": round(float(e["t"]), 4)}
            if len(e["key"]) == 1 and e["key"] != k and e["key"] != " ":
                ev["char"] = e["key"]          # typed with Shift: @ on the 2 key, A on the a key
            events.append(ev)
    if len(events) < 20:
        raise ValueError("Too few key presses were recorded to be useful.")
    name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-") or "session"
    base, i = name, 2
    while (prof.data / name).exists():
        name, i = f"{base}-{i}", i + 1
    folder = write_session(prof.data / name, x, events, SR, exact=False)
    f = Path(folder) / "events.json"
    meta = json.loads(f.read_text(encoding="utf-8"))
    meta["target"] = target
    # The browser's key clock and audio clock drift apart: line the key times up with the sounds.
    from .dataset import load_session, retime
    onsets = np.asarray(load_session(folder)[2]) / SR
    fixed, share = retime(np.array([e["t"] for e in meta["events"]]), onsets)
    for e, t in zip(meta["events"], fixed):
        e["t"] = round(float(t), 4)
    f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    labels = np.array(load_session(folder)[3])
    return {"name": name, "keys": len(events), "seconds": round(len(x) / SR, 1),
            "matched": int((labels != "noise").sum())}


def _run_train(prof: paths.Profile) -> None:
    """Train in a separate process, so serving the page cannot slow it down (and the other way round)."""
    import os
    import sys
    _train[prof.id] = {"state": "working", "log": "", "started": time.time()}
    try:
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1")
        r = subprocess.run([sys.executable, "-m", "keyboard_transcribe", "train", "--profile", prof.id], cwd=str(ROOT),
                           env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log = r.stdout + (("\nTraining failed:\n" + r.stderr[-1500:]) if r.returncode else "")
        _train[prof.id] = {"state": "idle", "log": log}
    except BaseException as exc:
        _train[prof.id] = {"state": "idle", "log": f"Training failed: {exc}"}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # keep the terminal quiet
        pass

    def _json(self, obj, code=200):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, download: str | None = None):
        if not path.exists() or not path.is_file():
            return self._json({"error": "not found"}, 404)
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else end
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionError, OSError):
            pass

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _pid(self, pid: str) -> str | None:
        return pid if re.fullmatch(r"[a-z0-9-]+", pid) and (STORE / pid / "meta.json").exists() else None

    def do_GET(self):
        u = urlparse(self.path)
        parts = [unquote(p) for p in u.path.strip("/").split("/")]
        try:
            if u.path == "/":
                return self._file(PAGE)
            q = parse_qs(u.query)
            if u.path == "/api/projects":
                return self._json({"projects": _project_list(), "profiles": _profiles()})
            if u.path == "/api/train":
                return self._json(_train_info(paths.get_profile(q.get("profile", [None])[0])))
            if u.path == "/api/train/prompts":
                from .prompts import for_session, summary
                prof = paths.get_profile(q.get("profile", [None])[0])
                lines = for_session(prof.data, q.get("target", ["everything"])[0], random.Random())
                return self._json({"lines": lines, "summary": summary(lines)})
            if len(parts) == 3 and parts[:2] == ["api", "project"] and self._pid(parts[2]):
                return self._json(_project(parts[2]))
            if len(parts) == 2 and parts[0] == "media" and self._pid(parts[1]):
                return self._file(Path(_meta(parts[1])["media"]))
            if parts[0] == "dl" and len(parts) == 3 and self._pid(parts[1]):
                kinds = {"text": "captions.typed.txt", "lines": "captions.lines.srt",
                         "typewriter": "captions.typewriter.srt", "json": "captions.typed.json",
                         "decisions": "decisions.txt"}
                if parts[2] in kinds:
                    stem = Path(_meta(parts[1])["name"]).stem
                    return self._file(STORE / parts[1] / kinds[parts[2]],
                                      download=stem + "." + kinds[parts[2]].split(".", 1)[1] if parts[2] != "decisions" else stem + ".decisions.txt")
            return self._json({"error": "not found"}, 404)
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            return self._json({"error": str(exc)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        parts = [unquote(p) for p in u.path.strip("/").split("/")]
        try:
            # Only this page may change things.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).hostname not in ("localhost", "127.0.0.1"):
                return self._json({"error": "forbidden"}, 403)
            body = self._body()
            prof_ref = q.get("profile", [None])[0]
            if u.path == "/api/train/session":
                return self._json(_save_session(paths.get_profile(prof_ref), q.get("name", ["session"])[0],
                                                q.get("target", ["everything"])[0], body))
            if u.path == "/api/train/run":
                prof = paths.get_profile(prof_ref)
                if _train.get(prof.id, {}).get("state") != "working":
                    threading.Thread(target=_run_train, args=(prof,), daemon=True).start()
                return self._json({"ok": True})
            if u.path == "/api/profiles/new":
                prof = paths.create_profile(json.loads(body.decode("utf-8"))["name"])
                paths.set_active(prof.id)
                return self._json({"id": prof.id})
            if u.path == "/api/profiles/rename":
                paths.rename_profile(paths.get_profile(prof_ref).id, json.loads(body.decode("utf-8"))["name"])
                return self._json({"ok": True})
            if u.path == "/api/profiles/use":
                paths.set_active(paths.get_profile(prof_ref).id)
                return self._json({"ok": True})
            if len(parts) == 4 and parts[:2] == ["api", "project"] and self._pid(parts[2]):
                pid = parts[2]
                if parts[3] == "decisions":
                    _write_decisions(pid, json.loads(body.decode("utf-8"))["decisions"])
                    meta = _meta(pid)
                    meta["source"] = "edited"
                    _save_meta(pid, meta)
                    _captions(pid)
                    return self._json({"ok": True})
                if parts[3] == "profile":
                    _set_profile(pid, json.loads(body.decode("utf-8"))["profile"])
                    return self._json({"ok": True})
                if parts[3] == "delete":
                    shutil.rmtree(STORE / pid, ignore_errors=True)
                    _jobs.pop(pid, None)
                    return self._json({"ok": True})
            return self._json({"error": "not found"}, 404)
        except (Exception, SystemExit) as exc:
            traceback.print_exc()
            return self._json({"error": str(exc)}, 400)


def serve(port: int = 8765, open_browser: bool = True) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    paths.ensure()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}"
    print(f"keyboard-transcribe web interface: {url}   (Ctrl+C to stop)")
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
