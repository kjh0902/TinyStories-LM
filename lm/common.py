import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "leaderboard-kit"


def load_config(path=None):
    with open(path or ROOT / "lm/config.toml", "rb") as f:
        return tomllib.load(f)


def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dump(p, value):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(p)


def kit():
    sys.path.insert(0, str(KIT))
    return importlib.import_module("score"), importlib.import_module("submit")


def kit_hashes():
    return {p.name: sha256(p) for p in sorted(KIT.iterdir()) if p.is_file()}


class Progress:
    def __init__(self, stage, total):
        self.stage, self.total = stage, total
        self.start = self.last = time.monotonic()

    def update(self, done, force=False, **extra):
        now = time.monotonic()
        if not force and now - self.last < 15:
            return
        elapsed = now - self.start
        rate = done / max(elapsed, 1e-9)
        print(json.dumps({"stage": self.stage, "done": done, "total": self.total,
                          "percent": round(100 * done / max(self.total, 1), 2),
                          "elapsed_s": round(elapsed, 1), "eta_s": round((self.total - done) / max(rate, 1e-9), 1), **extra}), flush=True)
        self.last = now
