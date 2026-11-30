"""Read settings from a .env file in the project folder (no extra package needed).

Priority, highest first: command-line options of run.py > real environment variables > .env > defaults.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path | None = None) -> list[str]:
    """Copy KEY=value lines into os.environ without overriding anything already set.
    Blank values are ignored, so `WORLDCRAFT_MODEL=` means "use the default"."""
    path = path or ROOT / ".env"
    loaded: list[str] = []
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return loaded
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()  # allow trailing comments
        if not key or not value:
            continue
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
