"""Read-only helpers shared by the user-run ADG benchmark tools."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Reuse the project's optional validation packages when installed there.
if (ROOT / ".validation_deps").is_dir():
    # Prefer an activated WSL virtual environment to packages installed by a
    # previous Windows or WSL verification run; this directory is a fallback.
    sys.path.append(str(ROOT / ".validation_deps"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mechanism_species(path: Path) -> list[dict]:
    species = []
    for line in path.read_text().splitlines():
        fields = line.split("#", 1)[0].split()
        if not fields or fields[0] != "species":
            continue
        if len(fields) != 20:
            raise ValueError(f"invalid NASA7 species record in {path}")
        species.append({"name": fields[1], "W": float(fields[2]),
                        "low": float(fields[3]), "mid": float(fields[4]),
                        "high": float(fields[5]),
                        "nasa_low": list(map(float, fields[6:13])),
                        "nasa_high": list(map(float, fields[13:20]))})
    if not species:
        raise ValueError(f"no species in {path}")
    return species


def text_values(path: Path) -> dict[str, str]:
    result = {}
    for line in path.read_text().splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) == 2:
            result[fields[0]] = fields[1]
    return result
