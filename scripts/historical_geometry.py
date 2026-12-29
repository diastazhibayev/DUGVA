"""Restore the exact pre-pole-fix geometry in a NEW, isolated replay directory."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = json.loads((ROOT/"configs/historical_geometry.json").read_bytes())


def historical_bytes(name):
    data = (ROOT/name).read_bytes().replace(b"\r\n", b"\n")
    patch = PATCH.get(name)
    if patch is None:
        return data
    if hashlib.sha256(data).hexdigest() != patch["current"]:
        raise ValueError(f"Unexpected geometry revision: {name}")
    lines = data.decode("utf-8").splitlines(keepends=True)
    for start, end, replacement in reversed(patch["changes"]):
        lines[start:end] = [replacement]
    restored = "".join(lines).encode("utf-8")
    if hashlib.sha256(restored).hexdigest() != patch["historical"]:
        raise ValueError(f"Cannot reconstruct original geometry: {name}")
    return restored


def stage(output):
    files = [ROOT/"pyproject.toml", ROOT/"docs/results/coverage95_fit.json"]
    for directory in ("src", "simulation", "scripts", "configs"):
        files.extend(p for p in (ROOT/directory).rglob("*") if p.is_file()
                     and not p.is_symlink() and p.suffix in {".py", ".cc", ".txt", ".yaml", ".json", ".html"})
    output.mkdir(parents=True, exist_ok=False)
    for path in files:
        rel = path.relative_to(ROOT)
        dest = output/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(historical_bytes(rel.as_posix()) if rel.as_posix() in PATCH else path.read_bytes())
    print("Historical geometry for replay only:", output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    stage(parser.parse_args().output)
