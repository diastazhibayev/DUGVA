"""Recompute the public geometry experiments in isolation and verify the saved outputs."""
import csv
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import public_berlin, public_kim, public_powder


def compare(actual, expected, path):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value, f"{path}/{key}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare(a, b, f"{path}/{i}")
    elif actual != expected:
        try:
            if math.isclose(float(actual), float(expected), abs_tol=1e-5, rel_tol=1e-12):
                return
        except (ValueError, TypeError):
            pass
        raise AssertionError(f"{path}: {actual!r} vs archived {expected!r}")


def verify(directory, recorded, fields):
    def summary(path):
        return json.loads((path / "summary.json").read_text(encoding="utf-8"))
    fresh, saved = summary(directory), summary(recorded)
    for key in fields:
        compare(fresh[key], saved[key], key)
    for path in sorted(recorded.glob("*.csv")):
        if path.name in {"observation.csv", "annotations.csv", "seeds.csv"}:
            continue
        def load(p):
            with p.open("r", encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
        compare(load(directory / path.name), load(path), path.name)
    print(f"OK: {recorded.name} reproduced", flush=True)


def main():
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        berlin = tmp / "berlin"
        berlin.mkdir()
        for name in ("annotations.csv", "seeds.csv", "protocol_ru.md"):
            shutil.copyfile(public_berlin.OUT / name, berlin / name)
        public_berlin.predict(public_berlin.DATA, berlin)
        public_berlin.score(public_berlin.DATA, berlin)
        verify(berlin, public_berlin.OUT, ["primary", "held_out_raw", "held_out_corrected",
               "baseline_drone_gps", "sensitivity", "exploratory_post_hoc_speed", "reference_sha256"])
        public_kim.run(output=tmp / "kim")
        verify(tmp / "kim", public_kim.OUTPUT, ["metrics", "input_sha256"])
        public_powder.run(output=tmp / "powder")
        verify(tmp / "powder", public_powder.OUTPUT, ["pavement_repeatability", "pavement_pairs",
               "pavement_accepted", "decoded_frames", "verified_antenna_points", "input_sha256"])
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_public_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped:
        raise SystemExit("Not all public dataset checks passed")


if __name__ == "__main__":
    main()
