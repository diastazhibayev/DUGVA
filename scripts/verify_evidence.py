"""Run the portable evidence tests in the working tree or an extracted study archive."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("test_published_results.py", "test_audit_evidence.py",
          "test_supplementary_evidence.py", "test_coverage_evidence.py",
          "test_coverage_diagnostic.py", "test_flight_supplement.py",
          "test_pose_crosscheck.py", "test_gps_timing.py", "test_climb_evidence.py",
          "test_mot_sizes.py", "test_visual_audit.py", "test_study_707.py",
          "test_pose_revision.py", "test_anchor_study.py",
          "test_shape_evidence.py", "test_transfer_extension.py")


def verify_files(root):
    root = root.resolve()
    checksums = json.loads((root / "STUDY_SHA256.json").read_text(encoding="utf-8"))
    required = {"scripts/verify_evidence.py", "docs/results/evaluation_environment.json",
                *("tests/" + name for name in SUITES)}
    if not isinstance(checksums, dict) or required.difference(checksums):
        raise ValueError("Incomplete study inventory")
    for name, expected in checksums.items():
        path = root / name
        if (not path.resolve().is_relative_to(root) or path.is_symlink() or not path.is_file()
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise ValueError(f"Missing or changed study file: {name}")
    return len(checksums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Require the exported file inventory")
    args = parser.parse_args()
    if args.archive or (ROOT / "STUDY_SHA256.json").is_file():
        try:
            count = verify_files(ROOT)
        except (ValueError, OSError) as exc:
            sys.exit(str(exc))
        print(f"Verified SHA-256 of {count} study files.", flush=True)
    else:
        print("No exported inventory. Checking the working tree results only.", flush=True)
    suite = unittest.TestSuite()
    for name in SUITES:
        module = unittest.TestLoader().discover(str(ROOT / "tests"), pattern=name)
        if not module.countTestCases():
            sys.exit(f"Missing evidence tests: {name}")
        suite.addTests(module)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
