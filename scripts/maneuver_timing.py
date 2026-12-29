"""Preserve timing evidence for every simulator attempt, including technical rejections."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root):
    plan = json.loads((root/"plan.json").read_bytes())
    entries = {}
    for name,suite in plan["jobs"].items():
        sid = suite["scenarios"][0]["id"]
        entries[name] = []
        for a in sorted((root/name/sid).glob("attempt_*")):
            timing = json.loads((a/"timing_report.json").read_bytes())
            meta = json.loads((a/"manifest.json").read_bytes())
            if meta["scenario"] != suite["scenarios"][0] or str(meta["seed"]) != name:
                raise ValueError("Unexpected capture")
            log, = timing["estimator"]["logs"]
            if digest(a/log["path"]) != log["sha256"]:
                raise ValueError("Log mismatch")
            entries[name].append(dict(
                attempt=a.name, status=meta["status"], frames=meta["frame_count"],
                manifest_sha256=digest(a/"manifest.json"), timing_sha256=digest(a/"timing_report.json"),
                limits=timing["limits"], valid=timing["valid"], errors=timing["errors"],
                ulog=log["sha256"], dropouts=log["dropout_count"],
                matched=timing["camera"]["matched_frames"], unmatched=timing["camera"]["unmatched_frames"],
                paired=timing["pairing"]["valid_frames"], invalid=timing["pairing"]["invalid_frames"],
                gap_s=timing["pairing"]["position_gap_s"],
                wait_s=timing["pairing"]["pairing_wait_wall_s"],
                age_s=timing["estimator"]["output_sample_age_s"]))
    return dict(plan_sha256=digest(root/"plan.json"), attempts=entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/maneuvers"))
    parser.add_argument("--output", type=Path, default=Path("docs/results/maneuver_timing.json"))
    args = parser.parse_args()
    report = export(args.root)
    with args.output.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(report, f, allow_nan=False, separators=(",",":"))
        f.write("\n")
