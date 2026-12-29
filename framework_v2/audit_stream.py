"""Verify the stream log and count missed presentation deadlines on a paced file."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uav_events.engine import prediction_line


def audit(folder, period_ms=100.0):
    if not math.isfinite(period_ms) or period_ms <= 0:
        raise ValueError("Provide the recorded frame interval in milliseconds")
    summary = json.loads((folder / "run.json").read_text(encoding="utf8"))
    if summary["status"] != "finished" or summary["settings"]["input_kind"] != "paced":
        raise ValueError("Choose a finished --pace run")
    stats = summary["stats"]
    digest = hashlib.sha256()
    geo = observations = synced = 0
    latencies = []
    with (folder / "frames.jsonl").open(encoding="utf8") as rows:
        for i, line in enumerate(rows):
            row = json.loads(line)
            if (row["frame_id"] != i or row.pop("source_frame") != i or row.pop("skipped") or
                row["run_id"] != summary["run_id"] or row["source_id"] != summary["source_id"]):
                raise ValueError("Discontinuous stream or wrong recording")
            if not math.isclose(row["timestamp"] * 1000, i*period_ms, abs_tol=.001):
                raise ValueError("Unexpected recording timestamp")
            latencies.append(row.pop("capture_to_result_ms"))
            row.pop("captured_unix_s")
            row.pop("fps")
            observations += len(row["targets"])
            geo += sum(t.get("latitude") is not None and t.get("longitude") is not None
                       for t in row["targets"])
            synced += row["synchronization"].get("status") == "interpolated"
            digest.update(prediction_line(row))
    if (digest.hexdigest() != stats["prediction_sha256"] or observations != stats["observations"]
            or len(latencies) != stats["frames"] or not latencies):
        raise ValueError("Stream log does not reproduce the recorded prediction hash or counts")
    if not all(math.isfinite(n) and n >= 0 for n in latencies):
        raise ValueError("Invalid latency")
    last = sorted(latencies[-10000:])
    if last[math.ceil(.95*len(last))-1] != stats["capture_to_result_p95_ms"]:
        raise ValueError("Latency summary mismatch")
    with (folder/"frames.jsonl").open("rb") as f:
        log_digest = hashlib.file_digest(f, "sha256").hexdigest()
    summary["audit"] = {"period_ms":period_ms, "source_frames":len(latencies),
        "within_period":sum(l <= period_ms for l in latencies),
        "over_period":sum(l > period_ms for l in latencies),
        "synchronized_frames":synced, "geographic_outputs":geo,
        "max_ms":max(latencies), "first_ms":latencies[0],
        "frames_jsonl_sha256":log_digest}
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--period-ms", type=float, default=100.)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = [audit(folder, args.period_ms) for folder in args.runs]
    content = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(content+"\n")
    else:
        print(content)
