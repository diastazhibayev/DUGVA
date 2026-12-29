"""Post hoc GPS timing check against simulator motion. No EKF, flight or detector changes."""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy.interpolate import CubicSpline


SEEDS = (9102, 9122, 9116, 9138, 9113)
OFFSETS = list(range(-150, 151, 2))
SW = "d6f12ad1c4f70ad3230afd7d86e971421e02fef4"
DELAY = 110


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(errors, n):
    """Store the entire offset profile as NED sums of squared residuals."""
    if n <= 0 or not np.isfinite(errors).all():
        raise ValueError("Missing or invalid GPS comparisons")
    sse = (errors ** 2).sum(axis=1)
    best = int(np.argmin(sse.sum(axis=1)))
    def rmse(index):
        return math.sqrt(math.fsum(sse[index]) / n)
    return dict(n=n, sse_ned=sse.tolist(), best_offset_ms=OFFSETS[best],
                best_rmse_m_s=rmse(best), zero_rmse_m_s=rmse(OFFSETS.index(0)),
                delayed_rmse_m_s=rmse(OFFSETS.index(-DELAY)))


def analyze(folder, seed):
    meta = load(folder/"manifest.json")
    if (meta["seed"] != seed or meta["scenario"]["id"] != "02" or meta["status"] != "complete"
            or meta["frame_count"] != 120 or not load(folder/"validation_report.json")["valid"]):
        raise ValueError(f"Invalid capture for {seed}")
    log_path, = (folder/"px4/log").rglob("*.ulg")
    truth_path = folder/"ground_truth.jsonl"
    frames_path = folder/"synchronized_frames.jsonl"
    log = ULog(str(log_path), message_name_filter_list=["vehicle_gps_position"])
    if (log.msg_info_dict["ver_sw"] != SW or log.msg_info_dict["ver_hw"] != "PX4_SITL"
            or log.initial_parameters["EKF2_GPS_DELAY"] != DELAY
            or any(name == "EKF2_GPS_DELAY" for _, name, _ in log.changed_parameters)
            or log.dropouts):
        raise ValueError(f"Unexpected PX4 setup or log dropout for {seed}")
    data = log.get_dataset("vehicle_gps_position").data
    gps_us = data["timestamp"].astype(np.int64)
    velocity = np.column_stack([data[f"vel_{axis}_m_s"] for axis in "ned"]).astype(float)
    if (not np.array_equal(gps_us, data["timestamp_sample"]) or np.any(np.diff(gps_us) <= 0)
            or not np.all(data["vel_ned_valid"]) or np.any(data["fix_type"] < 3)
            or not np.isfinite(velocity).all()):
        raise ValueError(f"Invalid GPS fixes or inconsistent timestamps for {seed}")

    frames = [json.loads(s) for s in frames_path.read_text(encoding="utf-8").splitlines()]
    frame_us = np.rint([r["timestamp"] * 1e6 for r in frames]).astype(np.int64)
    if (len(frames) != 120 or not np.all(np.diff(frame_us) == 100000)
            or not all(r["valid"] for r in frames)):
        raise ValueError("Invalid recording interval")
    times, positions = [], []
    with truth_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            body, = (p for p in row["poses"] if p["name"] == "dataset_uav")
            east, north, up = body["position"]
            times.append(row["timestamp"])
            positions.append([north, east, -up])
    times, positions = np.asarray(times), np.asarray(positions)
    if not np.allclose(np.diff(times), 0.02, atol=1e-9, rtol=0):
        raise ValueError("Expected a uniform 50 Hz reference")

    keep = (gps_us > 7_000_000) & (gps_us < frame_us[-1])
    sample_us = gps_us[keep]
    query = (sample_us[None, :] + 1000 * np.array(OFFSETS)[:, None]) * 1e-6
    if query.min() < times[1] or query.max() > times[-2]:
        raise ValueError("Insufficient reference support for the full offset grid")
    cubic = CubicSpline(times, positions, extrapolate=False)(query, nu=1)
    central_v = (positions[2:] - positions[:-2]) / (times[2:] - times[:-2])[:, None]
    central = np.stack([np.interp(query, times[1:-1], v) for v in central_v.T], axis=-1)
    error = velocity[keep] - cubic
    cam = sample_us >= frame_us[0]
    return dict(seed=seed, attempt=folder.name, ulog_sha256=digest(log_path),
                reference_sha256=digest(truth_path), frames_sha256=digest(frames_path),
                gps_messages=len(gps_us), equal_timestamps=int(np.sum(gps_us == data["timestamp_sample"])),
                first_frame_us=int(frame_us[0]), last_frame_us=int(frame_us[-1]),
                px4_version=log.msg_info_dict["ver_sw"], gps_delay_ms=log.initial_parameters["EKF2_GPS_DELAY"],
                cubic=summarize(error, len(sample_us)), central=summarize(velocity[keep] - central, len(sample_us)),
                camera_only=summarize(error[:, cam], int(cam.sum())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/coverage_95"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh destination")
    flights = []
    for seed in SEEDS:
        base = args.root / str(seed)
        suite = load(base/"suite_manifest.json")
        if suite["seed"] != seed or suite["status"] != "complete" or suite["attempts"] != {"02":"02/attempt_001"}:
            raise ValueError(f"Unexpected source for {seed}")
        flights.append(analyze(base / suite["attempts"]["02"], seed))
    report = dict(post_hoc=True, offsets_ms=OFFSETS, axes=["north", "east", "down"],
                  offset_definition="GPS velocity at t minus Gazebo velocity at t + offset",
                  libraries={p: version(p) for p in ("pyulog","numpy","scipy")}, flights=flights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    for row in flights:
        print(row["seed"],row["gps_messages"],row["cubic"]["n"],row["camera_only"]["n"],
              *[row[name]["best_offset_ms"] for name in ("cubic","central","camera_only")],
              *[round(row["cubic"][k+"_rmse_m_s"],5) for k in ("zero","delayed","best")])


if __name__ == "__main__":
    main()
