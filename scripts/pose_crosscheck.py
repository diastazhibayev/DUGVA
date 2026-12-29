"""Independent post hoc cross-check of simulation frames against PX4 ULog and Gazebo."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from pyulog import ULog
from scipy.spatial.transform import Rotation, Slerp


SEEDS = (9122, 9116, 9102)
OFFSETS_MS = (-300, -152, -4, 0, 4, 152, 300)
ENU_TO_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
FRD_TO_FLU = np.diag([1, -1, -1])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def vector(data, key, n=3):
    return np.column_stack([data[f"{key}[{i}]"] for i in range(n)])


def rotation(q):
    return Rotation.from_quat(np.asarray(q)[:, [1, 2, 3, 0]])


def span(source, query, gap):
    if (not np.isfinite(source).all() or not np.isfinite(query).all() or
            np.any(np.diff(source) <= 0) or np.any(np.diff(query) <= 0) or
            query[0] < source[0]-1e-8 or query[-1] > source[-1]+1e-8):
        raise ValueError("Time reversal or query outside source clock")
    start = max(0, np.searchsorted(source, query[0]) - 1)
    end = np.searchsorted(source, query[-1], side="right") + 1
    if np.max(np.diff(source[start:end])) > gap + 1e-8:
        raise ValueError("Source gap in observation window")
    return np.clip(query, source[0], source[-1])


def angles(r):
    # Intrinsic yaw, pitch and roll. Return roll, pitch, yaw in that order.
    return r.as_euler("ZYX", degrees=True)[:, ::-1]


def separation_deg(a, b):
    return np.rad2deg((a.inv() * b).magnitude())


def rmse(r):
    return np.sqrt(np.mean(r**2, axis=0))


def inspect(root, job):
    seed = job["seed"]
    folder = root / str(seed) / "02" / job["attempt"]
    log, = (folder/"px4").rglob("*.ulg")
    files = {name: folder/name for name in ("manifest.json", "calibration.json", "frame_index.csv",
             "synchronized_frames.jsonl", "ground_truth.jsonl", "timing_report.json")}
    files["px4_ulog"] = log
    meta = read(files["manifest.json"])
    cal = read(files["calibration.json"])
    timing = read(files["timing_report.json"])
    frames = read_rows(files["synchronized_frames.jsonl"])
    with files["frame_index.csv"].open(encoding="utf-8", newline="") as stream:
        index = list(csv.DictReader(stream))
    if (meta["seed"] != seed or meta["status"] != "complete" or meta["frame_count"] != 120
            or len(frames) != 120 or len(index) != 120 or not timing["valid"]
            or timing["camera"]["matched_frames"] != 120 or cal["quaternion_order"] != "wxyz"):
        raise ValueError("Capture or timing profile mismatch")
    for i, (frame, source) in enumerate(zip(frames, index, strict=True)):
        if (not frame["valid"] or frame["frame_id"] != i or int(source["frame_id"]) != i
                or frame["pose_time_source"] != "ODOMETRY.timestamp_sample"
                or abs(frame["timestamp"] - float(source["capture_sim_s"])) > 1e-8):
            raise ValueError("Saved pose does not correspond to the camera timestamp")
    times = np.array([r["timestamp"] for r in frames])
    saved = rotation([[r[k] for k in ("qw", "qx", "qy", "qz")] for r in frames])
    truth = read_rows(files["ground_truth.jsonl"])
    tt = np.array([r["timestamp"] for r in truth])
    body, camera = [], []
    for row in truth:
        drone, = [p for p in row["poses"] if p["name"] == "dataset_uav"]
        sensor, = [p for p in row["poses"] if p["name"].startswith("camera/")]
        body.append(drone)
        camera.append(sensor)
    body_rotation = rotation([row["quaternion"] for row in body])
    body_position = np.array([row["position"] for row in body])
    camera_rotation = rotation([row["quaternion"] for row in camera])
    camera_position = np.array([row["position"] for row in camera])
    mount = Rotation.from_rotvec([0., cal["camera_pitch_body_flu_rad"], 0.])
    mount_ang = separation_deg(body_rotation * mount, camera_rotation)
    mount_err = body_position + body_rotation.apply(cal["camera_translation_body_flu_m"]) - camera_position
    real = Slerp(tt, body_rotation)
    gap = meta["max_gap_s"]

    def actual(t):
        rotations = real(span(tt, t, gap)).as_matrix()
        return Rotation.from_matrix(ENU_TO_NED @ rotations @ FRD_TO_FLU)

    topics = ["vehicle_attitude", "vehicle_odometry", "sensor_combined"]
    ulog = ULog(str(log), message_name_filter_list=topics)

    def estimated(topic, t):
        data = ulog.get_dataset(topic, multi_instance=0).data
        clock = data["timestamp_sample"].astype(float)*1e-6
        return Slerp(clock, rotation(vector(data, "q", 4)))(span(clock, t, gap))

    odometry = estimated("vehicle_odometry", times)
    attitude = estimated("vehicle_attitude", times)
    delta = {}
    for offset in OFFSETS_MS:
        difference = angles(saved) - angles(actual(times + offset/1000))
        delta[offset] = (difference + 180) % 360 - 180
    errors = delta[0]
    imu = ulog.get_dataset("sensor_combined", multi_instance=0).data
    stamp = imu["timestamp"].astype(float)*1e-6
    selected = (stamp >= times[0]) & (stamp <= times[-1])
    clock = stamp[selected]
    if (np.any(imu["accelerometer_timestamp_relative"][selected] != 0)
            or np.any(imu["accelerometer_clipping"][selected] != 0)
            or np.max(np.diff(clock)) > .0040001
            or clock[0] - times[0] > .0040001 or times[-1] - clock[-1] > .0040001):
        raise ValueError("Inconsistent sampled accelerometer window")
    acceleration = vector(imu, "accelerometer_m_s2")[selected]
    velocity = np.gradient(body_position @ ENU_TO_NED.T, tt, axis=0)
    duration = clock[-1]-clock[0]
    endpoints = np.column_stack([np.interp(clock[[0, -1]], tt, v) for v in velocity[:, :2].T])
    reference = (endpoints[1]-endpoints[0])/duration
    imu_check = {}
    for label, matrix in (("gazebo", actual(clock)), ("px4", estimated("vehicle_attitude", clock))):
        # Horizontal components of specific force equal horizontal acceleration.
        horizontal = matrix.apply(acceleration)[:, :2]
        mean = np.sum((horizontal[:-1]+horizontal[1:])*.5*np.diff(clock)[:, None], axis=0)/duration
        imu_check[label] = (mean-reference).tolist()
    return dict(seed=seed, attempt=job["attempt"], frames=len(frames),
                source_sha256={key: digest(path) for key, path in files.items()},
                frame_time_s=times[[0, -1]].tolist(), imu_samples=len(clock),
                imu_duration_s=float(duration), mean_acceleration_reference_ne_m_s2=reference.tolist(),
                mean_acceleration_difference_ne_m_s2=imu_check,
                mount_max_deg=float(np.max(mount_ang)),
                mount_max_m=float(np.max(np.linalg.norm(mount_err, axis=1))),
                saved_vs_odometry_max_deg=float(np.max(separation_deg(saved, odometry))),
                attitude_vs_odometry_max_deg=float(np.max(separation_deg(attitude, odometry))),
                rpy_error_deg=errors.tolist(), rpy_mean_deg=np.mean(errors, axis=0).tolist(),
                rpy_sd_deg=np.std(errors, axis=0).tolist(),
                shifted_truth_rpy_rms_deg={str(k): rmse(v).tolist() for k, v in delta.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/coverage_95"))
    parser.add_argument("--test", type=Path, default=Path("docs/results/coverage95_test.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    test = read(args.test)
    if test["role"] != "test" or digest(args.root/"plan.json") != test["version"]["plan"]:
        raise ValueError("Mismatched campaign")
    jobs = {r["seed"]: r for r in test["flights"]}
    result = dict(post_hoc=True, test_sha256=digest(args.test),
                  flights=[inspect(args.root, jobs[seed]) for seed in SEEDS])
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in result["flights"]:
        print(row["seed"], row["rpy_mean_deg"], row["mean_acceleration_difference_ne_m_s2"])


if __name__ == "__main__":
    main()
