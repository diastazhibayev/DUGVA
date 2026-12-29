"""POWDER geometry diagnostics on the bundled run 2 excerpt. No object tracking."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from bisect import bisect_right
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample

DATA = ROOT / "datasets/public_geolocation/powder_23717707"
OUTPUT = ROOT / "docs/results/public_geolocation/powder"
MARKS = [(1739, 1164), (1682, 1211), (1874, 1294), (1817, 1352), (2044, 1457), (1983, 1525)]
# Optical right, down, forward → forward, right, down. Use camera attitude directly.
OPTICAL_TO_FRD = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dump_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wrap(deg):
    return (deg + 180) % 360 - 180


class Samples:
    def __init__(self, records):
        self.records = records
        self.ts = [float(r["t_unix"]) for r in records]
        if len(self.ts) < 2 or not np.all(np.diff(self.ts) > 0):
            raise ValueError("Invalid time order")

    def at(self, t, keys, angles=()):
        if not self.ts[0] <= t <= self.ts[-1]:
            raise ValueError("Would extrapolate telemetry")
        hi = min(bisect_right(self.ts, t), len(self.ts) - 1)
        gap = self.ts[hi] - self.ts[hi - 1]
        if gap > 0.15:
            raise ValueError("Gap larger than 150 ms in the 10 Hz reference")
        weight = (t - self.ts[hi - 1]) / gap
        result = []
        for key in keys:
            low = float(self.records[hi - 1][key])
            delta = float(self.records[hi][key]) - low
            result.append(low + weight * (wrap(delta) if key in angles else delta))
        return result, gap

    def log_pose(self, t):
        angles = ["gimbal.roll", "gimbal.pitch", "osd.yaw"]
        return self.at(t, ["x_m", "y_m", "z_navd88_m"] + angles, angles)


class Terrain:
    def __init__(self, data):
        self.x, self.y = np.unique(data[:, 0]), np.unique(data[:, 1])
        self.z = data[:, 2].reshape(len(self.y), len(self.x))
        if not (np.all(data[:, 0].reshape(self.z.shape) == self.x) and
                np.all(data[:, 1].reshape(self.z.shape) == self.y[:, None]) and
                np.all(np.isfinite(self.z))):
            raise ValueError("DEM must be a complete grid in y,x order")

    def __call__(self, x, y):
        def bracket(axis, value):
            if not axis[0] <= value <= axis[-1]:
                raise ValueError("Outside the released DEM")
            i = min(bisect_right(axis, value) - 1, len(axis) - 2)
            return i, (value - axis[i]) / (axis[i + 1] - axis[i])
        i, a = bracket(self.x, x)
        j, b = bracket(self.y, y)
        return float(np.array([1 - b, b]) @ self.z[j:j+2, i:i+2] @ [1 - a, a])


def model(cal, roof=0, undistorted=False):
    k = cal["intrinsics"]
    lens = () if undistorted else (k["k1"], k["k2"], 0., 0.)
    camera = CameraModel(k["width"], k["height"], k["f_px"], k["f_px"], k["cx"], k["cy"], lens)
    return FlatGroundGeolocator(camera, camera_to_body_frd=OPTICAL_TO_FRD, surface_height_m=roof)


def project(geo, pose, uv, plane, terrain=None):
    x, y, z, roll, pitch, yaw = pose
    # Lat/lon do not affect local offsets. Compute only site east/north.
    for _ in range(40):
        sample = TelemetrySample(0., 40.76879, -111.84583, z - plane, roll, pitch, yaw)
        estimate = geo.locate(*uv, sample)
        xy = np.array([x + estimate.east_m, y + estimate.north_m])
        if terrain is None:
            return xy
        new_plane = terrain(*xy)
        if abs(new_plane - plane) < 1e-6:
            return xy
        plane = new_plane
    raise ValueError("DEM fixed point did not converge")


def verify_convention(cal):
    ref = cal["reference"]
    pose = [*ref["camera_xyz"], ref["roll_deg"], ref["pitch_deg"], ref["yaw_deg"]]
    matrix = np.array(ref["ground_homography"])
    geo = model(cal, undistorted=True)
    errors = []
    for v in (800, 1350, 1900):
        for u in (600, 1920, 3250):
            xyw = matrix @ [u, v, 1.]
            xy = project(geo, pose, (u, v), ref["ground_z_m"])
            errors.append(float(np.linalg.norm(xy - xyw[:2] / xyw[2])))
    if max(errors) > 1e-6:
        raise ValueError("Released undistorted homography disagrees with the camera convention")
    return max(errors)


def match(template, region):
    corr = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (x, y) = cv2.minMaxLoc(corr)
    yy, xx = np.ogrid[:corr.shape[0], :corr.shape[1]]
    gap = peak - float(corr[(xx - x)**2 + (yy - y)**2 > 7**2].max())
    dx, dy = x - 44, y - 44
    ok = max(abs(dx), abs(dy)) < 44 and peak >= .90 and gap >= .04
    return dx, dy, peak, gap, ok


def observations(video):
    templates = []
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 30000 / 1001) > .0001:
            raise ValueError("Expected HEVC clip at 30000/1001 fps")
        for i in range(240):
            ok, frame = cap.read()
            if not ok or frame.shape != (2160, 3840, 3):
                raise ValueError(f"Invalid frame {i}")
            for mark, (u, v) in enumerate(MARKS):
                patch = cv2.cvtColor(frame[v-76:v+77, u-76:u+77], cv2.COLOR_BGR2GRAY)
                if i == 0:
                    templates.append(patch[44:109, 44:109].copy())
                else:
                    dx, dy, peak, gap, valid = match(templates[mark], patch)
                    yield dict(clip_frame=i, k=i + 600, mark=mark + 1, u=u+dx, v=v+dy,
                               correlation=peak, margin=gap, accepted=valid)
        if cap.read()[0]:
            raise ValueError("Unexpected extra frame")
    finally:
        cap.release()


def repeatability(records, poses, geo, plane):
    baselines = [project(geo, poses[0], uv, plane) for uv in MARKS]
    results = []
    for row in records:
        if row["accepted"]:
            xy = project(geo, poses[row["clip_frame"]], (row["u"], row["v"]), plane)
            results.append(float(np.linalg.norm(xy - baselines[row["mark"] - 1])))
        else:
            results.append(None)
    return results


def summary(values):
    a = np.array([v for v in values if v is not None], dtype=float)
    if not len(a):
        return {"n": 0}
    return dict(n=len(a), mean_m=float(a.mean()), median_m=float(np.median(a)),
                p95_m=float(np.quantile(a, .95)), max_m=float(a.max()),
                rms_m=float(np.sqrt(np.mean(a**2))))


def reference_diagnostics(candidates, registered, log, clock, nominal, cal, first, terrain, flight, gnss):
    plane = cal["reference"]["ground_z_m"]
    cases = []
    # All pixels and choices are frozen before scoring. Neither candidate is verified.
    for tag, row in zip(("A", "B"), candidates, strict=True):
        u, v = float(row["u"]), float(row["v"])
        if (row["clip_frame"], row["k"]) != ("0", "600"):
            raise ValueError("Expected the first still")
        def add(case, pose=registered, t=clock, lens=cal, roof=1.5, dem=terrain, uv=(u, v)):
            pt = project(model(lens, roof), pose, uv, plane, dem)
            cases.append(dict(candidate=tag, case=case, u=uv[0], v=uv[1], t_unix=t,
                              predicted_e_m=float(pt[0]), predicted_n_m=float(pt[1])))
        add("registered_dem")
        add("registered_flat", dem=None)
        add("log_same_clock_lens", pose=log)
        add("log_nominal_run1_lens", pose=flight.log_pose(nominal)[0], lens=first, t=nominal)
        for h in (1.3, 1.7):
            add(f"roof_{h}", roof=h)
        for du, dv in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            add(f"pixel_{du}_{dv}", uv=(u + du, v + dv))
    for r in cases:
        (east, north), _ = gnss.at(r["t_unix"], ["x_m", "y_m"])
        de, dn = r["predicted_e_m"] - east, r["predicted_n_m"] - north
        r.update(reference_e_m=east, reference_n_m=north, delta_e_m=de,
                 delta_n_m=dn, conditional_distance_m=math.hypot(de, dn))
    return cases


def run(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    sample = DATA / "sample_600_839"
    video = sample / "DJI_0831_frames_600-839.mp4"
    file1 = DATA / "video/run1_hover/camera.json"
    file2 = DATA / "video/run2_hover/camera.json"
    dem = DATA / "site/dem_lot.csv"
    inputs = [file1, file2, dem, video, sample / "camera_poses.csv", sample / "car_samples.csv",
              sample / "flight_samples.csv"]
    checks = {name: digest for digest, name in (x.split("  ", 1) for x in
              (DATA.parent / "SHA256SUMS.txt").read_text().splitlines() if x)}
    for path in inputs:
        if sha(path) != checks[path.relative_to(DATA.parent).as_posix()]:
            raise ValueError(f"Incorrect source digest for {path}")
    cal1, cal = [json.loads(p.read_text()) for p in [file1, file2]]
    crosscheck = verify_convention(cal)
    frames = rows(sample / "camera_poses.csv")
    flight = Samples(rows(sample / "flight_samples.csv"))
    gnss = Samples(rows(sample / "car_samples.csv"))
    if len(frames) != 240 or any(r["fix_ok"] != "True" or r["fix_type"] != "3" for r in gnss.records):
        raise ValueError("Invalid coverage or GNSS fixes")
    terrain = Terrain(np.loadtxt(dem, skiprows=3, delimiter=","))
    registered, logs, checks_by_frame = [], [], []
    for i, row in enumerate(frames):
        t = float(row["t_unix"])
        if (int(row["clip_frame"]) != i or int(row["k"]) != 600+i or
                row["pose_source"] != "registered" or
                abs(t - (cal["t0_log_unix"] + (600+i)/cal["fps"] + cal["tau_s"])) > 1e-5):
            raise ValueError("Frame mismatch")
        pose = [float(row[k]) for k in ("x", "y", "z", "roll_deg", "pitch_deg", "yaw_deg")]
        log, gap = flight.log_pose(t)
        _, gps_gap = gnss.at(t, [])
        registered.append(pose)
        logs.append(log)
        checks_by_frame.append(dict(k=600+i, t_unix=t, flight_gap_s=gap, gnss_gap_s=gps_gap,
                                    horizontal_pose_difference_m=math.dist(pose[:2], log[:2]),
                                    dz_m=pose[2]-log[2], droll_deg=wrap(pose[3]-log[3]),
                                    dpitch_deg=wrap(pose[4]-log[4]), dyaw_deg=wrap(pose[5]-log[5])))
    matches = list(observations(video))
    stats = {}
    for source, poses in [("registered", registered), ("log", logs)]:
        values = repeatability(matches, poses, model(cal), cal["reference"]["ground_z_m"])
        for r, distance in zip(matches, values, strict=True):
            r[source+"_drift_m"] = distance
        stats[source] = dict(pooled_descriptive=summary(values),
                             by_mark={str(j+1): summary(values[j::len(MARKS)]) for j in range(len(MARKS))})
    observation = OUTPUT / "observation.csv"
    candidates = reference_diagnostics(rows(observation), registered[0], logs[0],
                                       checks_by_frame[0]["t_unix"], cal["t0_log_unix"]+600/cal["fps"],
                                       cal, cal1, terrain, flight, gnss)
    dump_csv(output / "timing_pose.csv", checks_by_frame)
    dump_csv(output / "pavement.csv", matches)
    dump_csv(output / "ambiguous_still.csv", candidates)
    report = dict(recording="run2_hover", first_k=600, last_k=839, decoded_frames=len(frames),
                  flight_rows=len(flight.ts), car_rows=len(gnss.ts),
                  gap_max_s={k:max(row[k] for row in checks_by_frame) for k in ["flight_gap_s","gnss_gap_s"]},
                  pose_registered_minus_log_medians={k:float(np.median([row[k] for row in checks_by_frame]))
                                                     for k in list(checks_by_frame[0])[4:]},
                  reference_homography_max_difference_m=crosscheck,
                  pavement_pairs=len(matches), pavement_accepted=sum(r["accepted"] for r in matches),
                  pavement_repeatability=stats, verified_antenna_points=0,
                  caveat="Repeatability only. Two competing image landmarks, no verified antenna label. "
                         "The authors fitted registered poses, lens and clock using the GNSS car.",
                  input_sha256={f.relative_to(ROOT).as_posix():sha(f) for f in
                                [*inputs, observation, OUTPUT / "protocol.md"]})
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(report["gap_max_s"], report["pavement_accepted"], crosscheck)
    for key, data in stats.items():
        print(key, data["pooled_descriptive"])
    for case in candidates:
        if case["case"] in ("registered_dem", "registered_flat", "log_same_clock_lens", "log_nominal_run1_lens"):
            print(case["candidate"], case["case"], case["conditional_distance_m"])


if __name__ == "__main__":
    run()
