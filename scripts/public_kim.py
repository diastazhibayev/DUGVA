"""Geolocate the nine published points of Kim (Zenodo 23249633), frame 0."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/public_geolocation/kim_23249633"
OUTPUT = ROOT / "docs/results/public_geolocation/kim"
DOI = "10.5281/zenodo.23249633"
# Published file checksums from https://zenodo.org/records/23249633 (v1).
CHECKSUMS = {
    "gcps_px_frame0.csv": "dc17a16092a0a12583c51084eef290ef",
    "gcps_utm52n.csv": "975a41bab20b6a6a7c1cf722575e56dc",
    "telemetry_srt.txt": "b9aa55b6b9e47a56b72d9a569b160c37",
}
WIDTH, HEIGHT = 3840, 2160
FOCAL = WIDTH * 24 / 36
IDS = tuple(f"GCP{i}" for i in range(1, 10))


def verify_inputs(folder):
    hashes = {}
    for name, expected in CHECKSUMS.items():
        data = (folder / name).read_bytes()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != expected:
            raise ValueError(f"{name} differs from Zenodo v1")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def read_points(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {row["id"]: [float(row[k]) for k in columns] for row in rows}
    if len(rows) != len(IDS) or set(lookup) != set(IDS):
        raise ValueError(f"{path} must contain GCP1 to GCP9 exactly once")
    values = np.asarray([lookup[name] for name in IDS])
    if not np.isfinite(values).all():
        raise ValueError("Non-finite coordinate")
    return values


def first_pose(srt):
    lines = srt.splitlines()
    if lines[:2] != ["1", "00:00:00,000 --> 00:00:01,000"]:
        raise ValueError("Missing telemetry at t=0")
    position = re.search(r"RTK \(([\d.-]+), ([\d.-]+), \d+\)", lines[2])
    height = re.search(r", H ([\d.-]+)m,", lines[2])
    angles = re.search(r"G\.PRY \(([\d.-]+)°, ([\d.-]+)°, ([\d.-]+)°\)", lines[2])
    if not all((position, height, angles)):
        raise ValueError("Expected first RTK, H, G.PRY in DJI subtitle")
    lon, lat = map(float, position.groups())
    pitch, roll, yaw = map(float, angles.groups())
    return TelemetrySample(0, lat, lon, float(height[1]), roll, pitch, yaw)


def geolocator(focal=FOCAL):
    # Virtual FRD axes are those of the gimbal. Apply its absolute angles once.
    camera = CameraModel(WIDTH, HEIGHT, focal, focal, WIDTH / 2, HEIGHT / 2)
    return FlatGroundGeolocator(camera, camera_to_body_frd=[[0, 0, 1], [1, 0, 0], [0, 1, 0]])


def project(uv, pose, focal=FOCAL):
    from rasterio.warp import transform

    model = geolocator(focal)
    points = [model.locate(u, v, pose) for u, v in uv]
    x, y = transform("EPSG:4326", "EPSG:32652",
                     [p.longitude for p in points], [p.latitude for p in points])
    result = np.column_stack([x, y])
    if not np.isfinite(result).all():
        raise ValueError("Invalid UTM projection")
    return result


def normalize(points):
    center = points.mean(axis=0)
    mean_norm = np.linalg.norm(points - center, axis=1).mean()
    if mean_norm <= 0:
        raise ValueError("Coincident control points")
    scale = np.sqrt(2) / mean_norm
    return (points - center) * scale, center, scale


def fit_predict(uv, xy, query):
    """Affine fit and normalized DLT. All normalization uses training pairs only."""
    image, origin, scale = normalize(uv)
    ground, offset, factor = normalize(xy)
    x = np.column_stack([image, np.ones(len(image))])
    q = np.r_[(query - origin) * scale, 1.0]
    coeff, _, rank, _ = np.linalg.lstsq(x, ground, rcond=None)
    if rank != 3:
        raise ValueError("Degenerate affine fit")
    zero = np.zeros_like(x)
    a = np.block([[x, zero, -ground[:, :1] * x],
                  [zero, x, -ground[:, 1:] * x]])
    if np.linalg.matrix_rank(a) < 8:
        raise ValueError("Degenerate projective fit")
    _, _, vt = np.linalg.svd(a)
    hq = vt[-1].reshape(3, 3) @ q
    if abs(hq[2]) < 1e-10:
        raise ValueError("Held-out projection at infinity")
    return offset + q @ coeff / factor, offset + hq[:2] / hq[2] / factor


def leave_one_out(uv, xy, direct):
    out = {key: np.empty_like(direct, dtype=float)
           for key in ("translation_loo", "affine_loo", "homography_loo")}
    for i in range(len(uv)):
        train = np.arange(len(uv)) != i
        out["translation_loo"][i] = direct[i] + (xy[train] - direct[train]).mean(axis=0)
        affine, homography = fit_predict(uv[train], xy[train], uv[i])
        out["affine_loo"][i] = affine
        out["homography_loo"][i] = homography
    return out


def metrics(delta):
    if not np.isfinite(delta).all():
        raise ValueError("Missing prediction")
    errors = np.linalg.norm(delta, axis=1)
    return dict(n=len(delta), mean_m=float(errors.mean()), median_m=float(np.median(errors)),
                rmse_m=float(np.sqrt(np.mean(errors**2))), max_m=float(errors.max()),
                mean_easting_error_m=float(delta[:, 0].mean()),
                mean_northing_error_m=float(delta[:, 1].mean()),
                count_le_2m=int(np.count_nonzero(errors <= 2)))


def sensitivity(uv, pose, base):
    for field, step in [("focal_pct", 5), ("altitude", 0.5), ("yaw", 1), ("pitch", 1)]:
        for change in (-step, step):
            if field == "focal_pct":
                changed = project(uv, pose, FOCAL * (1 + change / 100))
            else:
                changed = project(uv, replace(pose, **{field: getattr(pose, field) + change}))
            shifts = np.linalg.norm(changed - base, axis=1)
            yield dict(parameter=field, delta=change, mean_shift_m=float(shifts.mean()),
                       max_shift_m=float(shifts.max()), **dict(zip(IDS, shifts, strict=True)))


def details(uv, xy, predictions):
    for method, pred in predictions.items():
        for i, point in enumerate(IDS):
            training = [] if method == "direct" else [p for p in IDS if p != point]
            difference = pred[i] - xy[i]
            yield dict(method=method, test_id=point, training_ids=" ".join(training),
                       u_px=uv[i, 0], v_px=uv[i, 1], ref_e_m=xy[i, 0], ref_n_m=xy[i, 1],
                       pred_e_m=pred[i, 0], pred_n_m=pred[i, 1],
                       delta_e_m=difference[0], delta_n_m=difference[1],
                       error_m=np.linalg.norm(difference))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def draw_direct(path, xy, direct):
    """Two linked views of the direct estimate in metres, no plotting dependencies."""
    ink, grey, grid, teal, orange = "#153347", "#425f70", "#d5e1e6", "#006e69", "#bf4d16"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="640" '
           'viewBox="0 0 1100 640" font-family="Arial, sans-serif">',
           '<title>Kim frame 0. Horizontal errors from the nominal camera and telemetry.</title>',
           '<rect width="1100" height="640" fill="white"/>']

    def label(x, y, string, size=16, color=grey, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{string}</text>')

    def line(x, y, u, v, color=grid, stroke=1):
        svg.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" '
                   f'stroke="{color}" stroke-width="{stroke}"/>')

    label(44, 48, "Direct geolocation on nine surveyed points", 28, ink, weight=700)
    label(44, 81, "Kim • Frame 0   /   DJI Phantom 4 RTK   /   Nominal camera model and one telemetry sample")
    label(44, 131, "NORTHING (m)", 14, ink, weight=700)
    label(610, 131, "HORIZONTAL ERROR (m)", 14, ink, weight=700)
    for tick in range(0, 17, 4):
        x, y = 80 + 25*tick, 560 - 25*tick
        line(x, 160, x, 560)
        line(80, y, 480, y)
        label(x, 585, tick, anchor="middle")
        label(68, y+5, tick, anchor="end")
    label(480, 610, "EASTING (m)", 14, ink, "end", 700)
    label(44, 632, "UTM 52N offsets from E 318852 m, N 4147402 m", 14)
    for tick in range(4):
        x = 680 + 112*tick
        line(x, 160, x, 560, ink if tick == 2 else grid, 2 if tick == 2 else 1)
        label(x, 585, tick, anchor="middle")
    label(904, 610, "2 m threshold", 14, ink, "middle", 700)
    for i, (name, ref, est) in enumerate(zip(IDS, xy, direct, strict=True)):
        x, y = (ref - [318852, 4147402]) * [25, -25] + [80, 560]
        u, v = (est - [318852, 4147402]) * [25, -25] + [80, 560]
        line(x, y, u, v, ink, 2)
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{teal}"/>')
        svg.append(f'<rect x="{u-5}" y="{v-5}" width="10" height="10" fill="{orange}"/>')
        label(x-8, y-8, name[3:], 16, ink, "end", 700)
        distance = float(np.linalg.norm(est - ref))
        right, row = 680 + distance*112, 184 + 44*i
        label(665, row+5, name, 16, ink, "end")
        line(680, row, right, row, "#547897", 12)
        label(1065, row+5, f"{distance:.2f}", 16, ink, "end")
    svg.extend([f'<circle cx="222" cy="126" r="5" fill="{teal}"/>',
                f'<rect x="339" y="121" width="10" height="10" fill="{orange}"/>'])
    label(234, 131, "Surveyed", 15, teal)
    label(356, 131, "Estimated", 15, orange)
    path.write_text("\n".join(svg + ["</svg>", ""]), encoding="utf-8")


def run(folder=DATA, output=OUTPUT):
    import rasterio

    hashes = verify_inputs(folder)
    uv = read_points(folder / "gcps_px_frame0.csv", ("u", "v"))
    if not ((uv >= 0) & (uv < [WIDTH, HEIGHT])).all():
        raise ValueError("Pixel outside frame")
    pose = first_pose((folder / "telemetry_srt.txt").read_text("utf-8-sig"))
    direct = project(uv, pose)
    shifts = list(sensitivity(uv, pose, direct))
    # The direct estimate and all sensitivity runs are complete before reading labels.
    xy = read_points(folder / "gcps_utm52n.csv", ("X", "Y"))
    predictions = {"direct": direct, **leave_one_out(uv, xy, direct)}
    summary = {
        "doi": DOI, "frame": 0, "frames_evaluated": 1, "crs": "EPSG:32652",
        "input_sha256": hashes,
        "environment": dict(python=platform.python_version(), numpy=np.__version__,
                            rasterio=rasterio.__version__, proj=rasterio.__proj_version__),
        "pose_gimbal_absolute": pose.as_dict(), "nominal_camera": asdict(geolocator().camera),
        "metrics": {method: metrics(pred - xy) for method, pred in predictions.items()},
    }
    output.mkdir(exist_ok=True, parents=True)
    draw_direct(output / "direct.svg", xy, direct)
    write_csv(output / "points.csv", list(details(uv, xy, predictions)))
    write_csv(output / "sensitivity.csv", shifts)
    (output / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output)["metrics"], indent=2))
