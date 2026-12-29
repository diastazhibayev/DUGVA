"""Read public geolocation experiment results for the browser without running inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs/results/public_geolocation"
EXPORTS = {"berlin": "errors.csv", "kim": "points.csv", "powder": "pavement.csv"}
REFERENCE = ROOT / "datasets/public_geolocation/tu_berlin/marker_localization_3D/reference.csv"
# Frame 600 is the template in scripts/public_powder.py. The CSV starts at 601.
# Keep these six seed pixels here to avoid importing the video processing stack.
MARKS = ((1739, 1164), (1682, 1211), (1874, 1294), (1817, 1352), (2044, 1457), (1983, 1525))


def available():
    """The study viewer opens all three recorded studies as a single collection."""
    return (all((RESULTS / name / filename).is_file()
                for name, export in EXPORTS.items() for filename in (export, "summary.json"))
            and all((RESULTS / "berlin" / filename).is_file()
                    for filename in ("predictions.csv", "seeds.csv")))


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def _index(path, *columns):
    result = {}
    for row in _rows(path):
        key = tuple(row[column] for column in columns)
        if key in result:
            raise ValueError(f"Duplicate observation {key} in {path.name}")
        result[key] = row
    return result


def _berlin(folder):
    frames = {}
    predictions = _index(folder / "predictions.csv", "frame", "marker_id")
    errors = _index(folder / "errors.csv", "frame", "marker_id")
    references = _index(REFERENCE, "marker_id") if REFERENCE.is_file() else {}
    for row in _rows(folder / "seeds.csv"):
        frame_id, marker, status = int(row["frame"]), row["marker_id"], row["status"]
        frame = frames.setdefault(frame_id, dict(id=frame_id, status=status, points=[]))
        if status != frame["status"] or status not in ("visible", "partial", "absent"):
            raise ValueError(f"Inconsistent status at Berlin frame {frame_id}")
        if status != "visible":
            continue
        key = (row["frame"], marker)
        if key not in predictions or key not in errors:
            raise ValueError(f"Incomplete Berlin measurement {key}")
        pred, err = predictions.pop(key), errors.pop(key)
        ref = references.get((marker,))
        frame["points"].append(dict(
            id=marker, u=float(pred["u_px"]), v=float(pred["v_px"]),
            values=dict(direct=float(err["distance_m"]), gps=float(err["drone_only_m"])),
            east=float(err["east_error_m"]), north=float(err["north_error_m"]),
            lat=float(pred["estimated_lat"]), lon=float(pred["estimated_lon"]),
            drone_lat=float(pred["drone_lat"]), drone_lon=float(pred["drone_lon"]),
            ref_lat=float(ref["latitude_deg"]) if ref else None,
            ref_lon=float(ref["longitude_deg"]) if ref else None,
        ))
    if predictions or errors or sorted(frames) != list(range(0, 8201, 100)):
        raise ValueError("Berlin observations do not match the sampling plan")
    return dict(width=4096, height=2160, fps=60000 / 1001,
                frames=[frames[i] for i in sorted(frames)])


def _kim(folder):
    rows = _index(folder / "points.csv", "test_id", "method")
    methods = ("direct", "translation_loo", "affine_loo", "homography_loo")
    markers = [f"GCP{i}" for i in range(1, 10)]
    if rows.keys() != {(marker, method) for marker in markers for method in methods}:
        raise ValueError("Kim requires one result per point and method")
    points = []
    for marker in markers:
        direct = rows[marker, "direct"]
        points.append(dict(
            id=marker, u=float(direct["u_px"]), v=float(direct["v_px"]),
            values={method: float(rows[marker, method]["error_m"]) for method in methods},
            positions={method: [float(rows[marker, method]["pred_e_m"]),
                                float(rows[marker, method]["pred_n_m"])] for method in methods},
            ref_e=float(direct["ref_e_m"]), ref_n=float(direct["ref_n_m"]),
        ))
    # The published pixel observations cover a single still. One display step only.
    return dict(width=3840, height=2160, fps=1, frames=[dict(id=0, status="visible", points=points)])


def _powder(folder):
    templates = [dict(id=str(i), u=u, v=v, values=dict(log=None, registered=None))
                 for i, (u, v) in enumerate(MARKS, 1)]
    frames = [dict(id=600, status="reference", points=templates)]
    measurements = _index(folder / "pavement.csv", "k", "mark")
    for k in range(601, 840):
        points = []
        for template in templates:
            row = measurements.pop((str(k), template["id"]), None)
            if row is None or row["accepted"] != "True":
                continue
            points.append(dict(
                id=row["mark"], u=float(row["u"]), v=float(row["v"]),
                values=dict(log=float(row["log_drift_m"]),
                            registered=float(row["registered_drift_m"])),
            ))
        frames.append(dict(id=k, status="visible" if points else "absent", points=points))
    if measurements:
        raise ValueError("Unexpected POWDER frame or road marking")
    return dict(width=3840, height=2160, fps=30000 / 1001, frames=frames)


def dataset(name: str) -> dict:
    """Return a fresh, JSON-compatible data set using the original video frame IDs."""
    loaders = {"berlin": _berlin, "kim": _kim, "powder": _powder}
    if not isinstance(name, str) or name not in loaders:
        raise ValueError("Unknown public data set")
    folder = RESULTS / name
    result = loaders[name](folder)
    result["summary"] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return result
