"""Single-run observation store. Predictions are immutable, annotations are separate.

Frame numbers are zero-based and contiguous. Each target is addressed by the
frame number and its original position in targets, even when tracking_id is null.
Map queries use the fixed flight origin, never offsets from the moving aircraft.
"""
from __future__ import annotations

import csv
import io
import json
import math
import sqlite3
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path
from xml.etree import ElementTree as ET


_SCHEMA = """
CREATE TABLE session(id INTEGER PRIMARY KEY CHECK(id=1), metadata TEXT NOT NULL);
CREATE TABLE frames(frame_id INTEGER PRIMARY KEY, timestamp REAL, envelope TEXT NOT NULL);
CREATE INDEX timed_frames ON frames(frame_id) WHERE timestamp IS NOT NULL;
CREATE TABLE observations(
    frame_id INTEGER NOT NULL REFERENCES frames, ordinal INTEGER NOT NULL,
    tracking_id INTEGER, category TEXT NOT NULL, confidence REAL NOT NULL, area REAL NOT NULL,
    timestamp REAL, east REAL, north REAL, lon REAL, lat REAL, target TEXT NOT NULL,
    PRIMARY KEY(frame_id, ordinal), UNIQUE(tracking_id, frame_id)
) WITHOUT ROWID;
CREATE INDEX by_time ON observations(timestamp);
CREATE INDEX by_class ON observations(category, confidence);
CREATE INDEX by_map ON observations(east, north);
CREATE INDEX by_gps ON observations(lon, lat);
CREATE TABLE evaluations(
    frame_id INTEGER, ordinal INTEGER, result TEXT NOT NULL,
    PRIMARY KEY(frame_id, ordinal), FOREIGN KEY(frame_id, ordinal) REFERENCES observations
) WITHOUT ROWID;
CREATE TABLE markers(
    id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER NOT NULL REFERENCES frames,
    marker TEXT NOT NULL
);
PRAGMA user_version=1;
"""


def _encode(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _number(value) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _check_pair(x, y, geographic=False):
    if x is None and y is None:
        return
    if not (_number(x) and _number(y)):
        raise ValueError("Both coordinates must be finite or both null")
    if geographic and not (-180 <= x <= 180 and -90 <= y <= 90):
        raise ValueError("Invalid longitude or latitude")


def _observation(index, target, frame_id, timestamp):
    fid, ts = target.get("frame_id", frame_id), target.get("timestamp", timestamp)
    if type(fid) is not int or fid != frame_id or isinstance(ts, bool) or ts != timestamp:
        raise ValueError("Target and frame disagree")
    if "evaluation" in target:
        raise ValueError("Attach reference results separately with set_evaluation")
    track = target.get("tracking_id")
    confidence = target["confidence"]
    if track is not None and type(track) is not int:
        raise ValueError("tracking_id must be an integer or null")
    if not isinstance(target["class"], str) or not target["class"]:
        raise ValueError("Missing observation class")
    if not _number(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    box = target["bbox"]
    width, height = box["x2"] - box["x1"], box["y2"] - box["y1"]
    if width < 0 or height < 0 or not math.isfinite(width * height):
        raise ValueError("Invalid bounding box")
    east, north = target.get("map_east_m"), target.get("map_north_m")
    x, y = target.get("local_x_m"), target.get("local_y_m")
    _check_pair(x, y)
    if x is not None:
        if east is not None or north is not None:
            raise ValueError("Use one map coordinate system per observation")
        east, north = x, y  # Only the spatial index is shared. Never label local axes as ENU.
    lon, lat = target.get("longitude"), target.get("latitude")
    _check_pair(target.get("east_m"), target.get("north_m"))
    _check_pair(east, north)
    _check_pair(lon, lat, geographic=True)
    return (frame_id, index, track, target["class"], confidence, width * height,
            timestamp, east, north, lon, lat, _encode(dict(target, frame_id=frame_id, timestamp=timestamp)))


def _select_targets(include_evaluation: bool) -> str:
    # The reprocessing path never opens the reference table.
    if include_evaluation:
        return "target, result FROM observations LEFT JOIN evaluations USING(frame_id,ordinal)"
    return "target, NULL FROM observations"


class Store:
    """Open an existing run. All connection access is serialized across HTTP threads."""

    @classmethod
    def create(cls, path: Path, meta: dict) -> Store:
        if not meta.get("run_id") or not meta.get("source_id"):
            raise ValueError("run_id and source_id are required")
        payload = _encode(dict(meta, status="processing"))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Reserve the filename atomically, even if another process starts the same run.
        with path.open("xb"):
            pass
        db = sqlite3.connect(path)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                db.executescript(_SCHEMA)
                db.execute("INSERT INTO session VALUES (1, ?)", (payload,))
        finally:
            db.close()
        return cls(path)

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=rw", uri=True,
                                   check_same_thread=False)
        try:
            self._db.execute("PRAGMA foreign_keys=ON")
            if self._db.execute("PRAGMA user_version").fetchone()[0] != 1:
                raise ValueError("Not a supported observation store")
            meta = self.meta()
            self._identity = {k: meta[k] for k in ("run_id", "source_id")}
        except Exception:
            self._db.close()
            raise

    def close(self):
        with self._lock:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def meta(self) -> dict:
        with self._lock:
            return json.loads(self._db.execute("SELECT metadata FROM session").fetchone()[0])

    def synchronized_count(self) -> int:
        with self._lock:
            return sum(json.loads(row[0]).get("synchronization", {}).get("status") == "interpolated"
                       for row in self._db.execute("SELECT envelope FROM frames"))

    def finish(self, status: str, **extra):
        if status not in {"finished", "incomplete", "stopped", "error"}:
            raise ValueError("Unknown terminal status")
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            meta = self.meta()
            if meta["status"] != "processing" or self._identity.keys() & extra.keys():
                raise ValueError("Cannot change a terminal run or its identity")
            meta.update(extra, status=status)
            self._db.execute("UPDATE session SET metadata=?", (_encode(meta),))

    def append(self, frame: dict):
        """Commit the frame and all its targets together or roll back the entire frame."""
        frame_id, timestamp = frame["frame_id"], frame["timestamp"]
        if type(frame_id) is not int or frame_id < 0:
            raise ValueError("Invalid frame_id")
        if timestamp is not None and (not _number(timestamp) or timestamp < 0):
            raise ValueError("Invalid frame time")
        if any(frame.get(k, v) != v for k, v in self._identity.items()):
            raise ValueError("Frame belongs to a different run")
        if not isinstance(frame["targets"], list):
            raise ValueError("Expected a list of targets")
        envelope = _encode({**frame, **self._identity, "targets": []})
        rows = [_observation(i, t, frame_id, timestamp) for i, t in enumerate(frame["targets"])]
        with self._lock, self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if self.meta()["status"] != "processing":
                raise ValueError("Cannot append to a terminal run")
            (expected,) = self._db.execute("SELECT coalesce(max(frame_id)+1,0) FROM frames").fetchone()
            if frame_id != expected:
                raise ValueError(f"Expected frame {expected}, got {frame_id}")
            if timestamp is not None:
                previous = self._db.execute("""SELECT timestamp FROM frames WHERE timestamp IS NOT NULL
                                               ORDER BY frame_id DESC LIMIT 1""").fetchone()
                if previous and timestamp <= previous[0]:
                    raise ValueError("Non-increasing frame time")
            self._db.execute("INSERT INTO frames VALUES (?,?,?)", (frame_id, timestamp, envelope))
            self._db.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    def set_evaluation(self, frame_id: int, index: int, evaluation: dict):
        """Attach a simulation-only score by ordinal without updating any prediction."""
        self.set_evaluations([(frame_id, index, evaluation)])

    def set_evaluations(self, checks: Iterable[tuple[int, int, dict]]):
        """Publish an entire scoring pass atomically, including any revisions."""
        rows = ((fid, index, _encode(result)) for fid, index, result in checks)
        with self._lock, self._db:
            if self.meta()["status"] != "finished":
                raise ValueError("Only finished runs may be evaluated")
            self._db.executemany("""INSERT INTO evaluations VALUES (?,?,?)
                                    ON CONFLICT(frame_id,ordinal) DO UPDATE SET result=excluded.result""",
                                 rows)

    def frame(self, frame_id: int, *, include_evaluation: bool = True) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT envelope FROM frames WHERE frame_id=?", (frame_id,)).fetchone()
            if not row:
                return None
            frame = json.loads(row[0])
            sql = "SELECT " + _select_targets(include_evaluation) + " WHERE frame_id=? ORDER BY ordinal"
            for target, evaluation in self._db.execute(sql, (frame_id,)):
                item = json.loads(target)
                if evaluation is not None:
                    item["evaluation"] = json.loads(evaluation)
                frame["targets"].append(item)
            return frame

    def frames(self, *, include_evaluation: bool = True) -> Iterator[dict]:
        """Read a finite prefix even if processing continues during playback."""
        with self._lock:
            (count,) = self._db.execute("SELECT count(*) FROM frames").fetchone()
        for frame_id in range(count):
            yield self.frame(frame_id, include_evaluation=include_evaluation)

    def find(self, *, track_id=None, category=None, start=None, end=None,
             min_confidence=0.0, bounds=None, geo_bounds=None, include_evaluation=True) -> list[dict]:
        """Inclusive time (seconds) and west/south/east/north rectangle filters."""
        if any(v is not None and not _number(v) for v in (start, end)):
            raise ValueError("Invalid time filter")
        if start is not None and end is not None and start > end:
            raise ValueError("Reversed time interval")
        if not _number(min_confidence) or not 0 <= min_confidence <= 1:
            raise ValueError("Invalid confidence threshold")
        conditions, args = ["confidence>=?"], [min_confidence]
        for clause, value in (("tracking_id=?", track_id), ("category=?", category),
                              ("timestamp>=?", start), ("timestamp<=?", end)):
            if value is not None:
                conditions.append(clause)
                args.append(value)
        for rect, x, y in ((bounds, "east", "north"), (geo_bounds, "lon", "lat")):
            if rect is None:
                continue
            west, south, east, north = rect
            _check_pair(west, south, geographic=x == "lon")
            _check_pair(east, north, geographic=x == "lon")
            if None in rect or south > north or (x == "east" and west > east):
                raise ValueError("Invalid rectangle")
            # A geographic interval with west > east straddles the antimeridian.
            conditions.append(f"{x} BETWEEN ? AND ?" if west <= east else f"({x}>=? OR {x}<=?)")
            conditions.append(f"{y} BETWEEN ? AND ?")
            args.extend((west, east, south, north))
        sql = "SELECT frame_id, timestamp, ordinal, " + _select_targets(include_evaluation)
        sql += " WHERE " + " AND ".join(conditions) + " ORDER BY frame_id,ordinal"
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        result = []
        for fid, ts, index, target, evaluation in rows:
            item = dict(json.loads(target), **self._identity, frame_id=fid, timestamp=ts,
                        observation_index=index)
            if evaluation is not None:
                item["evaluation"] = json.loads(evaluation)
            result.append(item)
        return result

    def tracks(self) -> list[dict]:
        """Inclusive interior gaps, and best frame by confidence × sqrt(pixel area)."""
        with self._lock:
            rows = self._db.execute("""SELECT tracking_id, frame_id, category, confidence, area
                                       FROM observations WHERE tracking_id IS NOT NULL
                                       ORDER BY tracking_id, frame_id""").fetchall()
        return track_summary(rows)

    def markers(self) -> list[dict]:
        with self._lock:
            return [dict(json.loads(payload), id=mid) for mid, payload in
                    self._db.execute("SELECT id, marker FROM markers ORDER BY id")]

    def add_marker(self, marker: dict) -> dict:
        fid = marker["frame_id"]
        if type(fid) is not int or "id" in marker:
            raise ValueError("Supply an integer frame_id and no marker id")
        _check_pair(marker.get("u"), marker.get("v"))
        _check_pair(marker.get("longitude"), marker.get("latitude"), geographic=True)
        payload = _encode({**marker, **self._identity})
        with self._lock, self._db:
            if self._db.execute("SELECT 1 FROM frames WHERE frame_id=?", (fid,)).fetchone() is None:
                raise ValueError("Unknown marker frame")
            mid = self._db.execute("INSERT INTO markers(frame_id, marker) VALUES (?,?)",
                                   (fid, payload)).lastrowid
            return dict(json.loads(payload), id=mid)

    def delete_marker(self, id: int) -> bool:
        with self._lock, self._db:
            return self._db.execute("DELETE FROM markers WHERE id=?", (id,)).rowcount == 1

    def export(self, fmt: str) -> str:
        if self.meta()["status"] != "finished":
            raise ValueError("Export requires a finished recording")
        if fmt == "jsonl":
            return "".join(_encode(row) + "\n" for row in self.frames())
        if fmt == "markers":
            return _encode(self.markers())
        if fmt == "csv":
            return _csv(self.find(), local=self.meta().get("mode") == "local")
        if fmt in {"geojson", "kml"}:
            points = [obs for obs in self.find() if obs.get("longitude") is not None]
            if fmt == "geojson":
                return _encode({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": t, "geometry": {
                        "type": "Point", "coordinates": [t["longitude"], t["latitude"]]}}
                    for t in points]})
            return _kml(points)
        raise ValueError("Unknown export format")


def track_summary(rows):
    """Build timelines from (track, frame, class, confidence, area) rows in frame order per ID."""
    tracks, best = {}, {}
    for tid, fid, category, confidence, area in rows:
        if tid not in tracks:
            tracks[tid] = {"tracking_id": tid, "first": fid, "last": fid, "count": 0, "gaps": []}
        track = tracks[tid]
        if track["last"] + 1 < fid:
            track["gaps"].append([track["last"] + 1, fid - 1])
        track["last"] = fid
        track["count"] += 1
        score = confidence * math.sqrt(area)
        if score > best.get(tid, -1):
            track["best_frame"], track["class"], best[tid] = fid, category, score
    return list(tracks.values())


def _csv(rows, *, local=False):
    out = io.StringIO(newline="")
    fields = ["run_id", "source_id", "frame_id", "timestamp", "observation_index",
              "tracking_id", "class_id", "class",
              "confidence", "x1", "y1", "x2", "y2", "latitude", "longitude", "north_m", "east_m",
              "map_east_m", "map_north_m", "geolocation_error", "rms_horizontal_m", "error_m"]
    if local:
        fields.extend(["local_x_m", "local_y_m"])
    writer = csv.writer(out)
    writer.writerow(fields)
    for t in rows:
        row = {**t, **t["bbox"], "rms_horizontal_m": (t.get("uncertainty") or {}).get("rms_horizontal_m"),
               "error_m": (t.get("evaluation") or {}).get("error_m")}
        values = [row.get(k) for k in fields]
        # Guard spreadsheet users from interpreting text labels as formulas.
        writer.writerow("'" + v if isinstance(v, str) and (
            v.startswith(("\t", "\r", "\n")) or v.lstrip().startswith(("=", "+", "-", "@"))
        ) else v for v in values)
    return out.getvalue()


def _kml(points):
    root = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    doc = ET.SubElement(root, "Document")
    for t in points:
        mark = ET.SubElement(doc, "Placemark")
        track = t.get("tracking_id")
        label = t["class"] + (f" #{track}" if track is not None else "")
        ET.SubElement(mark, "name").text = f"{label}, frame {t['frame_id']}"
        attrs = ET.SubElement(mark, "ExtendedData")
        for key in ("run_id", "source_id", "frame_id", "timestamp", "observation_index",
                    "tracking_id", "confidence"):
            if t.get(key) is not None:
                ET.SubElement(ET.SubElement(attrs, "Data", name=key), "value").text = str(t[key])
        point = ET.SubElement(mark, "Point")
        ET.SubElement(point, "coordinates").text = f"{t['longitude']},{t['latitude']}"
    return ET.tostring(root, encoding="unicode", xml_declaration=True)
