"""Read-only point evaluation on a preselected frame per surveyed stop.

The survey and the manual visual matches are separate files. No nearest-object
selection or geometric alignment uses any measured vehicle coordinates.
"""
from __future__ import annotations

import csv
from hashlib import sha256
import io
import math
from pathlib import Path
import re

from .engine import prediction_line
from .local_area import INPUT, _inside, local_projector
from .sessions import DB
from .store import Store

SURVEY = "source_id,stop_id,frame_id,x_m,y_m"
MATCHES = "run_id,stop_id,tracking_id"


def _rows(data, header):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
    if reader.fieldnames != header.split(","):
        raise ValueError(f"Expected CSV header {header}")
    seen = set()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"CSV field count differs on line {reader.line_num}")
        item = {k:v.strip() for k,v in row.items()}
        sid = item["stop_id"]
        if not sid or sid in seen:
            raise ValueError("Each stop_id must be non-empty and unique within its file")
        seen.add(sid)
        yield item


def _index(cell):
    if not re.fullmatch(r"[0-9]{1,18}", cell):
        raise ValueError("Expected a nonnegative integer frame or tracking ID")
    return int(cell)


def _load(meta, surveyed, linked):
    plan, matches = {}, {}
    taken = set()
    for item in _rows(surveyed, SURVEY):
        if item["source_id"] != meta["source_id"]:
            raise ValueError("A stop belongs to another video. Verify source_id")
        fid = _index(item["frame_id"])
        if fid >= meta["stats"]["frames"]:
            raise ValueError("Stop frame outside this recording")
        xy = float(item["x_m"]), float(item["y_m"])
        if not all(abs(x) <= 1e8 for x in xy):
            raise ValueError("Use finite local coordinates in metres")
        plan[item["stop_id"]] = fid, xy
    if not plan:
        raise ValueError("No surveyed stops")
    for item in _rows(linked, MATCHES):
        sid = item["stop_id"]
        if item["run_id"] != meta["run_id"] or sid not in plan:
            raise ValueError("Wrong run_id or unknown stop_id in visual matches")
        if not item["tracking_id"]:
            continue
        tid = _index(item["tracking_id"])
        key = plan[sid][0], tid
        if key in taken:
            raise ValueError("A single observation cannot represent two stops")
        taken.add(key)
        matches[sid] = tid
    return plan, matches


def score_local_stops(directory, survey_csv, matches_csv):
    """Compare a fixed local run and a fixed survey. Missing stops stay in the denominator."""
    directory = Path(directory)
    survey, links = Path(survey_csv).read_bytes(), Path(matches_csv).read_bytes()
    with Store(directory/DB) as db:
        meta = db.meta()
        if meta["status"] != "finished" or meta["mode"] != "local":
            raise ValueError("Select a finished local run")
        plan, pairs = _load(meta, survey, links)
        projector = local_projector(directory, meta)
        wanted = {fid for fid, _ in plan.values()}
        records = {}
        checksum = sha256()
        for row in db.frames(include_evaluation=False):
            checksum.update(prediction_line(row))
            if row["frame_id"] in wanted:
                records[row["frame_id"]] = row
        if checksum.hexdigest() != meta["stats"]["prediction_sha256"]:
            raise ValueError("Changed local predictions")

    stops, errors = [], []
    for sid, (fid, xy) in plan.items():
        tid = pairs.get(sid)
        row = records[fid]
        sync = row["synchronization"]
        item = dict(stop_id=sid, frame_id=fid, timestamp_s=row["timestamp"],
                    tracking_id=tid, error_m=None, check_status=sync["status"])
        if not _inside(projector.anchors, xy):
            item.update(status="survey_outside_area")
        elif sync["status"] != "local":
            item.update(status=sync.get("code", "no_calibration"))
        elif tid is None:
            item.update(status="no_visual_match")
        else:
            point = next((t for t in row["targets"] if t["tracking_id"] == tid), None)
            if point is None:
                item.update(status="track_absent")
            elif point.get("local_x_m") is None or point.get("local_y_m") is None:
                item.update(status="no_projection", reason=point.get("geolocation_error"))
            else:
                error = math.dist(xy, (point["local_x_m"], point["local_y_m"]))
                errors.append(error)
                item.update(status="measured",error_m=error)
        stops.append(item)
    return dict(run_id=meta["run_id"], source_id=meta["source_id"], units="local metres",
                survey_sha256=sha256(survey).hexdigest(), matches_sha256=sha256(links).hexdigest(),
                calibration_sha256=meta["inputs"][INPUT], prediction_sha256=checksum.hexdigest(),
                target_pixel=projector.anchor, planned=len(plan), available=len(errors),
                unavailable=len(plan)-len(errors), coverage=len(errors)/len(plan),
                rmse_m_available=math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None,
                within_half_m=sum(e <= .5 for e in errors), within_two_m=sum(e <= 2 for e in errors),
                stops=stops)
