"""Independent, read-only post-run check against the 707 ground-centre coordinates.

The frozen detection-to-reference association is only valid for an identical set of
tracked boxes. New projections of those same boxes are allowed. No evaluator
table, stored residual or ground-truth input is used to produce a prediction.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from uav_events.demo import ARCHIVE, PROFILE, read, verify_input
from uav_events.engine import map_point
from uav_events.sessions import DB, digest, replay, vision_only
from uav_events.store import Store


def score(directory, *, baseline=False):
    profile = read(PROFILE)
    origin = profile["calibration"]["origin"]
    reference = origin["latitude"], origin["longitude"]
    archive = ARCHIVE / "ground/targets.jsonl"
    verify_input(archive, profile)
    distances = []
    expected = matches = 0
    with Store(Path(directory) / DB) as db, archive.open(encoding="utf8") as detector:
        meta = db.meta()
        if (meta["status"] != "finished" or meta["mode"] != "geographic"
                or meta["source_id"] != profile["video_sha256"]):
            raise ValueError("Requires finished geographic Flight 707 results")
        records = db.frames(include_evaluation=False)
        for index, (row, frame, line) in enumerate(zip(records, profile["frames"], detector, strict=True)):
            previous = json.loads(line)
            if (row["frame_id"] != index or frame["frame_id"] != index or previous["frame_id"] != index
                    or row["timestamp"] != previous["timestamp"] or vision_only(row)[1] != vision_only(previous)[1]):
                raise ValueError(f"Cannot reuse the frozen spatial association at frame {index}")
            objects = frame["targets"]
            expected += len(objects)
            truth = {x["track_id"]: x["ground_en_m"] for x in objects.values() if x["accepted"]}
            matches += len(truth)
            if set(truth) != {t["tracking_id"] for t in row["targets"]}:
                raise ValueError(f"Reference and track assignments differ at frame {index}")
            for target in row["targets"]:
                if target.get("latitude") is None or target.get("longitude") is None:
                    continue
                position = {k: target[k] for k in ("latitude", "longitude")}
                map_point(position, reference)
                east, north = truth[target["tracking_id"]]
                distances.append(math.hypot(position["map_east_m"] - east, position["map_north_m"] - north))
    if (expected, matches) != (600, 574):
        raise ValueError("Unexpected reference population")
    count = len(distances)
    rmse = math.sqrt(math.fsum(d*d for d in distances) / count) if count else None
    if baseline and (count != 574 or not math.isclose(rmse, 0.6772600614624856, abs_tol=1e-7)):
        raise ValueError(f"Baseline changed, count={count}, RMSE={rmse}")
    return dict(reference="707/06 simulated ground centres, fixed matching, unfiltered",
                reference_file_sha256=digest(PROFILE), prediction_sha256=meta["stats"]["prediction_sha256"],
                anchor=meta["parameters"]["geolocation_anchor"], opportunities=expected,
                matched=matches, located=count, missing=expected-count, rmse_m=rmse,
                within_1m=sum(x <= 1 for x in distances), within_2m=sum(x <= 2 for x in distances))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Fail on disagreement with the study")
    parser.add_argument("--compare-anchor", action="store_true",
                        help="Reproject exactly these tracks from the bottom of each box and compare")
    parser.add_argument("--out", type=Path, help="Write a new JSON file with the reported values")
    args = parser.parse_args()
    result = score(args.session, baseline=args.baseline)
    if args.compare_anchor:
        if result["anchor"] != "center":
            parser.error("Use a session projected from the centre of each tracked box")
        work = HERE / ".work"
        work.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=work) as tmp:
            new = Path(tmp) / "bottom"
            replay(args.session, new, changes={"geolocation_anchor": "bottom_center"})
            result = {"center": result, "bottom_center": score(new)}
    report = json.dumps(result, indent=2)
    if args.out:
        with args.out.open("x", encoding="utf8") as fh:
            fh.write(report + "\n")
    print(report)
