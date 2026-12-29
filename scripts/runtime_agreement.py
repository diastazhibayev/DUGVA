"""Verify all benchmark hashes and quantify changes in detector and tracking output."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def records(path, expected):
    digest = hashlib.sha256()
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            del row["processing_fps"]
            digest.update(json.dumps(row, sort_keys=True, allow_nan=False).encode() + b"\n")
            rows.append(row)
    if digest.hexdigest() != expected:
        raise ValueError(f"Prediction hash mismatch {path}")
    return rows


def compare(left, right):
    position = confidence = box = 0.
    changes = 0
    for a,b in zip(left,right,strict=True):
        for key in ("frame_id","timestamp","synchronization","uav"):
            if a[key] != b[key]:
                raise ValueError(f"Input or timing changed at {key}")
        for key in ("targets","detector_boxes"):
            for x,y in zip(a[key],b[key],strict=True):
                for field in ("tracking_id","category","class_id","class"):
                    if x.get(field) != y.get(field):
                        raise ValueError(f"Discrete prediction changed at {field}")
                confidence = max(confidence, abs(x["confidence"] - y["confidence"]))
                bx,by = x["bbox"],y["bbox"]
                if isinstance(bx,dict):
                    bx,by = [bx[k] for k in sorted(bx)],[by[k] for k in sorted(by)]
                box=max(box,*(abs(u-v) for u,v in zip(bx,by,strict=True)))
                if key == "targets":
                    for field in ("north_m","east_m"):
                        if (x.get(field) is None) != (y.get(field) is None):
                            raise ValueError("Position availability changed")
                    if x.get("north_m") is not None:
                        dist=math.hypot(x["east_m"]-y["east_m"], x["north_m"]-y["north_m"])
                        changes += dist > 0
                        position=max(position,dist)
    return dict(discrete_outputs_equal=True, changed_positions=changes, max_position_change_m=position,
                max_confidence_change=confidence, max_box_change_px=box)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    study=json.loads((args.input/"report.json").read_text())
    if study["smoke_only"]:
        parser.error("Full benchmark required")
    ref=None
    for run in study["runs"]:
        folder=args.input/f"r{run['repeat']}_t{run['threads']}"
        values=records(folder/"targets.jsonl",run["observations_sha256"])
        if len(values)!=run["frames_processed"]:
            raise ValueError("Incorrect number of predictions")
        if ref is None:
            ref=values
        run["agreement"]=compare(ref,values)
    for threads,group in study["groups"].items():
        runs=[row for row in study["runs"] if row["threads"]==int(threads)]
        group["median_warm_p50_p95_ms"]=[median(r["warm_compute_ms_p50_p95"][i] for r in runs) for i in (0,1)]
        group["max_position_change_m"]=max(r["agreement"]["max_position_change_m"] for r in runs)
        print(threads,group)
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(study,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
