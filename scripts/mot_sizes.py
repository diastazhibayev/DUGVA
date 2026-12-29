"""Re-score the post-hoc three-size VisDrone MOT comparison from saved tracks."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from scripts.prepare_holdout import HELD_OUT, ROOT, digest

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "results"
SIZES = (640, 960, 1280)
RATIOS = ("IDF1", "HOTA", "DetA", "AssA")
COUNTS = ("frames", "gt_boxes", "gt_ids", "CLR_TP", "CLR_FP", "CLR_FN", "IDSW", "Frag")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def index_runs(roots, protocol):
    """Allow split runs at a given size but never duplicate a size/sequence pair."""
    index = {}
    for root in roots:
        report = read(root / "report.json")
        size = report["imgsz"]
        if (size not in SIZES or report["available_sequences"] != len(HELD_OUT)
                or any(report[k] != v for k, v in protocol.items())):
            raise ValueError(f"Incompatible tracking protocol in {root}")
        for name, rows in report["sequences"].items():
            if name not in HELD_OUT or (size, name) in index:
                raise ValueError(f"Duplicate or unexpected sequence {name} at {size}")
            if set(rows) != set(protocol["variants"]):
                raise ValueError(f"Missing or extra variants for {name} at {size}")
            index[size, name] = root / name, rows
    if len(index) != len(SIZES) * len(HELD_OUT):
        raise ValueError("Incomplete size/sequence grid")
    return index


def aggregate(sequences, included, variants):
    result = {}
    for size, series in sequences.items():
        result[size] = {}
        for variant in variants:
            rows = [series[name][variant] for name in included]
            result[size][variant] = {
                **{key: mean(row[key] for row in rows) for key in RATIOS},
                **{key: sum(row[key] for row in rows) for key in COUNTS},
            }
    return dict(included=included, sizes=result)


def score(archive, roots):
    from scripts.evaluate_tracking import annotations, metrics

    manifest = read(RESULTS / "holdout_manifest.json")
    protocol = read(RESULTS / "scale_0268.json")["protocol"]
    if not digest(archive) == protocol["archive_sha256"] == manifest["subset_sha256"]:
        raise ValueError("Unexpected MOT subset")
    index = index_runs(roots, protocol)
    variants = protocol["variants"]
    sequences = {str(size): {} for size in SIZES}
    with ZipFile(archive) as z:
        for name, count in HELD_OUT.items():
            reference = manifest["sequences"][name]
            raw = z.read(f"{ROOT}/annotations/{name}.txt")
            if hashlib.sha256(raw).hexdigest() != reference["annotation_sha256"]:
                raise ValueError(f"Annotation mismatch for {name}")
            truth, regions = annotations(raw.decode("utf-8-sig"), count)
            for size in SIZES:
                folder, reported = index[size, name]
                records = sequences[str(size)][name] = {}
                for variant in variants:
                    data = (folder / f"{variant}.json").read_bytes()
                    frames = json.loads(data)
                    if len(frames) != count:
                        raise ValueError(f"Incomplete track log for {folder}/{variant}")
                    scores = metrics(truth, regions, frames)
                    if scores["gt_boxes"] != reference["vehicle_boxes"]:
                        raise ValueError(f"Unexpected ground truth count for {name}")
                    for key in RATIOS + COUNTS:
                        if not isclose(scores[key], reported[variant][key], rel_tol=0, abs_tol=1e-9):
                            raise ValueError(f"Failed to reproduce {key} for {folder}/{variant}")
                    row = {key: scores[key] for key in RATIOS + COUNTS}
                    records[variant] = dict(row, tracks_sha256=hashlib.sha256(data).hexdigest())
                print(f"Verified {size} {name}", flush=True)

    overlap = read(RESULTS / "holdout_overlap.json")["sequences"]
    clean = [name for name in HELD_OUT if not overlap[name]["matching_det_prefix"]
             and not overlap[name]["identical_det_files"]]
    if set(HELD_OUT) - set(clean) != {"uav0000117_02622_v"}:
        raise ValueError("Unexpected DET overlap audit")
    groups = dict(all=aggregate(sequences, list(HELD_OUT), variants),
                  without_0117=aggregate(sequences, clean, variants))
    return dict(exploratory=True, protocol=protocol, sequences=sequences, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = score(args.archive, args.runs)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
