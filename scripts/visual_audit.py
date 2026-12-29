"""Recompute visual comparisons from published metrics and cached detections."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import fmean, quantiles


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
MODELS = ("640", "960", "1280", "slices_960", "11s", "11m", "26n", "26n_free")
SEED = 18103
DRAWS = 10_000


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def missed_ids(scale, windows):
    missing = {}
    for size in ("960", "1280"):
        run = scale["runs"][size]
        if len(run["per_id"]) != run["metrics"]["gt_ids"]:
            raise ValueError("Incomplete ID coverage")
        missing[size] = {int(k) for k, row in run["per_id"].items() if not row["matched"]}
    original = missing["960"]
    if (sorted(original) != windows["prior_never_matched"]
            or windows["protocol"]["sequence"] != scale["sequence"]
            or windows["floor"] != scale["protocol"]["variants"]["strict"]["floor"]):
        raise ValueError("4K windows must use the full-sequence strict 960 reference")
    visible = {int(k) for k, n in windows["visible_per_id"].items() if n} & original
    hits = windows["results"]["full2880"]["tracker"]["hits_per_id"]
    return dict(common=sorted(original & missing["1280"]),
                only_960=sorted(original - missing["1280"]),
                only_1280=sorted(missing["1280"] - original),
                visible_from_960=sorted(visible),
                hits_2880_from_960={str(k): hits[str(k)] for k in sorted(visible) if hits[str(k)]})


def size_deltas(sizes):
    rows = sizes["sequences"]
    result = {}
    for excluded in [None, *sorted(rows["960"])]:
        included = [name for name in rows["960"] if name != excluded]
        result[excluded or "none"] = {
            mode: [100 * fmean(rows[b][name][mode]["IDF1"] - rows[a][name][mode]["IDF1"]
                               for name in included)
                   for a, b in (("640", "960"), ("960", "1280"))]
            for mode in ("strict", "weak")
        }
    return result


def trackers(report, sizes):
    sequences = report["sequences"]
    reference = sizes["sequences"]["960"]
    if (set(sequences) != set(reference) or report["imgsz"] != 960
            or report["profiles"]["gmc"] != sizes["protocol"]["profile"]):
        raise ValueError("Incompatible tracker study")
    for name, row in sequences.items():
        for key in ("IDF1", "HOTA", "IDSW", "Frag", "CLR_FP", "CLR_FN"):
            if row["results"]["gmc"][key] != reference[name]["weak"][key]:
                raise ValueError(f"Expected weak GMC at 960 for {name}, {key}")
    result = {}
    for method in report["profiles"]:
        rows = [s["results"][method] for s in sequences.values()]
        result[method] = {
            **{key: fmean(r[key] for r in rows) for key in ("IDF1", "HOTA")},
            **{key: sum(r[key] for r in rows) for key in ("IDSW", "Frag", "CLR_FP", "CLR_FN")},
            "update_ms": sum(r["update"]["mean_ms"] * r["frames"] for r in rows)
                         / sum(r["frames"] for r in rows),
        }
    return result


def fold(prefix):
    return int.from_bytes(hashlib.sha256(prefix.encode("ascii")).digest(), "big") % 5


def replay_counts(det, dataset, runs):
    """Reuse the original IoU matching and frozen thresholds, without inference."""
    from scripts.det_budget import counts, read_truth, replay

    truth, digest = read_truth(dataset)
    if digest != det["data_sha256"]:
        raise ValueError("DET data mismatch")
    roots = {size: runs / "detection_study" / size for size in ("640", "960", "1280")}
    roots["slices_960"] = runs / "detection_slices_960"
    roots.update({model: runs / "det_models" / model / "960" for model in ("11s", "11m", "26n")})
    roots["26n_free"] = runs / "det_models" / "26n" / "960_free"
    matrix = {}
    for model in MODELS:
        root = roots[model]
        study = det["runs"][model]
        scenes, digest = replay(truth, root, json.loads((root / "report.json").read_text(encoding="utf-8")))
        if digest != study["predictions_sha256"]:
            raise ValueError(f"DET prediction mismatch for {model}")
        for prefix, scene in scenes.items():
            row = matrix.setdefault(prefix, [scene.images, scene.gt])
            limits = study["sensitivity_5fold"]["folds"][str(fold(prefix))]
            for protocol in (limits, limits["guarded"]):
                row.extend(counts(scene, protocol["threshold"])[3::2])
    return dict(columns=["images", "gt"] + [f"{model}_{policy}_{metric}"
                for model in MODELS for policy in ("standard", "guarded") for metric in ("tp", "fp")],
                by_prefix=matrix)


def paired(det, counts):
    """Stratified prefix resampling conditional on all fitted thresholds."""
    data = counts["by_prefix"]
    if set(data) != set(det["calibration_prefixes"] + det["control_prefixes"]):
        raise ValueError("Missing DET prefixes")
    groups = [[data[key] for key in sorted(data) if fold(key) == i] for i in range(5)]
    for i, group in enumerate(groups):
        totals = list(map(sum, zip(*group, strict=True)))
        for j, model in enumerate(MODELS):
            source = det["runs"][model]["sensitivity_5fold"]["folds"][str(i)]
            for offset, policy in enumerate((source, source["guarded"])):
                first = 2 + 4*j + 2*offset
                if totals[:2] + totals[first:first+2] != [
                    policy["control"][k] for k in ("images", "gt", "tp", "fp")
                ]:
                    raise ValueError(f"DET fold {i} mismatch for {model}")

    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        sample = [row for group in groups for row in rng.choices(group, k=len(group))]
        draws.append(list(map(sum, zip(*sample))))
    observed = list(map(sum, zip(*data.values())))

    def difference(a, b):
        result = {}
        for name, offset, denominator, unit in (("recall_pp", 0, 1, 100), ("fppi", 1, 0, 1)):
            def delta(row):
                return unit * (row[a+offset] - row[b+offset]) / row[denominator]
            q = quantiles(map(delta, draws), n=40, method="inclusive")
            result[name] = dict(delta=delta(observed), percentile_95=[q[0], q[-1]])
        return result

    baseline = counts["columns"].index("960_standard_tp")
    return dict(seed=SEED, draws=DRAWS, conditional_on_fixed_thresholds=True,
                prefixes_per_fold=list(map(len, groups)),
                standard_vs_960={model: difference(2+4*j, baseline)
                                 for j, model in enumerate(MODELS) if model != "960"},
                guarded_vs_standard={model: difference(4+4*j, 2+4*j)
                                     for j, model in enumerate(MODELS)})


def audit(counts):
    sizes = read("mot_sizes")
    return dict(strict_0268=missed_ids(read("scale_0268"), read("mot4k")),
                idf1_delta_pp_640_960_then_960_1280_by_excluded=size_deltas(sizes),
                weak_trackers_960=trackers(read("tracking_holdout_960"), sizes),
                det_5fold=paired(read("det_budget"), counts), det_counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "VisDrone2019-DET-val")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    report = audit(replay_counts(read("det_budget"), args.dataset, args.runs))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
