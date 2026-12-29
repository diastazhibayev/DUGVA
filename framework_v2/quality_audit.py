"""Compare validated detector and tracker runs, guarding against changes beyond NMS."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

DEFAULT_RUN = Path(__file__).resolve().parents[1] / "runs/agi_coop"
CLIPS = ("cam3_1", "cam3_2", "cam4_2", "cam3_3", "cam3_4", "cam4_3", "cam4_4")


def read(path):
    return json.loads(path.read_bytes())


def audit(folder, size, shared):
    report = read(folder / "validation.json")
    if report["mode"] != "full" or not report["exports_checked"] or report["agnostic_nms"] != shared:
        raise ValueError(f"Full validation required for {folder}")
    entries = report["runs"][str(size)]
    if set(entries) != set(CLIPS):
        raise ValueError("Expected seven recordings")
    signatures, clips = {}, {}
    config = entries[CLIPS[0]]["config"]
    for name, info in entries.items():
        vision = (folder/f"vision_{size}/{name}.json").read_bytes()
        projected = (folder/f"projected_{size}/{name}.json").read_bytes()
        seals = {"vision": sha256(vision).hexdigest(), "projection": sha256(projected).hexdigest()}
        if info["seal"] != seals:
            raise ValueError(f"Data changed since validation for {name}")
        v, p = json.loads(vision), json.loads(projected)
        if (v["config"] != config or info["config"] != config or config["imgsz"] != size or
                config.get("agnostic_nms", False) != shared or p["vision_sha256"] != seals["vision"]):
            raise ValueError(f"Unexpected configuration for {name}")
        signatures[name] = (p["camera_sha256"], [(r["source_id"],r["sha256"]) for r in v["frames"]])
        s, t, d = info["summary"], info["tracking"], info["diagnostics"]
        if len(v["frames"]) != s["n_frames"] or s["n_ref"] != t["gt_boxes"]:
            raise ValueError(f"Frame or reference count mismatch for {name}")
        clips[name] = dict(frames=s["n_frames"], eligible=s["n_ref"], detector_tp=s["tp_det"],
                           detector_fp=s["n_det"]-s["tp_det"], detector_fn=s["n_ref"]-s["tp_det"],
                           matches=s["n_pairs"], unmatched=s["n_pred"]-s["n_pairs"],
                           duplicate=d["extra_duplicate"], duplicate_other_class=d["extra_duplicate_different_class"],
                           id_switches=t["IDSW"], fragments=t["Frag"], hota=t["HOTA"], idf1=t["IDF1"],
                           strict_road_2m=s["n_strict"], strict_ambiguous=d["strict_ambiguous"],
                           strict_other_detection=d["strict_other_detection"],
                           strict_source_below_iou_or_outside=d["strict_source_below_iou_or_outside"])
    subsets = {"all": CLIPS, "development": CLIPS[:3], "later": CLIPS[3:]}
    for section, ids in list(subsets.items()):
        for cam in ("cam3","cam4"):
            subsets[f"{section}_{cam}"] = [n for n in ids if n.startswith(cam)]
    for label, names in subsets.items():
        clips[label] = {k:(mean if k in ("hota","idf1") else sum)(clips[n][k] for n in names)
                        for k in clips[CLIPS[0]]}
    return config, signatures, clips


def check_settings(left, right, changed):
    if {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)} != {changed}:
        raise ValueError(f"Settings must differ only in {changed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads-control", action="store_true", help="Also check a separate four-thread repeat")
    args = parser.parse_args()
    report = dict(notes=[
        "Inputs and poses verified by saved SHA256 for each clip, camera and frame. Same software and model settings.",
        "Detector FP and FN are protocol counts within the evaluation area. Unmatched predictions need not be false.",
        "Duplicate means IoU at least 0.5 with an already assigned best reference. ID switches are CLEAR events.",
        "HOTA and IDF1 are unweighted means across the selected recordings. All other fields are counts.",
        "Strict is the original two-metre road criterion before refinement. Source diagnostics use class-confidence signatures.",
        "Four-thread control, where present, is separate from the primary three-thread 1280 comparison."],
        settings={}, results={})
    for size in (960,1280):
        base, keys, baseline = audit(DEFAULT_RUN, size, False)
        shared, other, scores = audit(DEFAULT_RUN/f"nms_{size}", size, True)
        check_settings(base, shared, "agnostic_nms")
        if keys != other:
            raise ValueError("Different cameras or input frames")
        entries = [(str(size),base,baseline), (f"{size}_shared_nms",shared,scores)]
        if args.threads_control and size == 1280:
            repeat, inputs, values = audit(DEFAULT_RUN/"threads_4/nms_1280",size,True)
            check_settings(shared,repeat,"threads")
            if inputs != keys or repeat["threads"] != 4:
                raise ValueError("Control input or thread mismatch")
            entries.append(("1280_shared_nms_threads_4",repeat,values))
        for tag, settings, stats in entries:
            report["settings"][tag] = settings
            report["results"][tag] = stats
            print(tag, stats["all"])
    out = Path(__file__).resolve().parent/"results/quality_audit.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
