"""Offline review ablations on recorded tracks. No thresholds fitted by this script.

Run python -B framework_v2/experiment_tracks.py [--write] from the repository.
Only flagged observations would be hidden in a filtered review. Never treat these
counts as a fresh detector, identity assignment, or tracker evaluation.
"""
from __future__ import annotations

from collections import Counter
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from uav_events.quality_tracks import METHODS, track_flags
from uav_events.quality_edge import edge_flags

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent / "runs/agi_coop"
DEV = ("cam3_1", "cam3_2", "cam4_2")
LATER = ("cam3_3", "cam3_4", "cam4_3", "cam4_4")


def load(path, digests):
    data = path.read_bytes()
    digests[path.relative_to(ROOT).as_posix()] = sha256(data).hexdigest()
    return json.loads(data)


def compare(rows, evaluated, flags):
    """Apply a review mask to *fixed* prior assignments, including misses."""
    counts = dict(frames=len(rows), outputs=sum(len(r["tracks"]) for r in rows),
                  eligible=evaluated["summary"]["n_ref"], flagged_all=len(flags),
                  duplicate=sum(v == "duplicate" for v in flags.values()),
                  edge_only=sum(v == "edge" for v in flags.values()),
                  unconfirmed=sum(v == "unconfirmed" for v in flags.values()),
                  scored=0, matched=0, unmatched=0, strict=0, moving_strict=0,
                  hidden_matched=0, hidden_unmatched=0, hidden_strict=0,
                  hidden_moving_strict=0)
    all_ids, matched_ids, kept_ids, kept_matched_ids = set(), set(), set(), set()
    for frame, score in zip(rows, evaluated["frames"], strict=True):
        if frame["id"] != score["id"] or frame["source_id"] != score["source_id"]:
            raise ValueError("Predictions and evaluation refer to different frames")
        original = {p['id']: p for p in frame["tracks"]}
        seen = set()
        for point in score["points"]:
            tid = point["id"]
            if tid is None or tid in seen or any(point[k] != original[tid][k] for k in ("bbox", "cls", "confidence")):
                raise ValueError("Nonunique or changed observation")
            seen.add(tid)
            counts["scored"] += 1
            hidden = (frame["id"], tid) in flags
            all_ids.add(tid)
            if not hidden:
                kept_ids.add(tid)
            if point.get("ref_id") is not None:
                matched_ids.add(tid)
                if not hidden:
                    kept_matched_ids.add(tid)
            fields = ["matched" if point.get("ref_id") is not None else "unmatched"]
            if point.get("strict"):
                fields.append("strict")
                if point["moving"]:
                    fields.append("moving_strict")
            for name in fields:
                counts[("hidden_" if hidden else "") + name] += 1
    for name, key in (("matched", "n_pairs"), ("strict", "n_strict"), ("scored", "n_pred")):
        if counts[name] + counts.get("hidden_" + name, 0) != evaluated["summary"][key]:
            raise ValueError(f"Disagreement with original {key}")
    counts["hidden_unscored"] = counts["flagged_all"] - counts["hidden_matched"] - counts["hidden_unmatched"]
    counts.update(scored_track_ids=len(all_ids), visible_scored_track_ids=len(kept_ids),
                  never_matched_ids=len(all_ids - matched_ids),
                  visible_never_matched_ids=len(kept_ids - kept_matched_ids),
                  ids_losing_all_matches=len(matched_ids - kept_matched_ids))
    return counts


def experiment(include_shared_1280=False):
    report = dict(
        protocol={
            "development": DEV, "later": LATER, "selected": "balanced",
            "choice": "On development clips, avoid losing prior strict successes before comparing reductions of unmatched tracks. The twofold support rule avoids deciding ties by score.",
            "usage": "Offline review mask only. Scores freeze existing associations and identity assignments. New detector and tracker predictions are not inferred.",
            "definitions": "Each scored track box is matched or unmatched. Unmatched is a proxy for a false observation. Strict requires a matching raw detection and track, consistent clip ID and position within 2 m. Strict denominator includes all eligible references. Hidden unscored boxes lie outside the evaluation protocol.",
            "ids": "IDs are counted separately per clip on scored observations only. Visible means at least one unflagged scored observation. An ID losing all its matches need not represent a lost vehicle or a strict success.",
            "caveat": "One intersection, temporally related clips, supplied calibration. Sizes and cameras share traffic. Later clips were previously used in the broader project.",
            "shared_nms": "Separate class-agnostic detector runs, each with its own matching and identity assignments.",
            "edge": "Tracks of at least ten observations with car/van fraction >= 0.8 and boundary fraction >= 0.8. Edge only counts newly hidden boxes in the joint mask.",
            "temporal": "At most two observations and mean score < 0.50.",
            "confidence_nms": "Single-frame greedy track-box suppression by confidence, IoU >= 0.70.",
            "support_nms": "Single-frame greedy suppression by full-clip track length, then confidence sum, IoU >= 0.50.",
            "balanced": "Temporal mask plus IoU >= 0.50 against an unmasked track of at least twice the support.",
            "cautious": "As balanced, but require fivefold support."
        },
        clips={}, totals={}, input_sha256={})
    runs = [("960", 960, ROOT), ("1280", 1280, ROOT), ("960_shared_nms", 960, ROOT/"nms_960")]
    if include_shared_1280:
        runs.append(("1280_shared_nms", 1280, ROOT/"nms_1280"))
    for label, size, base in runs:
        for clip in DEV + LATER:
            frames = load(base/f"projected_{size}"/f"{clip}.json", report["input_sha256"])["frames"]
            masks = {"raw": {}}
            for method in METHODS:
                masks[method] = track_flags(frames, method)
            masks["edge"] = dict.fromkeys(edge_flags(frames), "edge")
            masks["balanced_and_edge"] = masks["edge"] | masks["balanced"]
            scored = load(base/f"evaluated_{size}"/f"{clip}.json", report["input_sha256"])
            split = "development" if clip in DEV else "later"
            for method, flags in masks.items():
                scores = compare(frames, scored, flags)
                report["clips"].setdefault(label, {}).setdefault(clip, {})[method] = scores
                for view in ("all", clip.split("_")[0]):
                    key = f"{label}/{split}/{view}"
                    report["totals"].setdefault(key, {}).setdefault(method, Counter()).update(scores)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the dedicated experiment report")
    parser.add_argument("--include-shared-1280", action="store_true")
    args = parser.parse_args()
    report = experiment(args.include_shared_1280)
    for subset, metrics in report["totals"].items():
        print(subset, "unmatched / hidden matches / hidden successes / hidden moving successes")
        for name, m in metrics.items():
            print(name, m["unmatched"], m["hidden_matched"], m["hidden_strict"], m["hidden_moving_strict"])
    if args.write:
        (HOME/"results"/"quality_tracks.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
