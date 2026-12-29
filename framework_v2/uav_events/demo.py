"""Flight 707. No training, no synthetic predictions and no ground truth in the event graph."""
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile

from uav_monitoring.config import PipelineConfig

from .sessions import DB, _make, digest, png, vision_only
from .store import Store

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "runs/study_707/transfer_707_06_attempt_001"
CAPTURE = ROOT / "datasets/transfer_707/06/attempt_001"
PROFILE = ROOT / "docs/results/study_707.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify_input(path, profile):
    if digest(path) != profile["source_sha256"][path.relative_to(ROOT).as_posix()]:
        raise ValueError(f"Flight 707 input differs from the study: {path.name}")


def demo(directory, **options):
    """Use archived vision only. Independently recompute telemetry, coordinates and uncertainty."""
    from PIL import Image
    directory = Path(directory)
    profile = read(PROFILE)
    archive = ARCHIVE/"ground/targets.jsonl"
    prepared = ARCHIVE/"prepared"
    for path in (archive, ARCHIVE/"camera.json", prepared/"prepared.json",
                 prepared/"frame_mapping.jsonl"):
        verify_input(path, profile)
    info = read(prepared/"prepared.json")
    if digest(prepared/"telemetry.csv") != info["telemetry_sha256"]:
        raise ValueError("Telemetry differs from the recorded flight")
    noise = ROOT/"configs/uncertainty_example.json"
    if read(noise) != profile["profile"]["uncertainty_sigmas"]:
        raise ValueError("Noise model differs from flight 707")
    cfg = PipelineConfig(video_path=prepared/"video.avi", telemetry_path=prepared/"telemetry.csv",
                         camera_calibration_path=ARCHIVE/"camera.json", strict=True,
                         geolocation_anchor="center", uncertainty_path=noise, imgsz=960,
                         max_sync_gap_s=info["max_sync_gap_s"], filter_geolocation=True,
                         tracker="botsort_motion.yaml", classes=(3, 4, 5, 8), device="cpu")

    def source():
        checksum = hashlib.sha256()
        with archive.open(encoding="utf8") as predictions, (prepared/"frame_mapping.jsonl").open() as timing:
            for a, b in zip(predictions, timing, strict=True):
                row, sync = json.loads(a), json.loads(b)
                fid = sync["frame_id"]
                ts = sync["video_timestamp_s"]
                if row["frame_id"] != fid or ts != row["timestamp"]:
                    raise ValueError(f"Prediction and recording differ at {fid}")
                frame = png(directory, fid)
                copyfile(png(CAPTURE, fid), frame)
                with Image.open(frame) as im:
                    checksum.update(im.convert("RGB").tobytes("raw", "BGR"))
                raw, tracks = vision_only(row)
                ids = {"car":3, "van":4, "truck":5, "bus":8}
                for box in raw:
                    box["class_id"] = ids[box["category"]]
                yield fid, ts, (raw,tracks)
        if checksum.hexdigest() != info["decoded_pixels_sha256"]:
            raise ValueError("Flight 707 image sequence checksum mismatch")

    meta = _make(directory, cfg, width=640, height=360, fps=10, expected=info["frames"],
                 vision=lambda fid, boxes: boxes, source=source(),
                 source_id=info["video_sha256"], title="Flight 707", relative=False,
                 provenance={"kind": "archived_vision", "simulation": True,
                             "targets_sha256": digest(archive), **profile["profile"]}, **options)
    if meta["status"] == "finished":
        evaluate_707(directory)
    return meta


def evaluate_707(directory):
    """Only reuse independent scores after validating the entire set of matching predictions."""
    profile = read(PROFILE)
    reference = ARCHIVE/"ground/evaluation_raw.json"
    archive = ARCHIVE/"ground/targets.jsonl"
    verify_input(reference, profile)
    verify_input(archive, profile)
    samples = read(reference)["samples"]
    checks = []
    max_delta = 0.0
    with Store(Path(directory)/DB) as store, archive.open(encoding="utf8") as original:
        if store.meta()["status"] != "finished" or store.meta()["source_id"] != profile["video_sha256"]:
            raise ValueError("Expected a complete, matching recording of flight 707")
        for row, line, sample in zip(store.frames(include_evaluation=False), original, samples, strict=True):
            base = json.loads(line)
            fid = row["frame_id"]
            if (fid != base["frame_id"] or fid != sample["frame_id"] or
                    row["timestamp"] != base["timestamp"] or vision_only(row)[1] != vision_only(base)[1]):
                raise ValueError(f"Vision or timestamp changed at {fid}")
            scores = {r["tracking_id"]: (label,r) for label,r in sample["targets"].items()
                      if r["status"] == "located"}
            for i,(t, ref) in enumerate(zip(row["targets"], base["targets"], strict=True)):
                for name in ("latitude","longitude","north_m","east_m"):
                    delta = abs(t[name] - ref[name])
                    if delta > (1e-10 if name in ("latitude","longitude") else 1e-7):
                        raise ValueError(f"Position changed at {fid} ({name})")
                    if name.endswith("_m"):
                        max_delta = max(max_delta, delta)
                label, match = scores[t["tracking_id"]]
                checks.append((fid, i, {"object": label, "status": "located",
                              "error_m": match["detector_pixel_px4_pose_error_m"]}))
        if len(checks) != 574:
            raise ValueError("Unexpected number of validated positions")
        store.set_evaluations(checks)
    summary = {"source":"verified flight 707 simulation, archived scoring",
               "matched":len(checks), "opportunities":600, "max_offset_delta_m":max_delta,
               "rmse_m":math.sqrt(sum(x["error_m"]**2 for _,_,x in checks)/len(checks))}
    (Path(directory)/"evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary
