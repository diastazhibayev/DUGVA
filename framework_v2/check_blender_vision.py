"""Rerun detection and tracking from RGB. Never feed logged targets, poses or labels to YOLO."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uav_events.blender_inputs import HOME, MODEL, catalog, lines, require_hash
from uav_events.sessions import png, vision_only
from uav_events.vision import Vision
from uav_monitoring.config import PipelineConfig
from uav_monitoring.vision import resolve_tracker_config


def verify(clip):
    import cv2
    import numpy as np
    import torch
    from ultralytics.utils import torch_utils

    report = clip.report()
    profile = report["profile"]
    params = profile["vision"]
    require_hash(MODEL, profile["weights_sha256"])
    require_hash(Path(resolve_tracker_config(params["tracker"])), profile["tracker_sha256"])
    torch_utils.NUM_THREADS = 2
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(42)
    cfg = PipelineConfig(clip.source / "frames", model=str(MODEL), device="cpu", cpu_threads=2,
                         tracker=params["tracker"], imgsz=params["imgsz"], confidence=params["confidence"],
                         iou=params["nms_iou"], classes=tuple(params["classes"]))
    vision = Vision(cfg)
    pixels = hashlib.sha256()
    outputs = []
    for fid in range(clip.count):
        data = png(clip.source, fid).read_bytes()
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Missing {clip.key} frame {fid}")
        pixels.update(image)
        outputs.append(vision(fid, image))
    if pixels.hexdigest() != report["pixels_sha256"]:
        raise ValueError(f"Decoded frames differ in {clip.key}")
    for fid, (output, ref) in enumerate(zip(outputs, lines(clip.metrics / "targets.jsonl"), strict=True)):
        raw, tracks = output
        expected, expected_tracks = vision_only(ref)
        raw = [{k: v for k, v in r.items() if k != "class_id"} for r in raw]
        if fid != ref["frame_id"] or raw != expected or tracks != expected_tracks:
            raise ValueError(f"Output mismatch {clip.key} frame {fid}, detector={raw == expected}, tracks={tracks == expected_tracks}")
    return dict(frames=len(outputs), detector_boxes=sum(len(d) for d, _ in outputs),
                track_outputs=sum(len(t) for _, t in outputs), pixels_sha256=pixels.hexdigest(),
                weights_sha256=profile["weights_sha256"], predictions_sha256=report["predictions_sha256"],
                exact_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    os.environ["YOLO_CONFIG_DIR"] = str(HOME / ".work/yolo")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    args.out.mkdir(parents=True, exist_ok=True)
    clips = catalog()
    for key in args.only or clips:
        result = verify(clips[key])
        with (args.out / f"{key}.json").open("x", encoding="utf8") as fh:
            json.dump(result, fh, indent=2)
        print(key, result["frames"], "frames matched", flush=True)


if __name__ == "__main__":
    main()
