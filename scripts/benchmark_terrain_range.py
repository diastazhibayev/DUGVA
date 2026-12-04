"""Compare flat and surveyed terrain projection against known 3D distances."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from random import Random

from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


def benchmark():
    camera = CameraModel.from_fov(1280, 720, 70.0, 60.0)
    # Each scene is (height above the road under the UAV, pitch, north grade, east grade).
    scenes = {
        "flat_control": (75.0, 8.0, 0.0, 0.0),
        "straight_grade": (50.0, -6.0, 0.05, 0.0),
        "mixed_grade": (100.0, 12.0, 0.04, -0.03),
        "steep_grade": (150.0, -15.0, -0.08, 0.06),
    }
    random = Random(91)
    rows = []
    for scene, (agl, pitch, grade_n, grade_e) in scenes.items():
        pose = TelemetrySample(0.0, 30.0, 70.0, agl, 0.0, pitch, 0.0)
        theta = math.radians(pitch)
        sin_pitch, cos_pitch = math.sin(theta), math.cos(theta)
        flat = FlatGroundGeolocator(camera)
        surveyed = FlatGroundGeolocator(camera, terrain_grade_north=grade_n,
                                       terrain_grade_east=grade_e)
        uncertain = FlatGroundGeolocator(camera, terrain_grade_north=grade_n + 0.01,
                                        terrain_grade_east=grade_e - 0.01)
        for front in (-0.20, -0.10, 0.0, 0.10, 0.20):
            for side in (-0.45, -0.30, -0.15, 0.0, 0.15, 0.30, 0.45):
                north, east = agl * front, agl * side
                down = agl - (grade_n * north + grade_e * east)
                truth = math.hypot(north, east, down)
                # Forward projection from the known 3D point. No inverse projection code.
                depth = sin_pitch * north + cos_pitch * down
                u = camera.cx + camera.fx * east / depth
                v = camera.cy + camera.fy * (sin_pitch * down - cos_pitch * north) / depth
                if not (0 <= u < camera.width and 0 <= v < camera.height):
                    raise ValueError(f"{scene} generated an off-image point")
                noisy_u, noisy_v = u + random.gauss(0.0, 2.0), v + random.gauss(0.0, 2.0)
                noisy_pose = replace(pose, altitude=agl + random.gauss(0.0, 0.5),
                                     pitch=pitch + random.gauss(0.0, 0.3))
                variants = {
                    "flat_exact_inputs": flat.locate(u, v, pose),
                    "surveyed_exact_inputs": surveyed.locate(u, v, pose),
                    "flat_noisy_inputs": flat.locate(noisy_u, noisy_v, noisy_pose),
                    "surveyed_noisy_inputs": surveyed.locate(noisy_u, noisy_v, noisy_pose),
                    "biased_grade_noisy_inputs": uncertain.locate(noisy_u, noisy_v, noisy_pose),
                }
                rows.append({
                    "scene": scene, "point_ned_m": [north, east, down], "pixel": [u, v],
                    "noisy_pixel": [noisy_u, noisy_v], "noisy_altitude_m": noisy_pose.altitude,
                    "noisy_pitch_deg": noisy_pose.pitch, "true_range_m": truth,
                    "estimated_range_m": {k: v.slant_range_m for k, v in variants.items()},
                })

    summary = {}
    for group in (*scenes, "sloped_combined"):
        selected = [r for r in rows if r["scene"] == group or
                    (group == "sloped_combined" and r["scene"] != "flat_control")]
        summary[group] = {"samples": len(selected), "models": {}}
        for mode in selected[0]["estimated_range_m"]:
            errors = [r["estimated_range_m"][mode] - r["true_range_m"] for r in selected]
            summary[group]["models"][mode] = {
                "rmse_m": math.sqrt(sum(e**2 for e in errors) / len(errors)),
                "max_absolute_m": max(map(abs, errors)),
            }
    return {
        "scenes": {key: dict(zip(("agl_m", "pitch_deg", "grade_north", "grade_east"), value))
                   for key, value in scenes.items()},
        "noise": {"seed": 91, "sigma_pixel": 2.0, "sigma_agl_m": 0.5, "sigma_pitch_deg": 0.3,
                  "biased_grade": "north +0.01, east -0.01 rise per horizontal metre"},
        "summary": summary, "observations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = benchmark()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    for group, result in report["summary"].items():
        print(group, {name: round(values["rmse_m"], 4) for name, values in result["models"].items()})


if __name__ == "__main__":
    main()
