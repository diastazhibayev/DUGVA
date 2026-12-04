"""Measure flat-ground range sensitivity using analytically known target positions."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


def run_study():
    camera = CameraModel.from_fov(1280, 720, 60.0, 36.0)
    projector = FlatGroundGeolocator(camera)
    cases = [
        ('ideal', {}),
        ('height_plus_1m', {'height': 1.0}),
        ('height_minus_1m', {'height': -1.0}),
        ('height_plus_5m', {'height': 5.0}),
        ('pitch_plus_1deg', {'pitch': 1.0}),
        ('pitch_minus_1deg', {'pitch': -1.0}),
        ('pitch_plus_3deg', {'pitch': 3.0}),
        ('roll_plus_1deg', {'roll': 1.0}),
        ('pixel_right_3px', {'pixel_u': 3.0}),
        ('pixel_down_3px', {'pixel_v': 3.0}),
        ('surface_plus_1_5m', {'surface': 1.5}),
        ('pose_late_100ms', {'delay': 0.1}),
        ('pose_late_500ms', {'delay': 0.5}),
    ]
    observations = []
    for height in (50.0, 100.0, 150.0):
        pose = TelemetrySample(0.0, 30.0, 70.0, height, 0.0, 0.0, 0.0)
        for north_fraction in (-0.2, 0.0, 0.2):
            for east_fraction in (-0.4, 0.0, 0.4):
                north = height * north_fraction
                east = height * east_fraction
                # Independent pinhole construction for a level, north-facing camera.
                u = camera.cx + camera.fx * east / height
                v = camera.cy - camera.fy * north / height
                true_range = math.sqrt(height**2 + north**2 + east**2)
                for name, errors in cases:
                    delay = errors.get('delay', 0.0)
                    measured_pose = replace(
                        pose, timestamp=delay,
                        altitude=height + errors.get('height', 0.0) + delay,
                        roll=errors.get('roll', 0.0),
                        pitch=errors.get('pitch', 0.0) + 2.0 * delay,
                        yaw=5.0 * delay,
                    )
                    geolocator = projector
                    if 'surface' in errors:
                        geolocator = FlatGroundGeolocator(camera, surface_height_m=errors['surface'])
                    estimate = geolocator.locate(
                        u + errors.get('pixel_u', 0.0),
                        v + errors.get('pixel_v', 0.0), measured_pose,
                    )
                    observations.append({
                        'case': name, 'height_m': height,
                        'north_m': north, 'east_m': east, 'u': u, 'v': v,
                        'true_range_m': true_range,
                        'estimated_range_m': estimate.slant_range_m,
                        'range_error_m': estimate.slant_range_m - true_range,
                        'horizontal_error_m': math.hypot(
                            estimate.north_m + 5.0 * delay - north,
                            estimate.east_m - east,
                        ),
                    })
    summary = []
    for name, _ in cases:
        selected = [row for row in observations if row['case'] == name]
        summary.append({
            'case': name, 'samples': len(selected),
            'range_rmse_m': math.sqrt(sum(row['range_error_m']**2 for row in selected) / len(selected)),
            'max_abs_range_error_m': max(abs(row['range_error_m']) for row in selected),
            'horizontal_rmse_m': math.sqrt(sum(row['horizontal_error_m']**2 for row in selected) / len(selected)),
        })
    return {
        'experiment': 'Analytical flat-ground sensitivity, distances from camera centre',
        'assumptions': {
            'true_camera': 'level nadir, zero lever arm, north at image top',
            'heights_m': [50, 100, 150],
            'camera': dict(width=camera.width, height=camera.height, fx=camera.fx, fy=camera.fy),
            'surface': 'horizontal plane, targets at ground level',
            'delay_motion': 'UAV north 5 m/s, climb 1 m/s, pitch 2 deg/s, yaw 5 deg/s',
            'delay_target': 'stationary during pose mismatch',
            'sampling': '9 fixed locations at each height, individual errors applied separately',
        },
        'summary': summary, 'observations': observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run_study()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    for row in report['summary']:
        print(f"{row['case']:<24} range RMSE {row['range_rmse_m']:.3f} m, "
              f"horizontal RMSE {row['horizontal_rmse_m']:.3f} m")


if __name__ == '__main__':
    main()
