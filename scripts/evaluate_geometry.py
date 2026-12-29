"""Independent closed-form checks and controlled flat-ground sensitivity."""
import argparse
import json
import math
from pathlib import Path
from uav_monitoring.geolocation import CameraModel, FlatGroundGeolocator
from uav_monitoring.telemetry import TelemetrySample


def evaluate():
    geo = FlatGroundGeolocator(CameraModel(1000, 800, 500, 500, 500, 400))

    def offset(u=500, v=400, h=100, roll=0, pitch=0, yaw=0, dt=0):
        pose = TelemetrySample(dt, 0, 0, h, roll, pitch, yaw)
        p = geo.locate(u, v, pose)
        # Constant northward motion at 10 m/s, pose sampled dt seconds late.
        return p.north_m + 10*dt, p.east_m

    cases = [
        ('nadir', {}, (0, 0)), ('corner', dict(u=0, v=0), (80, -100)),
        ('east_heading', dict(u=750, yaw=90), (-50, 0)),
        ('pitch', dict(pitch=45), (100, 0)), ('roll', dict(roll=45), (0, -100)),
        ('near_horizon', dict(pitch=89), (100*math.tan(math.radians(89)), 0))]
    checks = {name: math.dist(offset(**args), expected) for name, args, expected in cases}
    if max(checks.values()) > 1e-8:
        raise AssertionError(checks)
    for invalid in [dict(pitch=90), dict(pitch=100), dict(h=0), dict(yaw=math.nan)]:
        try:
            offset(**invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    variations = dict(pixel_u={'u': 752}, height={'h': 101}, yaw={'yaw': 1},
                      pitch={'pitch': 1}, roll={'roll': 1}, time={'dt': .1})
    variations['joint'] = {k: v for params in variations.values() for k, v in params.items()}
    results = {}
    for name, params in variations.items():
        n, e = offset(**({'u': 750} | params))
        results[name] = dict(inputs=params, delta_n_m=n, delta_e_m=e-50,
                             error_m=math.hypot(n, e-50))
    return dict(reference_ne_m=[0, 50], residuals_m=checks, invalid_rejected=4,
                sensitivity=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    path = parser.parse_args().output
    report = evaluate()
    path.mkdir(parents=True)
    (path/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
