# UAV recorded-data processing framework

Process real UAV recordings locally:

```text
video -> YOLO -> BoT-SORT -> optional synchronized telemetry
      -> optional ground projection -> JSONL / annotated video / dashboard
```

The main processing application has no flight-control integration. Telemetry is optional:
without it, detections and tracks are preserved but coordinates are unavailable.
The detection confidence threshold defaults to **0.30**.

An independent [detector testing module](docs/DETECTION_LAB_RU.md) supports
swapping datasets, weights and detector adapters before generating full flights:
`python -m detection_lab --config configs/detection_lab.json --output runs/detection_lab/baseline`.

An optional, separate [Gazebo/PX4 dataset generator](docs/DATASET_GENERATOR.md)
provides `python -m dataset_generator doctor|run|validate` and offline evaluation.
See its guide for the simulator environment, recording checks and limitations.
New simulator captures include verified frame/pose pairing, render timestamps
and estimator sample-age measurements; see [timing validation](docs/TIMING_VALIDATION.md).
Dataset synchronization and camera-pose conversion happen **before** the framework:
see [external preparation and repeated framework tests](docs/SYNC_FRAMEWORK_RETEST_RU.md).
The framework consumes already synchronized inputs and does not estimate clock offsets.

## Installation

Python 3.11 or newer. From the project directory on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

On Linux, activate with `source .venv/bin/activate`. An existing `.venv-wsl`
environment can still be used in WSL; that name is not a project requirement.
First inference may download model weights.

## Video without telemetry

```shell
python -m uav_monitoring run --video footage.mp4 --classes 0,2,5,7 --confidence 0.3
python -m uav_monitoring serve --video footage.mp4 --classes 0,2,5,7 --port 8000
```

Open http://127.0.0.1:8000 for the dashboard. Stop a previous server with Ctrl+C
before reusing its port. The classes above are COCO person, car, bus and truck.

The batch command writes `runs/targets.jsonl` and `runs/annotated.mp4`.
The server writes JSONL by default. Use `--output-jsonl` and
`--output-video` for separate output paths: existing outputs are overwritten.
Run `python -m uav_monitoring run --help` for other options.

## Video with telemetry and geolocation

```shell
python -m uav_monitoring run --video footage.mp4 --telemetry flight.csv --hfov 78 --vfov 64 --max-sync-gap 0.5
```

**The FOV values above are examples, not a camera calibration.** Both must be
provided explicitly for geolocation and must describe the actual recorded image,
including any crop. The current projection assumes a fixed nadir camera and a
locally flat ground plane. It does not model an independently moving gimbal,
lens distortion, terrain or rolling shutter.

Required telemetry CSV columns:

```csv
timestamp,latitude,longitude,altitude,roll,pitch,yaw
```

- `timestamp`: seconds on the video's time axis, with the same original origin.
  Do not independently zero the first telemetry row if logging started earlier.
- `latitude,longitude`: WGS84 degrees.
- `altitude`: metres above the local ground plane (AGL), **not** ellipsoid or
  mean-sea-level altitude.
- `roll,pitch,yaw`: degrees, ZYX body-FRD to world-NED orientation; yaw is
  clockwise from north. Camera/gimbal orientation is not interchangeable with
  aircraft orientation.

Pose is interpolated at frame time (linear position, quaternion SLERP attitude).
By default each bracketing sample must be within 0.5 seconds; extrapolation is
not allowed. Missing synchronization preserves detections with null coordinates
and an explicit reason. This interpolation does not automatically recover clock
offset or drift. OpenCV frame timestamps are used, with index/FPS fallback;
variable-rate and edited recordings need additional timestamp validation.

ROS bags, image sequences, DJI SRT and native flight logs need dataset-specific
conversion: they are **not** accepted directly by the current CLI. Preserve
source timestamps, coordinate conventions and camera calibration during
conversion. Do not concatenate image sequences at an arbitrary FPS for
geolocation.

## Data and accuracy

- [Real recording sources and their limitations (Russian)](docs/REAL_VIDEO_DATASETS_RU.md)
- [Independent geolocation error measurement (Russian)](docs/GEOLOCATION_EVALUATION_RU.md)
- [Recorded-data synchronization](SYNC_Problem.md)
- [AirLock trial with assumed camera pose (Russian)](docs/AIRLOCK_EXPERIMENT_RU.md)
- [Current project context](PROJECT_CONTEXT_BOTSORT.md)
- [Experiment results, limitations and open tasks (Russian)](docs/EXPERIMENT_STATUS_RU.md)

Aircraft GPS is an input, not ground truth for cars or people. There is currently
no real-world object-reference loader/evaluator; dashboard error fields remain
unevaluated until independent reference annotations are integrated. Detector
confidence is not a distance error or a calibrated geolocation uncertainty.

## Tests

```shell
python -m unittest discover -s tests -v
python scripts/run_ideal_simulation.py --output runs/ideal_simulation_check
```

Tests use temporary image/CSV fixtures and an injected tracker; no flight
simulator or model download is needed.

The second command runs the recorded-video pipeline on a controlled moving-camera
scene. It exports video and separately scores range, missed observations and ID
changes. [Control setup and expected results](docs/GEOLOCATION_EVALUATION_RU.md).

## Calibration and scientific evaluation

Recorded-video processing supports explicit camera calibration, mounting and
surface hypotheses, optional causal geographic filtering, and optional independent
basemap registration. See [configuration and limitations](docs/FRAMEWORK_CALIBRATION_RU.md).

The external `dataset_generator` tooling includes a physical WMM magnetometer
compatible with the installed PX4 bridge; synchronization remains outside the
recorded-video framework. The scientific comparison, fixed parameters, negative
results and full-flight AirLock tests are documented in
the locally generated `runs/framework_scientific_20261031/REPORT_RU.md`.
Generated runs and videos are excluded from Git; use the scripts in `scripts/` to reproduce them.

### Gazebo geolocation results

The latest local Gazebo evaluation (31 October 2026) produced these ground-plane RMSE values. These simulator results do not measure real-world accuracy.

| Capture | RMSE (m) |
| --- | ---: |
| PX4 WMM physical 101 | 0.646 |
| PX4 WMM physical 202 | 0.642 |
| Timing 125 Hz | 1.931 |
| Legacy 101 | 2.097 |
| Legacy 202 | 2.106 |

Annotated videos with per-detection error in metres are stored locally under `runs/framework_scientific_20261031/videos_with_errors/`. See [dataset generation](docs/DATASET_GENERATOR.md), [timing validation](docs/TIMING_VALIDATION.md), [dataset results](docs/DATASET_GENERATION_RESULTS.md), and [asset licenses](docs/DATASET_ASSETS_LICENSE.md).
