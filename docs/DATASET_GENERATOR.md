# Gazebo/PX4 dataset generator

Completed recordings, measured accuracy, timing shifts and repeatability are
documented in [the generation results](DATASET_GENERATION_RESULTS.md).

This optional package is separate from `uav_monitoring`. It records simulator
imagery, source-timestamped PX4 estimator outputs and independently measured
Gazebo ground truth. It does not restore the removed live dashboard integration.

Test environment: Ubuntu 24.04.4 under WSL2, Python 3.12.3, Gazebo Harmonic
8.15.0, Transport 13 / Messages 10, PX4 v1.17.0. The default renderer initially
used Mesa llvmpipe. An explicit D3D12 adapter selection was verified to use the
NVIDIA GeForce RTX 4060 Laptop GPU. The supplied suite sets these process-local
render variables; remove `render_environment` for non-WSL machines. CUDA
availability alone is not evidence of accelerated Gazebo rendering.

The suite uses the Ogre 1 sensor renderer and an embedded COLLADA diffuse car
material. Ogre 2 produced incorrect materials locally. An SDF PBR override on
the car also caused off-centre rendering corruption in Ogre 1; it is deliberately
omitted. Ground/environment textures remain enabled. A separate procedural red
body visibility check catches this failure even when geometric projection and
ground-truth timing look correct. It is a renderer check, not a detector metric.

Use Ubuntu 24.04 in WSL2 to match the tested setup. The PX4 v1.17.0
Ubuntu setup script installs Gazebo Harmonic when simulation tools are
enabled. For the DUGVA plugin and Python bindings, also install
`libgz-sim8-dev`, `libgz-rendering8-dev`, `zlib1g-dev`,
`python3-gz-transport13` and `python3-gz-msgs10`. Build the PX4 SITL
binary with `make px4_sitl_default` in the PX4 checkout.
[PX4 setup](https://docs.px4.io/v1.17/en/dev_setup/dev_env_linux_ubuntu).

Run inside WSL, from the DUGVA repository, using the path to your own PX4 checkout:

```bash
cd '/path/to/DUGVA'
python3 -m venv --system-site-packages ~/.venvs/dugva-sim
source ~/.venvs/dugva-sim/bin/activate
python -m pip install -e '.[simulation]'
python -m dataset_generator doctor --px4-root "$HOME/PX4-Autopilot" --output datasets/environment.json
python -m dataset_generator run --px4-root "$HOME/PX4-Autopilot" \
  --suite configs/dataset_suite.yaml --profile low \
  --smoke --output datasets/smoke
# Proceed after checking smoke/01/attempt_001/validation_report.json and preview.jpg.
python -m dataset_generator run --px4-root "$HOME/PX4-Autopilot" \
  --suite configs/dataset_suite.yaml --profile low \
  --output datasets/series
python -m dataset_generator validate --dataset datasets/series/01/attempt_001
```

`--scenario 04` selects one scenario. `--seed 42` fixes procedural assets and
Gazebo's seed. `--resume` skips compatible, validated completed recordings and
creates a new attempt directory for failed/incomplete recordings. Existing
attempts are preserved. Changed settings require a new output directory when
completed attempts exist. `--wall-timeout 1800` bounds each flight/observation
phase in wall seconds; startup discovery and plugin compilation have separate
bounds. Observation duration always follows simulation time, excluding takeoff.

To reproduce close passes, edit scenario `06` in a copy of the suite. For
example, `lane_separation_m: 4.0` sets the cross-track distance between the two
vehicle centres, and `car_colors: [red, blue]` gives the vehicles different
paint. The defaults are 2.1 m and two red vehicles. Keep the seed and camera
profile fixed when changing one parameter, and use a fresh output directory for
each variant. The separate detector lab can score saved frames before tracking.

The first compile requires CMake, a C++ compiler and the Gazebo Harmonic
development package. Python needs the project dependencies plus its optional
`simulation` extra and Ubuntu's `python3-gz-transport13`. The existing WSL
virtual environment includes system packages. No ROS 2 is used. MP4 previews
use OpenCV's MPEG-4 encoder; FFmpeg is not required.

Each attempt contains raw PNGs, `frame_index.csv`, MP4, a three-frame preview,
raw telemetry, interpolated telemetry, independent truth, calibration, asset
provenance, environment, process/render logs and a manifest. The video is a
constant-rate convenience preview. Capture timestamps in the frame index are
authoritative, including gaps. UDP queue drops and missing frames are reported.
The validator rejects more than 2% missing nominal frames, invalid interpolation,
blank/bad images, missing entities and incomplete durations.

Flight commands are restricted to localhost SITL. The runner refuses an occupied
14540 receiver port, gives Gazebo a unique transport partition, owns its process
groups and terminates only those groups. PX4's transient working directory is
under `/tmp` because its startup scripts cannot handle paths containing spaces;
its diagnostics are copied into the attempt on exit.

## Geometry, timing and limitations

World truth is ENU, PX4 local position is NED, PX4 attitude is body FRD to NED
with wxyz quaternions. The camera's Gazebo sensor frame is X-forward, Y-left,
Z-up; optical coordinates are X-right, Y-down, Z-forward. Calibration records
the camera's fixed translation and tilt, K, clipping planes, ground plane and
geographic origin. The target point is the model's ground-centre, not the roof
or arbitrary bounding-box centre. Ground truth is never a flight-control or
normal geolocation input.

Installed PX4 `GZBridge::clockCallback` sets its clock from Gazebo simulation
time. New captures request MAVLink 2 ODOMETRY every 4 ms (the estimator publishes
at about 125 Hz in this setup): position and attitude
share the original `timestamp_sample` in microseconds. A dedicated receiver
drains telemetry independently of flight-control polling. Frames and poses are
paired by capture time, with position interpolation and quaternion SLERP, a
40 ms maximum bracket and a 500 ms wall-time deadline. Actual stream rates and
pairing delays are measured. No extrapolation or stale-pose reuse is allowed.
Startup estimator resets are allowed before capture; resets during capture fail
the run. Legacy recordings retain their original publication-time alignment.

`synchronized_frames.jsonl` records each live frame/pose result, its source
bracket and delivery delay. `camera_timing.jsonl` records actual render-buffer
checksums and render-scene timestamps. `timing_report.json` verifies these
against received images and measures PX4 sample-to-publication age from ULog.
Validation also checks the saved PNG bytes, recomputes aligned poses, and rejects
missing timing evidence. The runner installs a dedicated logger topic list only
in its private PX4 working directory; the installed PX4 tree is unchanged.

The camera uses an instantaneous virtual scene sample, with no physical shutter
integration. Render duration is measured separately from exposure time. The
4 ms simulation clock cannot resolve sub-step estimator execution time; a zero
sample age does not mean zero CPU latency. The render probe adds a buffer readback
and forces scene updates at physics frequency, so wall-time measurements include
instrumentation overhead. See [timing measurements and limits](TIMING_VALIDATION.md).

The six scenarios use one compact scene, with parking and road regions. Scenario
02 uses a 1 m/s observation pass at 40 m: the originally suggested 5 m/s would
not keep the target visible for 30 seconds. Scenario 04 uses a 65 m hover for
90 m of target travel. Planned target projection is checked before launch;
flight tracking error can still alter actual visibility. Scenario 06 uses two
opposing cars and an oblique camera; visual overlap must be checked in output.

The original procedural mesh is lightweight and textured, but stylized. Wheels
do not rotate and motion is kinematic. See [asset license](DATASET_ASSETS_LICENSE.md).
Reproducibility means fixed configuration and trajectories; multithreaded sensor
scheduling, estimator initialization and rendering are not bitwise deterministic.

## Offline analysis

To evaluate the verified YOLO11n–VisDrone detections against recorded target
positions, including the two-target scene, run:

```bash
python -m dataset_generator.geolocation_experiment \
  --dataset datasets/uav_final_20261018 \
  --detections runs/detection_lab/aerial_yolo11n_20261018T185639Z \
  --output runs/geolocation/new_experiment
python scripts/summarize_geolocation_experiment.py --results runs/geolocation/new_experiment
```

The completed experiment is `runs/geolocation/aerial_yolo11n_20261023/README.md`.
It reports horizontal ground-centre proxy errors and coverage, saves predicted
ENU/WGS84 coordinates separately from truth-based evaluation, and rejects
ambiguous image-space target matches. Nadir scenes use the existing application
geolocator; tilted scenes use the calibrated simulator evaluator. The latter
does not add tilted-camera support to the main recorded-video CLI.

```bash
python -m dataset_generator evaluate --dataset datasets/series/01/attempt_001
python -m dataset_generator evaluate --dataset datasets/series/04/attempt_001 --model yolo11n.pt
python -m dataset_generator align --dataset datasets/series/04/attempt_001 --shift-ms 100
python -m dataset_generator evaluate --dataset datasets/series/04/attempt_001 --shift-ms -200
```

Use shifts ±50, ±100 and ±200 ms on the same frames. The evaluator supports
single-target scenarios and reports oracle-pixel/oracle-pose and
oracle-pixel/PX4-pose errors in local metres, coverage and gaps. Optional real
YOLO/BoT-SORT inference reports a detector bbox-centre proxy separately. This
proxy includes ground-anchor bias and is **not** a like-for-like labelled
ground-point error. A fully comparable detector evaluation requires ground-point
annotations or a validated detector anchor model. Multiple detections are left
unassociated; no nearest-predicted-geolocation association is used.

The source-time PNG sequence must not be fed to the older video-only processing
CLI with invented frame times when gaps exist. Use this timestamp-aware evaluator
for experiments. Existing `uav_monitoring` workflows remain unchanged.

## Official API references

- [PX4 v1.17 Gazebo simulation](https://docs.px4.io/v1.17/en/sim_gazebo_gz/)
- [Gazebo Transport 13 Python API](https://gazebosim.org/api/transport/13/python.html)

Installed headers/source are the final reference for the exact Python request
signature, simulator plugins, camera model and PX4 timestamp implementation.
