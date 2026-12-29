"""Measure a 2x2 simulation intervention without estimating corrections from its outcomes."""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean, median
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from scripts.climb_campaign import ROOT, WORK, check_delay, digest, load, ready, snapshot, verified_report
from scripts.flight_coverage import previous_attempts
from scripts.flight_supplement import replay
from scripts.pose_crosscheck import ENU_TO_NED, FRD_TO_FLU, angles, read_rows, rotation, span

OUTPUT = Path("docs/results/climb_study.json")
CONTRASTS = {
    "vertical_at_110": ("direct", "vertical"),
    "delay_on_direct": ("direct", "direct_zero"),
    "vertical_at_0": ("direct_zero", "vertical_zero"),
    "delay_on_vertical": ("vertical", "vertical_zero"),
}


def attitude_error(truth_enu_flu, px4_ned_frd):
    """Compare the same physical forward, right and down directions in NED."""
    truth = Rotation.from_matrix(ENU_TO_NED @ truth_enu_flu.as_matrix() @ FRD_TO_FLU)
    delta = (angles(px4_ned_frd) - angles(truth) + 180.) % 360. - 180.
    relative = truth.inv()*px4_ned_frd
    tilt = np.rad2deg(np.arccos(np.clip(relative.as_matrix()[:,2,2],-1.,1.)))
    result = np.column_stack((delta,tilt))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite attitude")
    return result


def camera_axis_error(camera_enu, px4_ned_frd, mount_pitch_rad):
    """Separate the optical axis from body down when the camera is not nadir."""
    forward = camera_enu.apply([1.,0.,0.]) @ ENU_TO_NED.T
    predicted = px4_ned_frd.apply([math.cos(mount_pitch_rad),0.,math.sin(mount_pitch_rad)])
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(forward,predicted),axis=1),
                                np.sum(forward*predicted,axis=1)))


def measure_pose(folder, meta):
    frames = read_rows(folder/"synchronized_frames.jsonl")
    times = np.array([r["timestamp"] for r in frames])
    if (len(frames)!=120 or not np.allclose(np.diff(times),.1,rtol=0,atol=1e-8)
            or any(not r["valid"] or r["frame_id"]!=i or r["pose_time_source"]!="ODOMETRY.timestamp_sample"
                   for i,r in enumerate(frames))):
        raise ValueError("Invalid recording time or pose alignment")
    truth = read_rows(folder/"ground_truth.jsonl")
    clock = np.array([r["timestamp"] for r in truth])
    body, cameras = [], []
    for row in truth:
        entity, = [p for p in row["poses"] if p["name"]=="dataset_uav"]
        sensor, = [p for p in row["poses"] if p["name"].startswith("camera/")]
        body.append(entity)
        cameras.append(sensor["quaternion"])
    positions = np.asarray([p["position"] for p in body])
    ref = rotation([p["quaternion"] for p in body])
    query = span(clock,times,meta["max_gap_s"])
    real = Slerp(clock,ref)(query)
    estimated = rotation([[r[k] for k in ("qw","qx","qy","qz")] for r in frames])
    mount = load(folder/"calibration.json")["camera_pitch_body_flu_rad"]
    camera = Slerp(clock,rotation(cameras))(query)
    optical = camera_axis_error(camera,estimated,mount)
    delta = np.column_stack((attitude_error(real,estimated),optical))
    first5 = np.flatnonzero((positions[:,2]>=5.) & (clock<times[0]))
    if not len(first5):
        raise ValueError("No recorded departure")
    release = meta.get("lateral_release")
    vertical = meta["scenario"].get("vertical_until_m",0)
    if (bool(release)!=bool(vertical) or
            (release and (not -release["ned_m"][2]>=vertical or not release["sim_s"]<times[0]))):
        raise ValueError("Departure differs from the planned command")
    means = np.mean(delta,axis=0)
    return dict(samples_deg=delta.tolist(), mean_roll_deg=float(means[0]), mean_pitch_deg=float(means[1]),
                mean_yaw_deg=float(means[2]), mean_tilt_deg=float(means[3]), first_roll_deg=float(delta[0,0]),
                mean_optical_axis_deg=float(means[4]),
                start_sim_s=float(times[0]), xy_at_first_5m=positions[first5[0],:2].tolist(),
                lateral_release=release)


def inspect(root,work,plan,name,suite):
    attempt = ready(root,name,suite)
    if attempt is None:
        raise ValueError(f"Missing capture {name}")
    prior = previous_attempts(attempt,plan["protocol"]["max_attempts"],120)
    delay = suite["sitl_gps_delay_ms"]
    log = check_delay(attempt,delay)
    meta = load(attempt/"manifest.json")
    row, = verified_report(work/name,attempt,plan["weights"],plan["sigmas"])["datasets"]
    if row["capture"]!={k:meta[k] for k in ("scenario","seed","profile","frame_count")}:
        raise ValueError(f"Incorrect scoring cache {name}")
    directory = work/name/row["label"]
    prep = load(directory/"prepared/prepared.json")
    hashes = {k:prep[k] for k in ("decoded_pixels_sha256","telemetry_sha256")}
    identity = dict(seed=suite["seed"],scenario=meta["scenario"]["id"],gps_delay_ms=delay,
                    attempt=attempt.name,previous_attempts=prior,ulog_sha256=digest(log),
                    source_sha256={n:digest(attempt/n) for n in ("ground_truth.jsonl",
                                     "synchronized_frames.jsonl","manifest.json","calibration.json")})
    result = replay(attempt,directory,"ground",identity,hashes,include_oracle=True)
    ground = row["variants"]["ground"]
    if (result["tracking"] != ground["tracking"]
            or result["geo"]["rmse_m"] != ground["stages"]["end_to_end_rmse_m"]
            and not (len(result["errors"]) and math.isclose(result["geo"]["rmse_m"],
                     ground["stages"]["end_to_end_rmse_m"],abs_tol=1e-10))):
        raise ValueError("Replayed metrics differ")
    if len(result["oracle"]) != (240 if result["scenario"]=="06" else 120):
        raise ValueError("Different oracle population")
    result["pose"] = measure_pose(attempt,meta)
    result["oracle_rmse_m"] = math.sqrt(fmean(e*e+n*n for _,_,e,n in result["oracle"]))
    return result


def contrast(before, after):
    if not before or len(before)!=len(after) or not all(math.isfinite(x) and x>=0 for x in [*before,*after]):
        raise ValueError("Missing or invalid angle errors")
    differences = [b-a for a,b in zip(before,after)]
    reductions = [1.-b/a if a else None for a,b in zip(before,after)]
    mid = median(reductions) if None not in reductions else None
    return dict(after_minus_before_deg=differences, relative_reduction=reductions,
                mean_change_deg=fmean(differences), improved=sum(d<0 for d in differences),
                median_reduction=mid, passed=len(before)==6 and max(differences)<0 and mid is not None and mid>=.5)


def pooled(rows):
    rmse = [row["geo"]["rmse_m"] for row in rows]
    return dict(flights=len(rows), usable=sum(len(row["errors"]) for row in rows),
                expected=sum(row["geo"]["expected"] for row in rows),
                within_05_m=sum(r["geo"]["within_05_m"] for r in rows),
                within_1_m=sum(r["geo"]["within_1_m"] for r in rows),
                equal_flight_rmse_m=None if None in rmse else math.sqrt(fmean(x*x for x in rmse)),
                oracle_rmse_m=math.sqrt(fmean(r["oracle_rmse_m"]**2 for r in rows)),
                mean_abs_roll_deg=fmean(abs(r["pose"]["mean_roll_deg"]) for r in rows),
                mean_abs_pitch_deg=fmean(abs(r["pose"]["mean_pitch_deg"]) for r in rows),
                mean_tilt_deg=fmean(r["pose"]["mean_tilt_deg"] for r in rows),
                mean_optical_axis_deg=fmean(r["pose"]["mean_optical_axis_deg"] for r in rows),
                mean_idf1=fmean(r["tracking"]["IDF1"] for r in rows),
                mean_hota=fmean(r["tracking"]["HOTA"] for r in rows))


def summarize(protocol,flights):
    result={}
    for group,transfer in [("passes",False),("transfer",True)]:
        blocks=[(s,d) for s,d,_ in protocol["blocks"] if (d=="two_cars")==transfer]
        if len(blocks)!=(2 if transfer else 6):
            raise ValueError("Missing predeclared block")
        rows={arm:[flights[f"{seed}_{direction}_{arm}"] for seed,direction in blocks] for arm in protocol["arms"]}
        axis="mean_pitch_deg" if transfer else "mean_roll_deg"
        errors={arm:[abs(r["pose"][axis]) for r in items] for arm,items in rows.items()}
        pairs={k:contrast(errors[a],errors[b]) for k,(a,b) in CONTRASTS.items()}
        for k,r in pairs.items():
            if transfer or k not in ("vertical_at_110","delay_on_direct"):
                r.pop("passed")
        dd=[(a-b)-(c-d) for a,b,c,d in zip(errors["vertical_zero"], errors["direct_zero"],
                                             errors["vertical"],errors["direct"],strict=True)]
        result[group]=dict(seeds=[s for s,_ in blocks],axis=axis,abs_mean_errors_deg=errors,
                           contrasts=pairs,interaction_deg=dd,mean_interaction_deg=fmean(dd),
                           outcomes={arm:pooled(items) for arm,items in rows.items()})
    return result


def analyze(root,work,wait):
    plan = snapshot()
    if (load(root/"plan.json")!=plan or load(work/"plan.json")!=plan
            or digest(root/"plan.json")!=digest(work/"plan.json")):
        raise ValueError("Plan changed")
    flights={}
    for i,(name,suite) in enumerate(plan["jobs"].items(),1):
        deadline = time.monotonic()+wait
        while not (work/name/"report.json").is_file():
            if time.monotonic()>=deadline:
                raise RuntimeError(f"Scoring incomplete for {name}")
            time.sleep(5)
        flights[name]=inspect(root,work,plan,name,suite)
        print(f"Checked {i}/{len(plan['jobs'])}: {name}",flush=True)
    if snapshot()!=plan or load(root/"plan.json")!=plan or load(work/"plan.json")!=plan:
        raise ValueError("Study changed during replay")
    for field in ["decoded_pixels_sha256","telemetry_sha256","ulog_sha256"]:
        if len({row[field] for row in flights.values()})!=len(flights):
            raise ValueError("Duplicate input "+field)
    return dict(domain="simulation",plan=plan,plan_sha256=digest(root/"plan.json"),
                angle_columns=["roll","pitch","yaw","down_axis_separation","optical_axis_separation"],
                flights=flights,summary=summarize(plan["protocol"],flights))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--work",type=Path,default=WORK)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--wait",type=int,default=0)
    a=p.parse_args()
    if a.output.exists():
        p.error("Choose a fresh destination")
    result=analyze(a.root,a.work,a.wait)
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
