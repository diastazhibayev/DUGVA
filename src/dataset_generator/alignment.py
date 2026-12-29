"""Bounded source-time interpolation. Resets are fatal, not sorted away."""
from bisect import bisect_left
import math
import numpy as np
from uav_monitoring.synchronization import slerp


def interpolate(samples, timestamp, max_gap, quaternion=False):
    if not math.isfinite(timestamp) or not math.isfinite(max_gap) or max_gap <= 0:
        raise ValueError('Invalid interpolation parameters')
    if not samples:
        raise LookupError('missing stream')
    times = [s[0] for s in samples]
    if any(not math.isfinite(t) for t in times) or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('non-increasing source timestamps: reset or duplicate')
    i = bisect_left(times, timestamp)
    # Integer microseconds/nanoseconds converted by different scales can land
    # a few ulps on opposite sides of the same endpoint.
    if i > 0 and abs(times[i-1]-timestamp) < 1e-8:
        i -= 1
    if i < len(times) and abs(times[i]-timestamp) < 1e-8:
        value=np.asarray(samples[i][1],dtype=float)
        if not np.all(np.isfinite(value)): raise ValueError('Nonfinite source measurement')
        if quaternion: value=slerp(value,value,0)
        return value, 0.0
    if i == 0 or i == len(times):
        raise LookupError('outside stream coverage; extrapolation forbidden')
    gap = times[i]-times[i-1]
    if gap > max_gap:
        raise LookupError(f'bracket interval {gap:.6f}s exceeds {max_gap}s')
    f = (timestamp-times[i-1])/gap
    a, b = samples[i-1][1], samples[i][1]
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)): raise ValueError('Nonfinite source measurement')
    return (slerp(a, b, f) if quaternion else np.asarray(a)+(np.asarray(b)-a)*f), gap


def align(frames, raw, max_gap, shift_s=0):
    streams = {'LOCAL_POSITION_NED': [], 'ATTITUDE_QUATERNION': []}
    odometry = [row for row in raw if row['type'] == 'ODOMETRY']
    source = 'ODOMETRY.timestamp_sample' if odometry else 'legacy_publication_time'
    source_error = None
    if odometry:
        times = [row['source_timestamp_s']+shift_s for row in odometry]
        selected=odometry
        if frames:
            first=bisect_left(times,float(frames[0]['capture_sim_s']))
            last=bisect_left(times,float(frames[-1]['capture_sim_s']))
            selected=odometry[max(0,first-1):last+1]
        resets = {row['message'].get('reset_counter', 0) for row in selected}
        if len(resets) != 1:
            source_error = 'Estimator reset; new capture required'
        for row in odometry:
            msg = row['message']
            if msg.get('frame_id') != 1:
                source_error = 'ODOMETRY pose frame must be LOCAL_NED'
            t = row['source_timestamp_s'] + shift_s
            streams['LOCAL_POSITION_NED'].append((t, [msg[k] for k in ('x','y','z')]))
            streams['ATTITUDE_QUATERNION'].append((t, msg['q']))
    for row in raw:
        kind, msg = row['type'], row['message']
        if odometry or kind not in streams:
            continue
        value = [msg[k] for k in (('x','y','z') if kind == 'LOCAL_POSITION_NED' else ('q1','q2','q3','q4'))]
        streams[kind].append((row['source_timestamp_s'] + shift_s, value))
    results = []
    for frame in frames:
        row = {'frame_id': frame['frame_id'], 'timestamp': float(frame['capture_sim_s']),
               'valid': False, 'reason': '', 'position_gap_s': '', 'attitude_gap_s': '',
               'pose_time_source': source}
        try:
            if source_error: raise ValueError(source_error)
            p, pg = interpolate(streams['LOCAL_POSITION_NED'], row['timestamp'], max_gap)
            q, qg = interpolate(streams['ATTITUDE_QUATERNION'], row['timestamp'], max_gap, True)
            row.update(zip(('north_m','east_m','down_m'), map(float, p)))
            row.update(zip(('qw','qx','qy','qz'), map(float, q)))
            row.update(valid=True, position_gap_s=pg, attitude_gap_s=qg)
        except (LookupError, ValueError) as exc:
            row['reason'] = str(exc)
        results.append(row)
    return results
