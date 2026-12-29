"""Bounded image/pose pairing on source time, independent of delivery order.

Call under the recorder lock. Every accepted frame produces exactly one result,
including explicit unavailable results on timeout, reset or a missing stream.
"""
from collections import deque
from bisect import bisect_left
import time
import math
from .alignment import align


class LivePairer:
    def __init__(self, emit, max_gap_s=.04, max_wait_s=.5, clock=time.monotonic):
        if not all(math.isfinite(v) and v > 0 for v in (max_gap_s,max_wait_s)):
            raise ValueError('Synchronization limits must be positive')
        self.emit, self.max_gap, self.max_wait, self.clock = emit, max_gap_s, max_wait_s, clock
        self.poses = deque(maxlen=2000)
        self.pending = deque()
        self.error = None
        self.last_frame = None

    def pose(self, row):
        if row['type'] != 'ODOMETRY': return
        if self.poses:
            if row['source_timestamp_s'] <= self.poses[-1]['source_timestamp_s']:
                self.error = 'Non-increasing odometry sample time; new capture required'
            if row['message'].get('reset_counter', 0) != self.poses[-1]['message'].get('reset_counter', 0):
                if self.last_frame is None:
                    # PX4 initializes/rebases its estimate during takeoff.
                    # No captured image may span that estimator epoch.
                    self.poses.clear()
                else:
                    self.error = 'Estimator reset; new capture required'
        self.poses.append(row)
        self.poll()

    def frame(self, row):
        t = float(row['capture_sim_s'])
        if self.last_frame is not None and t <= self.last_frame:
            self.error = 'Non-increasing image time; new capture required'
        self.last_frame = t
        self.pending.append(row)
        # Bound memory even when a synthetic/failed clock never advances.
        if len(self.pending) > 256:
            self._emit(self.pending.popleft(), None, 'Synchronization queue overflow')
        self.poll()

    def _emit(self, frame, pose, reason=''):
        now = self.clock()
        row = dict(pose or {}, frame_id=frame['frame_id'], filename=frame['filename'],
                   timestamp=float(frame['capture_sim_s']), paired_monotonic_s=now,
                   image_received_monotonic_s=frame['received_monotonic_s'],
                   pairing_wait_wall_s=now-frame['received_monotonic_s'])
        if reason: row.update(valid=False, reason=reason)
        if pose and pose['valid']:
            t = row['timestamp']
            before = max((p for p in self.poses if p['source_timestamp_s'] <= t+1e-8),
                         key=lambda p: p['source_timestamp_s'])
            after = min((p for p in self.poses if p['source_timestamp_s'] >= t-1e-8),
                        key=lambda p: p['source_timestamp_s'])
            row.update(sample_before_s=before['source_timestamp_s'], sample_after_s=after['source_timestamp_s'],
                       nearest_sample_delta_s=min(abs(t-before['source_timestamp_s']), abs(after['source_timestamp_s']-t)),
                       latest_endpoint_arrival_delta_wall_s=max(before['received_monotonic_s'], after['received_monotonic_s'])-frame['received_monotonic_s'])
        self.emit(row)

    def poll(self, closing=False):
        while self.pending:
            frame = self.pending[0]
            expired = self.clock()-frame['received_monotonic_s'] >= self.max_wait
            if self.error or expired:
                self._emit(self.pending.popleft(), None, self.error or 'Telemetry pairing deadline exceeded')
                continue
            t = float(frame['capture_sim_s'])
            if not self.poses or self.poses[-1]['source_timestamp_s'] < t-1e-8:
                if closing:
                    self._emit(self.pending.popleft(), None, 'Missing bracketing telemetry at shutdown')
                    continue
                break
            samples=list(self.poses)
            i=bisect_left([p['source_timestamp_s'] for p in samples],t)
            # The receiver already checks ordering/reset continuity. Evaluate
            # just this frame's bracket instead of copying/validating 2000 poses.
            bracket=samples[max(0,i-1):i+1]
            pose = align([frame], bracket, self.max_gap)[0]
            self._emit(self.pending.popleft(), pose)
