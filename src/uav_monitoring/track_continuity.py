"""Conservative ID recovery and class voting on top of BoT-SORT observations."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import math

import numpy as np

from .trajectory import GeoTrackFilter, local_offset


_ROAD_VEHICLES = {"car", "van", "truck", "bus"}
_PARKED_RADIUS_M = 1.4


@dataclass
class _Track:
    raw_id: int
    timestamp: float
    pixel: np.ndarray
    bbox: dict[str, float]
    ground: tuple[float, float] | None
    pixel_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    ground_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    votes: deque = field(default_factory=lambda: deque(maxlen=12))
    stationary_origin: tuple[float, float] | None = None
    stationary_since: float = 0.

    @property
    def stable_class(self) -> str:
        totals = Counter()
        for name, score in self.votes:
            totals[name] += score
        return totals.most_common(1)[0][0]

    @property
    def parked(self) -> bool:
        return (self.stationary_origin is not None and self.timestamp - self.stationary_since >= 0.8
                and self.stable_class in _ROAD_VEHICLES)


def _ground(target):
    if target["latitude"] is not None:
        return target["latitude"], target["longitude"]
    return None


def _pixel(target):
    anchor = target["geolocation_pixel"]
    return np.array([anchor["u"], anchor["v"]])


def _size(box):
    return math.hypot(box["x2"] - box["x1"], box["y2"] - box["y1"])


def _overlaps(a, b):
    intersection = (max(0., min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
                    * max(0., min(a["y2"], b["y2"]) - max(a["y1"], b["y1"])))
    return intersection > 0.35 * (a["x2"] - a["x1"]) * (a["y2"] - a["y1"])


class TrackContinuity:
    """Assign public IDs, retaining raw classes and detector scores on strong observations."""

    def __init__(self, confidence, road_bearing_deg=None):
        self.confidence = confidence
        self.max_gap = 1.5
        self.prediction_gap = 0.45
        self.parked_gap = 2.5
        self.states: dict[int, _Track] = {}
        self.geo_filter = GeoTrackFilter(max_gap_s=self.max_gap)
        self.next_id = 1
        self.road_axis = None
        if road_bearing_deg is not None:
            angle = math.radians(road_bearing_deg)
            self.road_axis = np.array([math.sin(angle), math.cos(angle)])

    def _score(self, state, target, timestamp):
        age = timestamp - state.timestamp
        old_class, new_class = state.stable_class, target["class"]
        if old_class != new_class and not {old_class, new_class} <= _ROAD_VEHICLES:
            return math.inf

        ratio = _size(target["bbox"]) / max(1., _size(state.bbox))
        if not 0.58 <= ratio <= 1.72:
            return math.inf
        point = _ground(target)
        axis = None
        if point is not None and state.ground is not None:
            delta = local_offset(*point, state.ground)
            velocity = state.ground_velocity
            tolerance = 2.5 + 2.0 * age
            if self.road_axis is not None and np.linalg.norm(velocity) >= 1.5:
                direction = velocity / np.linalg.norm(velocity)
                if abs(float(direction @ self.road_axis)) >= 0.85:
                    axis = self.road_axis
        elif age <= 0.5:
            delta = _pixel(target) - state.pixel
            velocity = state.pixel_velocity
            tolerance = max(9., 0.40 * _size(state.bbox)) * (1.0 + age)
        else:
            return math.inf

        move_error = delta - velocity * age
        # A motion hypothesis and a stopped hypothesis share the same uncertainty.
        # The road direction gives a small cost to lateral deviation when aligned.
        moving = np.linalg.norm(move_error) / tolerance
        stopped = np.linalg.norm(delta) / tolerance + 0.20
        if axis is not None:
            lateral_axis = np.array([-axis[1], axis[0]])
            moving += 0.30 * abs(float(delta @ lateral_axis)) / tolerance
            stopped += 0.30 * abs(float(delta @ lateral_axis)) / tolerance
        score = min(moving, stopped) + 0.16 * abs(math.log(ratio))
        return float(score)

    def _observe(self, track_id, target, timestamp):
        raw_id = target["tracking_id"]
        ground = _ground(target)
        pixel = _pixel(target)
        state = self.states.get(track_id)
        if state is None:
            state = self.states[track_id] = _Track(raw_id, timestamp, pixel, target["bbox"], ground)
        age = timestamp - state.timestamp
        if age > 0.0:
            state.pixel_velocity = 0.5 * state.pixel_velocity + 0.5 * (pixel - state.pixel) / age
        if ground is not None:
            filtered = self.geo_filter.update(track_id, timestamp, *ground)
            state.ground_velocity = np.array([filtered["east_velocity_m_s"], filtered["north_velocity_m_s"]])
        if (ground is None or state.stationary_origin is None or age > 0.5
                or np.linalg.norm(local_offset(*ground, state.stationary_origin)) > _PARKED_RADIUS_M):
            state.stationary_origin = ground
            state.stationary_since = timestamp
        state.raw_id = raw_id
        state.timestamp = timestamp
        state.pixel = pixel
        state.bbox = target["bbox"]
        state.ground = ground
        state.votes.append((target["class"], target["confidence"]))
        target["raw_tracking_id"] = raw_id
        target["tracking_id"] = track_id
        target["stable_class"] = state.stable_class

    def update(self, targets, timestamp, *, project=None):
        """Return strong observations, weak observations and predictions in distinct lists."""
        self.states = {key: state for key, state in self.states.items()
                       if 0 <= timestamp - state.timestamp <= (self.parked_gap if state.parked else self.max_gap)}
        self.geo_filter.prune(timestamp)
        strong = [t for t in targets if t["confidence"] >= self.confidence]
        strong_ids = {t["tracking_id"] for t in strong}
        current = {state.raw_id: key for key, state in self.states.items()}
        candidates = {}
        for i, target in enumerate(strong):
            raw_id = target["tracking_id"]
            if raw_id is None or raw_id in current:
                continue
            for track_id, state in self.states.items():
                if state.raw_id in strong_ids or len(state.votes) < 3 or timestamp - state.timestamp > self.max_gap:
                    continue
                score = self._score(state, target, timestamp)
                if score <= 1.0:
                    candidates[i, track_id] = score

        recovered = {}
        for (i, track_id), score in candidates.items():
            # Require a clear preference on both sides. Ties leave both IDs alone.
            if all(score + 0.22 <= other_score
                   for (other_i, other_track), other_score in candidates.items()
                   if (i, track_id) != (other_i, other_track)
                   and (i == other_i or track_id == other_track)):
                recovered[i] = track_id

        seen = set()
        for i, target in enumerate(strong):
            raw_id = target["tracking_id"]
            if raw_id is None:
                continue
            track_id = current.get(raw_id, recovered.get(i))
            if track_id is None or track_id in seen:
                track_id = self.next_id
                self.next_id += 1
            self._observe(track_id, target, timestamp)
            seen.add(track_id)

        ambiguous = {track_id for i, track_id in candidates if recovered.get(i) != track_id}
        weak, predicted = [], []
        low_score = [target for target in targets if target["confidence"] < self.confidence]
        by_raw = {target["tracking_id"]: target for target in low_score if target["tracking_id"] is not None}
        parked_fallbacks = self._parked_fallbacks(low_score, strong, seen | ambiguous)
        for track_id, state in self.states.items():
            age = timestamp - state.timestamp
            if track_id in seen or track_id in ambiguous or len(state.votes) < 3:
                continue
            target = by_raw.get(state.raw_id)
            matched_by = "tracker"
            if target is None or age > self.prediction_gap or self._score(state, target, timestamp) > 0.72:
                target = parked_fallbacks.get(track_id)
                matched_by = "parked_position"
            if target is not None:
                weak.append(dict(tracking_id=track_id, raw_tracking_id=target["tracking_id"],
                                 stable_class=state.stable_class, raw_class=target["class"],
                                 confidence=target["confidence"], bbox=target["bbox"], matched_by=matched_by))
                continue
            if age > self.prediction_gap:
                continue

            # Project the ground forecast with the current camera pose when available.
            offset = state.pixel_velocity * min(age, 0.25)
            if project is not None and state.ground is not None:
                try:
                    offset = np.array(project(state.ground, state.ground_velocity * min(age, 0.25))) - state.pixel
                except ValueError:
                    continue
            dx, dy = (float(v) for v in offset)
            box = {key: value + (dx if key.startswith("x") else dy)
                   for key, value in state.bbox.items()}
            predicted.append(dict(tracking_id=track_id, stable_class=state.stable_class,
                                  bbox=box, age_s=age))
        return strong, weak, predicted

    def _parked_fallbacks(self, low_score, strong, excluded):
        parked = {key: state for key, state in self.states.items()
                  if key not in excluded and state.parked}
        matches = {}
        for target in low_score:
            ground = _ground(target)
            if (target["tracking_id"] is not None or ground is None
                    or any(_overlaps(target["bbox"], t["bbox"]) for t in strong)):
                continue
            eligible = []
            for key, state in parked.items():
                ratio = _size(target["bbox"]) / max(1., _size(state.bbox))
                if (state.stable_class == target["class"] and 0.58 <= ratio <= 1.72
                        and np.linalg.norm(local_offset(*ground, state.stationary_origin)) <= _PARKED_RADIUS_M):
                    eligible.append(key)
            if len(eligible) == 1:
                key = eligible[0]
                previous = matches.get(key)
                if previous is None or target["confidence"] > previous["confidence"]:
                    matches[key] = target
        return matches


def annotate_continuity(cv2, image, strong, weak, predicted):
    """Draw measured boxes solid and predicted boxes dashed."""
    view = image.copy()
    height, width = view.shape[:2]
    for items, color, status in ((strong, (205, 220, 0), ""), (weak, (30, 200, 255), " weak"),
                                 (predicted, (45, 170, 255), " predicted")):
        for target in items:
            box = target["bbox"]
            if box["x2"] < 0 or box["x1"] >= width or box["y2"] < 0 or box["y1"] >= height:
                continue
            x1, x2 = (min(width - 1, max(0, round(box[k]))) for k in ("x1", "x2"))
            y1, y2 = (min(height - 1, max(0, round(box[k]))) for k in ("y1", "y2"))
            if status == " predicted":
                for x in range(x1, x2 + 1, 10):
                    cv2.line(view, (x, y1), (min(x + 4, x2), y1), color, 2)
                    cv2.line(view, (x, y2), (min(x + 4, x2), y2), color, 2)
                for y in range(y1, y2 + 1, 10):
                    cv2.line(view, (x1, y), (x1, min(y + 4, y2)), color, 2)
                    cv2.line(view, (x2, y), (x2, min(y + 4, y2)), color, 2)
            else:
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            track_id = target["tracking_id"]
            label = f"id:{track_id} " if track_id is not None else ""
            label += target.get("stable_class") or target["class"]
            if "confidence" in target:
                raw_class = target.get("class", target.get("raw_class"))
                if raw_class != target.get("stable_class", raw_class):
                    label += f" (raw {raw_class})"
                label += f" {target['confidence']:.2f}"
            cv2.putText(view, label + status, (x1, max(12, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, label + status, (x1, max(12, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.49, color, 1, cv2.LINE_AA)
    return view
