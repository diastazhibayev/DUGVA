"""Coverage on the same frame/vehicle population, with sequence-wide ID checks."""
from collections import Counter, defaultdict
import math


def unique_mode(counts):
    best = counts.most_common(2)
    if not best or len(best) == 2 and best[0][1] == best[1][1]:
        return None
    return best[0][0]


def stage_metrics(samples):
    by_target, by_id = defaultdict(Counter), defaultdict(Counter)
    rows = [(name, row) for frame in samples for name, row in frame['targets'].items()]
    for name, row in rows:
        tid = row.get('tracking_id')
        if tid is not None:
            by_target[name][tid] += 1
            by_id[tid][name] += 1
    # Only accept mutually dominant IDs. Ties are unresolved, including a 50/50 swap.
    canonical = {name: tid for name, counts in by_target.items()
                 if (tid := unique_mode(counts)) is not None and unique_mode(by_id[tid]) == name}
    raw_available = all(row.get('raw_match') is not None for _, row in rows)
    counts = Counter()
    errors = []
    for name, row in rows:
        tid = row.get('tracking_id')
        identified = tid is not None and canonical.get(name) == tid
        error = row.get('detector_pixel_px4_pose_error_m')
        located = error is not None and math.isfinite(error)
        counts['detection'] += bool(row.get('raw_match'))
        counts['matched_output'] += 'tracking_id' in row
        counts['tracking'] += tid is not None
        counts['consistent_id'] += identified
        counts['geolocation'] += located
        counts['located_without_id'] += located and tid is None
        counts['located_consistent_id'] += located and identified
        if identified and located and row.get('raw_match'):
            errors.append(error)
    counts['end_to_end'] = len(errors)
    total = len(rows)
    return dict(expected=total, canonical_ids=canonical,
                identity_rule='unique reciprocal most frequent matched ID over the flight',
                stages={k: None if not raw_available and k in ('detection','end_to_end')
                        else dict(count=v, coverage=v/total if total else None)
                        for k, v in counts.items()},
                end_to_end_rmse_m=math.sqrt(sum(e*e for e in errors)/len(errors)) if errors else None)
