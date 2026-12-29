"""Measure the actual offline review layers. Keep all model outputs until scoring."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from uav_events.review import DEFAULT_RUN, ReviewRecording

LAYER_KEYS = {'raw': None, 'raised': 'alternative', 'refined': 'refined', 'limited': 'limited'}
THRESHOLDS = (.5, 1, 2)


class Match(NamedTuple):
    key: tuple
    valid: bool
    errors: dict
    moving: bool
    moving_step: bool
    flag: str | None


class Scores(NamedTuple):
    references: dict
    outputs: int
    flagged_all: int
    matches: list
    unmatched: list


def p95(values):
    if not values:
        return None
    data = sorted(values)
    position = .95 * (len(data)-1)
    low = math.floor(position)
    return data[low] + (data[math.ceil(position)]-data[low]) * (position-low)


def compare(clip, evaluated):
    """Fixed associations: no rematching, rerunning tracking or retuning scores."""
    references, counted = {}, set()
    matches, unmatched = [], []
    previous = {}
    if evaluated["id"] != clip.meta["source_id"]:
        raise ValueError("Different clip names")
    for frame, truth in zip(clip.frames, evaluated["frames"], strict=True):
        if (frame["frame_id"],frame["source_id"]) != (truth["id"],truth["source_id"]):
            raise ValueError("Scoring frame keys disagree")
        targets = {t['tracking_id']:t for t in frame['targets']}
        if None in targets or len(targets) != len(frame['targets']):
            raise ValueError("Scoring requires unique non-null AGI track IDs")
        prefix = evaluated["id"], truth["id"], truth["source_id"]
        for ref in truth["ref_boxes"]:
            reference = (*prefix, ref["id"])
            if reference in references:
                raise ValueError("Repeated eligible reference")
            references[reference] = ref["x"], ref["y"], ref["moving"]
        following = {}
        for p in truth["points"]:
            t = targets.pop(p["id"])
            if ([t["bbox"][k] for k in ("x1","y1","x2","y2")] != p["bbox"] or t["class"] != p["cls"]
                    or t["confidence"] != p["confidence"] or
                    (t["local_x_m"],t["local_y_m"]) != (p["x"],p["y"])):
                raise ValueError("Input to scoring differs from the original observation")
            flag = t.get("review_flag")
            if p.get('ref_id') is None:
                unmatched.append(flag)
                continue
            reference = (*prefix, p["ref_id"])
            if reference in counted or references.get(reference) != (p["ref_x"], p["ref_y"], p["moving"]):
                raise ValueError("Repeated or inconsistent reference match")
            counted.add(reference)
            key = p["id"], p["ref_id"]
            errors = {}
            prev = previous.get(key)
            following[key] = {"moving": p["moving"]}
            for label, field in LAYER_KEYS.items():
                pos = t if field is None else t[field]
                residual = (pos['local_x_m']-p['ref_x'],pos['local_y_m']-p['ref_y'])
                step = math.dist(residual,prev[label]) if prev else None
                errors[label] = (math.hypot(*residual),step)
                following[key][label] = residual
            ok = bool(p["raw_match"] and p["consistent"])
            if (ok and errors["raw"][0]<=2) != bool(p["strict"]):
                raise ValueError("Raw criterion differs from archived assignment")
            moving_step = bool(prev and prev['moving'] and p['moving'])
            matches.append(Match(reference, ok, errors, p['moving'], moving_step, flag))
        previous = following
    summary = evaluated['summary']
    if (sum(r.valid and r.errors['raw'][0] <= 2 for r in matches) != summary['n_strict']
            or len(references) != summary['n_ref']
            or sum(v[2] for v in references.values()) != summary['moving']['n_ref']
            or len(matches) != summary['n_pairs']
            or len(matches) + len(unmatched) != summary['n_pred']):
        raise ValueError("Mismatch in archived denominators or assignments")
    return Scores(references, clip.meta['summary']['observations'],
                  clip.meta['quality']['flagged'], matches, unmatched)


def rmse(values):
    return math.sqrt(math.fsum(d*d for d in values)/len(values)) if values else None


def summarize(groups):
    total = sum(len(g.references) for g in groups)
    moving_total = sum(v[2] for g in groups for v in g.references.values())
    observations = sum(g.outputs for g in groups)
    pairs = [p for g in groups for p in g.matches]
    unmatched = [flag for g in groups for flag in g.unmatched]
    stats = dict(eligible=total, moving_eligible=moving_total, output_boxes=observations,
                 unscored=observations-len(pairs)-len(unmatched),
                 matched=len(pairs), unmatched=len(unmatched),
                 flagged_all=sum(g.flagged_all for g in groups),
                 hidden_matched=sum(bool(r.flag) for r in pairs),
                 hidden_unmatched=sum(bool(f) for f in unmatched))
    stats['hidden_unscored'] = stats['flagged_all'] - stats['hidden_matched'] - stats['hidden_unmatched']
    if not 0 <= stats['hidden_unscored'] <= stats['unscored']:
        raise ValueError("Invalid mask counts")
    for label in LAYER_KEYS:
        layer = {}
        for group in ('all','moving'):
            selected = [r for r in pairs if group=='all' or r.moving]
            distance = [r.errors[label][0] for r in selected]
            steps = [r.errors[label][1] for r in selected
                     if r.errors[label][1] is not None and (group=='all' or r.moving_step)]
            layer[group] = dict(eligible=total if group=='all' else moving_total,
                matched=len(distance), steps=len(steps), rmse_m=rmse(distance),
                p95_m=p95(distance), step_p95_m=p95(steps), step_over_half_m=sum(t>.5 for t in steps))
        for limit in THRESHOLDS:
            passed = [r for r in pairs if r.valid and r.errors[label][0]<=limit]
            layer[f'pass_{limit}m'] = len(passed)
            layer[f'visible_pass_{limit}m'] = sum(r.flag is None for r in passed)
            layer['moving'][f'pass_{limit}m'] = sum(r.moving for r in passed)
            layer['moving'][f'visible_pass_{limit}m'] = sum(r.moving and r.flag is None for r in passed)
        stats[label] = layer
    return stats


def paired(base, shared):
    """Use reference keys, since detector suppression can change every predicted ID."""
    def index(groups):
        refs = {k: v for g in groups for k,v in g.references.items()}
        if len(refs) != sum(len(g.references) for g in groups):
            raise ValueError("Duplicate reference across clips")
        return refs, {r.key: r for g in groups for r in g.matches}
    refs, a = index(base)
    other, b = index(shared)
    if other != refs:
        raise ValueError("Base and shared NMS require identical reference opportunities")

    def counts(x, y):
        return dict(both=len(x & y), only_base=len(x - y), only_shared=len(y - x),
                    neither=len(refs) - len(x | y))

    common = a.keys() & b.keys()
    valid = {k for k in common if a[k].valid and b[k].valid}
    out = dict(eligible=len(refs), matched=counts(a.keys(), b.keys()), common_valid=len(valid))
    for layer in ('raw','refined'):
        row = {}
        for name, keys in (('common_matched',common), ('common_valid',valid)):
            row[name] = dict(n=len(keys), base_rmse_m=rmse([a[k].errors[layer][0] for k in keys]),
                             shared_rmse_m=rmse([b[k].errors[layer][0] for k in keys]))
        for limit in THRESHOLDS:
            left, right = [{k for k,r in stream.items() if r.valid and r.errors[layer][0] <= limit}
                           for stream in (a,b)]
            row[f'pass_{limit}m'] = counts(left, right)
            row[f'visible_pass_{limit}m'] = counts({k for k in left if a[k].flag is None},
                                                  {k for k in right if b[k].flag is None})
        out[layer] = row
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--include-shared-1280', action='store_true',
                        help='Also evaluate existing 1280 px class-agnostic NMS outputs')
    args=parser.parse_args()
    hashes={}
    def load(path):
        data=path.read_bytes()
        hashes[path.relative_to(DEFAULT_RUN).as_posix()] = sha256(data).hexdigest()
        return json.loads(data)

    out = dict(notes=[
        "One junction, supplied calibration. Camera views and sizes overlap. Previously explored data.",
        "Intervals 1 and 2 for development, 3 and 4 for diagnostics. Fixed height selected after comparison.",
        "Only projected tracks enter review. Labels are opened after enhancement.",
        "Limited caps the horizontal correction at 0.25 m before smoothing. Explored after a moving 1 m regression.",
        "Only review_flag is hidden in the visibility analysis. Persistent edge tracks remain visible.",
        "Position and step errors use all original matches, including flagged boxes.",
        "Steps compare consecutive displacements of the same track/reference pair at 10 Hz.",
        "Moving steps require reference speeds of at least 2 m/s at both endpoints.",
        "flagged_all counts all suggestions in the viewer. hidden_unscored have no evaluation match decision.",
        "Success requires detector and track matches, assigned ID and distance within the limit.",
        "Visible pass counts also exclude flagged boxes. Eligible denominator is unchanged.",
        "Shared NMS is a separate inference run and has its own assignments.",
        "Paired base/shared results use clip, frame, source ID and reference ID at one input size.",
        "Common matched RMSE uses both tracker matches. Common valid also requires raw matches and consistent identities in both runs. Neither applies a distance cutoff."],
        input_sha256=hashes, results={}, paired={})
    base_groups = {}
    for size,shared in [(960,False),(960,True),(1280,False),(1280,True)]:
        if size == 1280 and shared and not args.include_shared_1280:
            continue
        root = DEFAULT_RUN/f'nms_{size}' if shared else DEFAULT_RUN
        tag = str(size)+('_shared_nms' if shared else '')
        groups = defaultdict(list)
        for name in ['cam3_1','cam3_2','cam4_2','cam3_3','cam3_4','cam4_3','cam4_4']:
            frames=load(root/f'projected_{size}/{name}.json')['frames']
            clip=ReviewRecording(root.resolve(),name,size,frames,quality=True)
            truth=load(root/f'evaluated_{size}/{name}.json')
            record=compare(clip,truth)
            split='development' if name[-1] in '12' else 'later'
            for key in (name,split+'_'+name[:4],split):
                groups[key].append(record)
        out['results'][tag]={k:summarize(g) for k,g in groups.items()}
        if shared:
            out['paired'][str(size)] = {k:paired(base_groups[k],g) for k,g in groups.items()}
            base_groups = {}
        else:
            base_groups = groups
        print(tag)
        for name in ('later_cam3','later_cam4','later'):
            row=out['results'][tag][name]
            print(name, row['eligible'],row['matched'],row['unmatched'],row['hidden_unmatched'],row['hidden_matched'])
            for layer in LAYER_KEYS:
                v=row[layer]
                print(layer,*(round(v['all'][k],4) for k in ('rmse_m','step_p95_m','step_over_half_m')),
                      *(v[f'pass_{n}m'] for n in THRESHOLDS),v['visible_pass_2m'])
    if args.output:
        args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
