"""Post-hoc visibility audit of previously missed IDs, without re-running inference."""
import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def describe(rows):
    levels = Counter(r[9] for r in rows)
    if set(levels) - {0, 1, 2}:
        raise ValueError('Unknown occlusion level')
    return dict(ids=sorted({r[1] for r in rows}), boxes=len(rows),
                occlusion={k: levels[k] for k in range(3)},
                truncated=sum(r[8] != 0 for r in rows),
                median_wh=[median(r[i] for r in rows) for i in (4, 5)] if rows else None)


def audit(study, text):
    spec = study['protocol']
    sample = {start + i for start in spec['starts'] for i in range(spec['length'])}
    rows = [tuple(map(int, line.split(',')[:10])) for line in text.splitlines()]
    rows = [r for r in rows if r[0] in sample and r[6] and r[7] in (4, 5, 6, 9)]
    visible = Counter(r[1] for r in rows)
    if (visible != {int(k): v for k, v in study['visible_per_id'].items()}
            or len(rows) != len({r[:2] for r in rows})):
        raise ValueError('Inconsistent visibility counts')
    prior = set(study['prior_never_matched'])
    group = [r for r in rows if r[1] in prior]
    result = dict(all_visible=describe(rows), previously_missed=describe(group), modes={})
    for mode, item in study['results'].items():
        tracked = item['tracker']
        found = set(tracked['recovered_ids'])
        remaining = prior.intersection(visible) - found
        if (found & set(tracked['never_hit']) or not remaining <= set(tracked['never_hit'])
                or not found <= prior.intersection(visible)):
            raise ValueError('Inconsistent ID groups')
        result['modes'][mode] = dict(
            ids_with_some_match=describe([r for r in group if r[1] in found]),
            ids_still_unmatched=describe([r for r in group if r[1] in remaining]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('datasets/mot_holdout.zip'))
    parser.add_argument('--study', type=Path, default=Path('docs/results/mot4k.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    study = json.loads(args.study.read_text())
    with args.archive.open('rb') as f:
        digest = file_digest(f, 'sha256').hexdigest()
    if digest != study['protocol']['archive_sha256']:
        raise ValueError('Archive mismatch')
    sequence = study['protocol']['sequence']
    with ZipFile(args.archive) as z:
        name, = [p for p in z.namelist() if ('/' + p).endswith('/annotations/' + sequence + '.txt')]
        result = audit(study, z.read(name).decode('utf-8-sig'))
    with args.output.open('x') as out:
        json.dump(dict(exploratory=True, sequence=sequence, archive_sha256=digest, **result),
                  out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
