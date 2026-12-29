"""Tracker-only factorial replay on a frozen VisDrone MOT detector cache."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import yaml

from scripts.evaluate_tracking import PROFILE, annotations, metrics, replay


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def variants():
    profile = yaml.safe_load(PROFILE.with_name('botsort_motion.yaml').read_text())
    common = {k: profile[k] for k in ('track_high_thresh', 'track_low_thresh',
                                       'new_track_thresh', 'track_buffer', 'match_thresh', 'fuse_score')}
    result = {'byte': dict(common, tracker_type='bytetrack', with_reid=False)}
    for name, reid, gmc in [('motion', False, False), ('gmc', False, True),
                            ('reid', True, False), ('both', True, True)]:
        result[name] = dict(profile, with_reid=reid, gmc_method='sparseOptFlow' if gmc else None)
    return result


def validate_cache(source, archive_hash, weights_hash, imgsz):
    for key, expected in dict(archive_sha256=archive_hash, weights_sha256=weights_hash,
                              imgsz=imgsz, confidence=.1, nms_iou=.7).items():
        if source.get(key) != expected:
            raise ValueError(f'Incompatible cache for {key}: expected {expected}')
    if not source.get('sequences'):
        raise ValueError('Empty cache')


def timing(values):
    return dict(frames=len(values), mean_ms=float(np.mean(values)),
                p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                fps=1000 / float(np.mean(values)))


def contrasts(results):
    """Absolute changes in fractions. Estimate both conditional effects and interaction."""
    if results['motion']['IDF1'] is None:
        return {}
    pairs = dict(reid_given_no_gmc=('reid', 'motion'), reid_given_gmc=('both', 'gmc'),
                 gmc_given_no_reid=('gmc', 'motion'), gmc_given_reid=('both', 'reid'),
                 motion_minus_byte=('motion', 'byte'))
    changes = {key: {k: results[left][k]-results[right][k] for k in ('IDF1', 'HOTA', 'IDSW', 'Frag')}
               for key, (left, right) in pairs.items()}
    changes['interaction'] = {k: v-changes['reid_given_no_gmc'][k]
                              for k, v in changes['reid_given_gmc'].items()}
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'model', 'cache', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(2)
    source = json.loads((args.cache/'report.json').read_text())
    archive_hash, weights_hash = digest(args.archive), digest(args.model)
    validate_cache(source, archive_hash, weights_hash, args.imgsz)
    profiles = variants()
    report = dict(archive_sha256=archive_hash, weights_sha256=weights_hash,
                  cache_report_sha256=digest(args.cache/'report.json'), imgsz=args.imgsz,
                  confidence=source['confidence'], nms_iou=source['nms_iou'],
                  versions={p: version(p) for p in ['torch', 'ultralytics', 'trackeval', 'numpy']},
                  opencv=cv2.__version__, profiles=profiles, sequences={}, complete=False)
    args.output.mkdir(parents=True)
    with zipfile.ZipFile(args.archive) as archive:
        files = archive.namelist()
        for name, previous in source['sequences'].items():
            folder = args.cache/name
            annotation, = [p for p in files if ('/annotations/'+name+'.txt') in '/'+p and p.endswith('.txt')]
            paths = sorted(p for p in files if '/sequences/'+name+'/' in '/'+p and p.endswith('.jpg'))
            if not paths or [int(Path(p).stem) for p in paths] != list(range(1, len(paths)+1)):
                raise ValueError('Missing or unordered frames')
            truth, regions = annotations(archive.read(annotation).decode('utf-8-sig'), len(paths))
            predictions_dir = args.output/name
            predictions_dir.mkdir()
            results = {}
            for key, profile in profiles.items():
                samples = []
                frames = replay(archive, paths, folder, profile, profile['with_reid'],
                                floor=.10, update_ms=samples)
                result = metrics(truth, regions, frames)
                if key == 'gmc' and 'weak' in previous:
                    for metric in ('IDF1', 'HOTA', 'CLR_FP', 'frames'):
                        if result[metric] != previous['weak'][metric]:
                            raise ValueError(f'Baseline replay differs for {name} {metric}')
                result['update'] = timing(samples)
                results[key] = result
                (predictions_dir/(key+'.json')).write_text(json.dumps(frames, allow_nan=False))
                print(name, key, result['IDF1'], result['HOTA'], result['update']['mean_ms'], flush=True)
            report['sequences'][name] = dict(cache_sha256=digest(folder/'detections.zip'),
                                              results=results, contrasts=contrasts(results))
            report['complete'] = len(report['sequences']) == len(source['sequences'])
            (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
