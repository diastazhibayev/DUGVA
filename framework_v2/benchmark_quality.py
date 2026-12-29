"""Compare saved-vision replay sinks with identical predictions at 960 and 1280."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from uav_events.review_replay import Camera, DEFAULT_CAMERAS, project_clip, _compare
from uav_events.review import DEFAULT_RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    cases = {}
    for size, name in [(960,'cam3_3'),(1280,'cam4_4')]:
        agent = int(name[3])
        camera = Camera(json.loads((DEFAULT_CAMERAS/f'camera_{agent}.json').read_bytes()),agent)
        data = json.loads((DEFAULT_RUN/f'vision_{size}/{name}.json').read_bytes())
        baseline = json.loads((DEFAULT_RUN/f'projected_{size}/{name}.json').read_bytes())['frames']
        meta = dict(run_id=f'agi_review_{size}',source_id=name)
        trials = []
        # Alternating paired order, one untimed warm-up per sink.
        for n, storage in enumerate(['memory','sqlite','sqlite','memory','memory','sqlite','sqlite','memory']):
            start=perf_counter()
            result,frames=project_clip(data,camera,meta,storage=storage)
            elapsed=perf_counter()-start
            test=_compare(frames,baseline)
            digest = hashlib.sha256(json.dumps(frames, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if n == 0:
                expected = digest, result['stats']['prediction_sha256']
            if (digest,result['stats']['prediction_sha256']) != expected:
                raise ValueError('Replay outputs differ')
            if n >= 2:
                trials.append(dict(storage=storage,seconds=elapsed,fps=len(frames)/elapsed))
        cases[f'{size}_{name}']=dict(frames=len(frames), **test, output_sha256=expected[0],
                                     predictions_sha256=expected[1],trials=trials,median_fps={
            method:statistics.median(x['fps'] for x in trials if x['storage']==method)
            for method in ['memory','sqlite']})
    out=json.dumps(cases,indent=2,allow_nan=False)
    print(out)
    if args.output:
        args.output.write_text(out+'\n', encoding='utf8')


if __name__=='__main__':
    main()
