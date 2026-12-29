"""Build the offline comparison page. Only the preview videos are reduced to 960x540."""
import argparse
import json
from pathlib import Path
import shutil

from scripts.blender_sweep_report import PLAN, ROOT, digest, read, rows

OUT = Path('deliverables/Simulation_V2_Sweep')
TEMPLATE = Path(__file__).with_name('blender_sweep_view.html')


def playback(root, row):
    name = row['id']
    folder = root/name
    r = read(folder/'report.json')
    meta = read(root/'clips'/f'{name}.json')
    if (r['condition'] != row or r['truth_sha256'] != meta['truth_sha256']
            or r['truth_sha256'] != digest(folder/'truth.jsonl')
            or r['predictions_sha256'] != digest(folder/'targets.jsonl')
            or digest(root/'clips'/f'{name}.mp4') != meta['sha256']):
        raise ValueError(f'Mismatched preview and report for {name}')
    frames = []
    def box(values, label):
        return [*(round(x, 1) for x in values), label]
    for i, (label, pred) in enumerate(zip(rows(folder/'truth.jsonl'), rows(folder/'targets.jsonl'), strict=True)):
        if label['frame_id'] != i or pred['frame_id'] != i:
            raise ValueError('Mismatched frame order')
        truth = [box(xyxy, car) for car, xyxy in label['boxes'].items()]
        raw = [box(obj['bbox'], f"{obj['category']} {obj['confidence']:.2f}") for obj in pred['detector_boxes']]
        tracks = [box([t['bbox'][k] for k in ('x1', 'y1', 'x2', 'y2')],
                      t['class']+(' #'+str(t['tracking_id']) if t['tracking_id'] is not None else ''))
                  for t in pred['targets']]
        frames.append([truth, raw, tracks])
    d, t, g = r['detection'], r['tracking'], r['geo']
    return dict(seed=row['seed'], frames=frames, total=r['opportunities'], tp=d['tp'], fp=d['fp'],
                other=d['other_vehicle_predictions'], idf1=t['IDF1'], hota=t['HOTA'], swaps=t['IDSW'],
                accepted=r['usable'], rmse=g['rmse_m'], p95=g['p95_m'], within=g['within_1_m'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--preview', action='store_true', help='Build only complete comparisons during rendering')
    args = parser.parse_args()
    if args.preview and args.out == OUT:
        parser.error('Pass a separate --out directory when previewing partial results')
    plan = read(PLAN)
    data = dict(groups=plan['contrasts'], n=plan['frames'], fps=plan['fps'], start=plan['first_frame'], runs={})
    dest = args.out/'clips'
    dest.mkdir(exist_ok=True, parents=True)
    for row in plan['runs']:
        name = row['id']
        if args.preview and not ((args.root/name/'report.json').exists() and (args.root/'clips'/f'{name}.json').exists()):
            continue
        data['runs'][name] = playback(args.root, row)
        shutil.copyfile(args.root/'clips'/f'{name}.mp4', dest/f'{name}.mp4')
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    html = TEMPLATE.read_text(encoding='utf8').replace('/* DATA */null', payload)
    (args.out/'Explore.html').write_text(html, encoding='utf8')
    print('Sequences:', len(data['runs']))


if __name__ == '__main__':
    main()
