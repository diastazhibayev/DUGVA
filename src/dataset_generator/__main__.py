import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from .common import write_json


def main():
    parser=argparse.ArgumentParser(description='Gazebo Harmonic / PX4 simulation-time datasets')
    sub=parser.add_subparsers(dest='command',required=True)
    doctor=sub.add_parser('doctor'); doctor.add_argument('--px4-root',type=Path,default=Path('/home/dias/PX4-Autopilot')); doctor.add_argument('--output',type=Path)
    run=sub.add_parser('run'); run.add_argument('--suite',type=Path,default=Path('configs/dataset_suite.yaml'))
    run.add_argument('--profile',choices=['low','balanced','quality'],default='low')
    run.add_argument('--scenario'); run.add_argument('--seed',type=int); run.add_argument('--resume',action='store_true'); run.add_argument('--smoke',action='store_true')
    run.add_argument('--wall-timeout',type=float); run.add_argument('--px4-root',type=Path)
    run.add_argument('--output',type=Path,default=Path('datasets')/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    val=sub.add_parser('validate'); val.add_argument('--dataset',type=Path,required=True)
    align=sub.add_parser('align'); align.add_argument('--dataset',type=Path,required=True); align.add_argument('--shift-ms',type=float,default=0)
    evaluate=sub.add_parser('evaluate'); evaluate.add_argument('--dataset',type=Path,required=True); evaluate.add_argument('--model',type=Path); evaluate.add_argument('--shift-ms',type=float,default=0)
    score = sub.add_parser('score', help='Score saved predictions against Gazebo ground truth')
    score.add_argument('--dataset', type=Path, required=True, help='Gazebo capture directory')
    score.add_argument('--prepared', type=Path, required=True, help='Prepared inputs used for the video run')
    score.add_argument('--predictions', type=Path, required=True, help='Saved targets.jsonl from the video run')
    score.add_argument('--output', type=Path, required=True, help='New JSON evaluation report')
    args=parser.parse_args()
    try:
        if args.command=='doctor':
            from .doctor import inspect
            report=inspect(args.px4_root)
            if args.output: args.output.parent.mkdir(parents=True,exist_ok=True); write_json(args.output,report)
            print(json.dumps(report,indent=2)); return bool(report['blockers'])
        if args.command=='run':
            from .runner import run
            return run(args)
        if args.command=='validate':
            from .validation import validate
            report=validate(args.dataset); print(json.dumps(report,indent=2)); return not report['valid']
        if args.command=='align':
            import csv
            from .validation import save_alignment,read_jsonl
            folder=args.dataset; manifest=json.loads((folder/'manifest.json').read_text())
            with (folder/'frame_index.csv').open() as h: frames=list(csv.DictReader(h))
            rows=save_alignment(folder,frames,read_jsonl(folder/'telemetry_raw.jsonl'),manifest['max_gap_s'],args.shift_ms/1000)
            print(json.dumps({'frames':len(rows),'valid':sum(r['valid'] for r in rows),'shift_ms':args.shift_ms})); return 0
        if args.command=='evaluate':
            from .evaluate import evaluate
            report=evaluate(args.dataset,args.model,args.shift_ms/1000)
            print(json.dumps(report['modes'],indent=2)); return 0
        if args.command == 'score':
            from .framework_benchmark import score as score_predictions
            if args.output.exists():
                raise FileExistsError(f'Report already exists: {args.output}')
            report = score_predictions(args.dataset, args.prepared, args.predictions)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, report)
            print(json.dumps(report['slant_range']['aggregate']['detector_pixel_px4_pose'], indent=2))
            return 0
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr); return 1


if __name__=='__main__': sys.exit(main())
