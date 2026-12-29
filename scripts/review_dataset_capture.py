"""Record an explicit visual inspection; never infer it from file presence."""
import argparse
import json
from pathlib import Path
from dataset_generator.common import write_json

p=argparse.ArgumentParser(); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--result',choices=['accepted','rejected'],required=True); p.add_argument('--notes',required=True); args=p.parse_args()
datasets=[args.dataset]
if (args.dataset/'suite_manifest.json').exists():
    suite=json.loads((args.dataset/'suite_manifest.json').read_text())
    datasets=[args.dataset/path for path in suite['attempts'].values()]
for dataset in datasets:
    write_json(dataset/'visual_review.json',{'result':args.result,'reviewed':'beginning, middle, end preview','notes':args.notes})
    manifest=json.loads((dataset/'manifest.json').read_text()); manifest['visual_review']=args.result
    if args.result=='rejected': manifest['status']='incomplete'
    write_json(dataset/'manifest.json',manifest)
