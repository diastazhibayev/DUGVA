"""Read-only audit of legacy suite and instrumented recordings, saved separately."""
import argparse
import json
from pathlib import Path

from dataset_generator.common import write_json
from dataset_generator.prepare_framework import audit_preview
from dataset_generator.validation import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,action='append',default=[])
    parser.add_argument('--suite',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    folders = list(args.dataset)
    if args.suite:
        suite = json.loads((args.suite/'suite_manifest.json').read_text())
        folders.extend(args.suite/suite['attempts'][sid] for sid in suite['selected_scenarios'])
    results = []
    for folder in folders:
        manifest = json.loads((folder/'manifest.json').read_text())
        validation = validate(folder,write=False)
        preview = audit_preview(folder)
        result = {'dataset':str(folder),'validation':validation,'original_video':preview,
                  'strict_synchronization_verified':bool(manifest.get('timing_required')
                      and validation['valid'] and preview['valid']),
                  'timing_evidence':'instrumented' if manifest.get('timing_required') else 'legacy: render/sample-time evidence absent'}
        results.append(result)
        print(str(folder)+': '+json.dumps({k:result[k] for k in ('strict_synchronization_verified','timing_evidence')})+
              ' video='+str(preview['valid']),flush=True)
        write_json(args.output,{'recordings':results})


if __name__ == '__main__':
    main()
