import argparse
import json
from pathlib import Path
from .core import run


def main():
    parser = argparse.ArgumentParser(description='Independent detection experiments')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--source', help='Override dataset path')
    parser.add_argument('--weights', help='Override detector weights')
    parser.add_argument('--output', type=Path, required=True, help='New result directory; never overwritten')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    for key in ('source', 'weights'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config.get('preview_every', 30) < 1:
        parser.error('preview_every must be positive')
    print(json.dumps(run(config, args.output), indent=2))


if __name__ == '__main__':
    main()
