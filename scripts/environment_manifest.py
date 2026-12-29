"""Record evaluation dependencies, inputs and the Git worktree without personal paths."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCOPE = ('pyproject.toml', 'configs', 'scripts', 'src', 'tests', 'simulation')
PACKAGES = (
    'uav-ai-monitoring', 'numpy', 'scipy', 'opencv-python', 'PyYAML', 'ultralytics', 'torch',
    'torchvision', 'lap', 'trackeval', 'pymavlink', 'pyulog', 'protobuf', 'rasterio', 'kornia',
    'fastapi', 'starlette', 'uvicorn', 'httpx', 'pytest',
)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def git(*args):
    return subprocess.check_output(
        ['git', '-c', 'core.filemode=false', '-c', 'core.autocrlf=true', *args],
        cwd=ROOT, text=True, encoding='utf-8', timeout=90,
    )


def source_snapshot():
    # Hash the files themselves so replay can compare a checkout after a later commit.
    names = git('ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', *SCOPE)
    files = {}
    configs = {}
    for name in sorted(set(names.split('\0')) - {''}):
        path = ROOT / name
        if not path.is_file() or path.is_symlink():
            continue
        if 'configs' in path.relative_to(ROOT).parts or name == 'pyproject.toml':
            configs[name] = sha256(path)
        content = path.read_bytes()
        if b'\0' not in content:
            content = content.replace(b'\r\n', b'\n')
        files[name] = hashlib.sha256(content).hexdigest()
    changes = git('status', '--porcelain=v1', '-z', '--no-renames', '--untracked-files=all',
                  '--', *SCOPE)
    source_hash = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(head=git('rev-parse', 'HEAD').strip(), scope=list(SCOPE),
                changes=sorted(x for x in changes.split('\0') if x),
                files=len(files), source_sha256_lf=source_hash, config_sha256=configs)


def capture_versions(path):
    env = json.loads(path.read_text(encoding='utf-8'))
    versions = {}
    for key in ('gazebo', 'px4_version'):
        command = env[key]
        if command['returncode'] != 0:
            raise ValueError(f'Missing {key} in capture environment')
        versions[key] = command['stdout'].strip()
    return versions


def manifest(model, capture):
    return dict(schema=1, python=platform.python_version(), implementation=platform.python_implementation(),
                platform=platform.platform(), packages={p: version(p) for p in PACKAGES},
                source=source_snapshot(), weights=dict(filename=model.name, sha256=sha256(model)),
                capture_versions=capture_versions(capture) if capture else None)


def differences(expected, current):
    # A later clean commit can contain exactly the code used by the earlier dirty worktree.
    keys = ['schema', 'python', 'implementation', 'platform', 'packages', 'capture_versions']
    diff = [k for k in keys if expected[k] != current[k]]
    if expected['weights']['sha256'] != current['weights']['sha256']:
        diff.append('weights.sha256')
    for key in ('source_sha256_lf', 'config_sha256'):
        if expected['source'][key] != current['source'][key]:
            diff.append('source.' + key)
    return diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--capture', type=Path, help='environment.json from a completed simulation run')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path)
    mode.add_argument('--verify-against', type=Path)
    args = parser.parse_args()
    report = manifest(args.model, args.capture)
    if args.verify_against:
        expected = json.loads(args.verify_against.read_text(encoding='utf-8'))
        diff = differences(expected, report)
        if diff:
            sys.exit('Differences: ' + ', '.join(diff))
        print('Verified package versions, platform, source, configs, model and capture versions.')
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
