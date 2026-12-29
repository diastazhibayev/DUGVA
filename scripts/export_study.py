"""Reproducible ZIP of the evaluated source and compact reports. No video or weights."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from scripts.environment_manifest import ROOT, SCOPE, git

EXTRAS = ('README.md', '.gitignore', '.gitattributes', 'docs', 'data/video/README.md')


def inside(name, roots):
    return any(name == root or name.startswith(root + '/') for root in roots)


def check_source(contents):
    expected = json.loads(contents['docs/results/evaluation_environment.json'])['source']
    hashes = {}
    for name, data in contents.items():
        if not inside(name, SCOPE):
            continue
        if name in expected['config_sha256']:
            if hashlib.sha256(data).hexdigest() != expected['config_sha256'][name]:
                raise ValueError(f'Changed configuration: {name}')
        if b'\x00' not in data:
            data = data.replace(b'\r\n', b'\n')
        hashes[name] = hashlib.sha256(data).hexdigest()
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if digest != expected['source_sha256_lf']:
        raise ValueError('Source differs from the environment manifest')


def build(output):
    paths = git('ls-files', '-z', '--cached', '--others', '--exclude-standard', '--', *SCOPE, *EXTRAS)
    contents = {}
    for name in sorted(set(paths.split('\0')) - {''}):
        path = ROOT / name
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT):
            if (path.suffix not in {'.py','.cc','.txt','.html','.toml','.yaml','.json','.md'}
                    and name not in {'.gitignore', '.gitattributes'}):
                raise ValueError(f'Unexpected source type: {name}')
            contents[name] = path.read_bytes()
    check_source(contents)
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    contents['STUDY_SHA256.json'] = (json.dumps(checksums, sort_keys=True, indent=2) + '\n').encode()
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, 'x') as z:
        for name, data in contents.items():
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    with ZipFile(output) as z:
        if z.testzip() is not None or {name:z.read(name) for name in z.namelist()} != contents:
            raise ValueError('Export verification failed')
    print(f'{len(contents)} files, SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output)
