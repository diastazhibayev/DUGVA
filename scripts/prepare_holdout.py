"""Download the pinned validation archive, then select complete unused MOT sequences."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo


REVISION = '1ec3d15d4d5a5b4db3f00f29f93ca8979fbebc91'
SOURCE = f'https://huggingface.co/datasets/vanthanh/VisDrone2019-MOT/resolve/{REVISION}/VisDrone2019-MOT-val.zip'
SHA256 = 'e53571990dfc79229e0a8ae10264bc4fa604a027c44b06e3a097417e4fa55705'
SIZE = 1_602_397_759
CHUNK = 8 * 1024 * 1024
ROOT = 'VisDrone2019-MOT-val'
KNOWN = {'uav0000086_00000_v', 'uav0000305_00000_v', 'uav0000339_00001_v'}
HELD_OUT = {'uav0000117_02622_v': 349, 'uav0000137_00458_v': 233,
            'uav0000182_00000_v': 363, 'uav0000268_05773_v': 978}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(source):
    if source.stat().st_size != SIZE or digest(source) != SHA256:
        raise ValueError('Incorrect archive size or SHA-256 for the pinned revision')


def copy_new(path, dest):
    with path.open('rb') as src, dest.open('xb') as output:
        shutil.copyfileobj(src, output, length=1024 * 1024)


def download(dest):
    if dest.exists():
        verify(dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix='mot_holdout_') as work:
        def fetch(start):
            end = min(start + CHUNK, SIZE) - 1
            part = Path(work) / str(start)
            command = ['curl', '--disable', '--fail', '--silent', '--show-error', '--location',
                       '--proto', '=https', '--max-time', '240', '--retry', '3', '--retry-all-errors',
                       '--range', f'{start}-{end}', '--max-filesize', str(end-start+1),
                       '--output', str(part), '--write-out', '%{response_code}', SOURCE]
            result = subprocess.run(command, check=True, stdout=subprocess.PIPE)
            if result.stdout != b'206' or part.stat().st_size != end - start + 1:
                raise ValueError(f'Unexpected range response at {start}')
            return part

        target = Path(work) / 'source.zip'
        with ThreadPoolExecutor(6) as pool, target.open('xb') as output:
            for i, part in enumerate(pool.map(fetch, range(0, SIZE, CHUNK)), 1):
                output.write(part.read_bytes())
                part.unlink()
                if i % 12 == 0:
                    print('Downloaded bytes:', output.tell(), flush=True)
        verify(target)
        copy_new(target, dest)


def annotation_count(raw, count):
    positives = 0
    for line in raw.decode('utf-8-sig').splitlines():
        values = line.split(',')
        if len(values) < 8 or not 1 <= int(values[0]) <= count:
            raise ValueError('Invalid annotation row')
        if int(values[6]) and int(values[7]) in {4, 5, 6, 9}:
            positives += 1
    return positives


def member(path):
    """Keep the ZIP metadata (and therefore the digest) identical on WSL and Windows."""
    entry = ZipInfo(path)
    entry.create_system = 0
    entry.external_attr = 0o600 << 16
    return entry


def inspect(archive):
    files = archive.namelist()
    if len(set(files)) != len(files):
        raise ValueError('Ambiguous duplicate archive entries')
    seqs = {PurePosixPath(f).stem for f in files if f.startswith(ROOT+'/annotations/') and f.endswith('.txt')}
    if seqs != KNOWN | set(HELD_OUT):
        raise ValueError('Unexpected validation split')
    summary, excluded_images = {}, set()
    for name in sorted(seqs):
        prefix = f'{ROOT}/sequences/{name}/'
        frames = sorted(f for f in files if f.startswith(prefix) and f.endswith('.jpg'))
        count = len(frames)
        if not count or count != HELD_OUT.get(name, count) or frames != [
                f'{prefix}{i:07d}.jpg' for i in range(1, count+1)]:
            raise ValueError(f'Missing or misnumbered frames in {name}')
        label = f'{ROOT}/annotations/{name}.txt'
        raw = archive.read(label)
        vehicles = annotation_count(raw, count)
        if name in HELD_OUT and not vehicles:
            raise ValueError(f'Expected vehicles in {name}')
        if name in KNOWN:
            excluded_images.update(hashlib.sha256(archive.read(f)).digest() for f in frames)
        summary[name] = dict(frames=count, vehicle_boxes=vehicles,
                             annotation_sha256=hashlib.sha256(raw).hexdigest(),
                             subset='excluded' if name in KNOWN else 'holdout')
    return summary, excluded_images


def build(source, output):
    """Read a verified ZIP without extracting arbitrary paths. Keep only the four fixed series."""
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = output.with_suffix('.json')
    if output.exists() or manifest.exists():
        raise FileExistsError('Choose a new output archive and manifest path')
    with TemporaryDirectory(dir=output.parent, prefix='mot_holdout_') as work, ZipFile(source) as archive:
        summary, excluded = inspect(archive)
        target = Path(work) / 'subset.zip'
        with ZipFile(target, mode='x') as out:
            for name, count in HELD_OUT.items():
                label = f'{ROOT}/annotations/{name}.txt'
                out.writestr(member(label), archive.read(label))
                ordered_hashes = hashlib.sha256()
                for index in range(1, count+1):
                    path = f'{ROOT}/sequences/{name}/{index:07d}.jpg'
                    frame = archive.read(path)
                    sha = hashlib.sha256(frame).digest()
                    if sha in excluded:
                        raise ValueError(f'Frame also present in an excluded series: {path}')
                    ordered_hashes.update(sha)
                    out.writestr(member(path), frame)
                summary[name]['ordered_frame_digests_sha256'] = ordered_hashes.hexdigest()
        report = dict(source_url=SOURCE, source_bytes=SIZE, source_sha256=SHA256,
                      subset_sha256=digest(target), sequences=summary,
                      excluded_unique_frame_hashes=len(excluded), shared_frame_hashes=0)
        copy_new(target, output)
        with manifest.open('x', encoding='utf8', newline='\n') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('datasets/mot_holdout.zip'))
    args = parser.parse_args()
    if args.download:
        download(args.source)
    else:
        verify(args.source)
    build(args.source, args.output)
