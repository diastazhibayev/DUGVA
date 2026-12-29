"""Encode small synchronized inspection clips. All scoring uses the original PNGs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

DEFAULT = Path('runs/blender_sweep')
PLAN = Path('configs/blender_sweep.json')
FF = Path('.tmp/blender_tools/encoder/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe')


def digest(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp, 'sha256').hexdigest()


def encode(ffmpeg, folder, dest, plan):
    source = folder/'truth.jsonl'
    clip, meta = dest/(folder.name+'.mp4'), dest/(folder.name+'.json')
    if clip.exists() and meta.exists():
        data = json.loads(meta.read_text())
        if digest(clip) != data['sha256'] or digest(source) != data['truth_sha256']:
            raise ValueError(f'Stale clip {clip}')
        return
    count, fps = plan['frames'], plan['fps']
    for i, line in zip(range(count), source.read_text().splitlines(), strict=True):
        row = json.loads(line)
        if row['frame_id'] != i or digest(folder/'frames'/f'{i:06d}.png') != row['rgb_sha256']:
            raise ValueError(f'Invalid source in {folder}')
    cmd = [ffmpeg, '-hide_banner', '-nostdin', '-v', 'error', '-xerror']
    with TemporaryDirectory(dir=dest) as stage:
        path = Path(stage)/clip.name
        subprocess.run(cmd+['-framerate', str(fps), '-i', str(folder/'frames/%06d.png'),
                            '-frames:v', str(count), '-an', '-vf',
                            'scale=960:540:flags=lanczos:out_color_matrix=bt709,format=yuv420p',
                            '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                            '-c:v', 'libx264', '-threads', '3', '-crf', '15', '-g', '10',
                            '-movflags', '+faststart', str(path)], check=True)
        decoded = subprocess.check_output(cmd+['-i', str(path), '-fps_mode', 'passthrough',
                                               '-f', 'framemd5', '-'], text=True)
        pts = [int(r.split(',')[2]) for r in decoded.splitlines() if not r.startswith('#')]
        if (pts != list(range(count)) or f'#tb 0: 1/{fps}' not in decoded
                or '#dimensions 0: 960x540' not in decoded):
            raise ValueError(f'Invalid video timestamps in {folder}')
        data = dict(sha256=digest(path), truth_sha256=digest(source), frames=count, fps=fps)
        path.replace(clip)
        meta.write_text(json.dumps(data, indent=2)+'\n')
    print(folder.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--ffmpeg', default=str(FF) if FF.is_file() else 'ffmpeg')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    dest = args.root/'clips'
    dest.mkdir(exist_ok=True)
    plan = json.loads(PLAN.read_text())
    pending = [args.root/row['id'] for row in plan['runs']]
    while pending:
        for folder in pending.copy():
            if (folder/'truth.jsonl').exists():
                encode(args.ffmpeg, folder, dest, plan)
                pending.remove(folder)
        if pending:
            if not args.watch:
                raise FileNotFoundError(pending[0]/'truth.jsonl')
            time.sleep(3)


if __name__ == '__main__':
    main()
