"""Overlay frozen Flight 707 outputs on the new 1080p render with FFmpeg and libass."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile


REPO = Path(__file__).resolve().parents[1]
RUN = REPO / 'runs/blender_v2'
SCENE = RUN / 'new_1080'
METRICS = RUN / 'metrics/new_1080'
OUTPUT = REPO / 'deliverables/Simulation_V2/Flight_707_Tracks.mp4'
LOCAL_FFMPEG = REPO / '.tmp/blender_tools/encoder/imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v7.1.exe'
WIDTH, HEIGHT, COUNT, FPS = 1920, 1080, 300, 10
INK, WHITE = '091824', 'F7FCFF'
COLOURS = ('69FAEE', 'FFCF65')
HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Default,Segoe UI,30,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""


def digest(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_inputs():
    report = json.loads((METRICS / 'report.json').read_text())
    tracks, labels = METRICS / 'targets.jsonl', SCENE / 'truth.jsonl'
    if (report['variant'] != 'new_1080' or report['profile']['fps'] != FPS
            or (report['camera']['width'], report['camera']['height']) != (WIDTH, HEIGHT)
            or report['predictions_sha256'] != digest(tracks) or report['truth_sha256'] != digest(labels)):
        raise ValueError('The report, predictions and 1080p render must belong to the same run')
    rows = [json.loads(s) for s in tracks.read_text().splitlines()]
    # Use the renderer log only to check the actual PNG bytes and frame timing.
    for i, row, stamp in zip(range(COUNT), rows, labels.read_text().splitlines(), strict=True):
        frame = json.loads(stamp)
        if (row['frame_id'] != i or frame['frame_id'] != i or abs(row['timestamp'] - i/FPS) > 1e-8
                or abs(frame['capture_sim_s'] - 26 - i/FPS) > 1e-8
                or frame['rgb_sha256'] != digest(SCENE / 'frames' / f'{i:06}.png')):
            raise ValueError(f'Frame mismatch at {i}')

    # Only accepted pairs have a measured horizontal error. Keep other tracks visible.
    ids = report['stages']['canonical_ids']
    errors = {}
    for i, name, east, north in report['errors']:
        key = i, ids[name]
        matches = [t for t in rows[i]['targets'] if t['class'] == 'car' and t['tracking_id'] == ids[name]]
        if len(matches) != 1 or key in errors or not math.isfinite(math.hypot(east, north)):
            raise ValueError(f'Ambiguous or invalid error for {key}')
        errors[key] = math.hypot(east, north)
    if len(errors) != report['usable']:
        raise ValueError('Incorrect count of accepted measurements')
    return rows, errors


def clock(i):
    return f'0:00:{i//FPS:02}.{i%FPS}0'


def overlay(rows, errors):
    events = [HEADER]
    for i, row in enumerate(rows):
        def add(layer, x, y, colour, value, tags='', opacity=255, align=5):
            bgr = colour[4:] + colour[2:4] + colour[:2]
            style = rf'{{\an{align}\pos({x},{y})\1c&H{bgr}&\alpha&H{255-opacity:02X}&{tags}}}'
            events.append(f'Dialogue: {layer},{clock(i)},{clock(i+1)},Default,,0,0,0,,{style}{value}\n')

        def block(x, y, w, h, colour, opacity=255, layer=2):
            add(layer, x, y, colour, f'm 0 0 l {w} 0 {w} {h} 0 {h}', r'\p1', opacity, 7)

        def frame(x, y, w, h, colour, thickness, opacity, layer):
            a, b, d = w-thickness, h-thickness, thickness
            path = f'm 0 0 l {w} 0 {w} {h} 0 {h} m {d} {d} l {d} {b} {a} {b} {a} {d}'
            add(layer, x, y, colour, path, r'\p1', opacity, 7)

        block(40, 38, 578, 54, INK, 223)
        block(40, 38, 4, 54, COLOURS[0])
        add(3, 153, 65, WHITE, 'SIMULATION 707', r'\fs27\fsp1')
        block(260, 53, 1, 24, '81969F')
        add(3, 330, 65, WHITE, f'00:{i//FPS:02}.{i%FPS}', r'\fnConsolas\fs28\b0')
        block(400, 53, 1, 24, '81969F')
        add(3, 509, 65, WHITE, 'Horizontal error', r'\b0\fs28')

        for target in row['targets']:
            tid = target['tracking_id']
            kind = target['class']
            box = target['bbox']
            if not kind.isalpha() or target['frame_id'] != i:
                raise ValueError(f'Invalid track at {i}')
            x, y, right, bottom = (round(box[k]) for k in ('x1', 'y1', 'x2', 'y2'))
            w, h = right-x, bottom-y
            error = errors.get((i, tid)) if kind == 'car' else None
            colour = COLOURS[(tid-1) % len(COLOURS)] if error is not None else WHITE
            # Draw at the reported pixel boundaries. Never interpolate missing observations.
            frame(x-2, y-2, w+4, h+4, INK, 4, 172, 0)
            frame(x-1, y-1, w+2, h+2, colour, 2, 255, 1)
            # Place the two labels on opposite sides of this horizontal road.
            mid = (x+right)//2
            above = (y+bottom) < HEIGHT
            label_w, label_h, gap = 194, 44, 28
            left = max(6, min(mid-label_w//2, WIDTH-label_w-6))
            top = y-gap-label_h if above else bottom+gap
            if top < 0 or top+label_h > HEIGHT:
                above = not above
                top = y-gap-label_h if above else bottom+gap
            block(mid-1, top+label_h if above else bottom, 2, gap, colour)
            block(left, top, label_w, label_h, INK, 234)
            block(left+94, top+10, 1, 24, '657782')
            title = kind.title() + (f' #{tid}' if tid is not None else '')
            add(3, left+47, top+22, WHITE, title, r'\fs28')
            value = f'{error:.2f} m' if error is not None else 'Unscored'
            add(3, left+144, top+22, colour, value, r'\fs28' if error is not None else r'\fs23')
    return ''.join(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default=str(LOCAL_FFMPEG) if LOCAL_FFMPEG.exists() else 'ffmpeg')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    ffmpeg = [args.ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-xerror']
    rows, errors = read_inputs()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp).resolve()
        (work / 'tracks.ass').write_text(overlay(rows, errors), encoding='utf-8')
        out = work / 'tracks.mp4'
        subprocess.run([*ffmpeg, '-framerate', str(FPS), '-start_number', '0',
                        '-i', str(SCENE / 'frames/%06d.png'), '-frames:v', str(COUNT),
                        '-vf', 'scale=out_color_matrix=bt709,format=yuv420p,ass=tracks.ass',
                        '-c:v', 'libx264', '-threads', '4', '-preset', 'medium', '-crf', '15',
                        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                        '-movflags', '+faststart', '-metadata', 'title=Simulation 707 | Vehicle tracks',
                        str(out)], cwd=work, check=True)
        verify = subprocess.check_output([*ffmpeg, '-i', str(out), '-fps_mode', 'passthrough',
                                          '-f', 'framemd5', '-'], text=True)
        pts = [int(line.split(',')[2]) for line in verify.splitlines() if not line.startswith('#')]
        if ('#tb 0: 1/10' not in verify or '#dimensions 0: 1920x1080' not in verify
                or pts != list(range(COUNT))):
            raise ValueError('Re-encoded video size, frame count or timing mismatch')
        out.replace(args.output)
    print(args.output, COUNT, 'frames,', sum(len(r['targets']) for r in rows),
          'outputs,', len(errors), 'scored')


if __name__ == '__main__':
    main()
