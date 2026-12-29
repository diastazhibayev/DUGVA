"""Encode presentation copies from the actual 707 PNGs. These videos never enter inference."""
import argparse
from pathlib import Path
import subprocess

ROOT = Path('runs/blender_v2')
ARCHIVE = Path('datasets/transfer_707/06/attempt_001/frames')
OUT = Path('deliverables/Simulation_V2')


def frames(folder):
    expected = [folder/f'{i:06}.png' for i in range(300)]
    if sorted(folder.glob('*.png')) != expected:
        raise ValueError(f'Incomplete sequence {folder}')
    return ['-framerate', '10', '-start_number', '0', '-i', str(folder/'%06d.png')]


def labels(regular, bold):
    def title(text, x, y, size, color='f1f6fa', strong=False):
        font = (bold if strong else regular).resolve().as_posix().replace(':', r'\:')
        return f"drawtext=fontfile='{font}':text='{text}':x={x}:y={y}:fontsize={size}:fontcolor=0x{color}"
    parts = [title('Flight 707', 48, 24, 46, strong=True),
             title('UAV SIMULATION     /     TWO ONCOMING VEHICLES', 316, 41, 22, '9cafc0', True),
             title(r'FRAME   %{eif\:n\:d\:3}   /   299       •       10 Hz', 'w-tw-48', 39, 24, 'c1d1df', True),
             title('Gazebo', 48, 102, 32, strong=True),
             title('ORIGINAL    /    640 × 360', '944-tw', 111, 21, 'b1c3d1', True),
             title('Blender', 976, 102, 32, '68e2c4', True),
             title('REPLAY    /    1920 × 1080', '1872-tw', 111, 21, '68e2c4', True),
             title('Road detail', 48, 684, 26, strong=True),
             title('Matching crops at the same field of view', 225, 687, 23, 'b1c3d1'),
             title('Same camera poses, vehicle trajectories and PX4 telemetry', '1872-tw', 686, 23, 'b1c3d1'),
             'drawbox=x=48:y=1035:w=1824:h=4:color=0x324457:t=fill']
    return ','.join(parts)


def comparison(regular, bold):
    # The second row magnifies the same angular region on both sides, without extrapolating motion.
    return ('[0:v]split[a][c];[1:v]split[b][d];'
            '[a]scale=896:504:flags=lanczos[al];[b]scale=896:504:flags=lanczos[br];'
            '[c]crop=224:68:208:146,scale=896:272:flags=lanczos[cl];'
            '[d]crop=672:204:624:438,scale=896:272:flags=lanczos[dr];'
            'color=c=0x101c29:s=1920x1080:r=10:d=30[canvas];'
            '[canvas][al]overlay=48:154[o1];[o1][br]overlay=976:154[o2];'
            '[o2][cl]overlay=48:738[o3];[o3][dr]overlay=976:738,' + labels(regular, bold) + '[o4];'
            'color=c=0x68e2c4:s=1824x4:r=10:d=30[bar];'
            '[o4][bar]overlay=x=\'48-1824+1824*n/300\':y=1035:eval=frame,'
            'drawbox=x=0:y=1034:w=48:h=6:color=0x101c29:t=fill[v]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/segoeui.ttf'))
    parser.add_argument('--bold', type=Path, default=Path('C:/Windows/Fonts/segoeuib.ttf'))
    parser.add_argument('--mode', choices=['clean', 'comparison', 'both'], default='both')
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cmd = [args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n']
    codec = ['-frames:v', '300', '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
             '-crf', '14', '-preset', 'medium', '-movflags', '+faststart']
    new = frames(args.root/'new_1080/frames')
    if args.mode in ('clean', 'both'):
        subprocess.run(cmd + new + codec + [str(args.out/'Flight_707_Blender_1080p.mp4')], check=True)
    if args.mode in ('comparison', 'both'):
        if not (args.font.is_file() and args.bold.is_file()):
            parser.error('Pass two installed TrueType font paths via --font and --bold')
        graph = comparison(args.font, args.bold)
        subprocess.run(cmd + frames(ARCHIVE) + new + ['-filter_complex', graph, '-map', '[v]']
                       + codec + [str(args.out/'Flight_707_Comparison.mp4')], check=True)


if __name__ == '__main__':
    main()
