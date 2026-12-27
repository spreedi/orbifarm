"""Cut the finished shots into the two looping hero films.

python edit.py HALL_DIR MODULE_DIR CLOSE_DIR OUT_DIR [name]
PNG frames from finish.py --no-mark: film_####.png (hall), inside_####.png (module) and
film_####.png of the shot rendered with --close (robot and belts, for the portrait layout)

hero-film.mp4         1920x1080  hall -> module
hero-film-mobile.mp4  1080x830   module -> close-up; stands above the text on phones and portrait tablets
Each dissolves back into its own first frames. The film starts after those frames, so the last
picture runs straight into the first one. A WebP poster is written for each.
"""
import glob, os, subprocess, sys
import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish import FONT

FPS, D = 24, 20                      # dissolve length in frames
CUTS = {                             # name: size, ((shot, crop w:h:x:y), ...), mark size, mark margin x, mark baseline, crf
    'hero-film':        ((1920, 1080), (('hall', '1920:1080:0:0'), ('module', '1920:1080:0:0')), 43, 60, 990, 30),
    'hero-film-mobile': ((1080, 830), (('module', '1404:1079:270:1'), ('close', '1080:830:0:0')), 48, 46, 654, 30),
}

def mark_png(path, w, h, size, mx, base):
    """transparent OrbiFarm® wordmark, right edge mx from the right, on baseline base"""
    s = 4; f, r = ImageFont.truetype(FONT, size * s), ImageFont.truetype(FONT, int(size * .37 * s))
    L = Image.new('L', (w * s, h * s), 0); d = ImageDraw.Draw(L)
    x = (w - mx) * s - d.textlength('OrbiFarm', f) - d.textlength('®', r)
    d.text((x, base * s), 'OrbiFarm', 255, f, 'ls')
    d.text((x + d.textlength('OrbiFarm', f) + 4, (base - size * .53) * s), '®', 255, r, 'ls')
    L = L.resize((w, h), Image.LANCZOS)
    sh = np.asarray(L.filter(ImageFilter.GaussianBlur(6)), np.float32) / 255 * .4
    m = np.asarray(L, np.float32) / 255 * .72
    a = 1 - (1 - sh) * (1 - m); c = np.where(a > 0, m / np.maximum(a, 1e-6), 0)
    Image.fromarray((np.dstack([c, c, c, a]) * 255 + .5).astype(np.uint8), 'RGBA').save(path)

if __name__ == '__main__':
    dirs = dict(zip(('hall', 'module', 'close'), sys.argv[1:4])); out = sys.argv[4]; os.makedirs(out, exist_ok=True)
    shots = {k: sorted(glob.glob(f'{d}/*_[0-9][0-9][0-9][0-9].png')) for k, d in dirs.items()}
    for name, ((w, h), parts, size, mx, base, crf) in CUTS.items():
        if len(sys.argv) > 5 and name != sys.argv[5]: continue
        mp4, mk = f'{out}/{name}.mp4', f'{out}/{name}-mark.png'
        mark_png(mk, w, h, size, mx, base)
        n1, n2 = (len(shots[k]) for k, _ in parts); total = n1 - 2 * D + n2
        fit = [f'crop={c},scale={w}:{h}:flags=lanczos' for _, c in parts]; tail = 'setpts=PTS-STARTPTS,settb=1/24,format=yuv444p'
        g = (f'[0]{fit[0]},split[a][b];[a]trim=start_frame={D},{tail}[s1];[b]trim=end_frame={D},{tail}[s3];[1]{fit[1]},{tail}[s2];'
             f'[s1][s2]xfade=duration={D / FPS}:offset={(n1 - 2 * D) / FPS}[m];'
             f'[m][s3]xfade=duration={D / FPS}:offset={(total - D) / FPS}[f];'
             f'[f][2]overlay=format=auto,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p')
        src = []
        for k, _ in parts:
            stem, n = shots[k][0][:-4].rsplit('_', 1); src += ['-framerate', str(FPS), '-start_number', str(int(n)), '-i', f'{stem}_%04d.png']
        subprocess.run(['ffmpeg', '-v', 'error', '-y', *src, '-i', mk, '-filter_complex', g,
                        '-c:v', 'libx264', '-preset', 'veryslow', '-crf', str(crf), '-profile:v', 'high', '-r', str(FPS),
                        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                        '-movflags', '+faststart', '-an', mp4], check=True)
        cw, ch, x, y = map(int, parts[0][1].split(':'))
        p = Image.open(shots[parts[0][0]][D]).convert('RGBA').crop((x, y, x + cw, y + ch)).resize((w, h), Image.LANCZOS)
        Image.alpha_composite(p, Image.open(mk)).convert('RGB').save(f'{out}/{name}.webp', quality=78, method=6)
        print(name, total, 'frames', round(os.path.getsize(mp4) / 1e6, 2), 'MB')
