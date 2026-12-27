"""Cut the two finished shots into the looping hero film.

python edit.py HALL_DIR MODULE_DIR OUT_DIR
HALL_DIR / MODULE_DIR: PNG frames from finish.py --no-mark (film_####.png, inside_####.png)

hall -> dissolve -> module -> dissolve into the first hall frames. The film starts after
those frames, so the last picture runs straight into the first one.
Writes hero-film.mp4 (1920x1080), hero-film-mobile.mp4 (1080x830, stands above the text on phones) and a WebP poster for each.
"""
import glob, os, subprocess, sys
import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish import FONT

FPS, D = 24, 20                      # dissolve length in frames
CUTS = {                             # name: (crop width, output width, crop x in hall, crop x in module, mark size, mark margin x, mark baseline, crf)
    'hero-film':        (1920, 1920, 0, 0, 43, 60, 990, 30),
    'hero-film-mobile': (1404, 1080, 190, 270, 62, 60, 850, 31),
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
    hall, module, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
    n1, n2 = len(glob.glob(f'{hall}/film_*.png')), len(glob.glob(f'{module}/inside_*.png'))
    total = n1 - 2 * D + n2
    for name, (w, ow, x1, x2, size, mx, base, crf) in CUTS.items():
        mp4, mk = f'{out}/{name}.mp4', f'{out}/{name}-mark.png'
        mark_png(mk, w, 1080, size, mx, base)
        tail = 'setpts=PTS-STARTPTS,settb=1/24,format=yuv444p'
        g = (f'[0]crop={w}:1080:{x1}:0,split[a][b];[a]trim=start_frame={D},{tail}[s1];[b]trim=end_frame={D},{tail}[s3];'
             f'[1]crop={w}:1080:{x2}:0,{tail}[s2];'
             f'[s1][s2]xfade=duration={D / FPS}:offset={(n1 - 2 * D) / FPS}[m];'
             f'[m][s3]xfade=duration={D / FPS}:offset={(total - D) / FPS}[f];'
             f'[f][2]overlay=format=auto,scale={ow}:-2:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-framerate', str(FPS), '-i', f'{hall}/film_%04d.png',
                        '-framerate', str(FPS), '-i', f'{module}/inside_%04d.png', '-i', mk, '-filter_complex', g,
                        '-c:v', 'libx264', '-preset', 'veryslow', '-crf', str(crf), '-profile:v', 'high', '-r', str(FPS),
                        '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709',
                        '-movflags', '+faststart', '-an', mp4], check=True)
        p = Image.open(f'{hall}/film_{D:04d}.png').convert('RGBA').crop((x1, 0, x1 + w, 1080))
        p = Image.alpha_composite(p, Image.open(mk)).convert('RGB')
        p.resize((ow, round(1080 * ow / w / 2) * 2), Image.LANCZOS).save(f'{out}/{name}.webp', quality=78, method=6)
        print(name, total, 'frames', round(os.path.getsize(mp4) / 1e6, 2), 'MB')
