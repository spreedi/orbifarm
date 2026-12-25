"""Grade for the hero film: haze, LED glow, filmic tone curve, watermark. EXR in, PNG out.
  python finish.py OUTDIR in1.exr [in2.exr ...] [--no-mark]"""
import os, sys
import numpy as np, OpenEXR
from PIL import Image, ImageDraw, ImageFont, ImageFilter
FONT = '/usr/share/fonts/opentype/inter/Inter-Bold.otf'

def blur(a, r):
    """wide gaussian on a downsampled copy, linear light"""
    h, w = a.shape[:2]; k = max(1, int(r / 3)); sh, sw = max(2, h // k), max(2, w // k)
    ch = []
    for i in range(3):
        im = Image.fromarray(a[..., i].astype(np.float32), 'F').resize((sw, sh), Image.BOX)
        x = np.asarray(im); n = int(3 * r / k) + 1; g = np.exp(-.5 * (np.arange(-n, n + 1) / (r / k)) ** 2); g /= g.sum()
        for ax in (0, 1):
            p = [(0, 0), (0, 0)]; p[ax] = (n, n)
            x = np.apply_along_axis(lambda v: np.convolve(v, g, 'valid'), ax, np.pad(x, p, 'edge'))
        ch.append(np.asarray(Image.fromarray(x.astype(np.float32), 'F').resize((w, h), Image.BICUBIC)))
    return np.stack(ch, -1).clip(0)

def filmic(x):                                     # ACES fit (Narkowicz)
    return np.clip(x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14), 0, 1)

def grade(path, exposure=1.0):
    ch = {k: v for part in OpenEXR.File(path, separate_channels=True).parts for k, v in part.channels.items()}
    def get(s): return next(np.asarray(v.pixels, np.float32) for k, v in ch.items() if k.endswith(s))
    a = np.stack([get('Combined.' + c) for c in 'RGB'], -1)
    m = next(np.asarray(v.pixels, np.float32) for k, v in ch.items() if 'Mist' in k)[..., None]
    h = a.shape[0]
    # haze thickens with distance and takes on the light of its surroundings
    k = 1 - np.exp(-2.2 * m.clip(0, 1))
    around = blur(np.minimum(a, 3), h * .09)
    a = a * (1 - k * .62) + (around * .55 + np.array([.040, .062, .058])) * k * .62
    hot = np.minimum(np.maximum(a - 1.1, 0), 8)
    a = a + .10 * blur(hot, h * .006) + .09 * blur(hot, h * .022) + .06 * blur(hot, h * .08)
    a = filmic(a * exposure)
    a = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)
    lum = a @ np.array([.2126, .7152, .0722]); l = lum[..., None]
    a = l + (a - l) * 1.10                          # a little more colour
    a += (1 - l) ** 3 * np.array([-.006, .006, .004])   # cool shadows
    yy, xx = np.mgrid[-1:1:a.shape[0] * 1j, -1:1:a.shape[1] * 1j]
    return a * (1 - .28 * np.clip((xx ** 2 + yy ** 2) / 2, 0, 1) ** 1.5)[..., None]

def mark(w, h, scale=1.0):
    """RGBA watermark layer: OrbiFarm® wordmark, bottom right"""
    s = 4; f = ImageFont.truetype(FONT, int(h * .040 * scale * s)); r = ImageFont.truetype(FONT, int(h * .015 * scale * s))
    L = Image.new('L', (w * s, h * s), 0); d = ImageDraw.Draw(L)
    tw, rw = d.textlength('OrbiFarm', f), d.textlength('®', r)
    x, y = w * s - (tw + rw) - h * .055 * s, h * s * (1 - .055)
    d.text((x, y), 'OrbiFarm', 255, f, 'ls'); d.text((x + tw + 4, y - h * .021 * scale * s), '®', 255, r, 'ls')
    L = L.resize((w, h), Image.LANCZOS)
    sh = L.filter(ImageFilter.GaussianBlur(h * .006))
    return np.asarray(L, np.float32)[..., None] / 255, np.asarray(sh, np.float32)[..., None] / 255

if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]; out = args[0]; os.makedirs(out, exist_ok=True); mk = None
    for p in args[1:]:
        a = grade(p)
        if '--no-mark' not in sys.argv:
            if mk is None: mk = mark(a.shape[1], a.shape[0])
            a = a * (1 - .35 * mk[1]); a = a * (1 - .62 * mk[0]) + .62 * mk[0]
        rng = np.random.default_rng(abs(hash(os.path.basename(p))) % 2 ** 32)
        a = a + rng.uniform(-.5, .5, a.shape) / 255          # dither against banding
        Image.fromarray((a.clip(0, 1) * 255 + .5).astype(np.uint8)).save(os.path.join(out, os.path.basename(p)[:-4] + '.png'))
