"""Grade for the hero film: haze, LED glow, filmic tone curve, watermark. EXR in, PNG out.
  python finish.py OUTDIR in1.exr [in2.exr ...] [--no-mark]"""
import json, os, sys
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

def load(path):
    ch = {k: v for part in OpenEXR.File(path, separate_channels=True).parts for k, v in part.channels.items()}
    def get(s): return next(np.asarray(v.pixels, np.float32) for k, v in ch.items() if k.endswith(s))
    a = np.stack([get('Combined.' + c) for c in 'RGB'], -1)
    m = next(np.asarray(v.pixels, np.float32) for k, v in ch.items() if 'Mist' in k)[..., None]
    return a, m

def sample(img, x, y):
    """Catmull-Rom lookup, clamped at the border"""
    h, w = img.shape[:2]; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    W = lambda f: ((-f + 2 * f * f - f ** 3) / 2, (2 - 5 * f * f + 3 * f ** 3) / 2, (f + 4 * f * f - 3 * f ** 3) / 2, (f ** 3 - f * f) / 2)
    wx, wy = W(fx), W(fy); out = 0
    for j in range(4):
        r = 0
        yj = np.clip(y0 + j - 1, 0, h - 1)
        for i in range(4): r = r + wx[i] * img[yj, np.clip(x0 + i - 1, 0, w - 1)]
        out = out + wy[j] * r
    return out

def temporal(path, radius=2):
    """Average a frame with its neighbours, reprojected with depth and camera path.
    Whatever does not match (robots, disocclusions) keeps the current frame."""
    a, m = load(path); d, b = os.path.split(path); stem, n = b[:-4].rsplit('_', 1); n = int(n)
    J = json.load(open(os.path.join(d, 'camera.json'))); cam = lambda f: np.array(J['cams'][f - J['first']])
    h, w = m.shape[:2]; F = J['lens'] / J['sensor'] * w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); ray = np.stack([(xx + .5 - w / 2) / F, -(yy + .5 - h / 2) / F, -np.ones_like(xx)], -1)
    dist = J['mist'][0] + m[..., 0] * (J['mist'][1] - J['mist'][0])
    P = ray / np.linalg.norm(ray, axis=-1, keepdims=True) * dist[..., None]
    M = cam(n); P = P @ M[:3, :3].T + M[:3, 3]
    t = lambda x: x / (1 + x.max(-1, keepdims=True))          # compare and average in a compressed range
    it = lambda x: x / np.maximum(1 - x.max(-1, keepdims=True), 1e-3)
    c = t(a); acc, ws = c.copy(), np.ones((h, w, 1))
    for o in range(-radius, radius + 1):
        q = os.path.join(d, f'{stem}_{n + o:04d}.exr')
        if o == 0 or not os.path.exists(q): continue
        N = np.linalg.inv(cam(n + o)); v = P @ N[:3, :3].T + N[:3, 3]; z = np.minimum(v[..., 2], -1e-3)
        x, y = v[..., 0] / -z * F + w / 2 - .5, -v[..., 1] / -z * F + h / 2 - .5
        b, mb = load(q); s = sample(t(b), x, y).clip(0, .999)
        # same surface in both frames? (keeps moving robot arms from leaving ghosts)
        zi, zj = np.clip(np.rint(y).astype(int), 0, h - 1), np.clip(np.rint(x).astype(int), 0, w - 1)
        db = J['mist'][0] + mb[zi, zj] * (J['mist'][1] - J['mist'][0]); dv = np.linalg.norm(v, axis=-1, keepdims=True)
        diff = np.abs(s - c).max(-1, keepdims=True)
        k = np.exp(-(diff / .10) ** 2 - ((db - dv) / (.035 * dv)) ** 2) * ((x > 0) & (x < w - 1) & (y > 0) & (y < h - 1))[..., None]
        acc += k * s; ws += k
    return it(acc / ws), m

def grade(path, exposure=1.45):
    a, m = temporal(path)
    h = a.shape[0]
    # haze thickens with distance and takes on the light of its surroundings
    k = 1 - np.exp(-3.6 * m.clip(0, 1))
    around = blur(np.minimum(a, 3), h * .09)
    a = a * (1 - k * .50) + (around * .50 + np.array([.022, .040, .036])) * k * .50
    hot = np.minimum(np.maximum(a - 1.3, 0), 5)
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
