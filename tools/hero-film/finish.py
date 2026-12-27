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

AISLE, LIMIT = 5.0, .025          # robots work within this distance of the middle of the hall (m)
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
    aisle = (np.abs(P[..., :1]) < AISLE) * (stem == 'film')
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
        ok = ((x > 0) & (x < w - 1) & (y > 0) & (y < h - 1))[..., None]
        db = J['mist'][0] + mb[zi, zj] * (J['mist'][1] - J['mist'][0]); dv = np.linalg.norm(v, axis=-1, keepdims=True)
        diff = np.abs(s - c).max(-1, keepdims=True)
        # in the robots' space, small differences that hang together over an area are motion too
        # (white arm over white arm); noise averages out
        e = np.stack([np.asarray(Image.fromarray(np.where(ok, s - c, 0)[..., i].astype(np.float32), 'F').resize((w // 4, h // 4), Image.BOX)) for i in range(3)], -1)
        e = Image.fromarray((np.abs(e).max(-1) * 1000).clip(0, 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1))
        e = np.asarray(e.resize((w, h), Image.BILINEAR), np.float32)[..., None] / 1000
        k = np.exp(-(diff / .10) ** 2 - (e / LIMIT) ** 4 * aisle - ((db - dv) / (.035 * dv)) ** 2) * ok
        acc += k * s; ws += k
    return it(acc / ws), m

def spray(path, a, m, per=150):
    """additive aeroponic mist from the nozzles listed in camera.json, hidden by whatever is in front"""
    d, b = os.path.split(path); n = int(b[:-4].rsplit('_', 1)[1]); J = json.load(open(os.path.join(d, 'camera.json')))
    if not J.get('spray'): return a
    h, w = m.shape[:2]; q = 3; H, W = h // q, w // q; F = J['lens'] / J['sensor'] * W; t = n / J['fps']
    N = np.repeat(np.array(J['spray']), per, 0); s0, ang, wd = np.random.default_rng(3).random((3, len(N)))
    u = (s0 + t * (.35 + .2 * wd)) % 1; sp = .17 * u ** .85 * np.sqrt(wd)
    P = N[:, :3] + np.stack([N[:, 3] * (.03 + .17 * (1 - (1 - u) ** 2)), sp * np.sin(ang * 6.283), sp * np.cos(ang * 6.283) - .04 * u * u], -1)
    C = np.linalg.inv(np.array(J['cams'][n - J['first']])); v = P @ C[:3, :3].T + C[:3, 3]; z = -v[:, 2]
    dist = np.linalg.norm(v, axis=1); D = J['mist'][0] + m[:H * q:q, :W * q:q, 0] * (J['mist'][1] - J['mist'][0])
    L = np.zeros((H, W)); al = np.clip(u / .08, 0, 1) * (1 - u); size = (.008 + .075 * u)
    for k in np.nonzero(z > .25)[0]:
        x, y, r = v[k, 0] / z[k] * F + W / 2, -v[k, 1] / z[k] * F + H / 2, max(size[k] / z[k] * F, 1.)
        x0, x1, y0, y1 = max(int(x - r), 0), min(int(x + r) + 2, W), max(int(y - r), 0), min(int(y + r) + 2, H)
        if x0 >= x1 or y0 >= y1: continue
        yy, xx = np.ogrid[y0:y1, x0:x1]; g = np.clip(1 - np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r, 0, 1) ** 2
        L[y0:y1, x0:x1] += g * al[k] * np.clip((D[y0:y1, x0:x1] - dist[k]) / .04 + .5, 0, 1)
    L = np.asarray(Image.fromarray(L.astype(np.float32), 'F').resize((w, h), Image.BICUBIC)).clip(0)[..., None]
    return a + (1 - np.exp(-.085 * L)) * np.array([.62, .72, .76])

def shutter(path, a, m, open_=.5, taps=9):
    """motion blur of a half-open shutter, from depth and camera path (still scene)"""
    d, b = os.path.split(path); J = json.load(open(os.path.join(d, 'camera.json'))); i = int(b[:-4].rsplit('_', 1)[1]) - J['first']
    h, w = m.shape[:2]; F = J['lens'] / J['sensor'] * w; C = [np.array(c) for c in J['cams']]; i0, i1 = max(i - 1, 0), min(i + 1, len(C) - 1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); ray = np.stack([(xx + .5 - w / 2) / F, -(yy + .5 - h / 2) / F, -np.ones_like(xx)], -1)
    P = ray / np.linalg.norm(ray, axis=-1, keepdims=True) * (J['mist'][0] + m * (J['mist'][1] - J['mist'][0]))
    P = P @ C[i][:3, :3].T + C[i][:3, 3]
    def proj(c):
        N = np.linalg.inv(c); v = P @ N[:3, :3].T + N[:3, 3]; z = np.maximum(-v[..., 2], .05)
        return np.stack([v[..., 0] / z, -v[..., 1] / z], -1) * F
    V = (proj(C[i1]) - proj(C[i0])) / (i1 - i0) * open_
    V *= np.minimum(1, h * .04 / np.maximum(np.linalg.norm(V, axis=-1, keepdims=True), 1e-3))   # cap very near objects
    out = 0
    for s in np.linspace(-.5, .5, taps):
        x, y = np.rint(xx + V[..., 0] * s).astype(int).clip(0, w - 1), np.rint(yy + V[..., 1] * s).astype(int).clip(0, h - 1)
        out = out + np.minimum(a[y, x], 8)
    return out / taps

def grade(path):
    inside = 'inside' in os.path.basename(path)
    mood = json.load(open(os.path.join(os.path.dirname(path), 'camera.json'))).get('mood', 'night')
    exposure, haze, shade = dict(night=(2.0, (.030, .034, .026), (.004, .004, -.004)), day=(1.15, (.040, .046, .046), (-.004, .003, .004)),
                                 dusk=(1.65, (.060, .040, .022), (.006, .002, -.004)))[mood]
    if inside: exposure = .95
    a, m = temporal(path); a = spray(path, a, m)
    if inside: a = shutter(path, a, m)
    h = a.shape[0]
    # haze thickens with distance and takes on the light of its surroundings
    k = 1 - np.exp(-3.6 * m.clip(0, 1))
    around = blur(np.minimum(a, 3), h * .09)
    a = a * (1 - k * .50) + (around * .50 + np.array(haze)) * k * .50
    hot = np.minimum(np.maximum(a - 1.3, 0), 5)
    a = a + .10 * blur(hot, h * .006) + .09 * blur(hot, h * .022) + .06 * blur(hot, h * .08)
    a = filmic(a * exposure)
    a = np.where(a <= .0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - .055)
    lum = a @ np.array([.2126, .7152, .0722]); l = lum[..., None]
    a = l + (a - l) * 1.10                          # a little more colour
    a += (1 - l) ** 3 * np.array(shade)   # tinted shadows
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
