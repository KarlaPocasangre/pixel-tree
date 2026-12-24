import argparse
import io
import keyword
import math
import multiprocessing as mp
import os
import subprocess
import time
import tokenize

import numpy as np
import pygame

TAU = math.tau
COLS, ROWS = 60, 48
CW, CH = 9, 15
WIDTH, HEIGHT = COLS * CW, 960
SCENE_H = ROWS * CH
LOOP = 13.0

T_RING = (.1, .9)
T_TREE = (.5, 2.8)
T_LIGHTS = (2.7, 4.3)
T_ORNAMENTS = (4.2, 6.1)
T_STAR = 6.5
T_FALL = (12.0, 12.75)

CAMERA = ((0, 415, 1.0), (.7, 415, 1.0), (2.6, 275, 1.0), (2.8, 275, 1.0), (3.5, 345, .88), (4.7, 345, .88),
          (6.0, 305, .92), (6.4, 300, .92), (7.1, 337.9, .78), (12.4, 337.9, .78), (12.95, 415, 1.0), (LOOP, 415, 1.0))

TYPING = ((.1, 2.6, "_foliage", 8), (2.75, 4.1, "_lights", 5), (4.25, 6.2, "ornaments", 7),
          (6.45, 8.7, "_star", 9), (8.9, 11.5, "_greeting", 9))

AXIS, BASE, TIP = 274.5, 556, 122
GROUND, HORIZON = 574, 508
TILT = .19
MESSAGE = "Merry Christmas"
MUSIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chimes.wav")
FONTS = "dejavusansmono,liberationmono,consolas,menlo,couriernew"
SIGNATURE = ("@KarlaPocasangre", "karlapocasangre.dev")

GREEN = ((6, 44, 34), (10, 74, 44), (16, 112, 54), (28, 152, 66), (62, 194, 84), (150, 236, 124))
RED = ((70, 6, 16), (130, 14, 26), (196, 28, 38), (244, 62, 60), (255, 140, 124))
GOLD = ((84, 46, 6), (150, 92, 12), (214, 146, 26), (255, 198, 60), (255, 238, 150))
SILVER = ((44, 48, 62), (86, 92, 112), (140, 148, 170), (200, 208, 224), (250, 252, 255))
NIGHT = ((13, 18, 26), (22, 30, 42), (36, 48, 64), (58, 76, 98))
BULBS = ((255, 198, 60), (244, 62, 60), (255, 236, 200))

STAR = np.array([[int(c) for c in q] for q in (
    "000050000",
    "000553000",
    "555554333",
    "005543300",
    "005503300",
    "055000330")])

GLYPHS = [chr(c) for c in range(32, 127)] + ["·"]
NUM = {c: i for i, c in enumerate(GLYPHS)}
INK = ("1:.7", "17r:", "2735", "5649", "0986", "08#@")


def ramp(t, a, b):
    return min(1.0, max(0.0, (t - a) / (b - a)))


def smooth(x):
    return x * x * (3 - 2 * x)


def codes(text):
    return np.array([NUM[c] for c in text])


class Grid:
    def __init__(self):
        self.glyph = np.zeros((ROWS, COLS), int)
        self.col = np.zeros((ROWS, COLS, 3), np.float32)
        self.back = np.zeros((ROWS, COLS, 3), np.float32)
        self.obj = np.zeros((ROWS, COLS), bool)

    def clear(self):
        for m in (self.glyph, self.col, self.back, self.obj):
            m[:] = 0

    def put(self, m, glyph, col, fill=.0, obj=True):
        col = np.broadcast_to(np.asarray(col, np.float32), self.col.shape)[m]
        self.glyph[m] = np.broadcast_to(glyph, self.glyph.shape)[m]
        self.col[m] = col
        self.back[m] = col * fill
        self.obj[m] = obj

    def plot(self, f, c, glyph, col, fill=.0, obj=True):
        ok = (f >= 0) & (f < ROWS) & (c >= 0) & (c < COLS)
        f, c = f[ok], c[ok]
        col = np.broadcast_to(np.asarray(col, np.float32), (len(ok), 3))[ok]
        self.glyph[f, c] = np.broadcast_to(glyph, ok.shape)[ok]
        self.col[f, c], self.back[f, c], self.obj[f, c] = col, col * fill, obj


class Screen:
    def __init__(self, e):
        self.e, self.w, self.h = e, CW * e, CH * e
        path = pygame.font.match_font(FONTS, bold=True)
        f = pygame.font.Font(path, round(14.3 * e))
        self.atlas = np.zeros((len(GLYPHS), self.h, self.w), np.uint8)
        for n, c in enumerate(GLYPHS):
            q = pygame.Surface((self.w, self.h), 0, 32)
            g = f.render(c, True, (255, 255, 255))
            q.blit(g, g.get_rect(center=(self.w // 2, self.h // 2 - round(.6 * e))))
            self.atlas[n] = pygame.surfarray.array3d(q)[..., 0].T
        self.size = (WIDTH * e, SCENE_H * e)
        self.mask = pygame.Surface(self.size, 0, 8)
        self.mask.set_palette([(v, v, v) for v in range(256)])
        self.hole = pygame.Surface(self.size, 0, 8)
        self.hole.set_palette([(255 - v,) * 3 for v in range(256)])
        self.full = pygame.Surface((WIDTH * e, HEIGHT * e), 0, 32)
        self.canvas = self.full.subsurface((0, 0) + self.size)

    def _flat(self, m):
        s = pygame.surfarray.make_surface(np.clip(m, 0, 255).astype(np.uint8).transpose(1, 0, 2))
        return pygame.transform.scale(s, self.size)

    def draw(self, r):
        s = self.canvas
        ink = self.atlas[r.glyph].transpose(0, 2, 1, 3).reshape(self.size[1], -1).T
        pygame.surfarray.blit_array(self.mask, ink)
        pygame.surfarray.blit_array(self.hole, ink)
        s.blit(self.mask, (0, 0))
        s.blit(self._flat(r.col), (0, 0), special_flags=pygame.BLEND_MULT)
        backdrop = self._flat(r.back)
        backdrop.blit(self.hole.convert(backdrop), (0, 0), special_flags=pygame.BLEND_MULT)
        s.blit(backdrop, (0, 0), special_flags=pygame.BLEND_ADD)
        for cut, size, strength in ((40, (COLS * 2, ROWS * 2), 95), (34, (COLS // 2, ROWS // 2), 140)):
            b = pygame.transform.smoothscale(s, size)
            b.fill((cut,) * 3, special_flags=pygame.BLEND_SUB)
            b = pygame.transform.gaussian_blur(b, 2)
            b.fill((strength,) * 3, special_flags=pygame.BLEND_MULT)
            s.blit(pygame.transform.smoothscale(b, self.size), (0, 0), special_flags=pygame.BLEND_ADD)
        return self.full


class Panel:
    LINE_H, VISIBLE, X, Y = 13.6, 13, 62, 766
    PAPER, TEXT, KEYWORD, VALUE = (9, 8, 9), (216, 210, 208), (226, 104, 130), (224, 206, 142)
    FUNCTION, SYMBOL, NUMBER = (122, 200, 196), (176, 170, 174), (92, 86, 92)
    BUILTINS = {"range", "len", "max", "min", "abs", "round", "int", "float", "sorted", "zip", "enumerate", "sum"}

    def __init__(self, e):
        self.e = e
        path = pygame.font.match_font(FONTS)
        self.f = pygame.font.Font(path, round(10 * e))
        self.w = self.f.size("0" * 50)[0] / 50
        self.title = pygame.font.Font(path, round(12.5 * e)).render("pixel_tree.py", True, (236, 230, 228))
        thin = pygame.font.Font(path, round(10.5 * e))
        self.signature = [thin.render(q, True, (255, 255, 255)) for q in SIGNATURE]
        for q, alpha in zip(self.signature, (165, 105)):
            q.set_alpha(alpha)
        with open(__file__, encoding="utf-8") as f:
            source = f.read()
        self.lines = source.splitlines()
        self.tones = self._colorize(source)
        self._compose()

    def _colorize(self, source):
        tones = [[self.TEXT] * len(q) for q in self.lines]
        previous = ""
        for k in tokenize.generate_tokens(io.StringIO(source).readline):
            c = self.TEXT
            if k.type in (tokenize.STRING, tokenize.NUMBER) or tokenize.tok_name[k.type].startswith("FSTRING"):
                c = self.VALUE
            elif k.type == tokenize.OP:
                c = self.SYMBOL
            elif k.type == tokenize.NAME:
                if keyword.iskeyword(k.string):
                    c = self.KEYWORD
                elif previous == "def" or k.string in self.BUILTINS:
                    c = self.FUNCTION
            previous = k.string
            for i, q in enumerate(k.string.split("\n")):
                line, col = k.start[0] - 1 + i, k.start[1] if i == 0 else 0
                if line < len(tones):
                    tones[line][col:col + len(q)] = [c] * len(tones[line][col:col + len(q)])
        return tones

    def _compose(self):
        fits = int((WIDTH - self.X - 18) / (self.w / self.e))
        self.rows, letters, points = [], 0, [(0, 0)]
        for start, stop, name, count in TYPING:
            i0 = next(i for i, q in enumerate(self.lines) if q.lstrip().startswith(f"def {name}("))
            dedent = len(self.lines[i0]) - len(self.lines[i0].lstrip())
            if self.rows:
                self.rows.append((None, 0, "", []))
            points.append((start, letters))
            for i in range(i0, i0 + count):
                text, tones = self.lines[i][dedent:], self.tones[i][dedent:]
                indent = len(text) - len(text.lstrip())
                text, tones, number, width = text[indent:], tones[indent:], i + 1, indent
                while True:
                    cut = len(text)
                    if cut > fits - width:
                        cut = text.rfind(" ", 1, fits - width) + 1 or fits - width
                    self.rows.append((number, width, text[:cut], tones[:cut]))
                    letters += cut
                    text, tones = text[cut:], tones[cut:]
                    if not text:
                        break
                    number, width = None, indent + 4
            points.append((stop, letters))
        self.ends = np.cumsum([len(q[2]) for q in self.rows])
        t = np.arange(round(LOOP * 240)) / 240
        self.typed = np.interp(t, *zip(*points))
        drop = np.maximum(np.searchsorted(self.ends, self.typed - 1e-6) - self.VISIBLE + 1, 0).astype(float)
        k = np.exp(-(np.arange(-24, 25) / 240 / .04)**2 / 2)
        self.scroll = np.convolve(np.pad(drop, 24, "edge"), k / k.sum(), "valid")
        self.cache = {}

    def _line(self, i):
        if i not in self.cache:
            _, _, text, tones = self.rows[i]
            s = pygame.Surface((math.ceil(len(text) * self.w) + self.e, self.f.get_height()), pygame.SRCALPHA, 32)
            a = 0
            for b in range(1, len(text) + 1):
                if b == len(text) or tones[b] != tones[a]:
                    s.blit(self.f.render(text[a:b], True, tones[a]), (a * self.w, 0))
                    a = b
            number = self.f.render(str(self.rows[i][0] or ""), True, self.NUMBER)
            self.cache[i] = s, number
        return self.cache[i]

    def draw(self, s, t):
        e, n = self.e, min(int(t * 240), len(self.typed) - 1)
        for i, q in enumerate(self.signature):
            s.blit(q, (12 * e, (SCENE_H - 36 + 15 * i) * e))
        s.fill(self.PAPER, (0, SCENE_H * e, WIDTH * e, (HEIGHT - SCENE_H) * e))
        s.blit(self.title, (26 * e, (SCENE_H + 16) * e))
        shown, scroll = int(self.typed[n]), self.scroll[n]
        remain = 1 - ramp(t, T_FALL[0] + .1, T_FALL[1])
        cursor = int(np.searchsorted(self.ends, max(shown, 1)))
        for i in range(max(0, int(scroll) - 1), min(cursor, len(self.rows) - 1) + 1):
            y = self.Y + (i - scroll) * self.LINE_H
            _, indent, text, _ = self.rows[i]
            seen = min(len(text), shown - (self.ends[i] - len(text)))
            fade = min(1, max(0, (i - scroll + 1.0) / 2.2)) if scroll > 0 else 1
            line, number = self._line(i)
            for q in (line, number):
                q.set_alpha(int(255 * fade * remain))
            if seen > 0 or i == cursor:
                s.blit(number, ((self.X - 14) * e - number.get_width(), y * e))
            if seen > 0:
                s.blit(line, (self.X * e + indent * self.w, y * e), (0, 0, round(seen * self.w), line.get_height()))
            if i == cursor:
                idle = self.typed[max(0, n - 40)] == self.typed[n]
                if remain > .5 and (not idle or int(t * 4) % 2 == 0):
                    s.fill((240, 234, 232), (self.X * e + (indent + max(seen, 0)) * self.w + e, (y + .5) * e, 2 * e, 11 * e))


class Sprite:
    def __init__(self, rows, keys):
        self.h, self.w = len(rows), max(map(len, rows))
        self.col = np.zeros((self.h, self.w, 3), np.float32)
        self.filled = np.zeros((self.h, self.w), bool)
        self.light = np.zeros((self.h, self.w), int)
        for i, line in enumerate(rows):
            for j, c in enumerate(line):
                if c != " ":
                    pal, n = keys[c]
                    self.filled[i, j], self.col[i, j] = True, pal[n]
                    self.light[i, j] = 1 + n


class Ascii:
    TONES = {"r": RED[3], "R": RED[4], "o": GOLD[3], "O": GOLD[4], "b": SILVER[3], "B": SILVER[4], "g": SILVER[2]}

    def __init__(self, letters, colors):
        q = [(i, j, NUM[c], self.TONES[colors[i][j]]) for i, line in enumerate(letters) for j, c in enumerate(line) if c != " "]
        self.h, self.w = len(letters), len(letters[0])
        self.f, self.c, self.glyph = (np.array([v[n] for v in q]) for n in (0, 1, 2))
        self.col = np.array([v[3] for v in q], np.float32)


def ornaments():
    def ball(x):
        return Ascii((" ' ", "(@)", "`o'"), (" g ", x.upper() + x.upper() + x, x * 3))
    bell = Ascii((" n ", "/#\\", "~o~"), (" O ", "OOo", "oOo"))
    cane = Ascii(("/^\\", "  #", "  #"), ("rbr", "  b", "  r"))
    bow = Ascii((">o<", "/ \\"), ("rRr", "r r"))
    flake = Ascii(("\\|/", "-*-", "/|\\"), ("bBb", "BBB", "bBb"))
    return ((.14, .20, ball("r")), (.13, 1.75, bell), (.15, 3.30, ball("o")), (.13, 4.85, cane),
            (.38, 1.00, flake), (.39, 2.55, ball("r")), (.37, 4.10, bow), (.39, 5.65, ball("o")),
            (.64, .30, ball("b")), (.65, 2.40, cane), (.64, 4.50, ball("r")))


def gift(box, ribbon):
    g = {"s": (box, 0), "a": (box, 1), "b": (box, 2), "c": (box, 3), "x": (ribbon, 2), "y": (ribbon, 3), "z": (ribbon, 4)}
    return Sprite([" zy  yz ", "cczyxcba", "bbzyxbaa", "bbzyxbas", "aayxxass"], g)


def noise(rng, h, w, cy, cx):
    g = rng.random((h // cy + 2, w // cx))
    g = np.concatenate((g, g[:, :1]), 1)
    y, x = np.arange(h) / cy, np.arange(w) / cx
    i, j = y.astype(int), x.astype(int)
    fy, fx = smooth(y - i)[:, None], smooth(x - j)[None]
    top = g[i][:, j] * (1 - fx) + g[i][:, j + 1] * fx
    bottom = g[i + 1][:, j] * (1 - fx) + g[i + 1][:, j + 1] * fx
    return top * (1 - fy) + bottom * fy


def radius(h):
    return 4 + 176 * np.clip(1 - h, 0, 1)**.92


class Scene:
    NA, NH = 128, 44

    def __init__(self, scale=1, seed=24):
        rng = np.random.default_rng(seed)
        self.r, self.screen = Grid(), Screen(scale)
        self.panel = Panel(scale)
        self.row, self.col = np.mgrid[:ROWS, :COLS]
        self.px, self.py = (self.col + .5) * CW, (self.row + .5) * CH
        self.dice = rng.integers(0, 1 << 30, (256, 256))
        self.branches = .6 * noise(rng, self.NH, self.NA, 3, 8) + .4 * noise(rng, self.NH, self.NA, 2, 4)
        self.edge = noise(rng, self.NH, self.NA, 2, 4)
        self.ink = np.array([codes(q) for q in INK])
        q = np.linspace(0, 1, 6000)
        alt, ang = .035 + .87 * q, TAU * 4.1 * q
        step = np.hypot(np.gradient(ang) * radius(alt), np.gradient(alt) * (BASE - TIP))
        length = np.cumsum(step)
        def every(d):
            s = np.arange(d / 2, length[-1], d)
            return np.interp(s, length, alt), np.interp(s, length, ang)
        self.wire, self.bulbs = every(7), every(56)
        self.ornaments = ornaments()
        a, b = T_ORNAMENTS
        self.births = [a + .35 + (b - a - .35) * i / (len(self.ornaments) - 1) for i in range(len(self.ornaments))]
        self.gifts = [(.55, gift(RED, GOLD)), (2.65, gift(GOLD, RED)), (4.70, gift(RED, SILVER))]
        self.stars = (rng.uniform(-60, 600, 120), rng.uniform(-40, 540, 120), rng.random(120), rng.integers(3, 12, 120),
                      codes([".", "+", ".", "*", "·", "'"])[rng.integers(0, 6, 120)])
        self.snow = (rng.uniform(0, WIDTH, 80), rng.random(80), rng.integers(1, 4, 80), rng.uniform(4, 16, 80),
                     codes(["*", "+", ".", ".", "0", "1"])[rng.integers(0, 6, 80)], rng.uniform(.3, 1, 80))
        self.pines = [(x, rng.uniform(34, 92)) for x in np.arange(-150, 700, 27) + rng.uniform(-9, 9, 32)]
        self.bits = codes("".join(f"{ord(c):08b}" for c in MESSAGE + " "))
        self.sparks = (rng.uniform(0, TAU, 90), rng.uniform(80, 340, 90), rng.uniform(.8, 2.0, 90),
                       codes("*+.0118*+")[rng.integers(0, 9, 90)])
        self.fall_rate = rng.uniform(.8, 1.6, COLS)
        self.camera = self._track()

    def _track(self):
        p = np.array(CAMERA, float)
        t = np.arange(round(LOOP * 240)) / 240
        k = np.exp(-(np.arange(-90, 91) / 240 / .14)**2 / 2)
        v = [np.interp(t, p[:, 0], p[:, i]) for i in (1, 2)]
        return [np.convolve(np.concatenate((q[-90:], q, q[:90])), k / k.sum(), "valid") for q in v]

    def cell(self, x, y):
        cx, cy, z = self.cam
        line = np.floor(((y - cy) * z + SCENE_H / 2) / CH + 1e-6).astype(int)
        return line, np.floor(((x - cx) * z + WIDTH / 2) / CW + 1e-6).astype(int)

    def digit(self, light, a, b):
        n = np.clip((light * 6).astype(int), 0, 5)
        return self.ink[n, self.dice[a % 256, b % 256] % 4], n

    def _backdrop(self, t):
        r, (_, cy, z) = self.r, self.cam
        zl = 1 + (z - 1) * .3
        x, y = self.wx, self.wy
        ex, ey, phase, speed, glyph = self.stars
        b = .30 + .70 * np.maximum(0, np.sin(TAU * (speed * t / LOOP + phase)))
        f = np.floor(((ey - 360 - (cy - 360) * .35) * zl + 360) / CH).astype(int)
        c = np.floor(((ex - 270) * zl + 270) / CW).astype(int)
        r.plot(f, c, glyph, np.array([165, 176, 196]) * (b * (.4 + .6 * phase))[:, None], obj=False)
        for layer, (tall, foot, tone) in enumerate(((1.35, -8, 0), (.85, 6, 1))):
            alt = np.zeros(self.px.shape)
            for i, (q, h) in enumerate(self.pines):
                if i % 2 == layer:
                    rise = HORIZON + foot - y
                    side = h * tall * .30 * (1 - rise / (h * tall)) * (.62 + .38 * (1 - (rise / 15) % 1))
                    alt = np.maximum(alt, (np.abs(x - q - 13 * layer) < side) & (rise > 0))
            m = alt > 0
            n = self.dice[self.row + 31 * layer, self.col] % 7
            r.put(m, np.where(n < 3, NUM["1"], np.where(n < 5, NUM["0"], NUM[":"])),
                  np.array(NIGHT)[np.minimum(tone + (n == 0) + (n == 3), 3)], .30, False)
        p = np.clip((y - HORIZON) / 210, 0, 1.4)
        gx, gy = np.floor((x - 270) / (9 + 5 * p)).astype(int), np.floor(y / 15).astype(int)
        n = self.dice[gx % 256, gy % 256] % 12
        ground = y > HORIZON + 4
        haze = .8 * np.clip(1.25 - (y - GROUND) / 100, 0, 1)
        r.put(ground & (n < 9), codes("--·.-~01=")[np.minimum(n, 8)],
              np.array(NIGHT)[1 + (n % 3 == 0) + (n == 7)] * haze[..., None], .10, False)
        q = .30 * ramp(t, *T_TREE) + .40 * ramp(t, *T_LIGHTS) + .6 * ramp(t, T_STAR, T_STAR + .3)
        if t < T_FALL[0]:
            halo = np.exp(-((x - AXIS) / 175)**2 - ((y - GROUND) / 42)**2) * q
            r.col += np.where(ground, halo, 0)[..., None] * np.array([150, 118, 50])
            r.back += np.where(ground, halo, 0)[..., None] * np.array([26, 20, 8])

    def _ring(self, t, spin):
        q = smooth(ramp(t, *T_RING))
        for rad, n, tone in ((246, len(self.bits), 1.0), (222, 110, .40)):
            a = np.arange(n * 5) / (n * 5) * TAU
            a = a[a < TAU * q]
            i = np.floor(a / TAU * n).astype(int)
            f, c = self.cell(AXIS + rad * np.sin(a + spin), GROUND + rad * TILT * np.cos(a + spin))
            light = (.45 + .55 * (np.cos(a + spin) + 1) / 2) * tone
            fresh = np.exp(-(TAU * q - a) * 2.5) * (q < 1)
            col = np.array(GOLD[3]) * light[:, None] + np.array([255, 255, 255]) * fresh[:, None]
            self.r.plot(f, c, self.bits[i % len(self.bits)] if tone == 1 else NUM["-"], np.minimum(col, 255), .12)

    def _foliage(self, t, spin):
        r = self.r
        x, ys = self.wx - AXIS, self.wy
        y = ys
        for _ in range(5):
            rad = radius((BASE - y) / (BASE - TIP))
            y = ys - TILT * np.sqrt(np.clip(rad * rad - x * x, 0, None))
        h = (BASE - y) / (BASE - TIP)
        tier = np.clip(h, 0, 1)**.92 * 5
        rise = tier % 1
        rad = radius(h) * (1.07 - .27 * rise)
        u = np.clip(x / rad, -1, 1)
        phi = np.arcsin(u)
        ia = np.floor((phi - spin) / TAU * self.NA).astype(int) % self.NA
        ih = np.clip((h * (self.NH - 1)).astype(int), 0, self.NH - 1)
        m = (h > -.012) & (h < 1) & (np.abs(x) < rad * (.93 + .16 * self.edge[ih, ia]))
        front = -.05 + 1.12 * smooth(ramp(t, *T_TREE))**.9
        m &= h + .05 * (self.edge[ih, ia] - .5) < front
        light = .10 + .40 * (np.cos(phi + .62)) + .66 * (self.branches[ih, ia] - .5) + .20 * (1 - rise) - .26 * (rise > .80)
        light = np.clip(light, .19, .93)
        light = np.clip(light + .04 * ramp(t, *T_LIGHTS) + .16 * np.exp(-((t - T_STAR - .1 - (1 - h) * .7) / .10)**2) * 1.8, 0, .99)
        glyph, n = self.digit(light, ih, ia)
        col = np.array(GREEN, np.float32)[n]
        v = self.dice[ih, ia] % 97
        snow = (v < 3) & (rise < .45)
        glyph, col = np.where(snow, NUM["+"], glyph), np.where(snow[..., None], (222, 230, 240), col)
        edge = np.clip(1 - (front - h) / .13, 0, 1) * (t < T_TREE[1] + .1)
        scramble = self.dice[(self.row + int(t * 30) * 7) % 256, (self.col + int(t * 30) * 13) % 256]
        glyph = np.where((edge > .05) & (scramble % 3 > 0), codes("0123456789")[scramble % 10], glyph)
        col = col + (np.array([210, 255, 220]) - col) * (edge**1.4)[..., None]
        r.put(m, glyph, col, .26)

    def _lights(self, t, spin):
        r, q = self.r, ramp(t, *T_LIGHTS)
        if q <= 0:
            return
        def place(alt, ang):
            rad = radius(alt) * .985
            depth = np.cos(ang + spin)
            return AXIS + rad * np.sin(ang + spin), BASE - alt * (BASE - TIP) + TILT * rad * depth, depth
        alt, ang = self.wire
        x, y, depth = place(alt, ang)
        seen = (depth > .02) & (np.arange(len(alt)) < q * len(alt))
        r.plot(*self.cell(x[seen], y[seen]), NUM["-"], np.array([120, 96, 40]) * (.4 + .6 * depth[seen])[:, None], .12)
        alt, ang = self.bulbs
        x, y, depth = place(alt, ang)
        i = np.arange(len(alt))
        seen = (depth > .05) & (i < q * len(alt))
        fresh = np.exp(-np.clip(q * len(alt) - i, 0, None) / 4) * (q < 1)
        pulse = .82 + .30 * np.sin(TAU * (8 * t / LOOP + i * .31))
        pulse = pulse + 1.2 * np.exp(-((t - T_STAR - .1 - (1 - alt) * .7) / .10)**2)
        color = np.array(BULBS, np.float32)[i % len(BULBS)]
        strength = np.clip((pulse + fresh) * (.60 + .45 * depth), .35, 1.4)
        f, c = self.cell(x[seen], y[seen])
        for df, dc, k in ((0, -1, .40), (0, 1, .40), (0, -2, .14), (0, 2, .14),
                          (-1, 0, .30), (1, 0, .38), (1, 1, .16), (1, -1, .16)):
            ff, cc = f + df, c + dc
            ok = (ff >= 0) & (ff < ROWS) & (cc >= 0) & (cc < COLS)
            glow = (color[seen] * (k * strength[seen])[:, None])[ok]
            np.add.at(r.col, (ff[ok], cc[ok]), glow * 1.6)
            np.add.at(r.back, (ff[ok], cc[ok]), glow * .55)
        vivid = np.minimum(color[seen] * strength[seen][:, None], 255)
        r.plot(f, c, NUM["o"], vivid * .28, 0)
        ok = (f >= 0) & (f < ROWS) & (c >= 0) & (c < COLS)
        r.back[f[ok], c[ok]] = vivid[ok]

    def _ornament(self, d, x, y, age, light):
        if age <= 0:
            return
        r = self.r
        f, c = self.cell(np.array([x]), np.array([y]))
        f0, c0 = int(f[0]) - d.h // 2, int(c[0]) - d.w // 2
        i, j = np.mgrid[:d.h, -1:d.w + 1]
        ff, cc = (f0 + i).ravel(), (c0 + j).ravel()
        ok = (ff >= 0) & (ff < ROWS) & (cc >= 0) & (cc < COLS)
        r.col[ff[ok], cc[ok]] *= .28
        r.back[ff[ok], cc[ok]] *= .30
        glyph = d.glyph
        if age < .22:
            glyph = codes("0123456789")[self.dice[d.f + int(age * 30), d.c + 9] % 10]
        white = math.exp(-age * 6)
        col = d.col * light + (255 - d.col * light) * white
        r.plot(f0 + d.f, c0 + d.c, glyph, np.minimum(col * 1.12, 255), .32)

    def _gift(self, d, x, y, age, light):
        if age <= 0:
            return
        r = self.r
        s = self.cam[2] * (1 - math.exp(-9 * age) * math.cos(age * 15))
        w, h = max(1, round(d.w * s)), max(1, round(d.h * s))
        f, c = self.cell(np.array([x]), np.array([y]))
        f0, c0 = int(f[0]) - h + 1, int(c[0]) - w // 2
        i, j = np.mgrid[:h, :w]
        si, sj = ((i + .5) * d.h / h).astype(int), ((j + .5) * d.w / w).astype(int)
        filled = d.filled[si, sj]
        i, j, si, sj = i[filled], j[filled], si[filled], sj[filled]
        n = d.light[si, sj]
        white = math.exp(-age * 7)
        col = d.col[si, sj] * light + (255 - d.col[si, sj] * light) * white
        r.plot(f0 + i, c0 + j, self.ink[n, self.dice[si + 40, sj] % 4], col + (255 - col) * .12, .58)

    def _star(self, t):
        age = t - (T_STAR - .22)
        if age <= 0:
            return
        r, (tip, axis) = self.r, self.cell(AXIS, TIP)
        size = 1 - math.exp(-9 * age) * math.cos(age * 13)
        turn = math.cos(2 * TAU * math.exp(-7 * age))
        i = np.rint((self.row - tip + 2) / size).astype(int) + 2
        j = np.rint((self.col - axis) / size / max(.1, abs(turn))).astype(int) * (1 if turn > 0 else -1) + 4
        inside = (i >= 0) & (i < 6) & (j >= 0) & (j < 9)
        face = np.where(inside, STAR[np.clip(i, 0, 5), np.clip(j, 0, 8)], 0)
        x, y = (self.col - axis) * CW, (self.row - tip + 2) * CH
        d = np.hypot(x, y) + 1e-6
        flash = math.exp(-max(0, t - T_STAR) * 3.2)
        pulse = .5 + .5 * math.sin(TAU * 8 * t / LOOP)
        free = ~r.obj
        halo = np.clip(1 - d / 150, 0, 1)**2 * (.07 + .03 * pulse + .5 * flash) * min(1, size)
        r.back[free] += (np.array(GOLD[2]) * halo[..., None])[free]
        for k in range(8):
            a = k * TAU / 8
            length = (84 + 12 * pulse if k % 2 == 0 else 1) + 190 * flash * (t > T_STAR)
            offset = np.abs(x * math.cos(a) + y * math.sin(a))
            m = free & (offset < (4.6, 6, 7.4, 6)[k % 4]) & (x * math.sin(a) - y * math.cos(a) > 0) & (d < length) & (d > 52)
            r.col[m] = (np.array(GOLD[4]) * np.clip(1.1 - d / length, .16, .8)[..., None])[m]
            r.glyph[m] = NUM["|/-\\"[k % 4]]
            r.obj[m] = True
        glow = np.exp(-((x + y * .6 + 160 - (t % 1.625) * 330) / 20)**2) * .45
        n = np.clip(face, 1, 5) - 1
        col = np.array(GOLD, np.float32)[n]
        col = col + (255 - col) * np.clip(glow + flash * .55, 0, 1)[..., None]
        age, backdrop = t - T_STAR, r.back.copy()
        a, speed, life, glyph = self.sparks
        ok = (age < life) & (age > 0)
        dist = speed * (1 - np.exp(-2.6 * max(0, age))) / 1.4
        f, c = self.cell(AXIS + dist * np.cos(a), self.wy[max(0, tip - 2), 0] + dist * np.sin(a) + 60 * age**2)
        r.plot(f[ok], c[ok], glyph[ok], np.array(GOLD[4]) * (1 - max(0, age) / life[ok])[:, None])
        r.back[:] = backdrop
        self.quiet = d < 60
        r.put(face > 0, self.ink[n + 1, self.dice[self.row, self.col] % 4], col, .5 - .1 * flash)

    def _objects(self, t):
        spin = TAU * t / LOOP
        self._ring(t, spin)
        a, b = T_ORNAMENTS
        boxes = [(ang + spin, d, a + .16 * i) for i, (ang, d) in enumerate(self.gifts)]
        def put_boxes(in_front):
            for ang, d, birth in sorted(boxes, key=lambda q: math.cos(q[0])):
                depth = math.cos(ang)
                if (depth > 0) == in_front:
                    light = .62 + .38 * (depth + 1) / 2
                    self._gift(d, AXIS + 184 * math.sin(ang), GROUND + 6 + 36 * depth, t - birth, light)
        put_boxes(False)
        self._foliage(t, spin)
        self._lights(t, spin)
        for (alt, ang, d), birth in sorted(zip(self.ornaments, self.births), key=lambda q: math.cos(q[0][1] + spin)):
            depth, rad = math.cos(ang + spin), float(radius(alt))
            if depth > .16:
                x, y = AXIS + rad * .95 * math.sin(ang + spin), BASE - alt * (BASE - TIP) + TILT * rad * depth
                self._ornament(d, x, y, t - birth, .5 + .5 * min(1, depth * 1.5))
        put_boxes(True)
        self._star(t)

    def _snowfall(self, t):
        x, phase, laps, amp, glyph, b = self.snow
        v = (phase + laps * t / LOOP) % 1
        f, c = np.floor(v * ROWS).astype(int), np.floor((x + amp * np.sin(TAU * (2 * v + phase))) / CW).astype(int) % COLS
        free = ~self.r.obj[np.clip(f, 0, ROWS - 1), c] | (b > .82)
        free &= ~self.quiet[np.clip(f, 0, ROWS - 1), c]
        free &= (f < 42) | (f > 44) | (t < T_STAR) | (t > T_FALL[0])
        backdrop = self.r.back.copy()
        self.r.plot(f[free], c[free], glyph[free], np.array([214, 222, 236]) * b[free][:, None], 0, False)
        self.r.back[:] = backdrop

    def _greeting(self, t):
        text = " ".join(MESSAGE.lower())
        c = COLS // 2 - len(text) // 2
        self.r.glyph[42:45], self.r.back[42:45] = 0, 0
        for i, letter in enumerate(text):
            q = smooth(ramp(t, T_STAR + .6 + i * .05, T_STAR + 1.2 + i * .05))
            if q > 0 and letter != " ":
                self.r.put((self.row == 43) & (self.col == c + i), NUM[letter], np.array(GOLD[4]) * .72 * q)

    def frame(self, t):
        t %= LOOP
        i = int(t * 240) % len(self.camera[0])
        cy, z = (float(v[i]) for v in self.camera)
        cx = AXIS - CW / 2 / z
        self.cam = cx, cy, z
        self.wx, self.wy = cx + (self.px - WIDTH / 2) / z, cy + (self.py - SCENE_H / 2) / z
        r = self.r
        r.clear()
        self.quiet = np.zeros((ROWS, COLS), bool)
        if t <= T_FALL[0]:
            self._backdrop(t)
            self._objects(t)
            if t > T_STAR:
                self._greeting(t)
        else:
            self._objects(T_FALL[0])
            self._greeting(T_FALL[0])
            obj, glyph, col, back = r.obj.copy(), r.glyph.copy(), r.col.copy(), r.back.copy()
            r.clear()
            self._backdrop(t)
            q = ramp(t, *T_FALL)
            origin = self.row - (q**2 * 78 * self.fall_rate[None] * (1 + .5 * self.row / ROWS)).astype(int)
            ok = origin >= 0
            origin = np.maximum(origin, 0)
            ok &= obj[origin, self.col]
            r.put(ok, glyph[origin, self.col], col[origin, self.col], 0)
            r.back[ok] = back[origin, self.col][ok] * (1 - q)
        self._snowfall(t)
        r.col[45:, :15] *= .45
        r.back[45:, :15] *= .45
        np.clip(r.col, 0, 255, r.col)
        canvas = self.screen.draw(r)
        self.panel.draw(canvas, t)
        return canvas


_scene = None


def _setup(scale):
    global _scene
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    pygame.init()
    _scene = Scene(scale)


def _task(t):
    return pygame.image.tobytes(_scene.frame(t), "RGB")


def export(path, scale, fps):
    import imageio_ffmpeg
    audio = ["-i", MUSIC, "-c:a", "aac", "-b:a", "256k"] if os.path.exists(MUSIC) else []
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{WIDTH * scale}x{HEIGHT * scale}", "-r", str(fps), "-i", "-", *audio, "-c:v", "libx264", "-crf", "16",
               "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    total = round(LOOP * fps)
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    with mp.get_context("spawn").Pool(max(1, min(4, (os.cpu_count() or 2) // 2)), _setup, (scale,)) as pool:
        for n, data in enumerate(pool.imap(_task, [n / fps for n in range(total)], chunksize=10)):
            proc.stdin.write(data)
            if n % fps == 0:
                print(f"\r{n * 100 // total:3d} %", end="", flush=True)
    proc.stdin.close()
    if proc.wait():
        raise SystemExit("ffmpeg could not write the video")
    print(f"\rDone: {path} ({WIDTH * scale}x{HEIGHT * scale}, {LOOP:g} s, {fps} fps)")


def live(scale):
    pygame.init()
    window = pygame.display.set_mode((WIDTH * scale, HEIGHT * scale), pygame.SCALED | pygame.RESIZABLE)
    pygame.display.set_caption("pixel_tree.py")
    scene, clock = Scene(scale), pygame.time.Clock()
    music = None
    if os.path.exists(MUSIC):
        try:
            pygame.mixer.init(48000, -16, 2, 1024)
            music = pygame.mixer.Sound(MUSIC)
        except pygame.error as error:
            print("No sound:", error)
    t, paused = 0.0, False
    if music:
        music.play()
    clock.tick()
    while True:
        dt = min(clock.tick(30) / 1000, .1)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                pygame.quit()
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE:
                    t = 0.0
                    if music:
                        music.stop()
                        music.play()
                        if paused:
                            pygame.mixer.pause()
                elif ev.key == pygame.K_p:
                    paused = not paused
                    if music:
                        (pygame.mixer.pause if paused else pygame.mixer.unpause)()
                elif ev.key == pygame.K_s:
                    pygame.image.save(scene.screen.full, time.strftime("screenshot_%Y%m%d_%H%M%S.png"))
        if not paused:
            t += dt
            if t >= LOOP:
                t %= LOOP
                if music:
                    music.stop()
                    music.play()
            window.blit(scene.frame(t), (0, 0))
        pygame.display.flip()


def main():
    p = argparse.ArgumentParser(description="A Christmas tree made of numbers")
    p.add_argument("--export", metavar="VIDEO.mp4", help="save one full loop and exit")
    p.add_argument("--scale", type=int, choices=(1, 2), help="1 = 540x960, 2 = 1080x1920")
    p.add_argument("--fps", type=int, default=30, help="frame rate of the exported video")
    a = p.parse_args()
    if a.export:
        export(a.export, a.scale or 2, a.fps)
    else:
        live(a.scale or 1)


if __name__ == "__main__":
    main()
