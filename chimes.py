import math
import os
import wave

import numpy as np

from pixel_tree import LOOP, T_ORNAMENTS, T_TREE, T_FALL, T_STAR, T_LIGHTS, ornaments

HZ = 48000
N = round(LOOP * HZ)
TUBES = [261.63 * 2 ** (s / 12) for s in (0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24)]
MODES = ((1.0, 1.0, 2.5), (2.756, .15, .8), (5.404, .035, .3), (8.933, .008, .15))
PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chimes.wav")


def tube(hz, strength, rng):
    t = np.arange(round(7 * HZ)) / HZ
    s = np.zeros_like(t)
    length = (700 / hz) ** .45
    for ratio, weight, decay in MODES:
        f = hz * ratio
        if f < 16000:
            weight = weight * strength ** (.25 * (ratio - 1))
            for detune in (-.0007, .0007):
                s += .5 * weight * np.exp(-t / (decay * length / 2)) * np.sin(math.tau * f * (1 + detune) * t + rng.uniform(0, .6))
    strike = rng.normal(size=len(t)) * np.exp(-t / .004) * .008
    return (s + strike) * np.sin(math.pi / 2 * np.minimum(1, t / .012)) ** 2 * np.minimum(1, (7 - t) / .5) * strength


def score(rng):
    notes = []

    def play(t, i, strength):
        notes.append((t % LOOP, TUBES[i], strength, (i / (len(TUBES) - 1) - .5) * 1.3))

    a, b = T_TREE
    for k, i in enumerate((0, 2, 3, 5, 4, 6, 8)):
        play(a - .2 + (b - a) * (k / 6) ** .9 + rng.uniform(-.04, .04), i, .20 + .025 * k)
    a, b = T_LIGHTS
    for k in range(7):
        play(a + .12 + (b - a - .2) * k / 6 + rng.uniform(-.05, .05), int(rng.integers(6, 11)), rng.uniform(.09, .20))
    a, b = T_ORNAMENTS
    count = len(ornaments())
    for k in range(count):
        play(a + .35 + (b - a - .35) * k / (count - 1), (4, 7, 5, 8, 3, 6, 9, 5, 8, 7, 10)[k % 11], .24)
    for i, f in ((0, .42), (3, .32), (5, .40), (7, .30), (10, .26)):
        play(T_STAR + rng.uniform(0, .012), i, f)
    notes.append((T_STAR, TUBES[0] * .75, .34, 0))
    for k, i in enumerate((10, 8, 9, 7, 8, 6, 7)):
        play(T_STAR + .22 + .13 * k + rng.uniform(-.03, .03), i, .26 - .02 * k)
    for t0, tones in ((8.15, (5, 7, 8)), (9.2, (3, 6, 5, 9)), (10.35, (4, 7, 5)), (11.2, (8, 6))):
        t = t0
        for i in tones:
            play(t, i, rng.uniform(.18, .32))
            t += rng.uniform(.13, .30)
    a, b = T_FALL
    for k, i in enumerate((10, 9, 8, 7, 6, 5, 4, 3, 1, 0)):
        play(a + (b - a) * (k / 9) ** .8, i, .24 - .012 * k)
    return notes


def wind(rng):
    f = np.fft.rfftfreq(N, 1 / HZ)
    shape = np.exp(-(np.log(np.maximum(f, 1) / 420) / .75) ** 2)
    t = np.arange(N) / N
    gust = .55 + .25 * np.sin(math.tau * (2 * t - .15)) + .2 * np.sin(math.tau * (5 * t + .3))
    tracks = [np.fft.irfft(np.fft.rfft(rng.normal(size=N)) * shape, N) for _ in range(2)]
    return np.array([p / np.abs(p).max() * gust for p in tracks])


def room(x, rng):
    t = np.arange(round(3.2 * HZ)) / HZ
    out = np.zeros_like(x)
    f = np.fft.rfftfreq(N, 1 / HZ)
    for side in range(2):
        echo = np.zeros(N)
        echo[:len(t)] = rng.normal(size=len(t)) * np.exp(-t / .55) * np.minimum(1, t / .02)
        echo /= np.sqrt((echo ** 2).sum())
        out[side] = np.fft.irfft(np.fft.rfft(x[side]) * np.fft.rfft(echo) / (1 + (f / 2600) ** 2), N)
    return out


def compose():
    rng = np.random.default_rng(25)
    dry = np.zeros((2, N))
    for t, hz, strength, side in score(rng):
        s = tube(hz, strength, rng)
        where = (round(t * HZ) + np.arange(len(s))) % N
        pan = (side + 1) * math.pi / 4
        dry[0, where] += s * math.cos(pan)
        dry[1, where] += s * math.sin(pan)
    x = dry + .34 * room(dry, rng) + .045 * wind(rng)
    x = np.tanh(x / np.abs(x).max() * .9)
    return x / np.abs(x).max() * .6


def save(path=PATH):
    x = (compose().T * 32767).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(HZ)
        f.writeframes(x.tobytes())
    return path


if __name__ == "__main__":
    print("Done:", save())
