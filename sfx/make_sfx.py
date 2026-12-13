#!/usr/bin/env python3
"""Synthesise the built-in sound effects (stdlib only, deterministic). Output: <tag>/<tag>-1.wav, 48 kHz mono 16-bit.

    python3 sfx/make_sfx.py

The files are made from scratch here, so they are CC0 (see LICENSES.csv). To add a recorded effect, put it in
sfx/<tag>/ and add a row with its source and license to LICENSES.csv; files without a row are not used.
"""

import array
import math
import random
import wave
from pathlib import Path

RATE = 48000
ROOT = Path(__file__).resolve().parent


def render(seconds, sample):
    return [sample(n / RATE) for n in range(int(seconds * RATE))]


def sweep(seconds, freq, amp):
    """Sine with a time-varying frequency; phase is integrated so there are no clicks."""
    phase, out = 0.0, []
    for n in range(int(seconds * RATE)):
        t = n / RATE
        phase += 2 * math.pi * freq(t) / RATE
        out.append(math.sin(phase) * amp(t))
    return out


def noise_band(seconds, cutoff, amp, seed):
    """White noise through a resonant state-variable band-pass with a moving centre frequency."""
    rng, low, band, out = random.Random(seed), 0.0, 0.0, []
    for n in range(int(seconds * RATE)):
        t = n / RATE
        f = 2 * math.sin(math.pi * min(cutoff(t), RATE / 7) / RATE)
        high = rng.uniform(-1, 1) - low - 0.6 * band
        band += f * high
        low += f * band
        out.append(band * amp(t))
    return out


def pop():
    return sweep(0.12, lambda t: 350 + 900 * math.exp(-t * 60), lambda t: min(1, t / 0.002) * math.exp(-t * 45))


def ding():
    partials = [(1, 1.0, 5), (2.76, 0.45, 8), (5.4, 0.2, 14)]
    return render(
        0.9,
        lambda t: min(1, t / 0.002) * sum(a * math.exp(-t * d) * math.sin(2 * math.pi * 1320 * k * t) for k, a, d in partials),
    )


def whoosh():
    return noise_band(0.6, lambda t: 300 + 3200 * math.sin(math.pi * t / 0.6) ** 2, lambda t: math.sin(math.pi * t / 0.6) ** 2, 1)


def boing():
    return sweep(
        0.7,
        lambda t: 170 + 120 * t + 70 * math.sin(2 * math.pi * 14 * t) * math.exp(-t * 3),
        lambda t: min(1, t / 0.005) * math.exp(-t * 5),
    )


def record_scratch():
    """Two strokes: fast forward, then back."""

    def stroke(t):
        return math.sin(math.pi * t / 0.16) if t < 0.16 else math.sin(math.pi * (t - 0.16) / 0.26) if t < 0.42 else 0.0

    noise = noise_band(0.45, lambda t: 500 + 4500 * stroke(t), stroke, 2)
    tone = sweep(0.45, lambda t: 200 + 900 * stroke(t), lambda t: 0.35 * stroke(t))
    return [a + b for a, b in zip(noise, tone, strict=True)]


def laugh_short():
    """Four falling "ha" syllables: a buzzy voice source through two vowel formants."""
    out = [0.0] * int(0.75 * RATE)
    for k in range(4):
        pitch, phase = 330 - 25 * k, 0.0
        low, band = [0.0, 0.0], [0.0, 0.0]
        rng = random.Random(10 + k)
        for n in range(int(0.13 * RATE)):
            t = n / RATE
            phase = (phase + pitch * (1 - 0.6 * t) / RATE) % 1.0
            source = 2 * phase - 1 + 0.25 * rng.uniform(-1, 1)
            value = 0.0
            for j, (centre, gain) in enumerate(((800, 1.0), (1250, 0.7))):
                f = 2 * math.sin(math.pi * centre / RATE)
                high = source - low[j] - 0.15 * band[j]
                band[j] += f * high
                low[j] += f * band[j]
                value += gain * band[j]
            envelope = math.sin(math.pi * t / 0.13) ** 0.6
            out[int((0.02 + 0.17 * k) * RATE) + n] += value * envelope * (1 - 0.15 * k)
    return out


def save(tag, samples):
    fade = int(0.01 * RATE)
    for n in range(fade):
        samples[-1 - n] *= n / fade
    peak = max(abs(x) for x in samples)
    data = array.array("h", (round(x / peak * 0.7 * 32767) for x in samples))
    path = ROOT / tag / f"{tag}-1.wav"
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())
    print(path.relative_to(ROOT), f"{len(samples) / RATE:.2f} s")


if __name__ == "__main__":
    for tag, make in {"pop": pop, "ding": ding, "whoosh": whoosh, "boing": boing, "record-scratch": record_scratch, "laugh-short": laugh_short}.items():
        save(tag, make())
