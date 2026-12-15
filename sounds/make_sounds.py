#!/usr/bin/env python3
"""Synthesise the built-in sounds (stdlib only, deterministic), 48 kHz mono 16-bit:
sfx/<category>/<clip>.wav (short effects) and bgm/<category>/<clip>.wav (background music loops).

    python3 sounds/make_sounds.py

The files are made from scratch here, so they are CC0 (see LICENSES.csv). To add a recorded sound, put it in
<kind>/<category>/ and add a row with its source and license to LICENSES.csv; files without a row are not used.
The categories and the descriptions the language model reads are in src/lss/sounds/builtin.py.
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


# ---------- background music: loops whose length is a whole number of bars ----------

A4 = 440.0


def hz(note):
    """MIDI note number -> frequency."""
    return A4 * 2 ** ((note - 69) / 12)


class Loop:
    """A buffer of `bars` bars; notes that ring past the end continue at the start, so the loop is seamless."""

    def __init__(self, bpm, bars, beats=4):
        self.beat = 60 / bpm
        self.size = round(bars * beats * self.beat * RATE)
        self.data = [0.0] * self.size

    def add(self, at_beat, samples, gain=1.0):
        first = round(at_beat * self.beat * RATE)
        for n, x in enumerate(samples):
            self.data[(first + n) % self.size] += x * gain


def tone(freq, seconds, attack, decay, harmonics=((1, 1.0),), release=0.02):
    """Sum of sine partials with a linear attack, exponential decay and a short release at the end."""
    out, n_total = [], int(seconds * RATE)
    for n in range(n_total):
        t = n / RATE
        env = min(1.0, t / attack) * math.exp(-t * decay) * min(1.0, (n_total - n) / (release * RATE))
        out.append(env * sum(a * math.sin(2 * math.pi * freq * k * t) for k, a in harmonics))
    return out


def kick():
    return sweep(0.25, lambda t: 45 + 90 * math.exp(-t * 30), lambda t: min(1, t / 0.002) * math.exp(-t * 14))


def hat(seed):
    rng = random.Random(seed)
    out, prev = [], 0.0
    for n in range(int(0.05 * RATE)):
        x = rng.uniform(-1, 1)
        out.append((x - prev) * math.exp(-n / RATE * 90))  # first difference: only the high end
        prev = x
    return out


def upbeat():
    """120 bpm, C G Am F, plucked off-beat chords, bass, kick, hi-hat and a pentatonic melody. 16 s."""
    song = Loop(120, 8)
    chords = [(48, (60, 64, 67)), (43, (59, 62, 67)), (45, (60, 64, 69)), (41, (60, 65, 69))]
    pluck = ((1, 1.0), (2, 0.35), (3, 0.15))
    rng = random.Random(7)
    scale = [72, 74, 76, 79, 81, 84]
    for bar in range(8):
        root, chord = chords[bar // 2]
        for beat in range(4):
            at = bar * 4 + beat
            if beat in (0, 2):
                song.add(at, kick(), 0.8)
                song.add(at, tone(hz(root), 0.45, 0.005, 6, ((1, 1.0), (2, 0.3))), 0.55)
            for note in chord:
                song.add(at + 0.5, tone(hz(note), 0.3, 0.003, 12, pluck), 0.16)
            for half in (0, 0.5):
                song.add(at + half, hat(at * 2 + int(half * 2)), 0.12)
            if rng.random() < 0.6:
                song.add(at + rng.choice((0, 0.5)), tone(hz(rng.choice(scale)), 0.35, 0.004, 8, pluck), 0.22)
    return song.data


def calm():
    """75 bpm, Fmaj7 Em7 Dm7 Cmaj7 as soft pads, with a slow bell arpeggio. 19.2 s."""
    song = Loop(75, 6)
    chords = [(53, 57, 60, 64), (52, 55, 59, 62), (50, 53, 57, 60), (48, 52, 55, 59), (53, 57, 60, 64), (55, 59, 62, 65)]
    for bar, chord in enumerate(chords):
        for note in chord:
            for detune in (0.998, 1.002):
                song.add(bar * 4, tone(hz(note) * detune, 3.4, 0.8, 0.25, ((1, 1.0), (2, 0.12)), release=0.6), 0.07)
        for step, k in enumerate((0, 2, 1, 3, 2, 0, 3, 1)):
            song.add(bar * 4 + step * 0.5, tone(hz(chord[k] + 24), 1.2, 0.004, 3.5, ((1, 1.0), (2.76, 0.2))), 0.1)
    return song.data


def suspense():
    """96 bpm in A minor: a low pulse on the eighths, a ticking clock, a creeping two-note figure. 20 s."""
    song = Loop(96, 8)
    for bar in range(8):
        root = 33 if bar % 4 < 2 else 34  # A1, then a half step up for tension
        for eighth in range(8):
            at = bar * 4 + eighth / 2
            song.add(at, tone(hz(root), 0.28, 0.01, 7, ((1, 1.0), (2, 0.5), (3, 0.2))), 0.45 if eighth % 2 == 0 else 0.3)
        for beat in range(4):
            song.add(bar * 4 + beat, tone(2400, 0.03, 0.0005, 120, ((1, 1.0), (1.5, 0.5))), 0.18)
        for k, note in enumerate((69, 70) if bar % 2 == 0 else (69, 68)):
            song.add(bar * 4 + 2 * k, tone(hz(note), 1.9, 0.3, 0.9, ((1, 1.0), (2, 0.1)), release=0.3), 0.12)
    return song.data


def save(rel, samples, peak_to=0.7, fade=True):
    if fade:
        n_fade = int(0.01 * RATE)
        for n in range(n_fade):
            samples[-1 - n] *= n / n_fade
    peak = max(abs(x) for x in samples)
    data = array.array("h", (round(x / peak * peak_to * 32767) for x in samples))
    path = ROOT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(data.tobytes())
    print(path.relative_to(ROOT), f"{len(samples) / RATE:.2f} s")


SFX = {
    "surprise/record-scratch": record_scratch,
    "funny/boing": boing,
    "funny/laugh-short": laugh_short,
    "focus/ding": ding,
    "pop/pop": pop,
    "transition/whoosh": whoosh,
}
BGM = {"upbeat/upbeat": upbeat, "calm/calm": calm, "suspense/suspense": suspense}

if __name__ == "__main__":
    for name, make in SFX.items():
        save(f"sfx/{name}.wav", make())
    for name, make in BGM.items():  # loops: no fade at the end, a softer peak
        save(f"bgm/{name}.wav", make(), peak_to=0.5, fade=False)
