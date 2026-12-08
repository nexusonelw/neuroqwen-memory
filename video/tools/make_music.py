#!/usr/bin/env python3
"""
Render the explainer's soundtrack from its beat timeline (no samples, no network).

    node tools/export_timeline.js > audio/timeline.json
    python tools/make_music.py audio/timeline.json audio/soundtrack.wav

120 BPM in A minor. Every chapter starts on a bar line with an impact (and a riser
before it), the drum energy follows each chapter's `energy`, and every caption
phrase gets a bell accent on the exact eighth note where the text pops in — the
picture's captions and the music are cut to the same grid.

Needs numpy only (the project's .venv has it).
"""

from __future__ import annotations

import json
import sys
import wave

import numpy as np

SR = 44100
rng = np.random.default_rng(20261206)


def midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


# chord = (bass midi, [pad voicing midi])
CH = {
    "Am": (33, [57, 60, 64]),
    "F": (29, [57, 60, 65]),
    "C": (36, [55, 60, 64]),
    "G": (31, [55, 59, 62]),
    "Dm": (38, [57, 62, 65]),
    "E": (28, [56, 59, 64]),
    "Em": (28, [55, 59, 64]),
}
PROG = {
    "calm": ["Am", "F", "C", "G"],
    "tense": ["Am", "F", "Dm", "E"],
    "lift": ["F", "C", "G", "Am"],
    "drive": ["Am", "F", "C", "G"],
}


class Bus:
    def __init__(self, n: int) -> None:
        self.x = np.zeros((2, n), dtype=np.float64)

    def add(self, t0: float, sig: np.ndarray, pan: float = 0.0, gain: float = 1.0) -> None:
        i0 = int(round(t0 * SR))
        if i0 >= self.x.shape[1]:
            return
        if i0 < 0:
            sig = sig[-i0:]
            i0 = 0
        sig = sig[: self.x.shape[1] - i0] * gain
        # equal-power pan
        a = (pan + 1) * np.pi / 4
        self.x[0, i0 : i0 + len(sig)] += sig * np.cos(a)
        self.x[1, i0 : i0 + len(sig)] += sig * np.sin(a)


def tvec(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def pluck(freq: float, dur: float = 0.45, tau: float = 0.13) -> np.ndarray:
    t = tvec(dur)
    env = np.minimum(1, t / 0.004) * np.exp(-t / tau)
    return env * (np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t) + 0.12 * np.sin(6 * np.pi * freq * t))


def bell(freq: float, dur: float = 1.4) -> np.ndarray:
    t = tvec(dur)
    idx = 2.2 * np.exp(-t * 7)
    env = np.minimum(1, t / 0.002) * np.exp(-t * 3.2)
    return env * np.sin(2 * np.pi * freq * t + idx * np.sin(2 * np.pi * freq * 3.5 * t)) + 0.25 * env * np.sin(
        2 * np.pi * freq * 2 * t
    ) * np.exp(-t * 6)


def kick(strength: float = 1.0) -> np.ndarray:
    t = tvec(0.45)
    f = 46 + 120 * np.exp(-t * 32)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 7.5)
    click = rng.standard_normal(len(t)) * np.exp(-t * 400) * 0.25
    return np.tanh((body + click) * 1.6 * strength)


def hp(x: np.ndarray, order: int = 2) -> np.ndarray:
    for _ in range(order):
        x = np.diff(x, prepend=0.0)
    return x


def snare() -> np.ndarray:
    t = tvec(0.3)
    noise = hp(rng.standard_normal(len(t)), 1) * np.exp(-t * 16) * 0.55
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.5
    # three quick hits make it a clap
    clap = noise.copy()
    for d in (0.011, 0.023):
        k = int(d * SR)
        clap[k:] += noise[: len(noise) - k] * 0.6
    return clap + tone


def hat(dur: float = 0.06) -> np.ndarray:
    t = tvec(dur)
    return hp(rng.standard_normal(len(t)), 3) * np.exp(-t * 70) * 0.12


def pad_bar(notes: list[int], dur: float, bright: int, detune_side: float) -> np.ndarray:
    t = tvec(dur)
    att, rel = 0.25, 0.45
    env = np.minimum(1, t / att) * np.minimum(1, np.maximum(0, (dur - t) / rel))
    out = np.zeros(len(t))
    for n in notes:
        f0 = midi(n)
        for cents in (-7 * detune_side, 0.0, 7 * detune_side):
            f = f0 * 2 ** (cents / 1200)
            ph = rng.uniform(0, 2 * np.pi)
            for h in range(1, bright + 1):
                out += np.sin(2 * np.pi * f * h * t + ph * h) / (h**1.35)
    return out * env / (len(notes) * 3)


def bass_note(freq: float, dur: float) -> np.ndarray:
    t = tvec(dur)
    env = np.minimum(1, t / 0.01) * np.minimum(1, np.maximum(0, (dur - t) / 0.05)) * np.exp(-t * 1.5)
    x = np.sin(2 * np.pi * freq * t) + 0.45 * np.sin(4 * np.pi * freq * t) + 0.15 * np.sin(6 * np.pi * freq * t)
    return np.tanh(1.4 * x) * env


def riser(dur: float = 2.0) -> np.ndarray:
    t = tvec(dur)
    p = t / dur
    noise = hp(rng.standard_normal(len(t)), 1)
    # brighten over time by mixing in more high-passed noise
    noise = noise * (0.3 + 0.7 * p) + hp(noise, 1) * p
    sweep = np.sin(2 * np.pi * np.cumsum(220 + 900 * p**2) / SR) * 0.15
    return (noise * 0.18 + sweep) * p**2.2


def impact() -> np.ndarray:
    t = tvec(2.2)
    f = 32 + 40 * np.exp(-t * 6)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.2)
    crash = hp(rng.standard_normal(len(t)), 2) * np.exp(-t * 2.4) * 0.08
    return np.tanh(boom * 1.3) * 0.9 + crash


def convolve_reverb(x: np.ndarray, seconds: float = 2.4) -> np.ndarray:
    n_ir = int(seconds * SR)
    t = np.arange(n_ir) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n_ir) * np.exp(-t * 3.0 / seconds * 2.3)
        ir[: int(0.02 * SR)] = 0  # pre-delay
        ir = hp(ir, 1)
        ir /= np.sqrt(np.sum(ir**2))
        nfft = 1 << 19
        block = nfft - n_ir
        IR = np.fft.rfft(ir, nfft)
        for s in range(0, x.shape[1], block):
            seg = x[ch, s : s + block]
            y = np.fft.irfft(np.fft.rfft(seg, nfft) * IR, nfft)
            e = min(x.shape[1], s + nfft)
            out[ch, s:e] += y[: e - s]
    return out


def main(timeline_path: str, out_path: str) -> None:
    tl = json.load(open(timeline_path, encoding="utf-8"))
    beat = tl["beat"]
    bar = beat * 4
    total = tl["total"]
    n = int(total * SR)

    pad, bass, drums, arp, bells, fx = (Bus(n) for _ in range(6))
    kick_times: list[float] = []
    last_scene = tl["scenes"][-1]["id"]

    chord_at: list[tuple[float, float, str]] = []  # (start, end, chord)

    for si, sc in enumerate(tl["scenes"]):
        s0, dur, energy, mood = sc["start"], sc["dur"], sc["energy"], sc["mood"]
        prog = PROG[mood]
        bars = int(round(dur / bar))
        is_last = sc["id"] == last_scene
        for b in range(bars):
            t0 = s0 + b * bar
            name = prog[b % len(prog)]
            if is_last and b >= bars - 2:
                name = "Am"  # resolve home at the end
            chord_at.append((t0, t0 + bar, name))
            root, voicing = CH[name]
            bright = {1: 4, 2: 6, 3: 8}[energy]
            hold = bar + 0.45 if not (is_last and b == bars - 1) else bar + 1.5
            for side, p in ((1.0, -0.55), (0.6, 0.55)):
                pad.add(t0, pad_bar(voicing, hold, bright, side), pan=p, gain=0.55)

            # bass
            if energy >= 2:
                for e8 in range(8):
                    f = midi(root + (12 if e8 % 4 == 3 else 0))
                    bass.add(t0 + e8 * beat / 2, bass_note(f, beat / 2 * 0.92), gain=0.3)
            else:
                bass.add(t0, bass_note(midi(root), bar * 0.98), gain=0.26)

            # arpeggio (16ths) — sparse in the intro until the brand line
            notes = voicing + [voicing[0] + 12]
            pattern = [0, 1, 2, 3, 2, 1, 2, 3, 0, 2, 1, 3, 2, 1, 3, 2]
            arp_on = not (sc["id"] == "intro" and t0 < 4.9)
            if arp_on:
                for k16 in range(16):
                    if energy == 1 and k16 % 2:
                        continue
                    tt = t0 + k16 * beat / 4
                    nt = notes[pattern[k16]] + 12
                    arp.add(tt, pluck(midi(nt)), pan=-0.35 if k16 % 2 else 0.35, gain=0.11 if k16 % 4 else 0.15)

            # drums — silent for the last two beats before a cut (a breath before the drop)
            for k in range(4):
                tt = t0 + k * beat
                if not is_last and tt >= s0 + dur - 2 * beat - 1e-6:
                    continue
                if energy >= 2 or k == 0:
                    if not (sc["id"] == "intro" and tt < 9.4):
                        g = 0.6 if energy >= 2 else 0.42
                        drums.add(tt, kick(), gain=g)
                        kick_times.append(tt)
                if energy >= 2 and k in (1, 3):
                    drums.add(tt, snare(), gain=0.32 if energy == 2 else 0.4, pan=0.05)
                if energy >= 2 or mood == "tense":
                    drums.add(tt + beat / 2, hat(), pan=0.3, gain=1.0 if energy >= 2 else 0.6)
                if energy >= 3:
                    drums.add(tt + beat / 4, hat(0.04), pan=-0.25, gain=0.55)
                    drums.add(tt + 3 * beat / 4, hat(0.04), pan=-0.25, gain=0.55)

        # chapter cut: riser into it, impact on it
        if si > 0:
            fx.add(s0 - 2.0, riser(2.0), gain=0.75)
            fx.add(s0, impact(), gain=0.8)

        # caption accents: one bell per phrase, climbing the current chord
        for ci, cue in enumerate(sc["cues"]):
            for j, pt in enumerate(cue["phrases"]):
                name = next((c for a, b2, c in chord_at[::-1] if a <= pt + 1e-6), "Am")
                voicing = CH[name][1]
                tone = (voicing + [v + 12 for v in voicing])[j % 6] + 12
                g = 0.2 if j == 0 else 0.13
                bells.add(pt, bell(midi(tone)), pan=(-0.2 if j % 2 else 0.2), gain=g)

    # final hit on the brand line
    fin = tl["scenes"][-1]["cues"][-1]["t"]
    fx.add(fin, impact(), gain=1.0)

    # sidechain: pad and bass breathe with the kick
    duck = np.zeros(n)
    dk = np.exp(-np.arange(int(0.4 * SR)) / SR * 9)
    for kt in kick_times:
        i0 = int(round(kt * SR))
        seg = dk[: max(0, min(len(dk), n - i0))]
        duck[i0 : i0 + len(seg)] = np.maximum(duck[i0 : i0 + len(seg)], seg)
    side = 1 - 0.55 * duck

    # intro swell
    swell = np.ones(n)
    k = int(3.0 * SR)
    swell[:k] = np.linspace(0, 1, k) ** 1.6

    dry = pad.x * side * swell * 0.9 + bass.x * side * 0.8 + drums.x * 0.9 + arp.x + bells.x + fx.x
    # ping-pong dotted-eighth echo on the bells
    echo = np.zeros_like(bells.x)
    d = int(0.375 * SR)
    mono = bells.x.mean(axis=0)
    for i, g in enumerate((0.38, 0.24, 0.14), start=1):
        echo[i % 2, d * i :] += mono[: n - d * i] * g
    send = pad.x * 0.35 * swell + arp.x * 0.5 + bells.x * 0.6 + echo + drums.x * 0.08
    wet = convolve_reverb(send)
    mix = dry + echo * 0.8 + wet * 0.42

    # master: soft-clip only the rarest peaks, fade out (loudness is set by ffmpeg loudnorm)
    peak = np.percentile(np.abs(mix), 99.97)
    mix = np.tanh(mix / peak * 0.85)
    fo = int(4.0 * SR)
    mix[:, -fo:] *= np.linspace(1, 0, fo) ** 1.5
    mix *= 0.89 / np.max(np.abs(mix))

    pcm = (mix.T * 32767).astype("<i2")
    with wave.open(out_path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print(f"wrote {out_path}: {total:.1f}s, {len(kick_times)} kicks, "
          f"{sum(len(c['phrases']) for s in tl['scenes'] for c in s['cues'])} caption accents")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "audio/timeline.json",
         sys.argv[2] if len(sys.argv) > 2 else "audio/soundtrack.wav")
