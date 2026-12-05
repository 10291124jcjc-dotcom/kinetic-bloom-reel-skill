"""
Berlin Hypnotic Ambient Synth Audio Synthesizer for Kinetic Bloom Reels.

Generates a lush, evolving, seamless-loop-friendly 44.1kHz stereo ambient soundtrack
matching the hypnotic mood of @teknosis_sis:
  - Warm detuned analog-style evolving synth pads (4 rich seventh/ninth chords)
  - Breathing low-pass harmonic shimmer synced to the flower bloom cycles
  - Crystalline glass/kalimba stereo arpeggio drops with ping-pong delay
  - Deep velvety sub-bass foundation
  - Multi-tap circular stereo reverb (seamless at loop boundary)
  - Mastered cleanly to ~-16.0 dBFS RMS, Peak <= -1.5 dBFS
"""

from __future__ import annotations

import math
import wave
from typing import Any, Dict, List

import numpy as np
from scipy.signal import butter, sosfiltfilt


SR = 44100


def midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


# Curated Berlin ambient chord palettes (4 chords, 1 per visual loop cycle)
MOOD_CHORDS: Dict[str, Dict[str, Any]] = {
    "berlin_dream": {
        "chords": [
            [41, 48, 52, 55, 57, 60],  # Fmaj9
            [38, 45, 48, 52, 53, 57],  # Dm9
            [34, 41, 45, 48, 50, 53],  # Bbmaj9
            [36, 43, 45, 50, 52, 55],  # C6/9
        ],
        "arp_scale": [65, 67, 69, 72, 74, 76, 79, 81],  # F major pentatonic/lydian
    },
    "obsidian_pulse": {
        "chords": [
            [36, 43, 46, 50, 53, 55],  # Cm11
            [32, 39, 43, 46, 48, 51],  # Abmaj9
            [34, 41, 45, 48, 50, 55],  # Bb6/9
            [31, 38, 41, 46, 48, 50],  # Gm11
        ],
        "arp_scale": [60, 62, 63, 67, 70, 72, 74, 79],  # C minor9
    },
    "glass_gallery": {
        "chords": [
            [40, 47, 51, 54, 56, 59],  # Emaj9
            [37, 44, 47, 51, 52, 56],  # C#m9
            [33, 40, 44, 47, 49, 52],  # Amaj9
            [35, 42, 44, 49, 51, 54],  # B6/9
        ],
        "arp_scale": [64, 66, 68, 71, 73, 75, 78, 80],  # E major9
    },
}


def _warm_osc(freq: float, t: np.ndarray, phase0: float = 0.0) -> np.ndarray:
    """Band-limited warm analog pad waveform (fundamental + soft odd/even harmonics)."""
    w = 2.0 * math.pi * freq * t + phase0
    return (
        1.00 * np.sin(w)
        + 0.34 * np.sin(2.0 * w + 0.4)
        + 0.16 * np.sin(3.0 * w + 1.1)
        + 0.08 * np.sin(4.0 * w + 0.7)
        + 0.035 * np.sin(5.0 * w)
    ) / 1.45


def _circular_add(buf: np.ndarray, start_idx: int, grain: np.ndarray) -> None:
    """Wrap-around add into stereo buffer so reverb/delays remain 100% seamless."""
    n = buf.shape[0]
    m = grain.shape[0]
    start = start_idx % n
    end = start + m
    if end <= n:
        buf[start:end] += grain
    else:
        first = n - start
        buf[start:] += grain[:first]
        rem = m - first
        buf[:rem] += grain[first : first + min(rem, n)]


def _circular_reverb(sig: np.ndarray, sr: int = SR, wet: float = 0.38) -> np.ndarray:
    """Lush prime-tap circular stereo shimmer reverb (exact wrap at loop boundary)."""
    out = np.zeros_like(sig)
    # Multi-tap early + late reflections in seconds
    taps = [
        (0.061, 0.24, 0.18),
        (0.113, 0.18, 0.23),
        (0.197, 0.20, 0.15),
        (0.311, 0.14, 0.19),
        (0.467, 0.15, 0.11),
        (0.683, 0.10, 0.13),
        (0.941, 0.09, 0.07),
        (1.277, 0.06, 0.08),
        (1.693, 0.05, 0.04),
    ]
    for dt, gl, gr in taps:
        shift = int(round(dt * sr))
        rolled = np.roll(sig, shift, axis=0)
        # Cross-feed stereo channels for wide ambient cloud
        out[:, 0] += rolled[:, 0] * gl + rolled[:, 1] * (gr * 0.55)
        out[:, 1] += rolled[:, 1] * gr + rolled[:, 0] * (gl * 0.55)

    # Gentle high-cut damping on reverb tail for warm Berlin studio tone
    sos_lp = butter(2, 3400.0 / (0.5 * sr), btype="low", output="sos")
    out[:, 0] = sosfiltfilt(sos_lp, out[:, 0])
    out[:, 1] = sosfiltfilt(sos_lp, out[:, 1])
    return sig * (1.0 - wet * 0.45) + out * wet


def synthesize_ambient_audio(cfg: Dict[str, Any], duration_s: float, out_wav: str) -> Dict[str, float]:
    """Synthesize a seamless-loop stereo Berlin ambient synth track and write 16-bit WAV."""
    n_samples = int(round(duration_s * SR))
    t = np.arange(n_samples, dtype=np.float64) / SR

    mood_name = cfg.get("audio_mood", "berlin_dream")
    mood = MOOD_CHORDS.get(mood_name, MOOD_CHORDS["berlin_dream"])
    chords: List[List[int]] = mood["chords"]
    arp_scale: List[int] = mood["arp_scale"]
    loop_sec = float(cfg.get("loop_seconds", 7.0))
    bloom_cycles = int(cfg.get("bloom_cycles", 3))
    seed = int(cfg.get("seed", 108))
    rng = np.random.default_rng(seed)

    buf = np.zeros((n_samples, 2), dtype=np.float64)

    # 1. Evolving 4-chord warm detuned pad (crossfaded cleanly across loop boundaries)
    n_chords = len(chords)
    chord_dur = duration_s / n_chords
    xfade = min(1.8, chord_dur * 0.28)

    # Harmonic breathing LFO synced to bloom pulses
    bloom_hz = bloom_cycles / max(1.0, loop_sec)
    breath_lfo = 0.72 + 0.28 * np.sin(2.0 * math.pi * bloom_hz * t - math.pi * 0.5)
    slow_pan = 0.5 + 0.30 * np.sin(2.0 * math.pi * (1.0 / max(2.0, loop_sec)) * t)

    pad_l = np.zeros(n_samples, dtype=np.float64)
    pad_r = np.zeros(n_samples, dtype=np.float64)
    sub = np.zeros(n_samples, dtype=np.float64)

    for ci, chord in enumerate(chords):
        center_t = (ci + 0.5) * chord_dur
        # Periodic distance on circle [0, duration_s) for exact wrap-around crossfade
        dt = ((t - center_t + 0.5 * duration_s) % duration_s) - 0.5 * duration_s
        half_w = 0.5 * chord_dur
        # Raised-cosine plateau envelope per chord
        env = np.clip((half_w + 0.5 * xfade - np.abs(dt)) / xfade, 0.0, 1.0)
        env = 0.5 - 0.5 * np.cos(env * math.pi)

        # Sub-bass root (exact integer cycle quantization for clean wrap)
        root_hz = midi_to_hz(chord[0])
        root_hz_q = round(root_hz * duration_s) / duration_s
        sub += env * np.sin(2.0 * math.pi * root_hz_q * t) * 0.28

        for ni, midi_note in enumerate(chord[1:]):
            f_base = midi_to_hz(midi_note)
            # Quantize to exact periodic harmonic of duration_s -> zero phase click at loop!
            f_c = round(f_base * duration_s) / duration_s
            f_lo = round(f_base * 0.9965 * duration_s) / duration_s
            f_hi = round(f_base * 1.0035 * duration_s) / duration_s

            voice_l = _warm_osc(f_c, t, ni * 0.9) * 0.55 + _warm_osc(f_lo, t, ni * 1.7) * 0.45
            voice_r = _warm_osc(f_c, t, ni * 0.9 + 0.4) * 0.55 + _warm_osc(f_hi, t, ni * 2.3) * 0.45

            w_note = 0.14 if ni < 3 else 0.10
            pan_v = 0.35 + 0.30 * ((ni % 3) / 2.0)
            pad_l += env * voice_l * w_note * (1.0 - pan_v * 0.35)
            pad_r += env * voice_r * w_note * (0.65 + pan_v * 0.35)

    # Low-pass warmth on pads + airy upper shimmer modulated by bloom breath
    sos_warm = butter(3, 1450.0 / (0.5 * SR), btype="low", output="sos")
    sos_air = butter(2, [1100.0 / (0.5 * SR), 3800.0 / (0.5 * SR)], btype="band", output="sos")

    warm_l = sosfiltfilt(sos_warm, pad_l)
    warm_r = sosfiltfilt(sos_warm, pad_r)
    air_l = sosfiltfilt(sos_air, pad_l) * breath_lfo * 0.55
    air_r = sosfiltfilt(sos_air, pad_r) * breath_lfo * 0.55

    buf[:, 0] += warm_l * (0.90 + 0.15 * slow_pan) + air_l + sub
    buf[:, 1] += warm_r * (1.05 - 0.15 * slow_pan) + air_r + sub

    # 2. Crystalline glass / kalimba arpeggio drops synced to the 7s loop grid
    step_sec = loop_sec / 12.0  # 12 hypnotic pulses per 7s loop (~0.583s)
    n_steps = int(round(duration_s / step_sec))
    pattern = [0, 2, 4, 3, 5, 2, 6, 4, 7, 5, 3, 1]

    arp_buf = np.zeros((n_samples, 2), dtype=np.float64)
    grain_len = int(round(1.65 * SR))
    tg = np.arange(grain_len, dtype=np.float64) / SR

    for step_i in range(n_steps):
        # Leave graceful breathing rests on select beats so it feels human & hypnotic
        if step_i % 6 == 5:
            continue
        t_hit = step_i * step_sec
        idx_hit = int(round(t_hit * SR))
        note_idx = pattern[step_i % len(pattern)]
        # Gently lift octave on second half of track for musical evolution
        oct_shift = 12 if (step_i >= n_steps // 2 and step_i % 4 == 0) else 0
        freq = midi_to_hz(arp_scale[note_idx % len(arp_scale)] + oct_shift)

        # Delicate crystalline bell pluck (pure fundamental + soft 2x/3x FM glass overtone)
        atk = np.minimum(1.0, tg / 0.012)
        dec1 = np.exp(-tg / 0.42)
        dec2 = np.exp(-tg / 0.14)
        mod = 0.35 * dec2 * np.sin(2.0 * math.pi * (freq * 2.0) * tg)
        pluck = atk * (
            0.78 * dec1 * np.sin(2.0 * math.pi * freq * tg + mod)
            + 0.22 * dec2 * np.sin(2.0 * math.pi * (freq * 3.0) * tg)
        )

        # Gentle velocity swell across the track
        vel = (0.11 + 0.05 * math.sin(2.0 * math.pi * step_i / 12.0)) * (0.85 + 0.25 * rng.random())
        pan = 0.25 + 0.50 * ((step_i % 5) / 4.0)
        grain = np.stack([pluck * vel * (1.0 - pan), pluck * vel * pan], axis=-1)
        _circular_add(arp_buf, idx_hit, grain)

        # Stereo ping-pong echo 1 & 2
        d1 = int(round(step_sec * 1.5 * SR))
        d2 = int(round(step_sec * 3.0 * SR))
        _circular_add(arp_buf, idx_hit + d1, np.stack([grain[:, 1] * 0.42, grain[:, 0] * 0.42], axis=-1))
        _circular_add(arp_buf, idx_hit + d2, grain * 0.20)

    # 3. Delicate high ethereal harmonic shimmer swells (1 per loop)
    shimmer = np.zeros((n_samples, 2), dtype=np.float64)
    n_loops = max(1, int(round(duration_s / loop_sec)))
    for li in range(n_loops):
        t_sw = (li + 0.35) * loop_sec
        sw_len = int(round(3.8 * SR))
        ts = np.arange(sw_len, dtype=np.float64) / SR
        sw_env = np.sin(math.pi * ts / 3.8) ** 2
        f_sh = midi_to_hz(arp_scale[(li * 2 + 4) % len(arp_scale)] + 12)
        sig_s = sw_env * (
            0.055 * np.sin(2.0 * math.pi * f_sh * ts)
            + 0.030 * np.sin(2.0 * math.pi * (f_sh * 1.5) * ts)
        )
        pan_s = 0.35 if li % 2 == 0 else 0.65
        _circular_add(shimmer, int(round(t_sw * SR)), np.stack([sig_s * (1.0 - pan_s), sig_s * pan_s], axis=-1))

    mix = buf + arp_buf + shimmer

    # 4. Lush circular stereo reverb
    mix = _circular_reverb(mix, SR, wet=0.40)

    # 5. Clean sub-sonic DC high-pass at 28 Hz
    sos_hp = butter(2, 28.0 / (0.5 * SR), btype="high", output="sos")
    mix[:, 0] = sosfiltfilt(sos_hp, mix[:, 0])
    mix[:, 1] = sosfiltfilt(sos_hp, mix[:, 1])

    # 6. Normalize cleanly to target -16.0 dBFS RMS with soft-knee peak safety
    rms = float(np.sqrt(np.mean(mix * mix)) + 1e-12)
    target_rms = 10.0 ** (-16.0 / 20.0)
    mix = mix * (target_rms / rms)

    # Soft tanh limiter if peaks approach -1.5 dBFS (0.841)
    peak_limit = 10.0 ** (-1.5 / 20.0)
    peak = float(np.max(np.abs(mix)))
    if peak > peak_limit:
        mix = peak_limit * np.tanh(mix / peak_limit)

    final_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(mix * mix)) + 1e-12))
    final_peak_db = 20.0 * math.log10(float(np.max(np.abs(mix)) + 1e-12))

    pcm = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

    return {"rms_db": round(final_rms_db, 2), "peak_db": round(final_peak_db, 2)}
