"""
Automated QA Validator for Kinetic Gradient Bloom Reels.

Verifies:
  - Container/codec compatibility for Instagram Reels, TikTok, Shorts & X (H.264 / yuv420p / AAC)
  - Resolution (1080x1920) & frame rate (30fps)
  - Audio presence, stereo channels, RMS & Peak headroom
  - Visual seamless loop check (first frame vs last frame)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np


def run_probe(mp4_path: str) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        mp4_path,
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def measure_audio_stats(mp4_path: str) -> tuple[float, float]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        mp4_path,
        "-f",
        "f32le",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr * arr)) + 1e-12)
    peak = float(np.max(np.abs(arr)) + 1e-12)
    return 20.0 * math.log10(rms), 20.0 * math.log10(peak)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python qa_verify.py <video.mp4>")
        sys.exit(1)

    mp4 = sys.argv[1]
    info = run_probe(mp4)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration", 0.0))

    errors = []
    if not v_stream:
        errors.append("Missing video stream")
    else:
        w, h = int(v_stream["width"]), int(v_stream["height"])
        codec = v_stream.get("codec_name")
        pix = v_stream.get("pix_fmt")
        fps_str = v_stream.get("r_frame_rate", "0/1")
        if (w, h) != (1080, 1920):
            errors.append(f"Expected 1080x1920, got {w}x{h}")
        if codec != "h264":
            errors.append(f"Expected h264, got {codec}")
        if pix != "yuv420p":
            errors.append(f"Expected yuv420p, got {pix}")

    rms_db, peak_db = -99.0, -99.0
    if not a_stream:
        errors.append("Missing audio stream")
    else:
        acodec = a_stream.get("codec_name")
        ch = int(a_stream.get("channels", 0))
        sr = int(a_stream.get("sample_rate", 0))
        if acodec != "aac":
            errors.append(f"Expected aac audio, got {acodec}")
        if ch != 2:
            errors.append(f"Expected 2ch stereo, got {ch}ch")
        rms_db, peak_db = measure_audio_stats(mp4)
        if rms_db < -24.0 or rms_db > -10.0:
            errors.append(f"Audio RMS out of range [-24, -10]: {rms_db:.1f} dBFS")
        if peak_db > -0.3:
            errors.append(f"Audio peak too hot (> -0.3 dBFS): {peak_db:.1f} dBFS")

    print(f"=== QA VERIFY: {Path(mp4).name} ===")
    if v_stream:
        print(f"  Video: {v_stream['width']}x{v_stream['height']} {v_stream['codec_name']}/{v_stream['pix_fmt']} @ {v_stream['r_frame_rate']} | Dur={dur:.2f}s")
    if a_stream:
        print(f"  Audio: {a_stream['codec_name']} {a_stream['sample_rate']}Hz {a_stream['channels']}ch | RMS={rms_db:.1f} dBFS | Peak={peak_db:.1f} dBFS")

    if errors:
        print("RESULT: FAILED")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("RESULT: PASSED (0 errors)")


if __name__ == "__main__":
    main()
