"""
Multi-Core CLI Renderer for Kinetic Gradient Bloom Reels, Contact Sheets, GIFs & 4K Wallpapers.

Renders ONLY one exact seamless visual loop (e.g., 7.0s = 210 frames @ 30fps) in parallel across
CPU cores (writing frames directly to temp disk to avoid Windows IPC pipe overhead), tiles it
cleanly N times (e.g., 4x = 28.0s) over a continuous Berlin ambient stereo track, and optionally
exports a 2fps contact sheet, 1-loop README GIF, and Retina/4K phone wallpaper PNG.
"""

from __future__ import annotations

import os

# Prevent BLAS/OpenMP thread oversubscription across worker processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ambient_audio import synthesize_ambient_audio
from bloom_engine import KineticScene


_WORKER_SCENE: KineticScene | None = None
_WORKER_CFG_KEY: str | None = None


def _render_worker(args: Tuple[str, int, int, int, int, bool, str]) -> int:
    global _WORKER_SCENE, _WORKER_CFG_KEY
    cfg_json, frame_idx, n_loop_frames, w, h, ssaa, out_raw = args
    if _WORKER_SCENE is None or _WORKER_CFG_KEY != cfg_json:
        _WORKER_SCENE = KineticScene(json.loads(cfg_json))
        _WORKER_CFG_KEY = cfg_json
    t_anim = frame_idx / float(n_loop_frames)
    rgb = _WORKER_SCENE.render_frame(t_anim, w=w, h=h, ssaa_edges=ssaa)
    with open(out_raw, "wb") as f:
        f.write(rgb.tobytes())
    return frame_idx


def save_contact_sheet(frame_paths: List[str], w: int, h: int, fps: int, out_path: str) -> None:
    """Export a clean 2fps contact sheet across 1 full seamless loop (7x2 grid)."""
    n_loop = len(frame_paths)
    step = max(1, fps // 2)
    picks = [frame_paths[i] for i in range(0, n_loop, step)]
    tw, th = 270, 480
    cols = 7
    rows = (len(picks) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tw, rows * th), (20, 22, 28))
    for idx, fpath in enumerate(picks):
        raw = Path(fpath).read_bytes()
        im = Image.frombytes("RGB", (w, h), raw).resize((tw, th), Image.LANCZOS)
        r = idx // cols
        c = idx % cols
        canvas.paste(im, (c * tw, r * th))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def export_gif(mp4_path: str, gif_path: str, loop_sec: float) -> None:
    """Export an auto-playing 1-loop README GIF (compact < 6 MB, high quality palette)."""
    Path(gif_path).parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"trim=0:{loop_sec:.3f},setpts=PTS-STARTPTS,fps=18,scale=320:-1:flags=lanczos,"
        "split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    )
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", mp4_path, "-vf", vf, "-loop", "0", gif_path]
    subprocess.run(cmd, check=True)


def render_wallpaper(cfg: Dict[str, Any], out_path: str, w: int = 1290, h: int = 2796, t_hero: float = 0.04) -> None:
    """Render a crisp phone lock-screen wallpaper PNG directly from the 3D SDF engine."""
    scene = KineticScene(cfg)
    rgb = scene.render_frame(t_hero, w=w, h=h, ssaa_edges=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Kinetic Gradient Bloom Reel (1080x1920)")
    parser.add_argument("--config", required=True, help="Path to preset JSON config")
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument("--contact-sheet", default="", help="Optional contact sheet JPG path")
    parser.add_argument("--gif", default="", help="Optional 1-loop README GIF path")
    parser.add_argument("--wallpaper", default="", help="Optional phone wallpaper PNG path")
    parser.add_argument("--wallpaper-size", default="1290x2796", help="Wallpaper WxH (e.g. 1290x2796 or 2160x3840)")
    parser.add_argument("--audio-preview", default="", help="Optional MP3 copy of synthesized audio for QA")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    t_start = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    w = int(cfg.get("width", 1080))
    h = int(cfg.get("height", 1920))
    fps = int(cfg.get("fps", 30))
    loop_sec = float(cfg.get("loop_seconds", 7.0))
    loop_repeats = int(cfg.get("loop_repeats", 4))
    n_loop_frames = int(round(loop_sec * fps))
    total_dur = loop_sec * loop_repeats
    ssaa = bool(cfg.get("ssaa_edges", True))

    print(
        f"[kinetic-bloom] Mode={cfg.get('mode','bloom_flower')} | {w}x{h}@{fps}fps | "
        f"Loop={loop_sec}s ({n_loop_frames} unique frames) x {loop_repeats} = {total_dur:.1f}s | Workers={args.workers}",
        flush=True,
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cfg_json = json.dumps(cfg, sort_keys=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        frame_paths = [str(Path(tmpdir) / f"f_{i:04d}.rgb") for i in range(n_loop_frames)]
        tasks = [(cfg_json, i, n_loop_frames, w, h, ssaa, frame_paths[i]) for i in range(n_loop_frames)]

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_render_worker, task) for task in tasks]
            done_count = 0
            for fut in as_completed(futures):
                fut.result()
                done_count += 1
                if done_count % 30 == 0 or done_count == n_loop_frames:
                    print(f"  Rendered {done_count}/{n_loop_frames} unique loop frames ({time.time()-t_start:.1f}s)", flush=True)

        # Verify mathematical loop continuity on frame 0 vs frame N-1
        f_first = np.frombuffer(Path(frame_paths[0]).read_bytes(), dtype=np.uint8)
        f_last = np.frombuffer(Path(frame_paths[-1]).read_bytes(), dtype=np.uint8)
        mean_step_diff = float(np.mean(np.abs(f_first.astype(np.float32) - f_last.astype(np.float32))))
        print(f"  Seamless loop check (frame 0 vs frame {n_loop_frames-1}): mean diff = {mean_step_diff:.2f}/255", flush=True)

        # Synthesize continuous Berlin ambient stereo audio
        wav_path = str(Path(tmpdir) / "audio.wav")
        ffmpeg_log = str(Path(tmpdir) / "ffmpeg.log")
        audio_stats = synthesize_ambient_audio(cfg, total_dur, wav_path)
        print(f"  Audio synthesized: RMS={audio_stats['rms_db']} dBFS | Peak={audio_stats['peak_db']} dBFS", flush=True)

        if args.audio_preview:
            Path(args.audio_preview).parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", wav_path, "-c:a", "libmp3lame", "-b:a", "192k", args.audio_preview],
                check=True,
            )

        # Pipe tiled frames + audio into FFmpeg (H.264 High yuv420p + AAC, faststart)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            wav_path,
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-level:v",
            "4.2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            args.output,
        ]
        with open(ffmpeg_log, "wb") as logf:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logf)
            assert proc.stdin is not None
            for _ in range(loop_repeats):
                for fp in frame_paths:
                    proc.stdin.write(Path(fp).read_bytes())
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                err_txt = Path(ffmpeg_log).read_text(encoding="utf-8", errors="ignore")
                raise RuntimeError(f"FFmpeg failed (rc={rc}): {err_txt}")

        if args.contact_sheet:
            save_contact_sheet(frame_paths, w, h, fps, args.contact_sheet)
            print(f"  Contact sheet saved: {args.contact_sheet}", flush=True)

    size_mb = Path(args.output).stat().st_size / (1024 * 1024)
    print(f"  MP4 encoded: {args.output} ({size_mb:.2f} MB)", flush=True)

    if args.gif:
        export_gif(args.output, args.gif, loop_sec)
        gif_mb = Path(args.gif).stat().st_size / (1024 * 1024)
        print(f"  GIF saved: {args.gif} ({gif_mb:.2f} MB)", flush=True)

    if args.wallpaper:
        ww, wh = [int(x) for x in args.wallpaper_size.lower().split("x")]
        t_hero = float(cfg.get("wallpaper_t", 0.04))
        render_wallpaper(cfg, args.wallpaper, w=ww, h=wh, t_hero=t_hero)
        wp_mb = Path(args.wallpaper).stat().st_size / (1024 * 1024)
        print(f"  Wallpaper saved: {args.wallpaper} ({ww}x{wh}, {wp_mb:.2f} MB)", flush=True)

    print(f"[kinetic-bloom] Done in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
