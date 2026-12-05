---
name: kinetic-bloom-reel
description: Procedural 3D SDF kinetic gradient bloom Reel & 4K phone wallpaper generator (@teknosis_sis style). Renders Cinema 4D-grade velvety toroidal eversion flowers, 3-tier dark neon stacks, and twisted velvet ribbons with exact seamless visual loops and Berlin hypnotic ambient synth audio — zero C4D license and zero video-API spend.
---

# Kinetic Bloom Reel Skill (`kinetic-bloom-reel`)

Produce gallery-grade vertical `1080×1920` seamless-loop 3D kinetic gradient Reels (`28s` = 4×7s exact seamless visual loop + evolving Berlin ambient synth audio) and matching Retina/4K phone wallpapers using 100% pure local code (`NumPy + SciPy + Pillow + FFmpeg`).

## When to Use This Skill
- Creating hypnotic faceless 3D motion-art Reels (`@teknosis_sis` / Berlin studio aesthetic) with zero voiceover and zero language barrier.
- Batch-generating seamless-loop floral/geometric animations by swapping geometry mode, petal count, color ramp, and ambient chord mood.
- Exporting matching high-resolution mobile wallpapers (`1290×2796` or `2160×3840`) from the exact same 3D SDF scene.

## Core Architecture
1. **3D SDF Raymarching Engine** (`scripts/bloom_engine.py`):
   - Coarse-to-fine depth initialization (`1/8` coarse pass → tight active pixel mask → 56-step active-ray compaction) + silhouette-only 4× SSAA.
   - True 3D SDF Ambient Occlusion + soft wrap studio lighting + velvety Fresnel edge sheen (no harsh plastic Phong highlights).
   - Guaranteed floating-point seamless loop (`frame 0` vs `frame N` max pixel diff = `0`).
2. **Berlin Ambient Synth Engine** (`scripts/ambient_audio.py`):
   - 4-chord evolving detuned warm pad synced to the 7-second visual loops (`berlin_dream`, `obsidian_pulse`, `glass_gallery`).
   - Bloom-synced harmonic filter breathing + crystalline glass stereo ping-pong arpeggio drops + circular prime-tap stereo reverb.
   - Mastered cleanly to `-16.0 dBFS RMS`, Peak `≤ -1.5 dBFS`.
3. **Multi-Core Batch Renderer** (`scripts/render_bloom.py`):
   - Renders only the unique frames of 1 seamless loop (e.g., 210 frames for `7.0s @ 30fps`) in parallel across CPU cores, tiles `N` repeats cleanly into `H.264 High yuv420p + AAC`, and optionally exports a 2fps contact sheet, 1-loop README GIF, and high-res PNG wallpaper.
4. **Automated QA Validator** (`scripts/qa_verify.py`):
   - Verifies `1080×1920`, `h264/yuv420p`, `aac 44100Hz 2ch`, audio loudness window (`-24` to `-10 dBFS`), and peak headroom (`≤ -0.3 dBFS`).

## Production SOP

### Step 1: Choose or Customize a Config Preset
Inspect [references/geometry_and_palettes.md](references/geometry_and_palettes.md) for all modes (`bloom_flower`, `neon_stack`, `velvet_ribbon`), built-in cyclic silk palettes (`teknosis_bloom`, `neon_thermal`, `studio_prism`, `ribbon_chrome`), and ambient audio moods.

Create or edit a JSON config (see `examples/bloom_flower/config.json`):
```json
{
  "mode": "bloom_flower",
  "palette": "teknosis_bloom",
  "petals": 12,
  "bloom_cycles": 3,
  "color_cycles": 2,
  "loop_seconds": 7.0,
  "loop_repeats": 4,
  "audio_mood": "berlin_dream"
}
```

### Step 2: Render Video, Contact Sheet, GIF & Wallpaper
```bash
python .agents/skills/kinetic-bloom-reel/scripts/render_bloom.py \
  --config examples/bloom_flower/config.json \
  --output out/bloom_flower.mp4 \
  --contact-sheet out/bloom_sheet.jpg \
  --gif out/bloom_flower.gif \
  --wallpaper out/bloom_wallpaper.png \
  --wallpaper-size 1290x2796
```

### Step 3: Run Automated & Visual/Audio QA
1. Run the codec and loudness validator:
   ```bash
   python .agents/skills/kinetic-bloom-reel/scripts/qa_verify.py out/bloom_flower.mp4
   ```
2. Visually inspect `out/bloom_sheet.jpg` and `out/bloom_wallpaper.png`:
   - Confirm zero crease speckling, zero silhouette jaggies, clean bottom stem bleed (for `bloom_flower`), and rich velvety saturation.
3. Listen directly to the audio track to verify warm ambient pad transitions, stereo glass arpeggios, and zero clicks at loop boundaries.
