# Kinetic Bloom Reel Skill (`kinetic-bloom-reel`)

> **100% Procedural 3D Kinetic Gradient Bloom Reel & 4K Wallpaper Generator** — Zero Cinema 4D license, zero video-API spend, exact mathematical seamless loops, velvety studio SDF shading, and evolving Berlin ambient synth audio (inspired by `@teknosis_sis`).
>
> **纯代码本地生成 3D 丝绒渐变花朵循环短视频与高清手机壁纸 Skill** — 零 C4D 许可、零视频模型费用，纯数学严格无缝循环，内置单花内外翻涌、暗夜三层叠花、丝绒扭转彩带 3 种几何形态与柏林氛围电子合成配乐，支持一键导出配套 Retina/4K 手机壁纸。

<p align="center">
  <img src="docs/demo_bloom_flower.gif" alt="Kinetic Bloom 3D Seamless Loop Demo" width="320" />
</p>

- **Full 28s 1080×1920 MP4 Demo (with Berlin Ambient Audio)**: [`docs/demo_bloom_flower.mp4`](docs/demo_bloom_flower.mp4) (`28.0s` = 4×7s seamless loop, `30fps`, `H.264/AAC`)
- **Full 2fps Loop Contact Sheet**: [`docs/preview_contact_sheet.jpg`](docs/preview_contact_sheet.jpg)
- **Matching Phone Lock-Screen Wallpaper (`1290×2796` PNG)**: [`docs/wallpaper_bloom_flower.png`](docs/wallpaper_bloom_flower.png)

---

## Why This Skill Exists / 为什么做这个 Skill

Hypnotic 3D generative loop Reels (such as `@teknosis_sis`'s Berlin motion studio work) regularly reach **2M+ views** with **zero voiceover and zero language barrier** because:
1. A mathematically seamless 7-second toroidal bloom loop paired with a 28–42s evolving ambient synth soundtrack keeps viewers watching through multiple cycles.
2. Swapping the geometry mode or cyclic silk palette generates an entire portfolio of Reels plus matching high-res phone wallpapers.
3. **Why pure procedural 3D SDF code beats AI video models**: Video generation models drift in geometry, flicker in color, and cannot produce mathematically exact seamless loops or razor-sharp 4K wallpapers. This Skill raymarches true 3D signed distance fields with analytical ambient occlusion and velvet Fresnel sheen locally on CPU in under a minute.

这类柏林视觉艺术风格的 3D 渐变循环短视频全程无字无旁白、全球通吃，用 7 秒无缝视觉循环叠 28–42 秒渐进式氛围电子乐拉满停留时长，还能直接衍生配套手机壁纸。用 AI 视频模型做这种循环几何容易闪烁变形、接缝穿帮，而本 Skill 用纯本地 3D 数学代码一次算出首尾像素差为 0 的丝绒质感循环画面与氛围音轨，一分钟内零成本出片。

---

## Included Geometry Presets / 内置 3 套几何预设

| Mode | Preset Config | Visual & Audio Vibe / 视觉与音乐风格 |
| :--- | :--- | :--- |
| **`bloom_flower`** | [`examples/bloom_flower/config.json`](examples/bloom_flower/config.json) | 12-petal velvety 3D toroidal eversion flower on a swaying S-curve stem with upward-flowing silk rainbow gradient + `berlin_dream` ambient pad. |
| **`neon_stack`** | [`examples/neon_stack/config.json`](examples/neon_stack/config.json) | 3-tier stacked iridescent ruffled flowers pulsing in cascaded phase on a dark obsidian backdrop with soft glow halo + `obsidian_pulse` synth. |
| **`velvet_ribbon`** | [`examples/velvet_ribbon/config.json`](examples/velvet_ribbon/config.json) | Continuous twisting pleated 3D ribbon with fine chromatic stripes gliding across a clean gallery backdrop + `glass_gallery` ambient chimes. |

---

## Quick Start / 快速上手

### Option A: Use Directly as an Antigravity / Claude Code Skill

Install this repo into your workspace `.agents/skills/` directory, or paste this prompt to your AI coding agent:

```text
Clone https://github.com/10291124jcjc-dotcom/kinetic-bloom-reel-skill into .agents/skills/kinetic-bloom-reel and use the kinetic-bloom-reel skill to generate a 28-second seamless-loop 3D gradient bloom Reel and matching 1290x2796 phone wallpaper.
```

### Option B: Run Locally via CLI

#### 1. Prerequisites
- Python 3.10+
- `ffmpeg` and `ffprobe` available in `PATH`

```bash
pip install -r requirements.txt
```

#### 2. Render Any Preset (1080×1920 + Contact Sheet + Wallpaper)

```bash
# Flagship Bloom Flower demo + Retina phone wallpaper
python .agents/skills/kinetic-bloom-reel/scripts/render_bloom.py \
  --config examples/bloom_flower/config.json \
  --output out/bloom_flower.mp4 \
  --contact-sheet out/bloom_sheet.jpg \
  --wallpaper out/bloom_wallpaper.png \
  --wallpaper-size 1290x2796

# Dark-mode 3-tier Neon Stack
python .agents/skills/kinetic-bloom-reel/scripts/render_bloom.py \
  --config examples/neon_stack/config.json \
  --output out/neon_stack.mp4 \
  --wallpaper out/neon_stack_wallpaper.png

# Gallery Twisted Velvet Ribbon
python .agents/skills/kinetic-bloom-reel/scripts/render_bloom.py \
  --config examples/velvet_ribbon/config.json \
  --output out/velvet_ribbon.mp4
```

#### 3. Verify Output Quality (Codec, Resolution & Audio Loudness)

```bash
python .agents/skills/kinetic-bloom-reel/scripts/qa_verify.py out/bloom_flower.mp4
```

---

## Repository Structure / 目录结构

```text
kinetic-bloom-reel-skill/
├── .agents/skills/kinetic-bloom-reel/
│   ├── SKILL.md                           # Agent skill instructions & production SOP
│   ├── references/
│   │   └── geometry_and_palettes.md       # Geometry modes, seamless math & color ramps
│   └── scripts/
│       ├── bloom_engine.py                # Coarse-to-fine 3D SDF raymarcher & velvet shader
│       ├── ambient_audio.py               # Berlin ambient synth pad + glass arpeggio DSP
│       ├── render_bloom.py                # Multi-core loop video, GIF & 4K wallpaper CLI
│       └── qa_verify.py                   # Automated H.264/AAC & loudness QA validator
├── examples/
│   ├── bloom_flower/config.json
│   ├── neon_stack/config.json
│   └── velvet_ribbon/config.json
├── docs/
│   ├── demo_bloom_flower.mp4              # Full 28s 1080x1920 reference output
│   ├── demo_bloom_flower.gif              # Auto-playing 1-loop README preview GIF
│   ├── preview_contact_sheet.jpg          # 2fps full-loop contact sheet
│   └── wallpaper_bloom_flower.png         # Matching 1290x2796 phone lock-screen wallpaper
├── requirements.txt
└── LICENSE
```

---

## Visual Preview (Full 7s Seamless Loop Contact Sheet)

![Contact Sheet](docs/preview_contact_sheet.jpg)

---

## License

MIT License — free for personal and commercial use.
