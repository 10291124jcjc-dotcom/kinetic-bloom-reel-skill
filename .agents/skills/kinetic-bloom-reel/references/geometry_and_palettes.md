# Geometry Modes, Cyclic Silk Palettes & Audio Moods

## 1. Geometry Modes (`"mode"`)

| Mode | Visual Concept | Recommended Palette | Recommended Audio Mood |
| :--- | :--- | :--- | :--- |
| `bloom_flower` | Single 12-petal 3D toroidal eversion flower continuously rolling inside-out atop a swaying S-curve stem with upward-flowing gradient | `teknosis_bloom` or `studio_prism` | `berlin_dream` |
| `neon_stack` | 3-tier stacked iridescent ruffled flowers everting in cascaded phase offsets with optional soft dark-mode bloom halo | `neon_thermal` or `studio_prism` | `obsidian_pulse` |
| `velvet_ribbon` | Vertical S-helical pleated 3D ribbon twisting continuously with fine chromatic stripes gliding across its surface | `ribbon_chrome` or `teknosis_bloom` | `glass_gallery` |

## 2. Mathematical Seamless Loop Invariants
- `bloom_cycles`: Must be a positive integer (`2`, `3`, or `4`). Because the elliptical petal cross-section is symmetric under a `π` half-turn and the color field depends on `(r, y, theta, t)` rather than `sign(u, v)`, any integer `bloom_cycles` produces an exact bitwise seamless loop at `t = 0.0` vs `t = 1.0`.
- `color_cycles`: Must be a positive integer (`1`, `2`, or `3`) so the cyclic color ramp wraps back to its exact initial phase.
- `loop_seconds × loop_repeats`: Default `7.0 × 4 = 28.0s` (or `7.0 × 6 = 42.0s` to match `@teknosis_sis` full-length Reels) while rendering only the unique frames of 1 single loop (`210` frames at `30fps`).

## 3. Built-in Cyclic Silk Palettes (`"palette"`)
- `teknosis_bloom`: Deep indigo → cobalt → warm cream → vibrant lime → pastel mint → flamingo pink → velvety crimson.
- `neon_thermal`: Midnight indigo → electric blue → hot coral → tangerine → solar yellow → neon green → cyan.
- `studio_prism`: Deep navy → royal blue → pearl white → emerald → golden amber → scarlet → royal violet.
- `ribbon_chrome`: Charcoal slate → liquid silver → azure → hot magenta → amber → mint.
- Custom palettes: Pass a JSON list of `[r, g, b]` floats in `[0.0, 1.0]` directly in `"palette"`.

## 4. Audio Moods (`"audio_mood"`)
- `berlin_dream`: Fmaj9 → Dm9 → Bbmaj9 → C6/9 with warm F-Lydian glass drops.
- `obsidian_pulse`: Cm11 → Abmaj9 → Bb6/9 → Gm11 with nocturnal C-minor9 harmonics.
- `glass_gallery`: Emaj9 → C#m9 → Amaj9 → B6/9 with bright museum-ambient E-major9 chimes.
