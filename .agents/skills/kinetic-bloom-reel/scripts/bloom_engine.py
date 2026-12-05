"""
Pure-NumPy 3D SDF Raymarching Engine for Kinetic Gradient Bloom Reels & 4K Wallpapers.

Recreates Cinema 4D / Redshift velvety procedural motion loops (inspired by @teknosis_sis):
  - bloom_flower  : 12-petal 3D toroidal eversion flower on a swaying S-curve stem
  - neon_stack    : 3-tier stacked iridescent ruffled flowers on dark obsidian or light studio
  - velvet_ribbon : Continuous twisting 3D sinusoidal/Mobius ribbon with flowing chromatic stripes

Uses coarse-to-fine depth initialization + active-ray compaction + silhouette-only 4x SSAA
to deliver zero-facet mathematical curves, true 3D SDF ambient occlusion, velvet Fresnel sheen,
and exact floating-point seamless loops using only NumPy + Pillow.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Color Palettes (Cyclic Velvet Silk Gradients)
# ---------------------------------------------------------------------------

PALETTES: Dict[str, List[Tuple[float, float, float]]] = {
    # Signature Teknosis Bloom: deep indigo -> cobalt -> cream -> lime -> mint -> hot pink -> crimson
    "teknosis_bloom": [
        (0.05, 0.09, 0.30),
        (0.15, 0.30, 0.82),
        (0.92, 0.93, 0.87),
        (0.36, 0.72, 0.14),
        (0.89, 0.94, 0.87),
        (0.97, 0.34, 0.56),
        (0.76, 0.05, 0.22),
    ],
    # Dark-mode neon thermal bloom (orange -> coral -> violet -> electric blue -> lime)
    "neon_thermal": [
        (0.06, 0.05, 0.24),
        (0.22, 0.24, 0.95),
        (0.98, 0.18, 0.42),
        (1.00, 0.48, 0.08),
        (0.98, 0.88, 0.18),
        (0.28, 0.88, 0.38),
        (0.14, 0.52, 0.96),
    ],
    # Iridescent stacked studio rainbow (cobalt -> sky -> pearl -> emerald -> amber -> magenta)
    "studio_prism": [
        (0.07, 0.10, 0.32),
        (0.20, 0.42, 0.96),
        (0.94, 0.96, 0.98),
        (0.16, 0.68, 0.28),
        (0.96, 0.78, 0.14),
        (0.95, 0.22, 0.18),
        (0.46, 0.14, 0.78),
    ],
    # Candy kinetic ribbon (silver -> cyan -> magenta -> tangerine -> indigo -> mint)
    "ribbon_chrome": [
        (0.10, 0.12, 0.22),
        (0.92, 0.94, 0.97),
        (0.18, 0.64, 0.96),
        (0.95, 0.26, 0.58),
        (0.98, 0.66, 0.16),
        (0.24, 0.78, 0.52),
    ],
}


def get_palette_array(cfg: Dict[str, Any]) -> np.ndarray:
    pal = cfg.get("palette", "teknosis_bloom")
    if isinstance(pal, list):
        return np.asarray(pal, dtype=np.float32)
    return np.asarray(PALETTES.get(pal, PALETTES["teknosis_bloom"]), dtype=np.float32)


def sample_cyclic_palette(u: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """Smooth cosine-interpolated cyclic RGB palette lookup for any array u."""
    n = pal.shape[0]
    pos = (u % 1.0) * n
    i0 = np.floor(pos).astype(np.int32) % n
    i1 = (i0 + 1) % n
    frac = pos - np.floor(pos)
    # Cosine ease makes transitions velvety without flat dead-zones
    w = 0.5 - 0.5 * np.cos(frac * math.pi)
    c0 = pal[i0]
    c1 = pal[i1]
    return c0 + (c1 - c0) * w[..., None]


# ---------------------------------------------------------------------------
# 3D Math Helpers
# ---------------------------------------------------------------------------

def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def smin(a: np.ndarray, b: np.ndarray, k: float) -> Tuple[np.ndarray, np.ndarray]:
    """Polynomial smooth minimum returning (dist, blend_factor h in [0,1])."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    d = b * (1.0 - h) + a * h - k * h * (1.0 - h)
    return d, h


def apply_mat3(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    return p @ m.T


# ---------------------------------------------------------------------------
# Core Scene SDFs (Analytic, Exact Seamless Loop at t in [0, 1))
# ---------------------------------------------------------------------------

class KineticScene:
    """Evaluates SDF distance and velvety material color for all 3 modes."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.mode = cfg.get("mode", "bloom_flower")
        self.pal = get_palette_array(cfg)
        self.petals = int(cfg.get("petals", 12))
        self.bloom_cycles = int(cfg.get("bloom_cycles", 3))  # integer half-turns = exact 3 blooms
        self.color_cycles = int(cfg.get("color_cycles", 2))
        self.bg_top = np.asarray(cfg.get("bg_top", [0.815, 0.848, 0.905]), dtype=np.float32)
        self.bg_bottom = np.asarray(cfg.get("bg_bottom", [0.835, 0.862, 0.915]), dtype=np.float32)
        self.dark_mode = bool(cfg.get("dark_mode", False))
        self.glow_strength = float(cfg.get("glow_strength", 0.0 if not self.dark_mode else 0.35))

        # Camera setup (telephoto studio feel)
        self.cam_pos = np.asarray(cfg.get("cam_pos", [0.0, 0.16, 4.10]), dtype=np.float32)
        self.cam_target = np.asarray(cfg.get("cam_target", [0.0, -0.14, 0.0]), dtype=np.float32)
        self.focal = float(cfg.get("focal", 2.45))

        fwd = self.cam_target - self.cam_pos
        fwd = fwd / np.linalg.norm(fwd)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, fwd)
        self.cam_fwd = fwd.astype(np.float32)
        self.cam_right = right.astype(np.float32)
        self.cam_up = up.astype(np.float32)

        # Precompute bounding sphere/box depth limits
        self.t_near = 1.6
        self.t_far = 6.6

    # --- Helper: single scalloped eversion flower SDF & color coord ---
    def _flower_eval(
        self,
        p_local: np.ndarray,
        t: float,
        petals: int,
        R0: float,
        a_base: float,
        b_base: float,
        phase_offset: float = 0.0,
        color_offset: float = 0.0,
        need_color: bool = False,
    ):
        x = p_local[..., 0]
        y = p_local[..., 1]
        z = p_local[..., 2]

        r = np.sqrt(x * x + z * z) + 1e-8
        theta = np.arctan2(z, x)

        # Continuous poloidal eversion angle:
        # bloom_cycles * pi is exact seamless because ellipse is symmetric under pi
        # and phi/pi wraps by +bloom_cycles (integer) on cyclic palette!
        alpha = (t * self.bloom_cycles + phase_offset) * math.pi
        ca = math.cos(alpha)
        sa = math.sin(alpha)

        u0 = r - R0
        v0 = y
        u = u0 * ca + v0 * sa
        v = -u0 * sa + v0 * ca

        # Smooth C-infinity pillowy petals (eliminates grazing crease speckles completely!)
        c_half = np.cos(0.5 * petals * theta)
        petal_wave = np.sqrt(c_half * c_half + 0.045)
        p_puff = np.power(petal_wave, 0.62)

        # Slight breathing dilation synced to alpha so petals fan smoothly when flat
        rx = a_base * (0.74 + 0.28 * p_puff)
        ry = b_base * (0.80 + 0.22 * p_puff)

        # Exact-gradient ellipse SDF in (u, v)
        ux = u / rx
        vy = v / ry
        k0 = np.sqrt(ux * ux + vy * vy) + 1e-8
        ux2 = u / (rx * rx)
        vy2 = v / (ry * ry)
        k1 = np.sqrt(ux2 * ux2 + vy2 * vy2) + 1e-8
        d = k0 * (k0 - 1.0) / k1

        # Conservative Lipschitz factor for completely artifact-free creases
        d = d * 0.68

        if not need_color:
            return d, None, None

        # Broad Cinema 4D velvety color field erupting from center hole outward over petals
        # Depends only on (r, y, theta, t) -> 100% seamless for ANY integer bloom_cycles!
        tw = 2.0 * math.pi * t
        swirl = 0.09 * np.sin(theta + tw + phase_offset * 2.0) + 0.035 * np.cos(2.0 * theta - tw)
        g = 0.44 * r - 0.30 * y - float(self.color_cycles) * t + swirl + color_offset
        col = sample_cyclic_palette(g, self.pal)
        return d, col, p_puff

    # --- Mode 1: Single Bloom Flower on Flowing S-Curve Stem ---
    def _eval_bloom_flower(self, p: np.ndarray, t: float, need_color: bool = False):
        tw = 2.0 * math.pi * t
        hx = 0.07 * math.sin(tw)
        hy = 0.42 + 0.025 * math.cos(2.0 * tw)
        hz = 0.0

        # Head orientation: tilted cleanly toward camera + gentle rhythmic sway
        pitch = math.radians(52.0 + 5.5 * math.cos(tw))
        roll = math.radians(-11.0 * math.sin(tw))
        yaw = math.radians(8.0 * math.cos(tw))
        inv_rot = rot_z(-roll) @ rot_x(-pitch) @ rot_y(-yaw)

        p_head = apply_mat3(p - np.array([hx, hy, hz], dtype=np.float32), inv_rot)
        d_head, col_head, puff = self._flower_eval(
            p_head,
            t,
            petals=self.petals,
            R0=0.35,
            a_base=0.39,
            b_base=0.20,
            phase_offset=0.0,
            color_offset=0.0,
            need_color=need_color,
        )

        # Analytic S-curve stem extending cleanly off bottom edge (y0=-2.35) up to flower underside
        y0 = -2.35
        y1 = hy - 0.04
        inv_span = 1.0 / (y1 - y0)
        y = p[..., 1]
        s = np.clip((y - y0) * inv_span, 0.0, 1.0)

        # Smooth S-bend swaying organically in sync with the head
        sway_phase = 0.48 * math.sin(tw)
        s_sin = np.sin(math.pi * s)
        xc = hx * (s * s) + 0.22 * np.sin(math.pi * (1.55 * s - 0.25) + sway_phase) * s_sin
        zc = -0.08 * (1.0 - s) + 0.04 * s_sin

        # Derivative dx/dy for accurate Euclidean tube distance
        ds_dy = inv_span
        dxc_ds = (
            2.0 * hx * s
            + 0.22 * 1.55 * math.pi * np.cos(math.pi * (1.55 * s - 0.25) + sway_phase) * s_sin
            + 0.22 * math.pi * np.sin(math.pi * (1.55 * s - 0.25) + sway_phase) * np.cos(math.pi * s)
        )
        slope_corr = 1.0 / np.sqrt(1.0 + (dxc_ds * ds_dy) ** 2)

        dx = p[..., 0] - xc
        dz = p[..., 2] - zc
        dy_cap = np.maximum(0.0, np.maximum(y0 - y, y - y1))
        r_tube = 0.070 - 0.014 * s
        d_stem = np.sqrt((dx * dx + dz * dz) * (slope_corr * slope_corr) + dy_cap * dy_cap) - r_tube

        d, h = smin(d_head, d_stem, 0.048)
        if not need_color:
            return d, None, None

        # Stem color flows continuously UPWARD into the flower head (exact integer cycles!)
        g_stem = 1.35 * s - float(self.color_cycles) * t + 0.04 * np.sin(tw + 2.0 * math.pi * s)
        col_stem = sample_cyclic_palette(g_stem, self.pal)
        col = col_stem * (1.0 - h[..., None]) + col_head * h[..., None]
        crevice = 0.88 * (1.0 - h) + puff * h
        return d, col, crevice

    # --- Mode 2: 3-Tier Stacked Iridescent Flowers ---
    def _eval_neon_stack(self, p: np.ndarray, t: float, need_color: bool = False):
        tw = 2.0 * math.pi * t
        tiers = [
            (0.68, 0.34, 0.36, 0.19, 0.00, 0.00, 56.0),
            (-0.02, 0.40, 0.42, 0.21, 0.33, 0.33, 52.0),
            (-0.74, 0.44, 0.45, 0.22, 0.66, 0.66, 48.0),
        ]
        d_all = None
        col_all = None
        crev_all = None

        for idx, (cy, R0, a_b, b_b, ph, co, pitch_deg) in enumerate(tiers):
            ox = 0.04 * math.sin(tw + idx * 1.4)
            oy = cy + 0.03 * math.cos(tw + idx * 1.1)
            pitch = math.radians(pitch_deg + 4.0 * math.sin(tw + idx))
            roll = math.radians(6.0 * math.cos(tw + idx * 1.7))
            inv_rot = rot_z(-roll) @ rot_x(-pitch)
            p_loc = apply_mat3(p - np.array([ox, oy, 0.0], dtype=np.float32), inv_rot)
            di, ci, pi_puff = self._flower_eval(
                p_loc,
                t,
                petals=self.petals,
                R0=R0,
                a_base=a_b,
                b_base=b_b,
                phase_offset=ph,
                color_offset=co,
                need_color=need_color,
            )
            if d_all is None:
                d_all, col_all, crev_all = di, ci, pi_puff
            else:
                d_all, h = smin(di, d_all, 0.05)
                if need_color:
                    col_all = col_all * (1.0 - h[..., None]) + ci * h[..., None]
                    crev_all = crev_all * (1.0 - h) + pi_puff * h

        return d_all, col_all, crev_all

    # --- Mode 3: Twisting Velvet Ribbon ---
    def _eval_velvet_ribbon(self, p: np.ndarray, t: float, need_color: bool = False):
        tw = 2.0 * math.pi * t
        # Vertical S-helical ribbon spanning y in [-1.12, 1.12]
        y = p[..., 1]
        y_half = 1.12
        yn = np.clip(y / y_half, -1.0, 1.0)

        # Gentle lateral S-wave spine
        cx = 0.24 * np.sin(yn * 2.6 + tw)
        cz = 0.14 * np.cos(yn * 2.6 + tw)
        lx = p[..., 0] - cx
        lz = p[..., 2] - cz

        # Continuous twist along Y advancing smoothly with t
        twist = yn * math.pi * 1.85 + tw
        ct = np.cos(twist)
        st = np.sin(twist)
        rx = lx * ct + lz * st
        rz = -lx * st + lz * ct

        # Taper ribbon width at top and bottom smoothly like a sculpted petal-ribbon
        env = np.power(np.clip(1.0 - 0.72 * yn * yn, 0.08, 1.0), 0.55)
        half_w = 0.56 * env
        half_th = 0.055 * env

        # Pleated corrugated wave across width for tactile Cinema 4D stripes
        pleat = 0.018 * np.sin(rx * 28.0)
        rz_p = rz - pleat

        qx = np.maximum(np.abs(rx) - half_w, 0.0)
        qz = np.maximum(np.abs(rz_p) - half_th, 0.0)
        qy = np.maximum(np.abs(y) - y_half, 0.0)
        d = (np.sqrt(qx * qx + qy * qy + qz * qz) - 0.025) * 0.62

        if not need_color:
            return d, None, None

        # Multi-band fine chromatic stripes flowing along the twisted ribbon
        u_stripe = rx * 1.85 + yn * 0.65 - float(self.color_cycles) * t
        col = sample_cyclic_palette(u_stripe, self.pal)
        crev = 0.75 + 0.25 * np.cos(rx * 28.0)
        return d, col, crev

    # --- Unified Scene Dispatcher ---
    def eval_sdf(self, p: np.ndarray, t: float, need_color: bool = False):
        if self.mode == "neon_stack":
            return self._eval_neon_stack(p, t, need_color)
        if self.mode == "velvet_ribbon":
            return self._eval_velvet_ribbon(p, t, need_color)
        return self._eval_bloom_flower(p, t, need_color)

    # --- Ray Generation ---
    def make_rays(self, xs: np.ndarray, ys: np.ndarray, w: int, h: int) -> np.ndarray:
        aspect = w / float(h)
        nx = ((xs + 0.5) / w * 2.0 - 1.0) * aspect
        ny = 1.0 - (ys + 0.5) / h * 2.0
        rd = (
            self.cam_fwd[None, :] * self.focal
            + nx[:, None] * self.cam_right[None, :]
            + ny[:, None] * self.cam_up[None, :]
        )
        rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
        return rd.astype(np.float32)

    # --- Raymarch a flat batch of rays ---
    def trace_rays(
        self,
        rd: np.ndarray,
        t_anim: float,
        t_init: np.ndarray,
        max_steps: int = 44,
        eps: float = 0.0018,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = rd.shape[0]
        dist = t_init.astype(np.float32).copy()
        hit = np.zeros(n, dtype=bool)
        active = np.arange(n, dtype=np.int32)

        for _ in range(max_steps):
            if active.size == 0:
                break
            p = self.cam_pos[None, :] + rd[active] * dist[active, None]
            d, _, _ = self.eval_sdf(p, t_anim, need_color=False)

            is_hit = d < eps
            if np.any(is_hit):
                hit[active[is_hit]] = True

            dist[active] += d
            still = (~is_hit) & (dist[active] < self.t_far)
            active = active[still]

        return hit, dist

    # --- Velvet Studio Shading for Hit Points ---
    def shade_hits(self, p: np.ndarray, rd: np.ndarray, t_anim: float) -> np.ndarray:
        # 4-tap tetrahedral SDF gradient for smooth analytical normals
        e = 0.0032
        k0 = np.array([1.0, -1.0, -1.0], dtype=np.float32)
        k1 = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
        k2 = np.array([-1.0, 1.0, -1.0], dtype=np.float32)
        k3 = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        d0, _, _ = self.eval_sdf(p + k0 * e, t_anim, False)
        d1, _, _ = self.eval_sdf(p + k1 * e, t_anim, False)
        d2, _, _ = self.eval_sdf(p + k2 * e, t_anim, False)
        d3, _, _ = self.eval_sdf(p + k3 * e, t_anim, False)
        nrm = (
            k0[None, :] * d0[:, None]
            + k1[None, :] * d1[:, None]
            + k2[None, :] * d2[:, None]
            + k3[None, :] * d3[:, None]
        )
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-8

        # Base velvety gradient color & petal crevice factor
        _, base_col, crevice = self.eval_sdf(p, t_anim, need_color=True)

        # True 3D SDF Ambient Occlusion (3 steps along normal)
        ao = np.ones(p.shape[0], dtype=np.float32)
        for step_d, w_ao in ((0.065, 0.50), (0.16, 0.35), (0.32, 0.22)):
            ds, _, _ = self.eval_sdf(p + nrm * step_d, t_anim, False)
            ao -= w_ao * np.clip((step_d - ds) / step_d, 0.0, 1.0)
        ao = np.clip(ao, 0.38, 1.0)
        # Subtle extra softness inside petal valleys
        ao = ao * (0.82 + 0.18 * np.clip(crevice, 0.0, 1.0))

        # Studio softbox wrap lighting (no harsh plastic specular!)
        l1 = np.array([-0.42, 0.72, 0.55], dtype=np.float32)
        l1 /= np.linalg.norm(l1)
        l2 = np.array([0.64, -0.18, 0.75], dtype=np.float32)
        l2 /= np.linalg.norm(l2)

        ndotl1 = np.sum(nrm * l1[None, :], axis=-1)
        ndotl2 = np.sum(nrm * l2[None, :], axis=-1)
        wrap1 = np.clip((ndotl1 + 0.58) / 1.58, 0.0, 1.0)
        wrap2 = np.clip((ndotl2 + 0.55) / 1.55, 0.0, 1.0)

        view_dir = -rd
        ndotv = np.clip(np.sum(nrm * view_dir, axis=-1), 0.0, 1.0)
        fresnel = np.power(1.0 - ndotv, 2.3)

        if self.dark_mode:
            # Emissive neon velvet on obsidian backdrop
            light = (0.45 + 0.55 * wrap1 + 0.22 * wrap2) * ao
            col = base_col * light[:, None]
            # Luminous velvet rim
            rim_col = np.clip(base_col * 1.45 + 0.12, 0.0, 1.0)
            col = col + rim_col * (fresnel * 0.42)[:, None]
        else:
            # Signature Cinema 4D studio pastel velvet look (luminous silk key + soft sky sheen)
            light = (0.60 + 0.45 * wrap1 + 0.16 * wrap2) * ao
            col = base_col * light[:, None]
            # Soft frosted-velvet Fresnel lift toward studio sky
            lift_target = base_col * 0.50 + self.bg_top[None, :] * 0.50
            col = col * (1.0 - 0.34 * fresnel[:, None]) + lift_target * (0.34 * fresnel[:, None])
            # Gentle saturation & luminance silk polish
            luma = np.sum(col * np.array([0.299, 0.587, 0.114], dtype=np.float32)[None, :], axis=-1, keepdims=True)
            col = luma + (col - luma) * 1.12
            col = np.clip(col * 1.04, 0.0, 1.0)

        return np.clip(col, 0.0, 1.0)

    # --- Background Canvas ---
    def make_background(self, w: int, h: int) -> np.ndarray:
        yv = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = self.bg_top[None, None, :] * (1.0 - yv) + self.bg_bottom[None, None, :] * yv
        bg = np.broadcast_to(bg, (h, w, 3)).copy()
        if self.dark_mode:
            # Subtle radial deep-indigo vignette glow behind the stack
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx = (xx / w - 0.5) * 2.0
            dy = (yy / h - 0.5) * 2.0
            rad = np.exp(-(dx * dx * 1.6 + dy * dy * 1.2))
            bg += rad[..., None] * np.array([0.04, 0.05, 0.14], dtype=np.float32)
        return np.clip(bg, 0.0, 1.0)

    # --- Full Frame Renderer (Coarse-to-Fine + Silhouette 4x SSAA) ---
    def render_frame(self, t_anim: float, w: int = 1080, h: int = 1920, ssaa_edges: bool = True) -> np.ndarray:
        img = self.make_background(w, h)

        # 1. Coarse pass (1/8 resolution) to find active object mask + starting depth
        cw = max(64, w // 8)
        ch = max(112, h // 8)
        cy, cx = np.mgrid[0:ch, 0:cw]
        c_rd = self.make_rays(cx.ravel().astype(np.float32), cy.ravel().astype(np.float32), cw, ch)
        c_init = np.full(c_rd.shape[0], self.t_near, dtype=np.float32)
        c_hit, c_dist = self.trace_rays(c_rd, t_anim, c_init, max_steps=38, eps=0.008)

        c_hit_2d = c_hit.reshape(ch, cw)
        if not np.any(c_hit_2d):
            return (img * 255.0).astype(np.uint8)

        # Dilate coarse hit mask by 2 coarse cells (= 16px margin) so silhouette never clips
        mask_c = c_hit_2d.copy()
        for _ in range(2):
            p_m = np.pad(mask_c, 1, mode="constant", constant_values=False)
            mask_c = (
                p_m[:-2, :-2] | p_m[:-2, 1:-1] | p_m[:-2, 2:]
                | p_m[1:-1, :-2] | p_m[1:-1, 1:-1] | p_m[1:-1, 2:]
                | p_m[2:, :-2] | p_m[2:, 1:-1] | p_m[2:, 2:]
            )

        # Conservative min-depth map in coarse grid (for safe fast ray initialization)
        c_dist_2d = np.where(c_hit_2d, c_dist.reshape(ch, cw), self.t_far)
        min_d = c_dist_2d.copy()
        for _ in range(2):
            p_d = np.pad(min_d, 1, mode="edge")
            min_d = np.minimum.reduce([
                p_d[:-2, :-2], p_d[:-2, 1:-1], p_d[:-2, 2:],
                p_d[1:-1, :-2], p_d[1:-1, 1:-1], p_d[1:-1, 2:],
                p_d[2:, :-2], p_d[2:, 1:-1], p_d[2:, 2:],
            ])
        min_d = np.where(min_d < self.t_far - 0.5, np.maximum(self.t_near, min_d - 0.16), self.t_near)

        # Upsample coarse mask & conservative init depth to full resolution
        mask_full = np.asarray(
            Image.fromarray(mask_c.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
        ) > 0
        init_full = np.asarray(
            Image.fromarray(min_d.astype(np.float32)).resize((w, h), Image.NEAREST)
        )

        ys, xs = np.nonzero(mask_full)
        rd_f = self.make_rays(xs.astype(np.float32), ys.astype(np.float32), w, h)
        t0_f = init_full[ys, xs]

        hit_f, dist_f = self.trace_rays(rd_f, t_anim, t0_f, max_steps=56, eps=0.0012)

        hit_mask_2d = np.zeros((h, w), dtype=bool)
        if np.any(hit_f):
            hy_i = ys[hit_f]
            hx_i = xs[hit_f]
            hit_mask_2d[hy_i, hx_i] = True
            p_hit = self.cam_pos[None, :] + rd_f[hit_f] * dist_f[hit_f, None]
            cols = self.shade_hits(p_hit, rd_f[hit_f], t_anim)
            img[hy_i, hx_i] = cols

            # Optional dark-mode soft bloom halo around foreground
            if self.dark_mode and self.glow_strength > 0.0:
                fg_only = np.zeros((h, w, 3), dtype=np.float32)
                fg_only[hy_i, hx_i] = cols
                small_g = np.asarray(
                    Image.fromarray((fg_only * 255).astype(np.uint8)).resize((w // 12, h // 12), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                # Soft box blur on low-res halo
                for _ in range(3):
                    p_g = np.pad(small_g, ((1, 1), (1, 1), (0, 0)), mode="edge")
                    small_g = (
                        p_g[:-2, 1:-1] + p_g[2:, 1:-1] + p_g[1:-1, :-2] + p_g[1:-1, 2:] + 2.0 * p_g[1:-1, 1:-1]
                    ) / 6.0
                halo = np.asarray(
                    Image.fromarray((np.clip(small_g, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                    dtype=np.float32,
                ) / 255.0
                bg_only = ~hit_mask_2d
                img[bg_only] = np.clip(img[bg_only] + halo[bg_only] * self.glow_strength, 0.0, 1.0)

        # 2. Silhouette-only 4x Sub-Pixel Anti-Aliasing (razor-sharp edges!)
        if ssaa_edges and np.any(hit_mask_2d):
            pm = np.pad(hit_mask_2d, 1, mode="constant", constant_values=False)
            all_in = pm[:-2, 1:-1] & pm[2:, 1:-1] & pm[1:-1, :-2] & pm[1:-1, 2:] & hit_mask_2d
            any_in = pm[:-2, 1:-1] | pm[2:, 1:-1] | pm[1:-1, :-2] | pm[1:-1, 2:] | hit_mask_2d
            edge_2d = any_in & (~all_in)
            ey, ex = np.nonzero(edge_2d)

            if ey.size > 0:
                bg_edge = img[ey, ex].copy()
                # Recompute clean bg for edge pixels (since hit pixels currently hold fg color)
                yv_e = (ey.astype(np.float32) / max(1, h - 1))[:, None]
                clean_bg = self.bg_top[None, :] * (1.0 - yv_e) + self.bg_bottom[None, :] * yv_e
                if self.dark_mode:
                    clean_bg = np.where(hit_mask_2d[ey, ex, None], clean_bg, bg_edge)

                acc = np.zeros((ey.size, 3), dtype=np.float32)
                e_init = init_full[ey, ex]
                offsets = ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25))
                for ox, oy in offsets:
                    rd_s = self.make_rays(ex.astype(np.float32) + ox, ey.astype(np.float32) + oy, w, h)
                    hs, ds = self.trace_rays(rd_s, t_anim, e_init, max_steps=56, eps=0.0011)
                    sample_col = clean_bg.copy()
                    if np.any(hs):
                        ps = self.cam_pos[None, :] + rd_s[hs] * ds[hs, None]
                        sample_col[hs] = self.shade_hits(ps, rd_s[hs], t_anim)
                    acc += sample_col * 0.25
                img[ey, ex] = acc

        # Subtle deterministic micro-dither (+/-0.75/255) to eliminate 8-bit H.264 banding
        rng = np.random.default_rng(42)
        dither = (rng.random((h, w, 1), dtype=np.float32) - 0.5) * (1.5 / 255.0)
        out = np.clip((img + dither) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return out
