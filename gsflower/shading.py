"""Baking light into the Gaussians.

A 3DGS file has no lights: every Gaussian carries its final colour as a function of the
viewing direction.  So lighting is computed here, once, for the whole model:

1. shadows and ambient occlusion, by splatting the Gaussians into depth maps seen from each
   light and from many directions of the sky;
2. for every Gaussian the colour an observer sees from each of ~100 directions (two-sided
   diffuse, light shining through thin tissue, a glossy highlight, velvet sheen);
3. a least-squares fit of that function with spherical harmonics, which is what gets stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import sh
from .sampling import fibonacci_sphere
from .splats import Splats


@dataclass
class DirectionalLight:
    direction: tuple[float, float, float]  # towards the light
    color: tuple[float, float, float]  # irradiance on a surface facing it
    spread: float = 3.0  # angular radius of the source in degrees: softens shadow edges
    samples: int = 6


@dataclass
class Lighting:
    """A warm key from the viewer's upper left, a cool rim from behind, and a soft sky.
    Directions are in model space: z up, the viewer stands at -y."""

    lights: list[DirectionalLight] = field(
        default_factory=lambda: [
            DirectionalLight((-0.50, -0.55, 0.67), (3.10, 2.90, 2.60)),
            DirectionalLight((0.55, 0.70, 0.45), (0.95, 1.05, 1.25), spread=5.0),
        ]
    )
    zenith: tuple[float, float, float] = (0.40, 0.47, 0.60)
    horizon: tuple[float, float, float] = (0.46, 0.46, 0.47)
    ground: tuple[float, float, float] = (0.16, 0.14, 0.13)
    sky_samples: int = 72
    bounce: float = 0.45  # how much of the blocked sky light comes back off neighbouring tissue
    exposure: float = 0.62
    shoulder: float = 0.62  # display values above this are rolled off instead of clipped

    def sky(self, d: np.ndarray) -> np.ndarray:
        up = float(d[2])
        if up >= 0:
            t = up**0.6
            return (1 - t) * np.asarray(self.horizon) + t * np.asarray(self.zenith)
        t = (-up) ** 0.5
        return (1 - t) * np.asarray(self.horizon) + t * np.asarray(self.ground)


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _perpendicular(d: np.ndarray):
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    a = _unit(np.cross(d, helper))
    return a, np.cross(d, a)


def visibility(xyz: np.ndarray, cos_abs: np.ndarray, direction, pixel: float) -> np.ndarray:
    """Share of light from `direction` that reaches each point: 1 lit, 0 in shadow.

    The points are splatted into a depth map looking along the light; a point is lit when
    nothing sits clearly in front of it.  `cos_abs` is |normal . direction|: on a surface
    seen at a slant the neighbours in the same texel differ in depth, hence the slope bias.
    """
    d = _unit(direction)
    a, b = _perpendicular(d)
    u, v, depth = xyz @ a.astype(xyz.dtype), xyz @ b.astype(xyz.dtype), xyz @ d.astype(xyz.dtype)
    iu = np.floor((u - u.min()) / pixel).astype(np.int64) + 1
    iv = np.floor((v - v.min()) / pixel).astype(np.int64) + 1
    width = int(iu.max()) + 2
    texel = iv * width + iu
    zbuf = np.full(width * (int(iv.max()) + 2), -np.inf, np.float32)
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            np.maximum.at(zbuf, texel + (dv * width + du), depth)
    slope = np.sqrt(np.maximum(1.0 - cos_abs * cos_abs, 0.0)) / np.maximum(cos_abs, 0.15)
    bias = 0.6 * pixel + 1.5 * pixel * np.minimum(slope, 4.0)
    return np.clip((depth - zbuf[texel] + bias + pixel) / pixel, 0.0, 1.0).astype(np.float32)


def _random_rotation(rng) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.diag(r))


def irradiance(s: Splats, lighting: Lighting, pixel: float, rng, log=None):
    """Light arriving on the front and on the back of every Gaussian, shadows included.

    Returns (E_front, E_back, sky lost to occlusion on the front, on the back, visibility of
    the first light), all (N, 3) except the last.
    """
    n = len(s)
    normal = s.normal
    sky_f = np.zeros((n, 3), np.float32)
    sky_b = np.zeros((n, 3), np.float32)
    open_f = np.zeros((n, 3), np.float32)
    open_b = np.zeros((n, 3), np.float32)
    dirs = fibonacci_sphere(lighting.sky_samples) @ _random_rotation(rng).T
    weight = 4.0 * np.pi / len(dirs)
    for k, d in enumerate(dirs):
        cos = normal @ d.astype(np.float32)
        vis = visibility(s.xyz, np.abs(cos), d, pixel)
        radiance = (lighting.sky(d) * weight).astype(np.float32)
        cf, cb = np.maximum(cos, 0.0), np.maximum(-cos, 0.0)
        sky_f += (vis * cf)[:, None] * radiance
        sky_b += (vis * cb)[:, None] * radiance
        open_f += cf[:, None] * radiance
        open_b += cb[:, None] * radiance
        if log and (k + 1) % 24 == 0:
            log(f"    sky {k + 1}/{len(dirs)}")
    occ = s.occlusion[:, None]
    E_f, E_b = sky_f * occ, sky_b * occ
    lost_f, lost_b = open_f - E_f, open_b - E_b

    vis_first = np.ones(n, np.float32)
    for li, light in enumerate(lighting.lights):
        d0 = _unit(light.direction)
        a, b = _perpendicular(d0)
        vis = np.zeros(n, np.float32)
        for j in range(light.samples):  # a small disc of directions gives a penumbra
            r = np.tan(np.radians(light.spread)) * np.sqrt((j + 0.5) / light.samples)
            ang = j * 2.399963229728653
            d = _unit(d0 + r * (np.cos(ang) * a + np.sin(ang) * b))
            vis += visibility(s.xyz, np.abs(normal @ d.astype(np.float32)), d, pixel)
        vis /= light.samples
        cos = normal @ d0.astype(np.float32)
        color = np.asarray(light.color, np.float32)
        E_f += (vis * np.maximum(cos, 0.0))[:, None] * color
        E_b += (vis * np.maximum(-cos, 0.0))[:, None] * color
        if li == 0:
            vis_first = vis
        if log:
            log(f"    light {li + 1}/{len(lighting.lights)}")
    return E_f, E_b, lost_f, lost_b, vis_first


def to_display(x: np.ndarray, shoulder: float) -> np.ndarray:
    """Linear light -> display value: soft roll-off of highlights, then the sRGB-like gamma."""
    x = np.maximum(x, 0.0)
    over = np.maximum(x - shoulder, 0.0)
    rolled = shoulder + (1.0 - shoulder) * (1.0 - np.exp(-over / (1.0 - shoulder)))
    return np.where(x > shoulder, rolled, x) ** (1.0 / 2.2)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bake(s: Splats, lighting: Lighting | None = None, *, degree: int = 2, export_rotation=None,
         n_views: int = 96, seed: int = 0, pixel: float | None = None, log=None) -> np.ndarray:
    """Spherical-harmonic colour coefficients (N, K, 3) for the lit model.

    `export_rotation` is the rotation applied to the model on export: SH coefficients live
    in the exported frame, so the fit has to use directions in that frame.
    """
    lighting = lighting or Lighting()
    R = np.eye(3) if export_rotation is None else np.asarray(export_rotation, np.float64)
    rng = np.random.default_rng(seed)
    if pixel is None:
        pixel = 2.1 * float(np.median(s.scale[:, :2].max(axis=1)))
    if log:
        log(f"  shadows and sky occlusion ({pixel:.2f} mm depth maps)")
    E_f, E_b, lost_f, lost_b, vis_key = irradiance(s, lighting, pixel, rng, log)

    alb_f, alb_b = s.albedo, s.albedo_back
    E_f = E_f + lighting.bounce * lost_f * alb_f
    E_b = E_b + lighting.bounce * lost_b * alb_b
    tr = s.translucency[:, None]
    inv_pi = np.float32(1.0 / np.pi)
    # What the front shows: its own reflection plus light that came in through the back.
    L_f = alb_f * (E_f + tr * E_b * alb_f**0.6) * inv_pi
    L_b = alb_b * (E_b + tr * E_f * alb_b**0.6) * inv_pi
    sheen = s.sheen[:, None] * inv_pi * 0.5
    S_f = sheen * E_f * (0.5 + 0.5 * alb_f)
    S_b = sheen * E_b * (0.5 + 0.5 * alb_b)

    views = fibonacci_sphere(n_views)  # from the surface towards the observer, model space
    fit = np.linalg.pinv(sh.basis((-views) @ R.T, degree)).astype(np.float32)  # (K, M)
    key = lighting.lights[0]
    to_light = _unit(key.direction)
    half = _unit(to_light + views).astype(np.float32)
    key_color = np.asarray(key.color, np.float32) * inv_pi
    views32 = views.astype(np.float32)
    to_light32 = to_light.astype(np.float32)

    if log:
        log(f"  fitting degree-{degree} spherical harmonics over {n_views} view directions")
    n = len(s)
    out = np.empty((n, sh.n_coefs(degree), 3), np.float32)
    recon = np.linalg.pinv(fit).astype(np.float32)  # (M, K): back from coefficients to views
    misfit = 0.0
    chunk = 30_000
    for lo in range(0, n, chunk):
        sl = slice(lo, min(lo + chunk, n))
        normal = s.normal[sl]
        cos_v = normal @ views32.T  # (m, M)
        sheet = s.two_sided[sl][:, None] > 0.5
        front = np.where(sheet, _smoothstep(-0.25, 0.25, cos_v), 1.0).astype(np.float32)[..., None]
        radiance = front * L_f[sl][:, None, :] + (1.0 - front) * L_b[sl][:, None, :]
        side = np.where(sheet, np.sign(cos_v), 1.0).astype(np.float32)
        n_dot_h = np.clip((normal @ half.T) * side, 0.0, 1.0)
        lit = ((normal @ to_light32)[:, None] * side > 0.0) * vis_key[sl][:, None]
        highlight = s.specular[sl][:, None] * lit * n_dot_h ** s.gloss[sl][:, None]
        radiance += highlight[..., None] * key_color
        grazing = ((1.0 - np.abs(cos_v)) ** 3)[..., None]
        radiance += grazing * (front * S_f[sl][:, None, :] + (1.0 - front) * S_b[sl][:, None, :])
        shown = to_display(radiance * np.float32(lighting.exposure), lighting.shoulder).astype(np.float32)
        out[sl] = np.einsum("km,nmc->nkc", fit, shown - 0.5)
        misfit += float(np.sum((np.einsum("mk,nkc->nmc", recon, out[sl]) + 0.5 - shown) ** 2))
    if log:
        log(f"  view-dependent colour kept to within {np.sqrt(misfit / (n * n_views * 3)):.4f} RMS (display values 0..1)")
    return out
