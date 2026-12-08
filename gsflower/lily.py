"""An Oriental lily of the 'Stargazer' type, modelled as code.

Units are millimetres, z is up and the viewer stands at -y.  Every part is a function that
returns Gaussians (`Splats`): six tepals with ruffled margins, veins and raised papillae,
six stamens with pollen-covered anthers, the pistil, two buds, the stem and its leaves.
Shapes are parametric surfaces; colours are functions of the same surface parameters.
"""

from __future__ import annotations

import numpy as np

from . import sampling as sp
from .noise import fbm2, noise2
from .sampling import Curve
from .splats import Splats

TAU = 2.0 * np.pi


# ------------------------------------------------------------------ small helpers


def lin(r: float, g: float, b: float) -> np.ndarray:
    """A colour picked by eye (display values) -> linear reflectance."""
    return np.array([r, g, b], np.float64) ** 2.2


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t):
    t = np.asarray(t, np.float64)[..., None]
    return a * (1.0 - t) + b * t


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def frame(axis, hint=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Rotation whose third column is `axis` and whose first leans towards `hint`."""
    z = unit(axis)
    x = np.asarray(hint, np.float64)
    x = unit(x - (x @ z) * z)
    return np.stack([x, np.cross(z, x), z], axis=1)


def grain(n: int, rng, amount: float) -> np.ndarray:
    """Per-Gaussian brightness jitter: the fine sparkle of living tissue."""
    return np.clip(1.0 + amount * rng.normal(size=(n, 1)), 0.6, 1.4)


def count_for(area: float, spacing: float) -> int:
    """How many samples a hexagonal lattice of this spacing puts on an area."""
    return max(64, int(area / (0.866 * spacing * spacing)))


# ------------------------------------------------------------------ palette

WHITE = lin(0.99, 0.95, 0.96)
BLUSH = lin(0.97, 0.68, 0.79)
PINK = lin(0.91, 0.25, 0.48)
CRIMSON = lin(0.67, 0.04, 0.22)
SPOT = lin(0.33, 0.01, 0.09)
THROAT = lin(0.74, 0.83, 0.33)
KEEL = lin(0.70, 0.78, 0.48)
CLAW = lin(0.86, 0.90, 0.62)

FILAMENT_BASE = lin(0.70, 0.82, 0.45)
FILAMENT_PALE = lin(0.90, 0.94, 0.76)
FILAMENT_TIP = lin(0.93, 0.78, 0.74)
ANTHER = lin(0.63, 0.25, 0.05)
ANTHER_DARK = lin(0.34, 0.11, 0.03)
POLLEN = lin(0.88, 0.45, 0.08)
OVARY = lin(0.46, 0.63, 0.24)
STYLE_PALE = lin(0.84, 0.90, 0.66)
STYLE_TOP = lin(0.80, 0.62, 0.66)
STIGMA = lin(0.36, 0.09, 0.19)

STEM = lin(0.25, 0.43, 0.13)
STEM_LIGHT = lin(0.40, 0.56, 0.22)
STEM_FLECK = lin(0.22, 0.12, 0.13)
LEAF_DARK = lin(0.10, 0.29, 0.08)
LEAF_LIGHT = lin(0.24, 0.45, 0.13)
LEAF_VEIN = lin(0.46, 0.63, 0.28)
LEAF_BACK = lin(0.33, 0.50, 0.25)
BUD_BASE = lin(0.42, 0.58, 0.22)
BUD_MID = lin(0.80, 0.85, 0.57)
BUD_PINK = lin(0.89, 0.47, 0.60)
BUD_TIP = lin(0.55, 0.68, 0.30)


# ------------------------------------------------------------------ leaf-like sheets


class Blade:
    """A flat outline bent into space: the shared geometry of tepals and leaves.

    Parameters are x, arc length along the midrib, and y, distance across, both in mm, so
    the map is nearly isometric and an even lattice in (x, y) is even on the surface.  The
    midrib follows a curve in the (radial, up) plane whose slope angle is `psi(t)`,
    t = x / length; the cross-section is rolled with curvature `curl(t)`, pushed along the
    normal by `relief(x, y)`, then twisted and swayed sideways.  The front (+normal) is the
    upper, inner face.
    """

    def __init__(self, length, half_width, outline, psi, *, curl=None, relief=None, twist=None, sway=None,
                 rho0=0.0, z0=0.0):
        self.length, self.half_width = float(length), float(half_width)
        self.curl, self.relief, self.twist, self.sway = curl, relief, twist, sway
        self.rho0, self.z0 = rho0, z0
        self._outline = outline
        self._peak = float(outline(np.linspace(0.0, 1.0, 2001)).max())
        t = np.linspace(-0.05, 1.05, 2201)  # a little beyond both ends, for derivatives
        angle = psi(np.clip(t, 0.0, 1.0))
        x = t * self.length
        dx = np.diff(x)
        rho = np.concatenate([[0.0], np.cumsum(0.5 * (np.cos(angle[1:]) + np.cos(angle[:-1])) * dx)])
        z = np.concatenate([[0.0], np.cumsum(0.5 * (np.sin(angle[1:]) + np.sin(angle[:-1])) * dx)])
        self._x, self._psi = x, angle
        self._rho = rho - np.interp(0.0, x, rho)
        self._z = z - np.interp(0.0, x, z)

    def width(self, x):
        """Half-width of the outline at x."""
        return self.half_width * self._outline(np.clip(np.asarray(x, np.float64) / self.length, 0.0, 1.0)) / self._peak

    def __call__(self, x, y):
        t = x / self.length
        rho = np.interp(x, self._x, self._rho)
        z = np.interp(x, self._x, self._z)
        angle = np.interp(x, self._x, self._psi)
        across, lift = y, np.zeros_like(y)
        if self.curl is not None:  # roll the cross-section into a circular arc, keeping its length
            k = self.curl(t)
            across = y * np.sinc(k * y / np.pi)
            lift = 0.5 * k * y * y * np.sinc(k * y / TAU) ** 2
        if self.relief is not None:
            lift = lift + self.relief(x, y)
        if self.twist is not None:
            a = self.twist(t)
            across, lift = across * np.cos(a) - lift * np.sin(a), across * np.sin(a) + lift * np.cos(a)
        if self.sway is not None:
            across = across + self.sway(t)
        return np.stack([self.rho0 + rho - lift * np.sin(angle), across, self.z0 + z + lift * np.cos(angle)], axis=1)

    def sample(self, spacing: float, rng) -> np.ndarray:
        """Lattice points inside the outline plus a row along each edge for a clean rim."""
        uv = sp.hex_grid(0.0, self.length, -self.half_width, self.half_width, spacing, rng)
        inside = (uv[:, 0] > 0.0) & (uv[:, 0] < self.length) & (np.abs(uv[:, 1]) < self.width(uv[:, 0]) - 0.4 * spacing)
        n = int(self.length / (0.8 * spacing))
        x = (np.arange(n) + 0.5) / n * self.length
        w = self.width(x) - 0.3 * spacing
        x, w = x[w > 0.3 * spacing], w[w > 0.3 * spacing]
        return np.concatenate([uv[inside], np.stack([x, w], 1), np.stack([x, -w], 1)])


# ------------------------------------------------------------------ tepals (petals and sepals)


def _scatter_spots(blade: Blade, wanted: int, rng) -> np.ndarray:
    """Papillae: (x, y, radius, height).  Dense and tall near the throat, flat further out."""
    spots: list[tuple[float, float, float, float]] = []
    for _ in range(60 * wanted):
        if len(spots) >= wanted:
            break
        t = rng.uniform(0.07, 0.66)
        v = rng.uniform(-0.85, 0.85)
        density = (1.0 - smoothstep(0.28, 0.66, t)) * (1.0 - abs(v) ** 1.6) * smoothstep(0.06, 0.13, t)
        if rng.uniform() > density:
            continue
        x = t * blade.length
        y = v * float(blade.width(x))
        r = rng.uniform(0.45, 1.0) * (1.25 - 0.7 * t)
        if abs(y) < 1.6 or any(np.hypot(x - sx, y - sy) < 1.5 * (r + sr) for sx, sy, sr, _ in spots):
            continue
        spots.append((x, y, r, r * rng.uniform(0.6, 1.3) * (1.0 - 0.8 * t)))
    return np.array(spots, np.float64).reshape(-1, 4)


def tepal(inner: bool, azimuth: float, spacing: float, rng) -> Splats:
    """One of the six 'petals'.  The inner three are broad and ruffled, the outer three
    (the sepals) are narrower and smoother.  Built in the flower's frame at azimuth 0,
    then turned about the flower's axis."""
    length = (120.0 if inner else 114.0) * rng.uniform(0.97, 1.03)
    half_width = (27.0 if inner else 17.5) * rng.uniform(0.96, 1.04)
    seed = int(rng.integers(1, 2**30))

    # Slope of the midrib from base to tip: up out of the funnel, flat across, then curled back.
    knots = np.array([76.0, 24.0, -14.0, -112.0]) + rng.normal(0.0, 1.0, 4) * np.array([2.0, 4.0, 6.0, 12.0])
    if not inner:
        knots += np.array([0.0, -4.0, -6.0, -10.0])
    slope = np.polyfit([0.0, 0.38, 0.70, 1.0], np.radians(knots), 3)

    k_tip = (1.0 / 38.0 if inner else 1.0 / 30.0) * rng.uniform(0.8, 1.2)
    ruffle_amp = (3.4 if inner else 1.3) * rng.uniform(0.85, 1.15)
    ruffle_freq = (6.0 if inner else 4.0) * rng.uniform(0.9, 1.1)
    ruffle_phase = rng.uniform(0.0, TAU, 2)
    n_veins = 9 if inner else 6
    twist_amount = rng.normal(0.0, 0.10)
    sway_amount = rng.normal(0.0, 3.0)

    blade = Blade(
        length,
        half_width,
        outline=lambda t: (t + 0.035) ** 1.1 * (1.0 - t) ** 0.9,
        psi=lambda t: np.polyval(slope, t),
        # a channel at the claw, flat in the middle, margins rolled back towards the tip
        curl=lambda t: (1.0 / 13.0) * (1.0 - smoothstep(0.03, 0.42, t)) - k_tip * smoothstep(0.5, 0.92, t),
        twist=lambda t: twist_amount * t * t,
        sway=lambda t: sway_amount * t * t,
        rho0=4.2 if inner else 4.9,
        z0=0.0 if inner else -1.2,
    )
    spots = _scatter_spots(blade, 110 if inner else 60, rng)

    def spot_field(x, y, reach: float):
        """Sum of Gaussian bumps at the papillae, each `reach` radii wide."""
        out = np.zeros_like(x)
        for sx, sy, sr, sh in spots:
            out += sh * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (reach * sr) ** 2)
        return out

    def vein_wave(x, y, v):
        """+1 on a vein, -1 between two: parallel lines that wander a little."""
        return np.cos(TAU * n_veins * v + 2.0 * fbm2(x / 8.0, y / 8.0, 3, seed + 2))

    def relief(x, y):
        t = np.clip(x / length, 0.0, 1.0)
        w = np.maximum(blade.width(x), 1e-3)
        v = np.clip(y / w, -1.2, 1.2)
        a = np.abs(v)
        side = np.where(y > 0, 0, 1)
        # ruffles: waves that grow towards the margin
        body = smoothstep(0.5, 5.0, w)  # relief fades out where the outline closes to a point
        amp = ruffle_amp * smoothstep(0.10, 0.45, t) * (1.0 - 0.4 * smoothstep(0.8, 1.0, t)) * body
        wave = np.sin(TAU * ruffle_freq * t + ruffle_phase[side] + 1.3 * noise2(4.0 * t, 3.7 * side, seed))
        z = amp * a**2.4 * wave + 0.35 * amp * a**2 * noise2(9.0 * t, 2.0 * v, seed + 1)
        # the midrib: a furrow flanked by two soft ridges
        depth = 1.3 * (1.0 - 0.55 * t)
        half = 1.4 + 1.3 * (1.0 - t)
        z += -depth * np.exp(-((y / half) ** 2)) + 0.45 * depth * np.exp(-(((np.abs(y) - 2.3 * half) / (1.3 * half)) ** 2))
        # veins: faint parallel corrugation
        z += 0.03 * vein_wave(x, y, v) * smoothstep(0.05, 0.2, t) * np.clip(1.0 - a**4, 0.0, 1.0) * body
        return z + spot_field(x, y, 0.55)

    blade.relief = relief
    uv = blade.sample(spacing, rng)
    xyz, axes, scale = sp.surface(blade, uv, spacing)

    x, y = uv[:, 0], uv[:, 1]
    t = np.clip(x / length, 0.0, 1.0)
    v = y / np.maximum(blade.width(x), 1e-3)
    a = np.abs(v)
    blotch = fbm2(x / 8.0, y / 8.0, 4, seed + 2)
    streak = fbm2(x / 50.0, v * 9.0, 4, seed + 3)  # long streaks that follow the veins
    edge = a + 0.08 * blotch + 0.05 * streak
    limit = 0.46 + 0.14 * np.sin(np.pi * t) ** 0.8
    deep = 1.0 - smoothstep(limit - 0.30, limit + 0.10, edge)
    pink = 1.0 - smoothstep(0.62, 0.90, edge)
    col = mix(WHITE, BLUSH, 1.0 - smoothstep(0.80, 0.98, edge))
    col = mix(col, PINK, pink)
    col = mix(col, CRIMSON, deep * (0.80 + 0.20 * streak))
    vein = 0.5 + 0.5 * vein_wave(x, y, v)
    col = col * (1.0 - 0.13 * (vein**6 * pink)[:, None])
    col = mix(col, BLUSH, 0.45 * smoothstep(0.80, 1.0, t))
    # the midrib line, which widens into the green nectary furrow in the throat
    throat = 1.0 - smoothstep(0.05, 0.30, t)
    col = mix(col, CRIMSON * 0.7, 0.55 * np.exp(-((y / 1.2) ** 2)) * (1.0 - throat))
    col = mix(col, THROAT, np.clip(1.3 * throat * np.exp(-((y / (1.1 + 5.0 * throat**2)) ** 2)), 0.0, 1.0))
    col = mix(col, CLAW, 1.0 - smoothstep(0.0, 0.07, t))
    front = mix(col, SPOT, _spot_mask(x, y, spots))
    back = mix(col, WHITE, 0.50 if inner else 0.40)
    back = mix(back, KEEL, (0.55 if inner else 0.75) * np.exp(-((y / 2.4) ** 2)) * (1.0 - 0.6 * t))
    sparkle = grain(len(x), rng, 0.045) * (1.0 + rng.normal(0.0, 0.035, 3))
    return Splats.make(
        xyz, axes, scale, front * sparkle, albedo_back=back * sparkle,
        two_sided=True, translucency=0.50, sheen=0.30, specular=0.03, gloss=12.0,
    ).transformed(rot_z(azimuth))


def _spot_mask(x, y, spots) -> np.ndarray:
    """1 on a papilla, 0 away from it, with a soft edge."""
    mask = np.zeros_like(x)
    for sx, sy, sr, _ in spots:
        d = np.hypot(x - sx, y - sy)
        mask = np.maximum(mask, 1.0 - smoothstep(0.55 * sr, 1.0 * sr, d))
    return mask


# ------------------------------------------------------------------ stamens and pistil


def stamen(azimuth: float, spacing: float, rng) -> Splats:
    """A long arching filament carrying a pollen-covered anther, hinged at its middle."""
    reach, height, side = rng.uniform(25.0, 34.0), rng.uniform(66.0, 76.0), rng.normal(0.0, 3.0)
    curve = Curve.bezier(
        (3.4, 0.0, 3.0), (4.2, 0.3 * side, 34.0), (0.42 * reach, 0.8 * side, height - 20.0), (reach, side, height),
        up_hint=(1.0, 0.0, 0.0),
    )
    full = curve.length
    xyz, axes, scale, s, _ = sp.tube(curve, lambda s, th: 1.05 - 0.55 * np.clip(s / full, 0, 1) ** 1.4 + 0 * th, spacing, rng)
    t = s / full
    col = mix(FILAMENT_BASE, FILAMENT_PALE, smoothstep(0.0, 0.5, t))
    col = mix(col, FILAMENT_TIP, 0.5 * smoothstep(0.8, 1.0, t))
    parts = [Splats.make(xyz, axes, scale, col * grain(len(t), rng, 0.03), specular=0.12, gloss=30.0, sheen=0.10)]

    tip, T, N, B = (a[0] for a in curve.at(np.array([full])))
    tilt = rng.uniform(-0.5, 0.5)
    long_axis = unit(B * np.cos(tilt) + N * np.sin(tilt) + 0.25 * rng.normal() * T)
    R = frame(long_axis, hint=T)
    half_len, rad, bend = rng.uniform(8.0, 9.5), rng.uniform(2.1, 2.5), rng.uniform(0.7, 1.5)
    centre = tip + T * 0.9 * rad
    seed = int(rng.integers(1, 2**30))

    def lobes(q):
        return 1.0 + 0.22 * np.cos(2.0 * np.arctan2(q[:, 1], q[:, 0]))  # two pollen sacs side by side

    def anther(q):
        r = rad * lobes(q)
        local = np.stack([r * q[:, 0] + bend * (1.0 - q[:, 2] ** 2), 0.85 * r * q[:, 1], half_len * q[:, 2]], axis=1)
        return centre + local @ R.T

    n = count_for(TAU * rad * 2.0 * half_len * 0.8, spacing)
    xyz, axes, scale, q = sp.blob(anther, n)
    theta = np.arctan2(q[:, 1], q[:, 0])
    mottle = 0.5 + 0.5 * fbm2(theta * 2.5, q[:, 2] * 6.0, 3, seed)
    col = mix(ANTHER, ANTHER_DARK, np.clip(0.55 * mottle + 0.5 * (1.0 - lobes(q)) / 0.22 * 0.5, 0.0, 1.0))
    parts.append(Splats.make(xyz, axes, scale, col * grain(n, rng, 0.08), specular=0.0, sheen=0.35))

    # loose pollen: tiny round Gaussians standing off the surface, for the fuzzy outline
    m = n // 2
    pick = rng.integers(0, n, m)
    normal = axes[pick][:, :, 2]
    grains = xyz[pick] + normal * rng.uniform(0.02, 0.32, (m, 1)) + rng.normal(0.0, 0.10, (m, 3))
    g_axes, g_scale = sp.dots(m, rng.uniform(0.07, 0.13, m))
    g_col = mix(POLLEN, ANTHER, rng.uniform(0.0, 1.0, m) ** 1.5) * grain(m, rng, 0.12)
    parts.append(Splats.make(grains, g_axes, g_scale, g_col, normal=normal, opacity=0.85, specular=0.0, sheen=0.3))
    return Splats.concat(parts).transformed(rot_z(azimuth))


def pistil(spacing: float, rng) -> Splats:
    """Ribbed ovary, long style and a glossy three-lobed stigma."""
    seed = int(rng.integers(1, 2**30))

    def ovary(q):
        rib = 1.0 + 0.07 * np.cos(6.0 * np.arctan2(q[:, 1], q[:, 0]))
        return np.stack([2.7 * rib * q[:, 0], 2.7 * rib * q[:, 1], 8.5 + 9.5 * q[:, 2]], axis=1)

    n = count_for(TAU * 2.7 * 19.0 * 0.8, spacing)
    xyz, axes, scale, q = sp.blob(ovary, n)
    rib = 0.5 + 0.5 * np.cos(6.0 * np.arctan2(q[:, 1], q[:, 0]))
    parts = [Splats.make(xyz, axes, scale, mix(OVARY * 0.8, OVARY * 1.15, rib) * grain(n, rng, 0.03), specular=0.15, gloss=30.0)]

    lean = rng.uniform(0.0, TAU)
    end = np.array([9.0 * np.cos(lean), 9.0 * np.sin(lean), 92.0])
    curve = Curve.bezier((0.0, 0.0, 15.0), (0.0, 0.0, 45.0), (0.3 * end[0], 0.3 * end[1], 70.0), end, up_hint=(1.0, 0.0, 0.0))
    full = curve.length

    def radius(s, th):
        t = np.clip(s / full, 0.0, 1.0)
        return 1.35 - 0.30 * smoothstep(0.0, 0.5, t) + 0.9 * smoothstep(0.88, 1.0, t) + 0.0 * th

    xyz, axes, scale, s, _ = sp.tube(curve, radius, spacing, rng)
    t = s / full
    col = mix(OVARY, STYLE_PALE, smoothstep(0.0, 0.35, t))
    col = mix(col, STYLE_TOP, 0.7 * smoothstep(0.75, 1.0, t))
    parts.append(Splats.make(xyz, axes, scale, col * grain(len(t), rng, 0.03), specular=0.15, gloss=30.0, sheen=0.1))

    tip, T, N, B = (a[0] for a in curve.at(np.array([full])))
    R = np.stack([N, B, T], axis=1)
    centre = tip + 1.8 * T

    def stigma(q):
        theta = np.arctan2(q[:, 1], q[:, 0])
        r = 3.1 * (1.0 + 0.30 * np.cos(3.0 * theta) * (1.0 - q[:, 2] ** 2)) * (1.0 + 0.035 * noise2(theta * 5.0, q[:, 2] * 5.0, seed))
        return centre + np.stack([r * q[:, 0], r * q[:, 1], 2.3 * q[:, 2]], axis=1) @ R.T

    n = count_for(4.0 * np.pi * 3.0**2, spacing * 0.8)
    xyz, axes, scale, q = sp.blob(stigma, n)
    shade = 0.5 + 0.5 * fbm2(q[:, 0] * 4.0, q[:, 1] * 4.0 + q[:, 2] * 3.0, 3, seed + 1)
    parts.append(Splats.make(xyz, axes, scale, mix(STIGMA * 0.75, STIGMA * 1.3, shade), specular=0.55, gloss=45.0, sheen=0.2))
    return Splats.concat(parts)


def flower_head(spacing: float, spacing_fine: float, rng, log=None) -> Splats:
    """The open flower in its own frame: base at the origin, facing +z."""
    parts = []
    for k in range(3):
        parts.append(tepal(False, k * TAU / 3 + rng.normal(0.0, 0.04), spacing, rng))
    for k in range(3):
        parts.append(tepal(True, (k + 0.5) * TAU / 3 + rng.normal(0.0, 0.04), spacing, rng))
    if log:
        log(f"  6 tepals: {sum(len(p) for p in parts):,} Gaussians")
    organs = [stamen(k * TAU / 6 + rng.normal(0.0, 0.07), spacing_fine, rng) for k in range(6)]
    organs.append(pistil(spacing_fine, rng))
    if log:
        log(f"  6 stamens and the pistil: {sum(len(p) for p in organs):,} Gaussians")
    return Splats.concat(parts + organs)


# ------------------------------------------------------------------ buds, leaves, stem


def bud(length: float, radius: float, maturity: float, spacing: float, rng) -> Splats:
    """A closed bud, base at the origin, pointing along +z.  `maturity` 0..1 blushes it pink."""
    seed = int(rng.integers(1, 2**30))
    bend, twist, phase = rng.uniform(3.0, 7.0) * length / 80.0, rng.uniform(-0.3, 0.3), rng.uniform(0.0, TAU)

    def pattern(q):
        u = 0.5 * (1.0 + q[:, 2])
        theta = np.arctan2(q[:, 1], q[:, 0])
        seam = np.exp(-((np.sin(1.5 * (theta + twist * u + phase)) / 0.16) ** 2))  # where three sepals meet
        return u, theta, seam

    def shape(q):
        u, theta, seam = pattern(q)
        r = radius * np.sin(np.pi * np.clip(u, 0.0, 1.0) ** 0.82) ** 0.72
        r = r * (1.0 - 0.045 * np.cos(3.0 * (theta + twist * u + phase)) - 0.06 * seam)
        return np.stack([r * np.cos(theta) + bend * u * u, r * np.sin(theta), length * u], axis=1)

    n = count_for(TAU * radius * length * 0.66, spacing)
    xyz, axes, scale, q = sp.blob(shape, n)
    u, theta, seam = pattern(q)
    streak = fbm2(theta * 6.0, u * 2.5, 4, seed)
    col = mix(BUD_BASE, BUD_MID, smoothstep(0.0, 0.38, u))
    col = mix(col, BUD_PINK, maturity * smoothstep(0.22, 0.6, u) * (1.0 - 0.5 * smoothstep(0.85, 1.0, u)) * (0.75 + 0.25 * streak))
    col = mix(col, BUD_TIP, 0.7 * smoothstep(0.90, 1.0, u))
    col = mix(col, BUD_BASE * 0.9, 0.6 * seam)
    col = col * (1.0 + 0.07 * streak)[:, None]
    return Splats.make(xyz, axes, scale, col * grain(n, rng, 0.03), specular=0.10, gloss=20.0, sheen=0.25)


def leaf(length: float, half_width: float, spacing: float, rng, *, elevation: float, droop: float, rho0: float) -> Splats:
    """A lance-shaped leaf with parallel veins, folded along its midrib and arching over.
    Built at azimuth 0 with its base on the stem's surface."""
    seed = int(rng.integers(1, 2**30))
    e0, fall = np.radians(elevation), np.radians(droop)
    fold = rng.uniform(0.25, 0.42)
    wave_amp, wave_freq, wave_phase = rng.uniform(0.6, 1.6), rng.uniform(2.0, 4.0), rng.uniform(0.0, TAU, 2)
    twist_amount, sway_amount = rng.normal(0.0, 0.35), rng.normal(0.0, 9.0)
    veins = np.array([0.28, 0.52, 0.74, 0.90])
    blade = Blade(
        length,
        half_width,
        outline=lambda t: (t + 0.02) ** 0.6 * (1.0 - t) ** 1.1,
        psi=lambda t: e0 - fall * t**1.4,
        twist=lambda t: twist_amount * np.clip(t, 0.0, 1.0) ** 1.5,
        sway=lambda t: sway_amount * t * t,
        rho0=rho0,
    )

    def vein_lines(x, y, width_mm: float):
        w = np.maximum(blade.width(x), 1e-3)
        a = np.abs(np.clip(y / w, -1.3, 1.3))
        return sum(np.exp(-(((a - vv) * w / width_mm) ** 2)) for vv in veins)

    def relief(x, y):
        t = np.clip(x / length, 0.0, 1.0)
        w = blade.width(x)
        a = np.abs(np.clip(y / np.maximum(w, 1e-3), -1.3, 1.3))
        z = fold * (1.0 - 0.45 * t) * (np.sqrt(y * y + 0.25) - 0.5)  # V-shaped fold
        wave = np.sin(TAU * wave_freq * t + wave_phase[np.where(y > 0, 0, 1)])
        z += wave_amp * a**2 * wave * smoothstep(0.1, 0.4, t) * smoothstep(0.5, 4.0, w)
        z -= 0.30 * np.exp(-((y / 0.8) ** 2))  # the midrib is sunk on top
        return z - 0.07 * vein_lines(x, y, 0.45)

    blade.relief = relief
    uv = blade.sample(spacing, rng)
    xyz, axes, scale = sp.surface(blade, uv, spacing)
    x, y = uv[:, 0], uv[:, 1]
    t = np.clip(x / length, 0.0, 1.0)
    a = np.abs(y / np.maximum(blade.width(x), 1e-3))
    mottle = 0.5 + 0.5 * fbm2(x / 14.0, y / 6.0, 4, seed)
    lines = np.clip(vein_lines(x, y, 0.55), 0.0, 1.0)
    midrib = np.exp(-((y / 0.9) ** 2))
    top = mix(LEAF_DARK, LEAF_LIGHT, mottle)
    top = mix(top, LEAF_VEIN, np.clip(0.5 * lines + 0.7 * midrib, 0.0, 1.0))
    top = mix(top, LEAF_LIGHT, 0.5 * smoothstep(0.75, 1.0, a))
    top = mix(top, STEM_LIGHT, 0.5 * (1.0 - smoothstep(0.0, 0.08, t)))
    back = mix(LEAF_BACK * 0.9, LEAF_BACK * 1.15, mottle)
    back = mix(back, LEAF_VEIN * 1.1, np.clip(0.35 * lines + 0.8 * midrib, 0.0, 1.0))
    sparkle = grain(len(x), rng, 0.04)
    return Splats.make(
        xyz, axes, scale, top * sparkle, albedo_back=back * sparkle,
        two_sided=True, translucency=0.30, specular=0.30, gloss=28.0, sheen=0.10,
    )


def stalk(curve: Curve, radius, spacing: float, rng, *, flecks: float, base=STEM, light=STEM_LIGHT) -> Splats:
    """A green stem swept along a curve, striped lengthwise and flecked with dark purple."""
    seed = int(rng.integers(1, 2**30))
    xyz, axes, scale, s, theta = sp.tube(curve, radius, spacing, rng)
    col = mix(base, light, 0.5 + 0.5 * fbm2(s / 40.0, theta * 1.5, 4, seed))
    fleck = smoothstep(0.42, 0.6, noise2(s / 1.4, theta * 2.6, seed + 1)) * flecks
    col = mix(col, STEM_FLECK, fleck * (1.0 - 0.7 * np.clip(s / curve.length, 0.0, 1.0)))
    return Splats.make(xyz, axes, scale, col * grain(len(s), rng, 0.04), specular=0.16, gloss=26.0, sheen=0.1)


# ------------------------------------------------------------------ the whole plant


def build(quality: float = 1.0, seed: int = 7, log=None):
    """Model the lily.  `quality` scales the density of Gaussians (their number grows with
    its square).  Returns the Gaussians, named places worth looking at, and counts per part."""
    rng = np.random.default_rng(seed)
    k = 1.0 / quality
    sp_petal, sp_fine, sp_bud, sp_leaf, sp_stem = 0.20 * k, 0.15 * k, 0.24 * k, 0.30 * k, 0.30 * k
    parts: dict[str, Splats] = {}

    stem_curve = Curve.spline([(0, 0, 0), (-6, 3, 95), (5, -2, 200), (2, -6, 292)], up_hint=(1, 0, 0))
    node, stem_dir = stem_curve.points[-1], stem_curve.T[-1]
    stem_radius = lambda s, th: 3.9 - 0.9 * np.clip(s / stem_curve.length, 0, 1) + 0 * th  # noqa: E731
    stem_parts = [stalk(stem_curve, stem_radius, sp_stem, rng, flecks=0.75)]
    n = count_for(4 * np.pi * 3.6 * 5.0, sp_stem)
    xyz, axes, scale, _ = sp.blob(lambda q: node + q * np.array([3.6, 3.6, 6.5]), n)
    stem_parts.append(Splats.make(xyz, axes, scale, STEM * grain(n, rng, 0.04), specular=0.16, gloss=26.0))

    def pedicel(base, axis, r0: float, r1: float, reach: float):
        """Stalk from the top of the stem to a flower or bud, flaring into its receptacle."""
        curve = Curve.bezier(node - 4.0 * stem_dir, node + reach * stem_dir, base - 1.1 * reach * axis, base, up_hint=(1, 0, 0))
        full = curve.length
        radius = lambda s, th: r0 + (r1 - r0) * smoothstep(full - 14.0, full - 1.5, s) + 0 * th  # noqa: E731
        return stalk(curve, radius, sp_stem * 0.8, rng, flecks=0.25, base=STEM * 1.15, light=STEM_LIGHT * 1.1)

    if log:
        log("modelling the open flower")
    flower_axis = unit((0.28, -0.70, 0.66))
    flower_base = node + np.array([26.0, -46.0, 64.0])
    stem_parts.append(pedicel(flower_base, flower_axis, 2.5, 5.7, 30.0))
    parts["flower"] = flower_head(sp_petal, sp_fine, rng, log).transformed(frame(flower_axis, hint=(1.0, 0.0, 0.3)), flower_base)

    if log:
        log("modelling buds, stem and leaves")
    buds = []
    for base_offset, axis, length, radius, maturity in [
        ((-40.0, 12.0, 70.0), (-0.42, 0.15, 0.89), 84.0, 11.5, 0.85),
        ((8.0, 32.0, 60.0), (0.10, 0.36, 0.93), 52.0, 7.6, 0.15),
    ]:
        base, axis = node + np.array(base_offset), unit(axis)
        stem_parts.append(pedicel(base - 2.0 * axis, axis, 2.2, 3.6, 26.0))
        buds.append(bud(length, radius, maturity, sp_bud, rng).transformed(frame(axis, hint=(1.0, 0.0, 0.0)), base - 3.0 * axis))
    parts["buds"] = Splats.concat(buds)
    parts["stem"] = Splats.concat(stem_parts)

    leaves = []
    n_leaves = 14
    for i in range(n_leaves):
        f = i / (n_leaves - 1)
        s_at = stem_curve.length * (0.12 + 0.82 * f)
        origin = stem_curve.at(np.array([s_at]))[0][0]
        one = leaf(
            (150.0 - 60.0 * f) * rng.uniform(0.9, 1.1), (13.5 - 4.5 * f) * rng.uniform(0.9, 1.1), sp_leaf, rng,
            elevation=rng.uniform(38.0, 58.0), droop=rng.uniform(55.0, 95.0), rho0=float(stem_radius(s_at, 0.0)) - 1.0,
        )
        leaves.append(one.transformed(rot_z(i * sp.GOLDEN_ANGLE + 0.6 + rng.normal(0.0, 0.15)), origin))
    parts["leaves"] = Splats.concat(leaves)

    model = Splats.concat(list(parts.values()))
    lo, hi = model.xyz.min(axis=0), model.xyz.max(axis=0)
    anchors = {
        "plant": {"center": (0.5 * (lo + hi)).tolist(), "radius": float(0.5 * np.linalg.norm(hi - lo))},
        "flower": {"center": (flower_base + 34.0 * flower_axis).tolist(), "radius": 112.0},
        "heart": {"center": (flower_base + 60.0 * flower_axis).tolist(), "radius": 46.0},
        "bloom": {"center": (node + np.array([-2.0, -14.0, 78.0])).tolist(), "radius": 150.0},
    }
    return model, anchors, {name: len(p) for name, p in parts.items()}
