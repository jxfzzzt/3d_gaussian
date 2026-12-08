"""An Oriental lily of the 'Stargazer' type, modelled as code.

Units are millimetres, z is up and the viewer stands at -y.  `design()` describes the plant
as a list of parts (see `parts.py`): six tepals with ruffled margins, veins and raised
papillae, six stamens with pollen-covered anthers, the pistil, two buds, the stem and its
leaves.  Shapes are parametric surfaces; colours are functions of the same parameters.
Nothing here knows whether the parts will become Gaussians or polygons.
"""

from __future__ import annotations

import numpy as np

from . import sampling as sp
from .noise import fbm2, noise2
from .parts import TAU, Blade, Blob, Material, Part, Sheet, Tube, smoothstep
from .sampling import Curve
from .splats import Splats


# ------------------------------------------------------------------ small helpers


def lin(r: float, g: float, b: float) -> np.ndarray:
    """A colour picked by eye (display values) -> linear reflectance."""
    return np.array([r, g, b], np.float64) ** 2.2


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


def ring(fn, theta):
    """A pattern `fn(angle)` made seamless around a full turn, by fading it into itself one
    turn back.  Without this a noise pattern would show a seam where the angle wraps."""
    theta = np.mod(theta, TAU)
    w = theta / TAU
    return (1.0 - w) * fn(theta) + w * fn(theta - TAU)


# ------------------------------------------------------------------ palette and materials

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

PETAL_SKIN = Material(roughness=0.55, two_sided=True, translucency=0.50, sheen=0.30, specular=0.03, gloss=12.0, grain=0.045)
LEAF_SKIN = Material(roughness=0.35, two_sided=True, translucency=0.30, sheen=0.10, specular=0.30, gloss=28.0)
FILAMENT_SKIN = Material(roughness=0.40, sheen=0.10, specular=0.12, gloss=30.0, grain=0.03)
ANTHER_SKIN = Material(roughness=0.95, sheen=0.35, specular=0.0, grain=0.08)
PISTIL_SKIN = Material(roughness=0.40, sheen=0.10, specular=0.15, gloss=30.0, grain=0.03)
STIGMA_SKIN = Material(roughness=0.22, sheen=0.20, specular=0.55, gloss=45.0, grain=0.0)
BUD_SKIN = Material(roughness=0.50, sheen=0.25, specular=0.10, gloss=20.0, grain=0.03)
STEM_SKIN = Material(roughness=0.45, sheen=0.10, specular=0.16, gloss=26.0)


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


def _near(x, y, sx, sy, reach):
    """Indices of the points within `reach` of (sx, sy): keeps the loops over spots cheap."""
    return np.flatnonzero((np.abs(x - sx) < reach) & (np.abs(y - sy) < reach))


def tepal(inner: bool, index: int, azimuth: float, rng) -> Sheet:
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
    cast = 1.0 + rng.normal(0.0, 0.035, 3)  # each tepal has its own slight colour cast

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

    def across(x, y):
        """t along the tepal, v across it (-1..1 between the margins), and the local half-width."""
        w = np.maximum(blade.width(x), 1e-3)
        return np.clip(x / length, 0.0, 1.0), np.clip(y / w, -1.2, 1.2), w

    def vein_wave(x, y, v):
        """+1 on a vein, -1 between two: parallel lines that wander a little."""
        return np.cos(TAU * n_veins * v + 2.0 * fbm2(x / 8.0, y / 8.0, 3, seed + 2))

    def relief(x, y):
        """The large forms: ruffled margins and the midrib furrow."""
        t, v, w = across(x, y)
        a = np.abs(v)
        side = np.where(y > 0, 0, 1)
        body = smoothstep(0.5, 5.0, w)  # relief fades out where the outline closes to a point
        amp = ruffle_amp * smoothstep(0.10, 0.45, t) * (1.0 - 0.4 * smoothstep(0.8, 1.0, t)) * body
        wave = np.sin(TAU * ruffle_freq * t + ruffle_phase[side] + 1.3 * noise2(4.0 * t, 3.7 * side, seed))
        z = amp * a**2.4 * wave + 0.35 * amp * a**2 * noise2(9.0 * t, 2.0 * v, seed + 1)
        depth = 1.3 * (1.0 - 0.55 * t)
        half = 1.4 + 1.3 * (1.0 - t)
        return z - depth * np.exp(-((y / half) ** 2)) + 0.45 * depth * np.exp(-(((np.abs(y) - 2.3 * half) / (1.3 * half)) ** 2))

    def detail(x, y):
        """The fine relief: corrugation along the veins and the raised papillae."""
        t, v, w = across(x, y)
        z = 0.03 * vein_wave(x, y, v) * smoothstep(0.05, 0.2, t) * np.clip(1.0 - v**4, 0.0, 1.0) * smoothstep(0.5, 5.0, w)
        for sx, sy, sr, sh in spots:
            near = _near(x, y, sx, sy, 2.5 * sr)
            z[near] += sh * np.exp(-((x[near] - sx) ** 2 + (y[near] - sy) ** 2) / (0.55 * sr) ** 2)
        return z

    def colors(x, y):
        t, v, _ = across(x, y)
        a = np.abs(y / np.maximum(blade.width(x), 1e-3))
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
        on_spot = np.zeros_like(x)
        for sx, sy, sr, _ in spots:
            near = _near(x, y, sx, sy, sr)
            d = np.hypot(x[near] - sx, y[near] - sy)
            on_spot[near] = np.maximum(on_spot[near], 1.0 - smoothstep(0.55 * sr, sr, d))
        back = mix(col, WHITE, 0.50 if inner else 0.40)
        back = mix(back, KEEL, (0.55 if inner else 0.75) * np.exp(-((y / 2.4) ** 2)) * (1.0 - 0.6 * t))
        return mix(col, SPOT, on_spot) * cast, back * cast

    blade.relief, blade.detail = relief, detail
    return Sheet(
        name=f"tepal_{'inner' if inner else 'outer'}_{index}", group="flower", material=PETAL_SKIN,
        spacing=0.20, cell=0.6, blade=blade, colors=colors, thickness=0.55, texels=(1024, 2048), R=rot_z(azimuth),
    )


# ------------------------------------------------------------------ stamens and pistil


def stamen(index: int, azimuth: float, rng) -> list[Part]:
    """A long arching filament carrying a pollen-covered anther, hinged at its middle."""
    reach, height, side = rng.uniform(25.0, 34.0), rng.uniform(66.0, 76.0), rng.normal(0.0, 3.0)
    tilt, lean = rng.uniform(-0.5, 0.5), 0.25 * rng.normal()
    half_len, rad, bend = rng.uniform(8.0, 9.5), rng.uniform(2.1, 2.5), rng.uniform(0.7, 1.5)
    seed = int(rng.integers(1, 2**30))
    curve = Curve.bezier(
        (3.4, 0.0, 3.0), (4.2, 0.3 * side, 34.0), (0.42 * reach, 0.8 * side, height - 20.0), (reach, side, height),
        up_hint=(1.0, 0.0, 0.0),
    )
    full = curve.length

    def filament_color(s, theta):
        t = s / full
        col = mix(FILAMENT_BASE, FILAMENT_PALE, smoothstep(0.0, 0.5, t))
        return mix(col, FILAMENT_TIP, 0.5 * smoothstep(0.8, 1.0, t))

    filament = Tube(
        name=f"filament_{index}", group="flower", material=FILAMENT_SKIN, spacing=0.15, cell=0.35, curve=curve,
        radius=lambda s, th: 1.05 - 0.55 * np.clip(s / full, 0, 1) ** 1.4 + 0 * th, color=filament_color, texels=(32, 256),
    )

    tip, T, N, B = (a[0] for a in curve.at(np.array([full])))
    R = frame(unit(B * np.cos(tilt) + N * np.sin(tilt) + lean * T), hint=T)
    centre = tip + T * 0.9 * rad

    def lobes(q):
        return 1.0 + 0.22 * np.cos(2.0 * np.arctan2(q[:, 1], q[:, 0]))  # two pollen sacs side by side

    def local(q):
        r = rad * lobes(q)
        return np.stack([r * q[:, 0] + bend * (1.0 - q[:, 2] ** 2), 0.85 * r * q[:, 1], half_len * q[:, 2]], axis=1)

    def anther_color(q):
        mottle = 0.5 + 0.5 * ring(lambda a: fbm2(a * 2.5, q[:, 2] * 6.0, 3, seed), np.arctan2(q[:, 1], q[:, 0]))
        return mix(ANTHER, ANTHER_DARK, np.clip(0.55 * mottle + 0.25 * (1.0 - lobes(q)) / 0.22, 0.0, 1.0))

    def pollen_grain(q):
        p = local(q) / 0.35  # grains about a third of a millimetre across
        return 0.09 * (fbm2(p[:, 0], p[:, 2], 2, seed + 3) + fbm2(p[:, 1], p[:, 2] + 9.1, 2, seed + 4))

    anther = Blob(
        name=f"anther_{index}", group="flower", material=ANTHER_SKIN, spacing=0.15, cell=0.3,
        shape=lambda q: centre + local(q) @ R.T, color=anther_color, area=TAU * rad * 2.0 * half_len * 0.8,
        fuzz=(POLLEN, ANTHER), bumps=pollen_grain, texels=(256, 256),
    )
    return [p.moved(rot_z(azimuth)) for p in (filament, anther)]


def pistil(rng) -> list[Part]:
    """Ribbed ovary, long style and a glossy three-lobed stigma."""
    seed = int(rng.integers(1, 2**30))
    lean = rng.uniform(0.0, TAU)

    def ovary_shape(q):
        rib = 1.0 + 0.07 * np.cos(6.0 * np.arctan2(q[:, 1], q[:, 0]))
        return np.stack([2.7 * rib * q[:, 0], 2.7 * rib * q[:, 1], 8.5 + 9.5 * q[:, 2]], axis=1)

    def ovary_color(q):
        return mix(OVARY * 0.8, OVARY * 1.15, 0.5 + 0.5 * np.cos(6.0 * np.arctan2(q[:, 1], q[:, 0])))

    ovary = Blob(name="ovary", group="flower", material=PISTIL_SKIN, spacing=0.15, cell=0.5, shape=ovary_shape,
                 color=ovary_color, area=TAU * 2.7 * 19.0 * 0.8)

    end = np.array([9.0 * np.cos(lean), 9.0 * np.sin(lean), 92.0])
    curve = Curve.bezier((0.0, 0.0, 15.0), (0.0, 0.0, 45.0), (0.3 * end[0], 0.3 * end[1], 70.0), end, up_hint=(1.0, 0.0, 0.0))
    full = curve.length

    def style_radius(s, th):
        t = np.clip(s / full, 0.0, 1.0)
        return 1.35 - 0.30 * smoothstep(0.0, 0.5, t) + 0.9 * smoothstep(0.88, 1.0, t) + 0.0 * th

    def style_color(s, theta):
        t = s / full
        return mix(mix(OVARY, STYLE_PALE, smoothstep(0.0, 0.35, t)), STYLE_TOP, 0.7 * smoothstep(0.75, 1.0, t))

    style = Tube(name="style", group="flower", material=PISTIL_SKIN, spacing=0.15, cell=0.35, curve=curve,
                 radius=style_radius, color=style_color, texels=(32, 256))

    tip, T, N, B = (a[0] for a in curve.at(np.array([full])))
    R = np.stack([N, B, T], axis=1)
    centre = tip + 1.8 * T

    def stigma_shape(q):
        theta = np.arctan2(q[:, 1], q[:, 0])
        rough = ring(lambda a: noise2(a * 5.0, q[:, 2] * 5.0, seed), theta)
        r = 3.1 * (1.0 + 0.30 * np.cos(3.0 * theta) * (1.0 - q[:, 2] ** 2)) * (1.0 + 0.035 * rough)
        return centre + np.stack([r * q[:, 0], r * q[:, 1], 2.3 * q[:, 2]], axis=1) @ R.T

    def stigma_color(q):
        shade = 0.5 + 0.5 * fbm2(q[:, 0] * 4.0, q[:, 1] * 4.0 + q[:, 2] * 3.0, 3, seed + 1)
        return mix(STIGMA * 0.75, STIGMA * 1.3, shade)

    stigma = Blob(name="stigma", group="flower", material=STIGMA_SKIN, spacing=0.12, cell=0.25, shape=stigma_shape,
                  color=stigma_color, area=4.0 * np.pi * 3.0**2)
    return [ovary, style, stigma]


def flower_head(rng) -> list[Part]:
    """The open flower in its own frame: base at the origin, facing +z."""
    parts: list[Part] = [tepal(False, k + 1, k * TAU / 3 + rng.normal(0.0, 0.04), rng) for k in range(3)]
    parts += [tepal(True, k + 1, (k + 0.5) * TAU / 3 + rng.normal(0.0, 0.04), rng) for k in range(3)]
    for k in range(6):
        parts += stamen(k + 1, k * TAU / 6 + rng.normal(0.0, 0.07), rng)
    return parts + pistil(rng)


# ------------------------------------------------------------------ buds, leaves, stem


def bud(index: int, length: float, radius: float, maturity: float, rng) -> Blob:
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

    def color(q):
        u, theta, seam = pattern(q)
        streak = ring(lambda a: fbm2(a * 6.0, u * 2.5, 4, seed), theta)
        col = mix(BUD_BASE, BUD_MID, smoothstep(0.0, 0.38, u))
        flush = maturity * smoothstep(0.22, 0.6, u) * (1.0 - 0.5 * smoothstep(0.85, 1.0, u)) * (0.75 + 0.25 * streak)
        col = mix(col, BUD_PINK, flush)
        col = mix(col, BUD_TIP, 0.7 * smoothstep(0.90, 1.0, u))
        col = mix(col, BUD_BASE * 0.9, 0.6 * seam)
        return col * (1.0 + 0.07 * streak)[:, None]

    return Blob(name=f"bud_{index}", group="buds", material=BUD_SKIN, spacing=0.24, cell=0.7, shape=shape, color=color,
                area=TAU * radius * length * 0.66, texels=(512, 512))


def leaf(index: int, length: float, half_width: float, rng, *, elevation: float, droop: float, rho0: float) -> Sheet:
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
        """The large forms: the V-shaped fold along the midrib and a wavy margin."""
        t = np.clip(x / length, 0.0, 1.0)
        w = blade.width(x)
        a = np.abs(np.clip(y / np.maximum(w, 1e-3), -1.3, 1.3))
        wave = np.sin(TAU * wave_freq * t + wave_phase[np.where(y > 0, 0, 1)])
        return (fold * (1.0 - 0.45 * t) * (np.sqrt(y * y + 0.25) - 0.5)
                + wave_amp * a**2 * wave * smoothstep(0.1, 0.4, t) * smoothstep(0.5, 4.0, w))

    def detail(x, y):
        """The fine relief: the midrib and the parallel veins are sunk into the upper face."""
        return -0.30 * np.exp(-((y / 0.8) ** 2)) - 0.07 * vein_lines(x, y, 0.45)

    def colors(x, y):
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
        return top, mix(back, LEAF_VEIN * 1.1, np.clip(0.35 * lines + 0.8 * midrib, 0.0, 1.0))

    blade.relief, blade.detail = relief, detail
    return Sheet(name=f"leaf_{index}", group="leaves", material=LEAF_SKIN, spacing=0.30, cell=0.8, blade=blade,
                 colors=colors, thickness=0.4, texels=(256, 1024))


def stalk(name: str, curve: Curve, radius, rng, *, flecks: float, spacing: float, cell: float, texels,
          base=STEM, light=STEM_LIGHT) -> Tube:
    """A green stem swept along a curve, striped lengthwise and flecked with dark purple."""
    seed = int(rng.integers(1, 2**30))

    def color(s, theta):
        col = mix(base, light, 0.5 + 0.5 * ring(lambda a: fbm2(s / 40.0, a * 1.5, 4, seed), theta))
        fleck = smoothstep(0.42, 0.6, ring(lambda a: noise2(s / 1.4, a * 2.6, seed + 1), theta)) * flecks
        return mix(col, STEM_FLECK, fleck * (1.0 - 0.7 * np.clip(s / curve.length, 0.0, 1.0)))

    return Tube(name=name, group="stem", material=STEM_SKIN, spacing=spacing, cell=cell, curve=curve, radius=radius,
                color=color, texels=texels)


# ------------------------------------------------------------------ the whole plant


def design(seed: int = 7):
    """Describe one lily.  Returns its parts and named places worth looking at (mm).

    The seed decides everything about the individual: how each tepal bends, where the spots
    sit, how the leaves hang.  It does not depend on how densely the parts are later sampled.
    """
    rng = np.random.default_rng(seed)
    parts: list[Part] = []

    stem_curve = Curve.spline([(0, 0, 0), (-6, 3, 95), (5, -2, 200), (2, -6, 292)], up_hint=(1, 0, 0))
    node, stem_dir = stem_curve.points[-1], stem_curve.T[-1]
    stem_radius = lambda s, th: 3.9 - 0.9 * np.clip(s / stem_curve.length, 0, 1) + 0 * th  # noqa: E731
    parts.append(stalk("stem", stem_curve, stem_radius, rng, flecks=0.75, spacing=0.30, cell=0.9, texels=(256, 2048)))
    parts.append(Blob(name="node", group="stem", material=STEM_SKIN, spacing=0.30, cell=0.9,
                      shape=lambda q: node + q * np.array([3.6, 3.6, 6.5]),
                      color=lambda q: np.broadcast_to(STEM, (len(q), 3)).copy(), area=4 * np.pi * 3.6 * 5.0, texels=(32, 32)))

    def pedicel(name: str, base, axis, r0: float, r1: float, reach: float) -> Tube:
        """Stalk from the top of the stem to a flower or bud, flaring into its receptacle."""
        curve = Curve.bezier(node - 4.0 * stem_dir, node + reach * stem_dir, base - 1.1 * reach * axis, base, up_hint=(1, 0, 0))
        full = curve.length
        radius = lambda s, th: r0 + (r1 - r0) * smoothstep(full - 14.0, full - 1.5, s) + 0 * th  # noqa: E731
        return stalk(name, curve, radius, rng, flecks=0.25, spacing=0.24, cell=0.7, texels=(128, 512),
                     base=STEM * 1.15, light=STEM_LIGHT * 1.1)

    flower_axis = unit((0.28, -0.70, 0.66))
    flower_base = node + np.array([26.0, -46.0, 64.0])
    parts.append(pedicel("pedicel_flower", flower_base, flower_axis, 2.5, 5.7, 30.0))
    placement = frame(flower_axis, hint=(1.0, 0.0, 0.3))
    parts += [p.moved(placement, flower_base) for p in flower_head(rng)]

    for i, (offset, axis, length, radius, maturity) in enumerate([
        ((-40.0, 12.0, 70.0), (-0.42, 0.15, 0.89), 84.0, 11.5, 0.85),
        ((8.0, 32.0, 60.0), (0.10, 0.36, 0.93), 52.0, 7.6, 0.15),
    ]):
        base, axis = node + np.array(offset), unit(axis)
        parts.append(pedicel(f"pedicel_bud_{i + 1}", base - 2.0 * axis, axis, 2.2, 3.6, 26.0))
        parts.append(bud(i + 1, length, radius, maturity, rng).moved(frame(axis, hint=(1.0, 0.0, 0.0)), base - 3.0 * axis))

    n_leaves = 14
    for i in range(n_leaves):
        f = i / (n_leaves - 1)
        s_at = stem_curve.length * (0.12 + 0.82 * f)
        origin = stem_curve.at(np.array([s_at]))[0][0]
        one = leaf(
            i + 1, (150.0 - 60.0 * f) * rng.uniform(0.9, 1.1), (13.5 - 4.5 * f) * rng.uniform(0.9, 1.1), rng,
            elevation=rng.uniform(38.0, 58.0), droop=rng.uniform(55.0, 95.0), rho0=float(stem_radius(s_at, 0.0)) - 1.0,
        )
        parts.append(one.moved(rot_z(i * sp.GOLDEN_ANGLE + 0.6 + rng.normal(0.0, 0.15)), origin))

    anchors = {
        "flower": {"center": (flower_base + 34.0 * flower_axis).tolist(), "radius": 112.0},
        "heart": {"center": (flower_base + 60.0 * flower_axis).tolist(), "radius": 46.0},
        "bloom": {"center": (node + np.array([-2.0, -14.0, 78.0])).tolist(), "radius": 150.0},
    }
    return parts, anchors


def whole(lo, hi) -> dict:
    """The view that frames everything between two corners."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    return {"center": (0.5 * (lo + hi)).tolist(), "radius": float(0.5 * np.linalg.norm(hi - lo))}


def build(quality: float = 1.0, seed: int = 7, log=None):
    """The lily as Gaussians.  `quality` scales their density (their number grows with its
    square) and nothing else.  Returns the Gaussians, the named views and counts per organ."""
    parts, anchors = design(seed)
    pieces, counts = [], {}
    for i, part in enumerate(parts):
        piece = part.splats(quality, np.random.default_rng([seed, i]))  # sampling noise has its own stream
        pieces.append(piece)
        counts[part.group] = counts.get(part.group, 0) + len(piece)
    if log:
        log(f"  {len(parts)} parts: " + ", ".join(f"{name} {count:,}" for name, count in counts.items()))
    model = Splats.concat(pieces)
    return model, {"plant": whole(model.xyz.min(axis=0), model.xyz.max(axis=0)), **anchors}, counts
