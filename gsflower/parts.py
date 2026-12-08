"""A part of an object, described once and usable twice.

Every part is a surface given as a function plus a colour given as a function.  From that one
description `splats()` scatters surface-aligned Gaussians and `patches()` hands out the
parameter rectangles from which `mesh.py` builds polygons, UVs and textures.  Three kinds
cover a plant: `Sheet` (petals, leaves), `Tube` (stems, filaments) and `Blob` (closed bodies).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import sampling as sp
from .splats import Splats

TAU = 2.0 * np.pi


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def grain(n: int, rng, amount: float) -> np.ndarray:
    """Per-Gaussian brightness jitter: the fine sparkle of living tissue."""
    return np.clip(1.0 + amount * rng.normal(size=(n, 1)), 0.6, 1.4)


def count_for(area: float, spacing: float) -> int:
    """How many samples a hexagonal lattice of this spacing puts on an area."""
    return max(64, int(area / (0.866 * spacing * spacing)))


@dataclass(frozen=True)
class Material:
    """How a surface answers light.  `roughness` goes to the mesh's PBR material; the rest
    feeds the light bake of the Gaussians (see `shading.bake`)."""

    roughness: float = 0.5
    two_sided: bool = False
    translucency: float = 0.0
    specular: float = 0.03
    gloss: float = 24.0
    sheen: float = 0.0
    opacity: float = 0.97
    grain: float = 0.04

    def for_splats(self) -> dict:
        return {k: getattr(self, k) for k in ("two_sided", "translucency", "specular", "gloss", "sheen", "opacity")}


@dataclass
class Patch:
    """A rectangle of parameters (u, v) in [0, 1]^2 mapped into space, ready to be meshed.

    The surface faces `dP/du x dP/dv`.  `height` is fine relief along that normal, too small
    for the polygons, which becomes the normal map.
    """

    position: Callable  # (u, v) -> (N, 3) in mm
    color: Callable  # (u, v) -> (N, 3) linear RGB
    nu: int  # quads along u
    nv: int  # quads along v
    height: Callable | None = None  # (u, v) -> (N,) in mm
    wrap_u: bool = False  # u = 0 and u = 1 are the same line (tubes, closed bodies)
    pole_v0: bool = False  # the row v = 0 shrinks to a single point
    pole_v1: bool = False
    cap_v0: bool = False  # close the open ring at v = 0 with a flat cap
    cap_v1: bool = False
    texels: tuple[int, int] = (128, 128)  # texture width (u) and height (v) at texture size 2048


class Blade:
    """A flat outline bent into space: the shared geometry of tepals and leaves.

    Parameters are x, arc length along the midrib, and y, distance across, both in mm, so
    the map is nearly isometric and an even lattice in (x, y) is even on the surface.  The
    midrib follows a curve in the (radial, up) plane whose slope angle is `psi(t)`,
    t = x / length; the cross-section is rolled with curvature `curl(t)`, pushed along the
    normal by `relief(x, y)` (large forms) and `detail(x, y)` (veins, bumps), then twisted and
    swayed sideways.  The front (+normal) is the upper, inner face.
    """

    def __init__(self, length, half_width, outline, psi, *, curl=None, relief=None, detail=None, twist=None,
                 sway=None, rho0=0.0, z0=0.0):
        self.length, self.half_width = float(length), float(half_width)
        self.curl, self.relief, self.detail, self.twist, self.sway = curl, relief, detail, twist, sway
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

    def _surface(self, x, y, with_detail: bool):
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
        if with_detail and self.detail is not None:
            lift = lift + self.detail(x, y)
        if self.twist is not None:
            a = self.twist(t)
            across, lift = across * np.cos(a) - lift * np.sin(a), across * np.sin(a) + lift * np.cos(a)
        if self.sway is not None:
            across = across + self.sway(t)
        return np.stack([self.rho0 + rho - lift * np.sin(angle), across, self.z0 + z + lift * np.cos(angle)], axis=1)

    def __call__(self, x, y):
        """The surface with all its relief: what the Gaussians sit on."""
        return self._surface(x, y, True)

    def base(self, x, y):
        """The surface without the fine detail: what the polygons follow."""
        return self._surface(x, y, False)

    def normal(self, x, y, h: float = 0.05):
        """Unit normal of the base surface (its front)."""
        n = np.cross(self.base(x + h, y) - self.base(x - h, y), self.base(x, y + h) - self.base(x, y - h))
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def sample(self, spacing: float, rng) -> np.ndarray:
        """Lattice points inside the outline plus a row along each edge for a clean rim."""
        uv = sp.hex_grid(0.0, self.length, -self.half_width, self.half_width, spacing, rng)
        inside = (uv[:, 0] > 0.0) & (uv[:, 0] < self.length) & (np.abs(uv[:, 1]) < self.width(uv[:, 0]) - 0.4 * spacing)
        n = int(self.length / (0.8 * spacing))
        x = (np.arange(n) + 0.5) / n * self.length
        w = self.width(x) - 0.3 * spacing
        x, w = x[w > 0.3 * spacing], w[w > 0.3 * spacing]
        return np.concatenate([uv[inside], np.stack([x, w], 1), np.stack([x, -w], 1)])


@dataclass(kw_only=True)
class Part:
    name: str
    group: str  # which organ it belongs to: parts of a group share a parent in the mesh file
    material: Material
    spacing: float  # distance between Gaussians in mm at quality 1
    cell: float  # size of a mesh quad in mm at detail 1
    R: np.ndarray = field(default_factory=lambda: np.eye(3))  # placement: x -> R x + t
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def moved(self, R=None, t=None) -> "Part":
        """The same part, rigidly moved once more."""
        R = np.eye(3) if R is None else np.asarray(R, np.float64)
        t = np.zeros(3) if t is None else np.asarray(t, np.float64)
        return replace(self, R=R @ self.R, t=R @ self.t + t)

    def _place(self, p: np.ndarray) -> np.ndarray:
        return p @ self.R.T + self.t

    def splats(self, quality: float, rng) -> Splats:
        raise NotImplementedError

    def patches(self, detail: float) -> list[Patch]:
        raise NotImplementedError


@dataclass(kw_only=True)
class Sheet(Part):
    """A thin two-faced sheet over a `Blade`.  `colors(x, y)` returns (front, back)."""

    blade: Blade
    colors: Callable
    thickness: float = 0.5  # mm at the middle; the mesh closes to nothing at the rim
    texels: tuple[int, int] = (512, 1024)

    def splats(self, quality: float, rng) -> Splats:
        spacing = self.spacing / quality
        uv = self.blade.sample(spacing, rng)
        xyz, axes, scale = sp.surface(self.blade, uv, spacing)
        front, back = self.colors(uv[:, 0], uv[:, 1])
        sparkle = grain(len(uv), rng, self.material.grain)
        made = Splats.make(xyz, axes, scale, front * sparkle, albedo_back=back * sparkle, **self.material.for_splats())
        return made.transformed(self.R, self.t)

    def patches(self, detail: float) -> list[Patch]:
        b = self.blade
        nv = max(8, int(round(b.length * detail / self.cell)))
        nu = max(4, 2 * int(round(b.half_width * detail / self.cell)))  # even: an edge loop runs down the midrib

        def xy(u, v, side: int):
            """Patch parameters -> blade parameters.  Seen from its own side each face has
            u running the same way round, which is what makes both face outwards."""
            x = np.clip(v, 0.0, 1.0) * b.length
            return x, side * (1.0 - 2.0 * np.clip(u, 0.0, 1.0)) * b.width(x)

        def body(x, y):
            """Thickness: full along the middle, closing at the rim, the base and the tip."""
            t = x / b.length
            v = np.clip(np.abs(y) / np.maximum(b.width(x), 1e-9), 0.0, 1.0)
            return self.thickness * np.sqrt(1.0 - v**4) * smoothstep(0.0, 0.04, t) * (1.0 - smoothstep(0.96, 1.0, t))

        def front(u, v):
            return self._place(b.base(*xy(u, v, +1)))

        def back(u, v):
            x, y = xy(u, v, -1)
            return self._place(b.base(x, y) - body(x, y)[:, None] * b.normal(x, y))

        relief = (lambda u, v: b.detail(*xy(u, v, +1))) if b.detail is not None else None
        return [
            Patch(front, lambda u, v: self.colors(*xy(u, v, +1))[0], nu, nv, height=relief, pole_v1=True, texels=self.texels),
            Patch(back, lambda u, v: self.colors(*xy(u, v, -1))[1], nu, nv, pole_v1=True, texels=self.texels),
        ]


@dataclass(kw_only=True)
class Tube(Part):
    """A tube swept along a curve.  `radius(s, theta)` and `color(s, theta)` take the arc
    length and the angle around."""

    curve: sp.Curve
    radius: Callable
    color: Callable
    texels: tuple[int, int] = (64, 512)

    def splats(self, quality: float, rng) -> Splats:
        xyz, axes, scale, s, theta = sp.tube(self.curve, self.radius, self.spacing / quality, rng)
        col = self.color(s, theta) * grain(len(s), rng, self.material.grain)
        return Splats.make(xyz, axes, scale, col, **self.material.for_splats()).transformed(self.R, self.t)

    def patches(self, detail: float) -> list[Patch]:
        full = self.curve.length
        probe = np.linspace(0.0, full, 96)
        r_ref = float(np.max(self.radius(probe, np.zeros_like(probe))))
        nu = max(8, int(round(TAU * r_ref * detail / self.cell)))
        nv = max(2, int(round(full * detail / (1.5 * self.cell))))

        def position(u, v):
            s, theta = v * full, TAU * u
            P, _, N, B = self.curve.at(s)
            r = self.radius(s, theta)
            return self._place(P + r[:, None] * (np.cos(theta)[:, None] * N + np.sin(theta)[:, None] * B))

        return [Patch(position, lambda u, v: self.color(v * full, TAU * u), nu, nv, wrap_u=True, cap_v0=True,
                      cap_v1=True, texels=self.texels)]


@dataclass(kw_only=True)
class Blob(Part):
    """A closed body: `shape(q)` maps the unit sphere into space, `color(q)` paints it.

    `fuzz` (two colours) adds loose round Gaussians standing off the surface, such as pollen;
    a mesh cannot carry those, so `bumps(q)` gives it the same grain as a normal map instead.
    """

    shape: Callable
    color: Callable
    area: float  # rough surface area in mm^2: sets the number of Gaussians
    fuzz: tuple | None = None
    bumps: Callable | None = None
    texels: tuple[int, int] = (128, 128)

    def splats(self, quality: float, rng) -> Splats:
        n = count_for(self.area, self.spacing / quality)
        xyz, axes, scale, q = sp.blob(self.shape, n)
        kwargs = self.material.for_splats()
        out = [Splats.make(xyz, axes, scale, self.color(q) * grain(n, rng, self.material.grain), **kwargs)]
        if self.fuzz is not None:
            a, b = self.fuzz
            m = n // 2
            pick = rng.integers(0, n, m)
            normal = axes[pick][:, :, 2]
            where = xyz[pick] + normal * rng.uniform(0.02, 0.32, (m, 1)) + rng.normal(0.0, 0.10, (m, 3))
            f_axes, f_scale = sp.dots(m, rng.uniform(0.07, 0.13, m))
            col = (a + (b - a) * (rng.uniform(0.0, 1.0, m) ** 1.5)[:, None]) * grain(m, rng, 0.12)
            out.append(Splats.make(where, f_axes, f_scale, col, normal=normal, **{**kwargs, "opacity": 0.85}))
        return Splats.concat(out).transformed(self.R, self.t)

    def patches(self, detail: float) -> list[Patch]:
        def sphere(u, v):  # longitude u, latitude v from the south pole to the north
            ring = np.where((v <= 0.0) | (v >= 1.0), 0.0, np.sin(np.pi * v))
            return np.stack([ring * np.cos(TAU * u), ring * np.sin(TAU * u), -np.cos(np.pi * v)], axis=1)

        def position(u, v):
            return self._place(self.shape(sphere(u, v)))

        a = np.linspace(0.0, 1.0, 65)
        girth = np.linalg.norm(np.diff(position(a, np.full_like(a, 0.5)), axis=0), axis=1).sum()
        span = np.linalg.norm(np.diff(position(np.zeros_like(a), a), axis=0), axis=1).sum()
        relief = (lambda u, v: self.bumps(sphere(u, v))) if self.bumps is not None else None
        return [Patch(position, lambda u, v: self.color(sphere(u, v)), max(12, int(round(girth * detail / self.cell))),
                      max(8, int(round(span * detail / self.cell))), height=relief, wrap_u=True, pole_v0=True,
                      pole_v1=True, texels=self.texels)]
