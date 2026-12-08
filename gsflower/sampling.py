"""Turning surfaces written as functions into surface-aligned Gaussians.

The one idea: sample a parametric surface `f(u, v)` on an even grid of spacing `h` and give
each sample the image, under `f`, of a small round Gaussian in the parameter plane.  The
Jacobian of `f` says exactly how that disc is stretched and where it faces, so the flat
Gaussians tile the surface without gaps however it is bent.
"""

from __future__ import annotations

import numpy as np

GOLDEN_ANGLE = np.pi * (3.0 - np.sqrt(5.0))
SIGMA = 0.72  # Gaussian std as a share of the sample spacing: closes the surface (>98 % opaque)
FLAT = 0.12  # thickness of a surface Gaussian as a share of its width


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def hex_grid(x0: float, x1: float, y0: float, y1: float, spacing: float, rng, jitter: float = 0.22) -> np.ndarray:
    """Jittered hexagonal lattice covering a rectangle, as (M, 2)."""
    dy = spacing * np.sqrt(3.0) / 2.0
    nx = int(np.ceil((x1 - x0) / spacing)) + 2
    ny = int(np.ceil((y1 - y0) / dy)) + 2
    j, i = np.mgrid[0:ny, 0:nx]
    pts = np.stack([x0 + (i + 0.5 * (j & 1) - 0.5) * spacing, y0 + (j - 0.5) * dy], axis=-1).reshape(-1, 2)
    return pts + rng.uniform(-jitter, jitter, pts.shape) * spacing


def fibonacci_sphere(n: int) -> np.ndarray:
    """n nearly evenly spread unit vectors."""
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(i * GOLDEN_ANGLE), r * np.sin(i * GOLDEN_ANGLE), z], axis=1)


def frames_from_jacobian(pu: np.ndarray, pv: np.ndarray):
    """Principal directions and stretches of the linear map with columns (pu, pv).

    Returns rotation matrices (N, 3, 3) whose columns are the two principal tangent
    directions and the normal `pu x pv`, plus the two singular values.
    """
    a = np.einsum("ij,ij->i", pu, pu)
    b = np.einsum("ij,ij->i", pu, pv)
    c = np.einsum("ij,ij->i", pv, pv)
    phi = 0.5 * np.arctan2(2.0 * b, a - c)
    cs, sn = np.cos(phi)[:, None], np.sin(phi)[:, None]
    d1 = pu * cs + pv * sn
    d2 = -pu * sn + pv * cs
    s1 = np.linalg.norm(d1, axis=1)
    s2 = np.linalg.norm(d2, axis=1)
    d1 = d1 / np.maximum(s1, 1e-12)[:, None]
    n = _unit(np.cross(pu, pv))
    d2 = np.cross(n, d1)
    return np.stack([d1, d2, n], axis=2), s1, s2


def _splat_geometry(p, pu, pv, spacing, sigma, flat, max_stretch):
    axes, s1, s2 = frames_from_jacobian(pu, pv)
    # Guard against the odd sample at a singular point (a tip, a pole): no Gaussian may be
    # stretched far beyond what is typical for this surface.
    typical = float(np.median(np.sqrt(s1 * s2)))
    s1 = np.clip(s1, typical / max_stretch, typical * max_stretch)
    s2 = np.clip(s2, typical / max_stretch, typical * max_stretch)
    base = sigma * spacing
    scale = np.stack([base * s1, base * s2, flat * base * np.sqrt(s1 * s2)], axis=1)
    return p, axes, scale


def surface(f, uv: np.ndarray, spacing: float, *, sigma: float = SIGMA, flat: float = FLAT):
    """Gaussians for `f` at parameter points `uv` (M, 2) that lie `spacing` apart.

    `f(u, v) -> (M, 3)` must be vectorised.  The front of the sheet is `df/du x df/dv`.
    Returns centres (M, 3), axes (M, 3, 3) and scales (M, 3).
    """
    u, v = uv[:, 0], uv[:, 1]
    h = 0.3 * spacing
    p = f(u, v)
    pu = (f(u + h, v) - f(u - h, v)) / (2.0 * h)
    pv = (f(u, v + h) - f(u, v - h)) / (2.0 * h)
    return _splat_geometry(p, pu, pv, spacing, sigma, flat, max_stretch=3.0)


def blob(g, n: int, *, sigma: float = 0.78, flat: float = 0.15):
    """Gaussians on a closed surface given as a map `g(q) -> (M, 3)` of the unit sphere.

    Returns centres, axes, scales and the sphere points `q` (for colouring).  The normal
    points outwards as long as `g` keeps the sphere's orientation.
    """
    q = fibonacci_sphere(n)
    spacing = np.sqrt(4.0 * np.pi / n)
    ref = np.where(np.abs(q[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t1 = _unit(np.cross(ref, q))
    t2 = np.cross(q, t1)
    h = 0.3 * spacing
    pu = (g(_unit(q + h * t1)) - g(_unit(q - h * t1))) / (2.0 * h)
    pv = (g(_unit(q + h * t2)) - g(_unit(q - h * t2))) / (2.0 * h)
    return (*_splat_geometry(g(q), pu, pv, spacing, sigma, flat, max_stretch=6.0), q)


def dots(n: int, radius) -> tuple[np.ndarray, np.ndarray]:
    """Axes and scales of n round Gaussians of the given radius (std)."""
    axes = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    scale = np.broadcast_to(np.asarray(radius, float).reshape(-1, 1), (n, 3)).copy()
    return axes, scale


class Curve:
    """A smooth space curve by arc length, with a twist-free frame for sweeping tubes."""

    def __init__(self, points, up_hint=(0.0, 0.0, 1.0)):
        self.points = np.asarray(points, np.float64)
        seg = np.linalg.norm(np.diff(self.points, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = float(self.s[-1])
        self.T = _unit(np.gradient(self.points, self.s, axis=0))
        hint = np.asarray(up_hint, np.float64)
        n = hint - (hint @ self.T[0]) * self.T[0]
        if np.linalg.norm(n) < 1e-6:
            n = np.array([1.0, 0.0, 0.0]) - self.T[0, 0] * self.T[0]
        N = np.empty_like(self.T)
        N[0] = n / np.linalg.norm(n)
        for i in range(1, len(N)):  # parallel transport: carry the normal along without twist
            n = N[i - 1] - (N[i - 1] @ self.T[i]) * self.T[i]
            N[i] = n / np.linalg.norm(n)
        self.N = N

    @classmethod
    def bezier(cls, p0, p1, p2, p3, n: int = 400, **kw) -> "Curve":
        t = np.linspace(0.0, 1.0, n)[:, None]
        p0, p1, p2, p3 = (np.asarray(p, np.float64) for p in (p0, p1, p2, p3))
        pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3
        return cls(pts, **kw)

    @classmethod
    def spline(cls, points, n_per_segment: int = 120, **kw) -> "Curve":
        """Catmull-Rom curve through the given points."""
        P = np.asarray(points, np.float64)
        P = np.concatenate([[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]])
        t = np.linspace(0.0, 1.0, n_per_segment, endpoint=False)[:, None]
        out = []
        for i in range(1, len(P) - 2):
            a, b, c, d = P[i - 1], P[i], P[i + 1], P[i + 2]
            out.append(
                0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
            )
        out.append(P[-2][None])
        return cls(np.concatenate(out), **kw)

    def at(self, s):
        """Point, tangent, normal and binormal at arc length s (straight beyond the ends)."""
        s = np.asarray(s, np.float64)
        sc = np.clip(s, 0.0, self.length)

        def lerp(table):
            return np.stack([np.interp(sc, self.s, table[:, k]) for k in range(3)], axis=-1)

        T = _unit(lerp(self.T))
        N = _unit(lerp(self.N) - np.einsum("...j,...j->...", lerp(self.N), T)[..., None] * T)
        P = lerp(self.points) + (s - sc)[..., None] * T
        return P, T, N, np.cross(T, N)


def tube(curve: Curve, radius, spacing: float, rng, *, s0: float = 0.0, s1: float | None = None,
         sigma: float = SIGMA, flat: float = 0.14, jitter: float = 0.2):
    """Gaussians on a tube swept along `curve`; `radius(s, theta) -> r` may vary freely.

    Returns centres, axes, scales, and per sample the arc length s and the angle theta.
    """
    s1 = curve.length if s1 is None else s1
    probe = np.linspace(s0, s1, 96)
    r_ref = float(np.max(radius(probe, np.zeros_like(probe))))
    circumference = 2.0 * np.pi * r_ref
    n_a = max(8, int(round(circumference / spacing)))
    n_s = max(2, int(np.ceil((s1 - s0) / (spacing * np.sqrt(3.0) / 2.0))))
    j, i = np.mgrid[0 : n_s + 1, 0:n_a]
    a = (i + 0.5 * (j & 1) + rng.uniform(-jitter, jitter, i.shape)) * (circumference / n_a)
    s = np.clip(s0 + (j + rng.uniform(-jitter, jitter, j.shape)) * ((s1 - s0) / n_s), s0, s1)

    def f(a, s):  # (around, along): this order makes the normal point outwards
        P, T, N, B = curve.at(s)
        theta = a / r_ref
        r = radius(s, theta)
        return P + r[:, None] * (np.cos(theta)[:, None] * N + np.sin(theta)[:, None] * B)

    uv = np.stack([a.ravel(), s.ravel()], axis=1)
    p, axes, scale = surface(f, uv, spacing, sigma=sigma, flat=flat)
    return p, axes, scale, uv[:, 1], uv[:, 0] / r_ref
