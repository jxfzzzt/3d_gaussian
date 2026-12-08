"""Dependency-free 2D gradient noise, used for organic variation in shape and colour."""

from __future__ import annotations

import numpy as np

_M32 = np.uint64(0xFFFFFFFF)


def _hash(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Integer lattice point -> pseudo-random float in [0, 1)."""
    h = (
        (ix.astype(np.uint64) * np.uint64(0x9E3779B1))
        ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77))
        ^ (np.uint64(seed & 0xFFFFFFFF) * np.uint64(0xC2B2AE3D))
    ) & _M32
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x2C1B3C6D)) & _M32
    h ^= h >> np.uint64(12)
    h = (h * np.uint64(0x297A2D39)) & _M32
    h ^= h >> np.uint64(15)
    return h.astype(np.float64) * (1.0 / 4294967296.0)


def noise2(x, y, seed: int = 0) -> np.ndarray:
    """Perlin-style gradient noise, roughly in [-1, 1], with a feature size of 1."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)

    def corner(dx: int, dy: int) -> np.ndarray:
        angle = 2.0 * np.pi * _hash(ix + dx, iy + dy, seed)
        return np.cos(angle) * (fx - dx) + np.sin(angle) * (fy - dy)

    u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    a, b, c, d = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 1.4142135623730951


def fbm2(x, y, octaves: int = 4, seed: int = 0, gain: float = 0.5, lacunarity: float = 2.0) -> np.ndarray:
    """Fractal sum of `noise2`, normalised to stay roughly in [-1, 1]."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    total, amplitude, norm, freq = 0.0, 1.0, 0.0, 1.0
    for octave in range(octaves):
        total = total + amplitude * noise2(x * freq, y * freq, seed + 101 * octave)
        norm += amplitude
        amplitude *= gain
        freq *= lacunarity
    return total / norm
