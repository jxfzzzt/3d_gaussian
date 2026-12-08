"""A reference Gaussian-splatting renderer in plain numpy.

It follows the original 3DGS rasterizer step by step (perspective projection of each
covariance, the 0.3 px low-pass, SH colour, front-to-back alpha blending of depth-sorted
Gaussians, alpha cut-offs at 1/255 and 0.99), so a picture made here shows what any standard
viewer shows for the same `.ply`.  It trades the GPU's per-tile loops for sorting fragments.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import sh
from .cloud import GaussianCloud

NEAR = 0.05
ALPHA_MIN = 1.0 / 255.0
ALPHA_MAX = 0.99
T_MIN = 1e-4  # a pixel is finished once this little light gets through
LOW_PASS = 0.3  # px^2 added to every projected covariance, as in the reference
MAX_RADIUS = 600


def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v)


@dataclass
class Camera:
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray
    fov_y: float  # degrees
    width: int
    height: int

    def rotation(self) -> np.ndarray:
        """World -> camera rotation; rows are the camera's right, down and forward."""
        forward = _unit(np.asarray(self.target, np.float64) - np.asarray(self.eye, np.float64))
        right = _unit(np.cross(forward, _unit(self.up)))
        return np.stack([right, np.cross(forward, right), forward])


def orbit(target, distance: float, azimuth: float, elevation: float, *, up, front, fov_y: float = 35.0,
          width: int = 800, height: int = 800) -> Camera:
    """Camera on a sphere around `target`.  Azimuth 0 looks at the model's front; positive
    azimuth walks to the viewer's right, positive elevation climbs."""
    up = _unit(up)
    front = np.asarray(front, np.float64)
    front = _unit(front - (front @ up) * up)
    right = np.cross(-front, up)
    a, e = np.radians(azimuth), np.radians(elevation)
    offset = np.cos(e) * (np.cos(a) * front + np.sin(a) * right) + np.sin(e) * up
    target = np.asarray(target, np.float64)
    return Camera(eye=target + distance * offset, target=target, up=up, fov_y=fov_y, width=width, height=height)


def _cov6(cloud: GaussianCloud) -> np.ndarray:
    cached = getattr(cloud, "_cov6_cache", None)
    if cached is None:
        cached = cloud.covariance6()
        cloud._cov6_cache = cached
    return cached


def render(cloud: GaussianCloud, cam: Camera, *, supersample: int = 1, budget: int = 4_000_000):
    """Rasterize `cloud`.  Returns premultiplied colour (H, W, 3) and coverage (H, W)."""
    ss = int(supersample)
    W, H = cam.width * ss, cam.height * ss
    focal = 0.5 * H / np.tan(0.5 * np.radians(cam.fov_y))
    cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
    R = cam.rotation()
    rel = cloud.xyz.astype(np.float64) - np.asarray(cam.eye, np.float64)
    pc = rel @ R.T
    z = pc[:, 2]
    with np.errstate(invalid="ignore"):
        keep = (z > NEAR) & (np.abs(pc[:, 0]) < 1.3 * (0.5 * W / focal) * z) & (np.abs(pc[:, 1]) < 1.3 * (0.5 * H / focal) * z)
    idx = np.flatnonzero(keep)
    idx = idx[np.argsort(z[idx], kind="stable")]  # front to back

    x, y, z = pc[idx, 0], pc[idx, 1], pc[idx, 2]
    inv_z = 1.0 / z
    cov = _cov6(cloud)[idx].astype(np.float64)
    # Rows of (screen Jacobian) x (camera rotation): how a world offset moves the pixel.
    t0 = (focal * inv_z)[:, None] * (R[0][None, :] - (x * inv_z)[:, None] * R[2][None, :])
    t1 = (focal * inv_z)[:, None] * (R[1][None, :] - (y * inv_z)[:, None] * R[2][None, :])

    def quad(v, w):  # v^T Sigma w for symmetric Sigma stored as xx, xy, xz, yy, yz, zz
        return (
            v[:, 0] * (cov[:, 0] * w[:, 0] + cov[:, 1] * w[:, 1] + cov[:, 2] * w[:, 2])
            + v[:, 1] * (cov[:, 1] * w[:, 0] + cov[:, 3] * w[:, 1] + cov[:, 4] * w[:, 2])
            + v[:, 2] * (cov[:, 2] * w[:, 0] + cov[:, 4] * w[:, 1] + cov[:, 5] * w[:, 2])
        )

    a = quad(t0, t0) + LOW_PASS
    b = quad(t0, t1)
    c = quad(t1, t1) + LOW_PASS
    det = a * c - b * b
    op = cloud.opacity[idx].astype(np.float64)
    mx, my = focal * x * inv_z + cx, focal * y * inv_z + cy
    # Half-size of the box in which alpha can reach 1/255.
    reach = np.sqrt(2.0 * np.log(np.maximum(op / ALPHA_MIN, 1.0 + 1e-9)))
    rad = np.minimum(np.ceil(reach * np.sqrt(np.maximum(a, c))), MAX_RADIUS).astype(np.int64)
    on = (det > 1e-12) & (op > ALPHA_MIN) & (mx + rad > 0) & (mx - rad < W - 1) & (my + rad > 0) & (my - rad < H - 1)

    idx, rad = idx[on], rad[on]
    det = det[on]
    conic_a = (c[on] / det).astype(np.float32)
    conic_b = (-b[on] / det).astype(np.float32)
    conic_c = (a[on] / det).astype(np.float32)
    op = op[on].astype(np.float32)
    mx, my = mx[on].astype(np.float32), my[on].astype(np.float32)
    ix0, iy0 = np.rint(mx).astype(np.int32), np.rint(my).astype(np.int32)
    view = rel[idx]
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    color = sh.evaluate(cloud.sh[idx], view).astype(np.float32)

    T = np.ones(W * H, np.float64)
    C = np.zeros((W * H, 3), np.float32)
    n = len(idx)
    cum = np.cumsum((2 * rad + 1) ** 2)
    start = 0
    while start < n:
        done = cum[start - 1] if start else 0
        end = int(np.searchsorted(cum, done + budget, side="right"))
        end = min(max(end, start + 1), start + (1 << 22) - 1, n)
        r_chunk = rad[start:end]
        keys = []
        for r in np.unique(r_chunk):
            local = np.flatnonzero(r_chunk == r)
            o = np.arange(-r, r + 1, dtype=np.int32)
            oy, ox = (m.ravel() for m in np.meshgrid(o, o, indexing="ij"))
            step = max(1, budget // len(ox))
            for lo in range(0, len(local), step):
                loc = local[lo : lo + step]
                g = loc + start
                px = ix0[g, None] + ox[None, :]
                py = iy0[g, None] + oy[None, :]
                dx = px.astype(np.float32) - mx[g, None]
                dy = py.astype(np.float32) - my[g, None]
                power = -0.5 * (conic_a[g, None] * dx * dx + conic_c[g, None] * dy * dy) - conic_b[g, None] * dx * dy
                alpha = op[g, None] * np.exp(power)
                ok = (alpha >= ALPHA_MIN) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
                pix = py[ok].astype(np.int64) * W + px[ok]
                live = T[pix] > T_MIN
                q_alpha = np.rint(np.minimum(alpha[ok][live], ALPHA_MAX) * 65535.0).astype(np.int64)
                rank = np.broadcast_to(loc[:, None], ok.shape)[ok][live]
                # One sortable integer per fragment: pixel, then depth rank, then alpha.
                keys.append((pix[live] << 38) | (rank << 16) | q_alpha)
        start_next = end
        key = np.concatenate(keys) if keys else np.empty(0, np.int64)
        if len(key):
            key.sort()
            pix = key >> 38
            rank = (key >> 16) & 0x3FFFFF
            alpha = (key & 0xFFFF) * (1.0 / 65535.0)
            first = np.empty(len(pix), bool)
            first[0] = True
            np.not_equal(pix[1:], pix[:-1], out=first[1:])
            starts = np.flatnonzero(first)
            seg = np.cumsum(first) - 1
            upix = pix[starts]
            log_t = np.log1p(-alpha)
            cs = np.cumsum(log_t)
            before = cs - log_t  # log transmittance in front of each fragment, whole chunk
            seg_base = before[starts]
            trans = T[upix][seg] * np.exp(before - seg_base[seg])
            weight = np.where(trans > T_MIN, trans * alpha, 0.0).astype(np.float32)
            C[upix] += np.add.reduceat(weight[:, None] * color[start + rank], starts, axis=0)
            seg_last = np.concatenate([starts[1:], [len(pix)]]) - 1
            T[upix] *= np.exp(cs[seg_last] - seg_base)
        start = start_next

    C = C.reshape(H, W, 3)
    A = (1.0 - T).astype(np.float32).reshape(H, W)
    if ss > 1:
        C = C.reshape(cam.height, ss, cam.width, ss, 3).mean(axis=(1, 3))
        A = A.reshape(cam.height, ss, cam.width, ss).mean(axis=(1, 3))
    return C, A


def backdrop(width: int, height: int, top=(0.16, 0.17, 0.19), bottom=(0.03, 0.03, 0.035), glow: float = 0.35) -> np.ndarray:
    """A studio backdrop: vertical gradient with a soft bright pool behind the subject."""
    yy, xx = np.mgrid[0:height, 0:width]
    v = (yy / max(height - 1, 1))[..., None]
    img = np.asarray(top, np.float32) * (1 - v) + np.asarray(bottom, np.float32) * v
    r2 = ((xx - 0.5 * width) / (0.55 * width)) ** 2 + ((yy - 0.42 * height) / (0.55 * height)) ** 2
    return (img * (1.0 + glow * np.exp(-2.5 * r2))[..., None]).astype(np.float32)


def composite(color: np.ndarray, coverage: np.ndarray, background) -> np.ndarray:
    """Premultiplied colour over a background colour or image -> uint8 (H, W, 3)."""
    bg = np.asarray(background, np.float32)
    img = color + (1.0 - coverage)[..., None] * bg
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
