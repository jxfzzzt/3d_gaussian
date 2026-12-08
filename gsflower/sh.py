"""Real spherical harmonics in the exact convention of the reference 3DGS rasterizer.

A Gaussian's colour seen along the unit direction `d` (camera -> Gaussian) is
`max(0, 0.5 + sum_k basis(d)[k] * coef[k])`.
"""

from __future__ import annotations

import numpy as np

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def n_coefs(degree: int) -> int:
    return (degree + 1) ** 2


def basis(dirs: np.ndarray, degree: int) -> np.ndarray:
    """SH basis values, shape (..., (degree + 1)^2), for unit directions of shape (..., 3)."""
    if not 0 <= degree <= 3:
        raise ValueError("SH degree must be 0..3")
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    out = [np.full_like(x, C0)]
    if degree >= 1:
        out += [-C1 * y, C1 * z, -C1 * x]
    if degree >= 2:
        xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
        out += [C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy)]
    if degree >= 3:
        out += [
            C3[0] * y * (3 * xx - yy),
            C3[1] * xy * z,
            C3[2] * y * (4 * zz - xx - yy),
            C3[3] * z * (2 * zz - 3 * xx - 3 * yy),
            C3[4] * x * (4 * zz - xx - yy),
            C3[5] * z * (xx - yy),
            C3[6] * x * (xx - 3 * yy),
        ]
    return np.stack(out, axis=-1)


def evaluate(coefs: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Colours (N, 3) of Gaussians with coefficients (N, K, 3) seen along `dirs` (N, 3)."""
    degree = int(round(np.sqrt(coefs.shape[1]))) - 1
    b = basis(dirs.astype(coefs.dtype, copy=False), degree)
    return np.maximum(np.einsum("nk,nkc->nc", b, coefs) + 0.5, 0.0)
