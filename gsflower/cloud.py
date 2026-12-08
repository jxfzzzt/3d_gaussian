"""The finished Gaussians and their file format (the `.ply` layout of the original 3DGS code)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) -> unit quaternions (N, 4) as (w, x, y, z)."""
    R = np.asarray(R, np.float64)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    # 4w^2, 4x^2, 4y^2, 4z^2: divide by the largest one for numerical safety.
    t = np.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], axis=1)
    k = np.argmax(t, axis=1)
    s = 2.0 * np.sqrt(np.maximum(t[np.arange(len(R)), k], 1e-12))
    w = np.choose(k, [s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s])
    x = np.choose(k, [(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s])
    y = np.choose(k, [(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s])
    z = np.choose(k, [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4])
    q = np.stack([w, x, y, z], axis=1)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Quaternions (N, 4) as (w, x, y, z), any length -> rotation matrices (N, 3, 3)."""
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


@dataclass
class GaussianCloud:
    """A set of 3D Gaussians, with every value in its natural (activated) form."""

    xyz: np.ndarray  # (N, 3) centres
    scale: np.ndarray  # (N, 3) standard deviations along the local axes
    quat: np.ndarray  # (N, 4) rotation (w, x, y, z) of the local axes
    opacity: np.ndarray  # (N,) peak opacity in (0, 1)
    sh: np.ndarray  # (N, K, 3) spherical-harmonic colour coefficients
    normal: np.ndarray | None = None  # (N, 3) optional; viewers ignore it

    def __len__(self) -> int:
        return len(self.xyz)

    @property
    def degree(self) -> int:
        return int(round(np.sqrt(self.sh.shape[1]))) - 1

    def covariance6(self) -> np.ndarray:
        """World-space covariances as (N, 6): xx, xy, xz, yy, yz, zz."""
        M = quat_to_rotmat(self.quat) * np.asarray(self.scale, np.float64)[:, None, :]
        S = M @ M.transpose(0, 2, 1)
        return np.stack([S[:, 0, 0], S[:, 0, 1], S[:, 0, 2], S[:, 1, 1], S[:, 1, 2], S[:, 2, 2]], axis=1).astype(
            np.float32
        )

    # ------------------------------------------------------------------ file format

    def _property_names(self) -> list[str]:
        n_rest = 3 * (self.sh.shape[1] - 1)
        return (
            ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
            + [f"f_rest_{i}" for i in range(n_rest)]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        )

    def save_ply(self, path: str | Path) -> Path:
        """Write the standard 3DGS `.ply`: logit opacity, log scale, channel-major SH."""
        path = Path(path)
        n = len(self)
        names = self._property_names()
        data = np.empty((n, len(names)), dtype="<f4")
        data[:, 0:3] = self.xyz
        data[:, 3:6] = 0.0 if self.normal is None else self.normal
        data[:, 6:9] = self.sh[:, 0, :]
        k = 9
        n_rest = 3 * (self.sh.shape[1] - 1)
        if n_rest:
            data[:, k : k + n_rest] = self.sh[:, 1:, :].transpose(0, 2, 1).reshape(n, n_rest)
            k += n_rest
        opacity = np.clip(np.asarray(self.opacity, np.float64), 1e-6, 1 - 1e-6)
        data[:, k] = np.log(opacity / (1 - opacity))
        data[:, k + 1 : k + 4] = np.log(np.maximum(self.scale, 1e-12))
        data[:, k + 4 : k + 8] = self.quat
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
        header += [f"property float {name}" for name in names]
        header += ["end_header", ""]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write("\n".join(header).encode("ascii"))
            data.tofile(f)
        return path

    @classmethod
    def load_ply(cls, path: str | Path) -> "GaussianCloud":
        with open(path, "rb") as f:
            if f.readline().strip() != b"ply":
                raise ValueError(f"{path} is not a PLY file")
            n, names = 0, []
            while True:
                line = f.readline()
                if not line:
                    raise ValueError(f"{path}: unexpected end of header")
                words = line.decode("ascii").split()
                if not words:
                    continue
                if words[0] == "format" and words[1] != "binary_little_endian":
                    raise ValueError("only binary little-endian PLY is supported")
                if words[0] == "element":
                    if words[1] != "vertex":
                        raise ValueError("only a single `vertex` element is supported")
                    n = int(words[2])
                elif words[0] == "property":
                    if words[1] not in ("float", "float32"):
                        raise ValueError(f"property {words[2]} is {words[1]}; only float is supported")
                    names.append(words[2])
                elif words[0] == "end_header":
                    break
            raw = np.fromfile(f, dtype="<f4", count=n * len(names)).reshape(n, len(names))
        col = {name: i for i, name in enumerate(names)}

        def take(*keys: str) -> np.ndarray:
            return raw[:, [col[key] for key in keys]]

        n_rest = sum(1 for name in names if name.startswith("f_rest_"))
        sh = np.empty((n, 1 + n_rest // 3, 3), np.float32)
        sh[:, 0, :] = take("f_dc_0", "f_dc_1", "f_dc_2")
        if n_rest:
            rest = take(*[f"f_rest_{i}" for i in range(n_rest)])
            sh[:, 1:, :] = rest.reshape(n, 3, n_rest // 3).transpose(0, 2, 1)
        quat = take("rot_0", "rot_1", "rot_2", "rot_3").astype(np.float32)
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        normal = take("nx", "ny", "nz").copy() if "nx" in col else None
        return cls(
            xyz=take("x", "y", "z").copy(),
            scale=np.exp(take("scale_0", "scale_1", "scale_2")),
            quat=quat,
            opacity=1.0 / (1.0 + np.exp(-raw[:, col["opacity"]])),
            sh=sh,
            normal=normal,
        )
