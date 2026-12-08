"""Gaussians while they are being modelled: geometry plus what the shader needs.

Units are millimetres with z up.  Nothing here is a colour yet: `shading.bake` turns the
material into view-dependent colour (spherical harmonics) once the whole model exists.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

_F = np.float32


def _per_point(value, n: int, width: int | None = None) -> np.ndarray:
    shape = (n,) if width is None else (n, width)
    return np.ascontiguousarray(np.broadcast_to(np.asarray(value, _F), shape)).copy()


@dataclass
class Splats:
    xyz: np.ndarray  # (N, 3) centres
    axes: np.ndarray  # (N, 3, 3) rotation; columns are the Gaussian's principal axes
    scale: np.ndarray  # (N, 3) standard deviation along each axis
    opacity: np.ndarray  # (N,) peak opacity
    normal: np.ndarray  # (N, 3) shading normal; its side is the "front"
    albedo: np.ndarray  # (N, 3) linear RGB reflectance of the front
    albedo_back: np.ndarray  # (N, 3) the same for the back of a thin sheet
    two_sided: np.ndarray  # (N,) 1 for thin sheets seen from both sides, 0 for solids
    translucency: np.ndarray  # (N,) share of the light on the far side that shows through
    specular: np.ndarray  # (N,) strength of the glossy highlight
    gloss: np.ndarray  # (N,) Blinn-Phong exponent of that highlight
    sheen: np.ndarray  # (N,) velvet brightening at grazing angles
    occlusion: np.ndarray  # (N,) extra hand-painted darkening of ambient light (1 = none)

    def __len__(self) -> int:
        return len(self.xyz)

    @classmethod
    def make(
        cls,
        xyz,
        axes,
        scale,
        albedo,
        *,
        normal=None,
        albedo_back=None,
        opacity=0.97,
        two_sided=False,
        translucency=0.0,
        specular=0.03,
        gloss=24.0,
        sheen=0.0,
        occlusion=1.0,
    ) -> "Splats":
        n = len(xyz)
        axes = np.asarray(axes, _F)
        return cls(
            xyz=np.asarray(xyz, _F),
            axes=axes,
            scale=np.asarray(scale, _F),
            opacity=_per_point(opacity, n),
            normal=axes[:, :, 2].copy() if normal is None else np.asarray(normal, _F),
            albedo=_per_point(albedo, n, 3),
            albedo_back=_per_point(albedo if albedo_back is None else albedo_back, n, 3),
            two_sided=_per_point(float(two_sided) if isinstance(two_sided, bool) else two_sided, n),
            translucency=_per_point(translucency, n),
            specular=_per_point(specular, n),
            gloss=_per_point(gloss, n),
            sheen=_per_point(sheen, n),
            occlusion=_per_point(occlusion, n),
        )

    def transformed(self, R=None, t=None) -> "Splats":
        """Rigidly moved copy: x -> R x + t."""
        R = np.eye(3, dtype=_F) if R is None else np.asarray(R, _F)
        t = np.zeros(3, _F) if t is None else np.asarray(t, _F)
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["xyz"] = self.xyz @ R.T + t
        out["axes"] = np.einsum("ij,njk->nik", R, self.axes)
        out["normal"] = self.normal @ R.T
        return Splats(**out)

    @staticmethod
    def concat(parts: list["Splats"]) -> "Splats":
        return Splats(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(Splats)})
