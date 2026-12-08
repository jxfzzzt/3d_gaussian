"""The same parts as a polygon mesh: grids of quads, UVs, baked textures, one glTF file.

Each `Patch` of a part (see `parts.py`) is a rectangle of parameters.  Sampling it on a
regular grid gives the vertices; neighbouring samples make quads (written as two triangles
each, as glTF requires); the parameters themselves are the UVs.  The colour function is
evaluated per texel into a base-colour texture, and relief too fine for the polygons goes
into a tangent-space normal map.  Lighting is left to whatever program opens the file.
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .parts import Part, Patch

# Model space (mm, z up, viewer at -y) -> glTF space (metres, y up, viewer at +z).
TO_GLTF = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
METRE = 0.001
MARGIN = 2  # texels of padding around each patch in its texture


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


@dataclass
class MeshPart:
    name: str
    group: str
    roughness: float
    positions: np.ndarray  # (V, 3) mm, model space
    normals: np.ndarray  # (V, 3)
    uvs: np.ndarray  # (V, 2), origin at the top left of the image as in glTF
    triangles: np.ndarray  # (F, 3)
    color: np.ndarray  # (H, W, 3) uint8, sRGB
    normal_map: np.ndarray | None  # (H, W, 3) uint8, +X right, +Y up, +Z out
    origin: np.ndarray  # (3,) pivot of the object, mm


# ------------------------------------------------------------------ geometry


def _grid_normals(patch: Patch, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Normals from the surface function itself (not from the facets), one-sided at edges."""
    eu, ev = 0.2 / patch.nu, 0.2 / patch.nv
    ua, ub = (u - eu, u + eu) if patch.wrap_u else (np.clip(u - eu, 0.0, 1.0), np.clip(u + eu, 0.0, 1.0))
    va, vb = np.clip(v - ev, 0.0, 1.0), np.clip(v + ev, 0.0, 1.0)
    pu = (patch.position(ub, v) - patch.position(ua, v)) / (ub - ua)[:, None]
    pv = (patch.position(u, vb) - patch.position(u, va)) / (vb - va)[:, None]
    return _unit(np.cross(pu, pv))


def tessellate(patch: Patch):
    """Vertices, normals, patch parameters per vertex, and triangles of one patch."""
    nu, nv = patch.nu, patch.nv
    U, V = np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv)
    u, v = U.ravel(), V.ravel()
    P = patch.position(u, v).reshape(nv + 1, nu + 1, 3)
    N = _grid_normals(patch, u, v).reshape(nv + 1, nu + 1, 3)
    if patch.wrap_u:  # the seam: same place, two sets of UVs
        P[:, nu], N[:, nu] = P[:, 0], N[:, 0]
    if patch.pole_v0:
        P[0], N[0] = P[0, 0], _unit(N[1].mean(axis=0))
    if patch.pole_v1:
        P[nv], N[nv] = P[nv, 0], _unit(N[nv - 1].mean(axis=0))

    idx = np.arange(nv + 1)[:, None] * (nu + 1) + np.arange(nu + 1)[None, :]
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    first, second = np.stack([a, b, c], -1), np.stack([a, c, d], -1)  # each quad a-b-c-d as two triangles
    keep_first, keep_second = np.ones((nv, nu), bool), np.ones((nv, nu), bool)
    if patch.pole_v0:
        keep_first[0] = False  # a and b are the same point there
    if patch.pole_v1:
        keep_second[-1] = False  # c and d are the same point there
    pos, nrm, par = [P.reshape(-1, 3)], [N.reshape(-1, 3)], [np.stack([u, v], 1)]
    tris = [first[keep_first], second[keep_second]]

    count = (nv + 1) * (nu + 1)
    for wanted, row, inner in ((patch.cap_v0, 0, 1), (patch.cap_v1, nv, nv - 1)):
        if not wanted:
            continue
        ring = P[row]
        centre = ring[:nu].mean(axis=0)
        out = _unit(centre - P[inner, :nu].mean(axis=0))  # pointing out of the tube at this end
        pos.append(np.concatenate([ring, centre[None]]))
        nrm.append(np.broadcast_to(out, (nu + 2, 3)))
        par.append(np.concatenate([np.stack([np.arange(nu + 1) / nu, np.full(nu + 1, row / nv)], 1), [[0.5, row / nv]]]))
        i = count + np.arange(nu)
        hub = np.full(nu, count + nu + 1)
        tris.append(np.stack([hub, i + 1, i], 1) if row == 0 else np.stack([hub, i, i + 1], 1))
        count += nu + 2
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(par), np.concatenate(tris).astype(np.uint32)


# ------------------------------------------------------------------ textures


def _in_blocks(fn, u: np.ndarray, v: np.ndarray, size: int = 300_000) -> np.ndarray:
    return np.concatenate([fn(u[i : i + size], v[i : i + size]) for i in range(0, len(u), size)])


def bake(patch: Patch, width: int, height: int):
    """Base colour (sRGB) and, if the patch has fine relief, its normal map, as uint8 images.

    Texel (row, column) holds the patch at u = column, v = row, so the image's x axis is u
    and its downward y axis is v.
    """
    cu = np.clip((np.arange(width) + 0.5 - MARGIN) / (width - 2 * MARGIN), 0.0, 1.0)
    cv = np.clip((np.arange(height) + 0.5 - MARGIN) / (height - 2 * MARGIN), 0.0, 1.0)
    U, V = np.meshgrid(cu, cv)
    u, v = U.ravel(), V.ravel()
    linear = np.clip(_in_blocks(patch.color, u, v), 0.0, 1.0)
    color = (linear ** (1.0 / 2.2) * 255.0 + 0.5).astype(np.uint8).reshape(height, width, 3)
    if patch.height is None:
        return color, None

    # Bump -> normal.  With P the smooth surface and h the relief, the bumped normal is
    # N - grad(h).  Its components along the image's right (dP/du) and up (-dP/dv) directions
    # follow from the surface's metric E, F, G; this is the frame renderers rebuild from UVs.
    P = _in_blocks(patch.position, u, v).reshape(height, width, 3)
    h = _in_blocks(patch.height, u, v).reshape(height, width)
    Pu, Pv = np.gradient(P, axis=1), np.gradient(P, axis=0)
    hu, hv = np.gradient(h, axis=1), np.gradient(h, axis=0)
    E, F, G = (Pu * Pu).sum(-1), (Pu * Pv).sum(-1), (Pv * Pv).sum(-1)
    ok = (E > 1e-12) & (G - F * F / np.maximum(E, 1e-12) > 1e-12)
    E_safe = np.where(ok, E, 1.0)
    x = np.where(ok, -hu / np.sqrt(E_safe), 0.0)
    y = np.where(ok, (hv - F / E_safe * hu) / np.sqrt(np.where(ok, G - F * F / E_safe, 1.0)), 0.0)
    x, y = np.clip(x, -4.0, 4.0), np.clip(y, -4.0, 4.0)
    inv = 1.0 / np.sqrt(x * x + y * y + 1.0)
    normal = ((np.stack([x * inv, y * inv, inv], -1) * 0.5 + 0.5) * 255.0 + 0.5).astype(np.uint8)
    return color, normal


def mesh_part(part: Part, detail: float = 1.0, texture: int = 2048) -> MeshPart:
    """Tessellate a part and bake its textures.  Its patches sit side by side in one image."""
    patches = part.patches(detail)
    k = texture / 2048.0
    sizes = [(max(8, 4 * round(p.texels[0] * k / 4)), max(8, 4 * round(p.texels[1] * k / 4))) for p in patches]
    W, H = sum(w for w, _ in sizes), max(h for _, h in sizes)
    color = np.zeros((H, W, 3), np.uint8)
    normal = np.empty((H, W, 3), np.uint8) if any(p.height is not None for p in patches) else None
    if normal is not None:
        normal[:] = (128, 128, 255)
    pos, nrm, uvs, tris = [], [], [], []
    x0 = n_vertices = 0
    for patch, (w, h) in zip(patches, sizes):
        P, N, par, T = tessellate(patch)
        c, n = bake(patch, w, h)
        color[:h, x0 : x0 + w] = c
        color[h:, x0 : x0 + w] = c[-1:]
        if n is not None:
            normal[:h, x0 : x0 + w] = n
        pos.append(P)
        nrm.append(N)
        uvs.append(np.stack([(x0 + MARGIN + par[:, 0] * (w - 2 * MARGIN)) / W, (MARGIN + par[:, 1] * (h - 2 * MARGIN)) / H], 1))
        tris.append(T + n_vertices)
        if x0 == 0:
            origin = P[: patch.nu].mean(axis=0)  # the middle of the part's first edge: its base
        x0 += w
        n_vertices += len(P)
    return MeshPart(
        name=part.name, group=part.group, roughness=part.material.roughness,
        positions=np.concatenate(pos), normals=np.concatenate(nrm), uvs=np.concatenate(uvs),
        triangles=np.concatenate(tris), color=color, normal_map=normal, origin=origin,
    )


# ------------------------------------------------------------------ glTF


def _encode(image: np.ndarray, kind: str) -> tuple[bytes, str]:
    from PIL import Image

    out = io.BytesIO()
    if kind == "jpeg":
        Image.fromarray(image).save(out, "JPEG", quality=92, subsampling=0)
        return out.getvalue(), "image/jpeg"
    Image.fromarray(image).save(out, "PNG", compress_level=6)
    return out.getvalue(), "image/png"


def write_glb(path: str | Path, meshes: list[MeshPart], *, name: str = "Lily", views: dict | None = None) -> Path:
    """Write one binary glTF 2.0 file: a root, a node per group, an object per part with its
    own material and embedded textures.  Units are metres and +Y is up, as glTF prescribes."""
    binary = bytearray()
    views_, accessors, images, textures, materials, gl_meshes = [], [], [], [], [], []
    nodes: list[dict] = [{"name": name, "children": []}]
    group_node: dict[str, int] = {}

    def view(data: bytes, target: int | None = None) -> int:
        binary.extend(b"\0" * (-len(binary) % 4))
        entry = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
        if target is not None:
            entry["target"] = target
        binary.extend(data)
        views_.append(entry)
        return len(views_) - 1

    def accessor(array: np.ndarray, kind: str, component: int, target: int, bounds: bool = False) -> int:
        entry = {"bufferView": view(array.tobytes(), target), "componentType": component, "count": len(array), "type": kind}
        if bounds:
            entry["min"], entry["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        accessors.append(entry)
        return len(accessors) - 1

    def texture(image: np.ndarray, label: str, kind: str) -> dict:
        data, mime = _encode(image, kind)
        images.append({"name": label, "bufferView": view(data), "mimeType": mime})
        textures.append({"sampler": 0, "source": len(images) - 1})
        return {"index": len(textures) - 1}

    for m in meshes:
        origin = m.origin @ TO_GLTF.T * METRE
        local = (m.positions @ TO_GLTF.T * METRE - origin).astype("<f4")
        attributes = {
            "POSITION": accessor(local, "VEC3", 5126, 34962, bounds=True),
            "NORMAL": accessor(_unit(m.normals @ TO_GLTF.T).astype("<f4"), "VEC3", 5126, 34962),
            "TEXCOORD_0": accessor(m.uvs.astype("<f4"), "VEC2", 5126, 34962),
        }
        indices = accessor(m.triangles.astype("<u4").reshape(-1), "SCALAR", 5125, 34963)
        material = {
            "name": m.name,
            "pbrMetallicRoughness": {
                "baseColorTexture": texture(m.color, f"{m.name}_color", "jpeg"),
                "metallicFactor": 0.0,
                "roughnessFactor": m.roughness,
            },
        }
        if m.normal_map is not None:
            material["normalTexture"] = texture(m.normal_map, f"{m.name}_normal", "png")
        materials.append(material)
        gl_meshes.append({"name": m.name, "primitives": [{"attributes": attributes, "indices": indices, "material": len(materials) - 1}]})
        if m.group not in group_node:
            nodes.append({"name": m.group.capitalize(), "children": []})
            group_node[m.group] = len(nodes) - 1
            nodes[0]["children"].append(len(nodes) - 1)
        nodes.append({"name": m.name, "mesh": len(gl_meshes) - 1, "translation": origin.tolist()})
        nodes[group_node[m.group]]["children"].append(len(nodes) - 1)

    binary.extend(b"\0" * (-len(binary) % 4))
    scene = {"name": name, "nodes": [0]}
    if views:
        scene["extras"] = {"views": views}
    document = {
        "asset": {"version": "2.0", "generator": "gsflower"},
        "scene": 0,
        "scenes": [scene],
        "nodes": nodes,
        "meshes": gl_meshes,
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors,
        "bufferViews": views_,
        "buffers": [{"byteLength": len(binary)}],
    }
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(binary)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(binary), b"BIN\0") + bytes(binary))
    return path


def model_to_gltf(point_mm) -> list[float]:
    """A point of the model in the file's coordinates."""
    return (np.asarray(point_mm, np.float64) @ TO_GLTF.T * METRE).tolist()
