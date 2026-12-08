"""Reading a .glb back and drawing it.

This is a check, not a production renderer: it parses the file the way any glTF importer
does (buffers, accessors, node transforms, embedded images), culls back faces, looks up the
textures through the UVs and applies the normal map in the tangent frame derived from those
UVs.  If the mesh, its winding, its UVs or its textures were wrong, the picture would show it.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

from .render import Camera
from .shading import visibility

_COMPONENT = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path: str | Path):
    """Parse a binary glTF.  Returns the objects (world-space arrays plus decoded textures)
    and the scene's `extras`."""
    from PIL import Image

    raw = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2 or total != len(raw):
        raise ValueError(f"{path} is not a glTF 2.0 binary file")
    n_json, kind = struct.unpack_from("<I4s", raw, 12)
    if kind != b"JSON":
        raise ValueError("the first chunk must be JSON")
    doc = json.loads(raw[20 : 20 + n_json])
    n_bin, kind = struct.unpack_from("<I4s", raw, 20 + n_json)
    if kind != b"BIN\0":
        raise ValueError("the second chunk must be BIN")
    blob = raw[28 + n_json : 28 + n_json + n_bin]

    def view(i: int) -> bytes:
        bv = doc["bufferViews"][i]
        return blob[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]

    def accessor(i: int) -> np.ndarray:
        acc = doc["accessors"][i]
        width = _WIDTH[acc["type"]]
        data = np.frombuffer(view(acc["bufferView"]), _COMPONENT[acc["componentType"]], acc["count"] * width,
                             acc.get("byteOffset", 0))
        return data.reshape(acc["count"], width) if width > 1 else data

    def image(texture_ref) -> np.ndarray | None:
        if texture_ref is None:
            return None
        source = doc["textures"][texture_ref["index"]]["source"]
        return np.asarray(Image.open(io.BytesIO(view(doc["images"][source]["bufferView"]))).convert("RGB"))

    objects = []

    def walk(index: int, offset: np.ndarray) -> None:
        node = doc["nodes"][index]
        if any(key in node for key in ("rotation", "scale", "matrix")):
            raise ValueError("only translated nodes are supported")
        offset = offset + np.asarray(node.get("translation", [0.0, 0.0, 0.0]))
        if "mesh" in node:
            for prim in doc["meshes"][node["mesh"]]["primitives"]:
                material = doc["materials"][prim["material"]]
                pbr = material["pbrMetallicRoughness"]
                objects.append({
                    "name": node["name"],
                    "positions": accessor(prim["attributes"]["POSITION"]).astype(np.float64) + offset,
                    "normals": accessor(prim["attributes"]["NORMAL"]).astype(np.float64),
                    "uvs": accessor(prim["attributes"]["TEXCOORD_0"]).astype(np.float64),
                    "triangles": accessor(prim["indices"]).reshape(-1, 3).astype(np.int64),
                    "color": image(pbr.get("baseColorTexture")),
                    "normal_map": image(material.get("normalTexture")),
                    "roughness": pbr.get("roughnessFactor", 1.0),
                })
        for child in node.get("children", []):
            walk(child, offset)

    scene = doc["scenes"][doc.get("scene", 0)]
    for root in scene["nodes"]:
        walk(root, np.zeros(3))
    return objects, scene.get("extras", {})


def _pattern(m: int) -> np.ndarray:
    """Barycentric coordinates of the centres of the m*m small triangles of a triangle."""
    up = [((i + 1 / 3) / m, (j + 1 / 3) / m) for i in range(m) for j in range(m - i)]
    down = [((i + 2 / 3) / m, (j + 2 / 3) / m) for i in range(m - 1) for j in range(m - 1 - i)]
    return np.array(up + down)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-20)


def tangent_frames(e1, e2, d1, d2):
    """Per-triangle tangent and bitangent from the UVs, the way renderers derive them.

    `e1`, `e2` are two edges of each triangle and `d1`, `d2` the same edges in UV space.
    T follows increasing u (image right) and B decreasing v (image up, since glTF's v runs
    down).  The last value flags triangles whose UVs have no area.
    """
    det = d1[:, 0] * (-d2[:, 1]) - d2[:, 0] * (-d1[:, 1])
    flat = np.abs(det) < 1e-14
    det = np.where(flat, 1.0, det)
    T = (e1 * (-d2[:, 1:2]) - e2 * (-d1[:, 1:2])) / det[:, None]
    B = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    return T, B, flat


def apply_normal_map(N, T, B, texel):
    """Shading normals: `texel` (0..255 RGB of a normal map: +X right, +Y up, +Z out) turned
    into space with the frame (T, B, N), orthonormalised around the smooth normal N."""
    n = texel / 255.0 * 2.0 - 1.0
    tangent = _unit(T - N * np.einsum("ij,ij->i", N, T)[:, None])
    bitangent = np.cross(N, tangent)
    bitangent = bitangent * np.sign(np.einsum("ij,ij->i", bitangent, B))[:, None]
    return _unit(n[:, 0:1] * tangent + n[:, 1:2] * bitangent + n[:, 2:3] * N)


def _soft_shadows(objects, to_light, samples: int = 8, spread: float = 4.0) -> np.ndarray:
    """Share of the key light reaching every vertex of every object.  A handful of directions
    within a small cone stand in for a light of some size, which softens the edges."""
    every = np.concatenate([o["positions"] for o in objects]).astype(np.float32)
    normals = np.concatenate([o["normals"] for o in objects]).astype(np.float32)
    edges = np.concatenate([np.linalg.norm(o["positions"][o["triangles"][::7, 1]] - o["positions"][o["triangles"][::7, 0]], axis=1) for o in objects])
    pixel = 1.3 * float(np.median(edges))  # depth-map texel: a little more than the spacing of vertices
    helper = np.array([1.0, 0.0, 0.0]) if abs(to_light[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    a = _unit(np.cross(to_light, helper))
    b = np.cross(to_light, a)
    lit = np.zeros(len(every), np.float32)
    for j in range(samples):
        r, angle = np.tan(np.radians(spread)) * np.sqrt((j + 0.5) / samples), j * 2.399963229728653
        d = _unit(to_light + r * (np.cos(angle) * a + np.sin(angle) * b))
        lit += visibility(every, np.abs(normals @ d.astype(np.float32)), d, pixel)
    return lit / samples


def draw(objects, cam: Camera, *, supersample: int = 2, key=(-0.50, 0.67, 0.55), key_color=(2.6, 2.45, 2.2),
         exposure: float = 0.66):
    """Draw the objects with one shadowed key light and a soft ambient.  Returns premultiplied
    colour (H, W, 3) and coverage (H, W), like `render.render`."""
    ss = int(supersample)
    W, H = cam.width * ss, cam.height * ss
    focal = 0.5 * H / np.tan(0.5 * np.radians(cam.fov_y))
    cx, cy = 0.5 * (W - 1), 0.5 * (H - 1)
    R, eye = cam.rotation(), np.asarray(cam.eye, np.float64)
    to_light = _unit(np.asarray(key, np.float64))
    key_color = np.asarray(key_color)

    lit_all = _soft_shadows(objects, to_light)  # once for the whole model, at the vertices
    start = 0

    zbuf = np.full(W * H, np.inf, np.float32)
    image = np.zeros((W * H, 3), np.float32)
    for o in objects:
        pos, nrm, uv, tri = o["positions"], o["normals"], o["uvs"], o["triangles"]
        lit = lit_all[start : start + len(pos)]
        start += len(pos)
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        e1, e2 = p1 - p0, p2 - p0
        face = np.cross(e1, e2)
        centre = (p0 + p1 + p2) / 3.0
        depth = (centre - eye) @ R[2]
        seen = (np.einsum("ij,ij->i", face, eye - centre) > 0.0) & (depth > 1e-4)  # front faces only
        if not seen.any():
            continue
        tri, p0, e1, e2, depth = tri[seen], p0[seen], e1[seen], e2[seen], depth[seen]
        T, B, flat = tangent_frames(e1, e2, uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]])

        step = 0.8 * depth / focal  # about one sample per pixel and a bit
        longest = np.sqrt(np.maximum.reduce([(e1 * e1).sum(1), (e2 * e2).sum(1), ((e2 - e1) ** 2).sum(1)]))
        m = np.clip(np.ceil(longest / step), 1, 40).astype(int)
        for k in np.unique(m):
            sel = np.flatnonzero(m == k)
            bary = _pattern(k)
            for lo in range(0, len(sel), max(1, 400_000 // len(bary))):
                s = sel[lo : lo + max(1, 400_000 // len(bary))]
                b1, b2 = bary[None, :, 0:1], bary[None, :, 1:2]
                b0 = 1.0 - b1 - b2
                t = tri[s]

                def blend(values):
                    return (b0 * values[t[:, 0]][:, None] + b1 * values[t[:, 1]][:, None] + b2 * values[t[:, 2]][:, None]).reshape(-1, values.shape[-1])

                P = (p0[s][:, None] + b1 * e1[s][:, None] + b2 * e2[s][:, None]).reshape(-1, 3)
                N = _unit(blend(nrm))
                st = blend(uv)
                shadow = blend(lit[:, None])[:, 0]
                tex = o["color"]
                col_i = np.clip((st[:, 0] * tex.shape[1]).astype(int), 0, tex.shape[1] - 1)
                row_i = np.clip((st[:, 1] * tex.shape[0]).astype(int), 0, tex.shape[0] - 1)
                albedo = (tex[row_i, col_i] / 255.0) ** 2.2
                if o["normal_map"] is not None:
                    bumped = apply_normal_map(N, np.repeat(T[s], len(bary), axis=0), np.repeat(B[s], len(bary), axis=0),
                                              o["normal_map"][row_i, col_i])
                    N = np.where(np.repeat(flat[s], len(bary))[:, None], N, bumped)
                to_eye = _unit(eye - P)
                diffuse = np.maximum(N @ to_light, 0.0) * shadow
                ambient = 0.42 + 0.22 * N[:, 1]
                shine = 2.0 / max(o["roughness"], 0.05) ** 2
                gloss = 0.5 * (1.0 - o["roughness"]) ** 2 * np.clip(np.einsum("ij,ij->i", N, _unit(to_eye + to_light)), 0, 1) ** shine * shadow
                light = albedo * (ambient[:, None] + diffuse[:, None] * key_color / np.pi * 1.6) + gloss[:, None] * key_color / np.pi
                shown = np.clip(light * exposure, 0.0, 1.0) ** (1.0 / 2.2)

                pc = (P - eye) @ R.T
                z = pc[:, 2].astype(np.float32)
                fx, fy = focal * pc[:, 0] / pc[:, 2] + cx - 0.5, focal * pc[:, 1] / pc[:, 2] + cy - 0.5
                ix, iy = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
                targets = []
                for oy in (0, 1):
                    for ox in (0, 1):
                        inside = (ix + ox >= 0) & (ix + ox < W) & (iy + oy >= 0) & (iy + oy < H)
                        pix = (iy[inside] + oy) * W + ix[inside] + ox
                        np.minimum.at(zbuf, pix, z[inside])
                        targets.append((pix, inside))
                for pix, inside in targets:
                    win = z[inside] <= zbuf[pix]
                    image[pix[win]] = shown[inside][win]

    cover = np.isfinite(zbuf).astype(np.float32).reshape(H, W)
    image = image.reshape(H, W, 3) * cover[..., None]
    if ss > 1:
        image = image.reshape(cam.height, ss, cam.width, ss, 3).mean(axis=(1, 3))
        cover = cover.reshape(cam.height, ss, cam.width, ss).mean(axis=(1, 3))
    return image, cover
