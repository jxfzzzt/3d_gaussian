import json
import struct

import numpy as np
import pytest

from gsflower import lily, mesh, meshview
from gsflower.parts import Patch


@pytest.fixture(scope="module")
def built():
    parts, _ = lily.design(seed=3)
    return [mesh.mesh_part(part, detail=0.3, texture=256) for part in parts]


def welded(m):
    """Triangles with vertices at the same place merged: the solid behind the UV seams."""
    _, index = np.unique(np.round(m.positions, 6), axis=0, return_inverse=True)
    return index.reshape(-1)[m.triangles]


def test_every_part_is_a_closed_solid_facing_outwards(built):
    assert len(built) == 42
    for m in built:
        tri = welded(m)
        assert (tri[:, 0] != tri[:, 1]).all() and (tri[:, 1] != tri[:, 2]).all() and (tri[:, 0] != tri[:, 2]).all(), m.name
        # watertight and consistently wound: every directed edge is matched by its reverse, once
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        forward = set(map(tuple, edges))
        assert len(forward) == len(edges), f"{m.name}: an edge is used twice in the same direction"
        assert forward == set(map(tuple, edges[:, ::-1])), f"{m.name}: open edges"
        # outward: positive volume, and vertex normals on the same side as the faces
        p0, p1, p2 = (m.positions[m.triangles[:, k]] for k in range(3))
        assert np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0 > 0, m.name
        face = np.cross(p1 - p0, p2 - p0)
        agree = np.einsum("ij,ij->i", face, m.normals[m.triangles].sum(axis=1)) > 0
        assert agree.mean() > 0.995, f"{m.name}: {1 - agree.mean():.1%} of faces disagree with their normals"


def test_attributes_are_sane(built):
    for m in built:
        assert np.isfinite(m.positions).all() and np.isfinite(m.normals).all(), m.name
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1.0, atol=1e-6), m.name
        assert m.uvs.min() >= 0.0 and m.uvs.max() <= 1.0, m.name
        assert m.triangles.max() < len(m.positions)
        assert m.color.dtype == np.uint8 and m.color.shape[2] == 3
    with_relief = {m.name.rsplit("_", 1)[0] for m in built if m.normal_map is not None}
    assert with_relief == {"tepal_inner", "tepal_outer", "leaf", "anther"}


def test_mesh_is_the_same_individual_as_the_gaussians(built):
    """Both outputs come from one description: every Gaussian must sit on the mesh's surface,
    and that must hold whatever the sampling density (quality is density, never shape)."""
    vertices = np.concatenate([m.positions for m in built]).astype(np.float32)
    for quality in (0.12, 0.24):
        model, _, _ = lily.build(quality=quality, seed=3)
        probe = model.xyz[np.random.default_rng(0).choice(len(model), 1500, replace=False)]
        gap = np.concatenate([
            np.sqrt(((chunk[:, None, :] - vertices[None, :, :]) ** 2).sum(-1).min(axis=1)) for chunk in np.array_split(probe, 30)
        ])
        # vertices are ~2 mm apart at this detail, so "on the surface" means within a cell or so
        assert np.percentile(gap, 99) < 2.5 and gap.max() < 5.0, (quality, np.percentile(gap, 99), gap.max())
    other, _, _ = lily.build(quality=0.12, seed=4)  # another individual does not fit this mesh
    probe = other.xyz[np.random.default_rng(0).choice(len(other), 1500, replace=False)]
    gap = np.sqrt(((probe[:, None, :] - vertices[None, ::4, :]) ** 2).sum(-1).min(axis=1))
    assert np.percentile(gap, 99) > 8.0


def test_glb_file_structure(built, tmp_path):
    path = mesh.write_glb(tmp_path / "lily.glb", built, views={"plant": {"center": [0, 0.2, 0], "radius": 0.3}})
    raw = path.read_bytes()
    magic, version, total = struct.unpack_from("<4sII", raw, 0)
    assert (magic, version, total) == (b"glTF", 2, len(raw))
    n_json, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON" and n_json % 4 == 0
    doc = json.loads(raw[20 : 20 + n_json])
    n_bin, kind = struct.unpack_from("<I4s", raw, 20 + n_json)
    assert kind == b"BIN\0" and n_bin % 4 == 0 and doc["buffers"] == [{"byteLength": n_bin}]
    assert 28 + n_json + n_bin == len(raw)
    for bv in doc["bufferViews"]:
        assert bv["byteOffset"] % 4 == 0 and bv["byteOffset"] + bv["byteLength"] <= n_bin
    assert len(doc["meshes"]) == len(doc["materials"]) == 42
    assert {n["name"] for n in doc["nodes"] if "children" in n} == {"Lily", "Stem", "Flower", "Buds", "Leaves"}
    for gl in doc["meshes"]:
        prim = gl["primitives"][0]
        position = doc["accessors"][prim["attributes"]["POSITION"]]
        assert position["type"] == "VEC3" and len(position["min"]) == len(position["max"]) == 3
        assert doc["accessors"][prim["indices"]]["count"] % 3 == 0

    objects, extras = meshview.read_glb(path)
    assert extras["views"]["plant"]["radius"] == 0.3
    by_name = {m.name: m for m in built}
    for o in objects:
        m = by_name[o["name"]]
        # back in the file's frame: metres, y up, and exactly the triangles that went in
        assert np.allclose(o["positions"], m.positions @ mesh.TO_GLTF.T * mesh.METRE, atol=1e-6)
        assert np.array_equal(o["triangles"], m.triangles)
        assert o["color"].shape == m.color.shape and (o["normal_map"] is None) == (m.normal_map is None)
        assert abs(o["color"].astype(int) - m.color.astype(int)).mean() < 6  # JPEG, not garbage
        if m.normal_map is not None:
            assert np.array_equal(o["normal_map"], m.normal_map)  # PNG is lossless
    up = np.concatenate([o["positions"] for o in objects])[:, 1]
    assert abs(up.min()) < 0.003 and 0.38 < up.max() < 0.48  # stands on the ground, y up, in metres


@pytest.mark.parametrize("mirrored", [False, True])
def test_normal_map_reproduces_the_relief(mirrored):
    """Bake a bump into a normal map, then decode it the way a renderer would (tangent frame
    from the UVs) and compare with the true normal of the bumped surface."""
    sign = -1.0 if mirrored else 1.0

    def position(u, v):  # a sheared, tilted, unevenly stretched plane, optionally mirrored in u
        x, y = 30.0 * u * sign, 20.0 * v
        return np.stack([x + 0.3 * y, y * sign, 0.2 * x + 0.1 * y], axis=1)

    def height(u, v):
        return 0.8 * np.exp(-(((u - 0.4) * 30.0) ** 2 + ((v - 0.55) * 20.0) ** 2) / 9.0) + 0.1 * np.sin(40.0 * u)

    patch = Patch(position, lambda u, v: np.full((len(u), 3), 0.5), 24, 16, height=height, texels=(512, 512))
    P, N, par, tri = mesh.tessellate(patch)
    _, normal_map = mesh.bake(patch, 512, 512)
    uv = np.stack([(mesh.MARGIN + par[:, 0] * (512 - 2 * mesh.MARGIN)) / 512, (mesh.MARGIN + par[:, 1] * (512 - 2 * mesh.MARGIN)) / 512], 1)

    p0 = P[tri[:, 0]]
    e1, e2 = P[tri[:, 1]] - p0, P[tri[:, 2]] - p0
    T, B, flat = meshview.tangent_frames(e1, e2, uv[tri[:, 1]] - uv[tri[:, 0]], uv[tri[:, 2]] - uv[tri[:, 0]])
    assert not flat.any()
    centre_uv = uv[tri].mean(axis=1)
    texel = normal_map[np.clip((centre_uv[:, 1] * 512).astype(int), 0, 511), np.clip((centre_uv[:, 0] * 512).astype(int), 0, 511)]
    decoded = meshview.apply_normal_map(N[tri].mean(axis=1) / np.linalg.norm(N[tri].mean(axis=1), axis=1, keepdims=True), T, B, texel)

    # the truth: normal of position + height * normal, by finite differences in (u, v)
    u, v = par[tri][:, :, 0].mean(axis=1), par[tri][:, :, 1].mean(axis=1)
    flat_normal = N[0]

    def bumped(u, v):
        return position(u, v) + height(u, v)[:, None] * flat_normal

    h = 1e-4
    truth = np.cross(bumped(u + h, v) - bumped(u - h, v), bumped(u, v + h) - bumped(u, v - h))
    truth /= np.linalg.norm(truth, axis=1, keepdims=True)
    assert (truth @ flat_normal).min() > 0  # same side as the mesh's normals
    inner = (u > 0.05) & (u < 0.95) & (v > 0.05) & (v < 0.95)
    error = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", decoded, truth), -1, 1)))[inner]
    tilt = np.degrees(np.arccos(np.clip(truth @ flat_normal, -1, 1)))[inner]
    assert tilt.max() > 15  # the bump is a real one
    assert error.max() < 2.5 and error.mean() < 0.6, (error.max(), error.mean())
