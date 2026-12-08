import numpy as np
import pytest

from gsflower import sampling, sh, shading
from gsflower.cloud import GaussianCloud, quat_to_rotmat, rotmat_to_quat
from gsflower.render import Camera, render
from gsflower.splats import Splats


def random_rotations(n, seed=0):
    q = np.random.default_rng(seed).normal(size=(n, 4))
    return quat_to_rotmat(q)


def one_gaussian(xyz, scale, color, opacity=0.8):
    """Clouds of view-independent Gaussians (degree 0) with the given colours."""
    xyz = np.atleast_2d(np.asarray(xyz, np.float32))
    n = len(xyz)
    coef = (np.atleast_2d(np.asarray(color, np.float32)) - 0.5) / sh.C0
    return GaussianCloud(
        xyz=xyz,
        scale=np.broadcast_to(np.asarray(scale, np.float32), (n, 3)).copy(),
        quat=np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        opacity=np.broadcast_to(np.asarray(opacity, np.float32), (n,)).copy(),
        sh=coef[:, None, :],
    )


def test_quaternion_round_trip():
    R = random_rotations(500)
    assert np.allclose(np.linalg.det(R), 1.0)
    assert np.allclose(quat_to_rotmat(rotmat_to_quat(R)), R, atol=1e-9)
    # rotations by 180 degrees, where the trace formula alone breaks down
    half_turns = np.array([np.diag(d) for d in ([1, -1, -1], [-1, 1, -1], [-1, -1, 1])], float)
    assert np.allclose(quat_to_rotmat(rotmat_to_quat(half_turns)), half_turns, atol=1e-9)


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_ply_round_trip(tmp_path, degree):
    rng = np.random.default_rng(1)
    n, k = 200, (degree + 1) ** 2
    cloud = GaussianCloud(
        xyz=rng.normal(size=(n, 3)).astype(np.float32),
        scale=rng.uniform(0.01, 0.5, (n, 3)).astype(np.float32),
        quat=rotmat_to_quat(random_rotations(n)).astype(np.float32),
        opacity=rng.uniform(0.05, 0.98, n).astype(np.float32),
        sh=rng.normal(size=(n, k, 3)).astype(np.float32),
    )
    path = cloud.save_ply(tmp_path / "c.ply")
    header = path.read_bytes().split(b"end_header\n")[0].decode()
    assert header.count("property float") == 17 + 3 * (k - 1)
    assert "property float f_dc_0" in header and "property float rot_3" in header
    assert path.stat().st_size == len(header) + len("end_header\n") + n * 4 * (17 + 3 * (k - 1))
    back = GaussianCloud.load_ply(path)
    assert back.degree == degree
    for name in ("xyz", "scale", "opacity", "sh"):
        assert np.allclose(getattr(back, name), getattr(cloud, name), rtol=1e-5, atol=1e-6), name
    assert np.allclose(np.abs(np.sum(back.quat * cloud.quat, axis=1)), 1.0, atol=1e-5)


def test_sh_basis_is_orthonormal_up_to_sign():
    dirs = sampling.fibonacci_sphere(20000)
    B = sh.basis(dirs, 3)
    gram = 4 * np.pi * (B.T @ B) / len(dirs)
    assert np.allclose(gram, np.eye(16), atol=2e-3)


def test_sh_evaluate_matches_reference_formula():
    rng = np.random.default_rng(2)
    coefs = rng.normal(size=(5, 4, 3)).astype(np.float32) * 0.2
    d = sampling.fibonacci_sphere(5)
    x, y, z = d[:, 0:1], d[:, 1:2], d[:, 2:3]
    expect = sh.C0 * coefs[:, 0] - sh.C1 * y * coefs[:, 1] + sh.C1 * z * coefs[:, 2] - sh.C1 * x * coefs[:, 3] + 0.5
    assert np.allclose(sh.evaluate(coefs, d), np.maximum(expect, 0), atol=1e-6)


def test_surface_gaussians_follow_the_jacobian():
    rng = np.random.default_rng(3)
    uv = rng.uniform(-1, 1, (50, 2))
    # a plane stretched 2x along u and sheared: the normal stays +z, the area doubles
    p, axes, scale = sampling.surface(lambda u, v: np.stack([2 * u + 0.5 * v, v, 0 * u], 1), uv, 0.1, sigma=1.0, flat=0.1)
    assert np.allclose(axes[:, :, 2], [0, 0, 1], atol=1e-7)
    assert np.allclose(np.linalg.det(axes), 1.0)
    assert np.allclose(scale[:, 0] * scale[:, 1], 2 * 0.1**2, rtol=1e-6)
    # the covariance must equal J J^T * spacing^2
    J = np.array([[2, 0.5], [0, 1], [0, 0]])
    cov = np.einsum("nij,nj,nkj->nik", axes[:, :, :2], scale[:, :2] ** 2, axes[:, :, :2])
    assert np.allclose(cov, 0.01 * J @ J.T, atol=1e-9)


def test_blob_on_a_sphere():
    p, axes, scale, q = sampling.blob(lambda q: 3.0 * q, 4000, sigma=1.0)
    assert np.allclose(np.linalg.norm(p, axis=1), 3.0)
    assert np.allclose(axes[:, :, 2], q, atol=1e-4)  # outward normals
    spacing = 3.0 * np.sqrt(4 * np.pi / 4000)
    assert np.allclose(scale[:, :2], spacing, rtol=2e-2)


def test_tube_normals_point_outwards():
    curve = sampling.Curve.bezier((0, 0, 0), (0, 0, 10), (5, 0, 20), (15, 0, 25))
    p, axes, scale, s, theta = sampling.tube(curve, lambda s, th: 1.5 + 0 * s, 0.2, np.random.default_rng(4))
    centre = curve.at(s)[0]
    radial = (p - centre) / np.linalg.norm(p - centre, axis=1, keepdims=True)
    assert np.allclose(np.linalg.norm(p - centre, axis=1), 1.5, atol=1e-6)
    assert np.all(np.einsum("ij,ij->i", axes[:, :, 2], radial) > 0.99)


def camera(size=65, fov=40.0):
    return Camera(eye=np.array([0.0, 0.0, -5.0]), target=np.zeros(3), up=np.array([0.0, -1.0, 0.0]), fov_y=fov, width=size, height=size)


def test_render_single_gaussian_profile():
    cam = camera()
    sigma, opacity = 0.2, 0.8
    color, cover = render(one_gaussian([0, 0, 0], sigma, [1.0, 0.5, 0.25], opacity), cam)
    focal = 0.5 * cam.height / np.tan(np.radians(cam.fov_y) / 2)
    var = (sigma * focal / 5.0) ** 2 + 0.3
    yy, xx = np.mgrid[0:65, 0:65] - 32.0
    expect = opacity * np.exp(-0.5 * (xx**2 + yy**2) / var)
    expect[expect < 1 / 255] = 0
    assert np.allclose(cover, expect, atol=2e-4)
    assert np.allclose(color, expect[..., None] * np.array([1.0, 0.5, 0.25]), atol=2e-4)


def test_render_blends_front_to_back():
    cam = camera()
    cloud = one_gaussian([[0, 0, 1.0], [0, 0, 0.0]], 0.3, [[0, 0, 1], [1, 0, 0]], [0.6, 0.5])  # red is nearer
    color, cover = render(cloud, cam)
    red, blue = 0.5, 0.6
    focal = 0.5 * 65 / np.tan(np.radians(20))
    # centre pixel: both Gaussians peak there
    assert np.allclose(color[32, 32], [red, 0, (1 - red) * blue], atol=2e-4)
    assert np.isclose(cover[32, 32], 1 - (1 - red) * (1 - blue), atol=2e-4)
    # tiny chunks must give the same picture as one big chunk
    again, _ = render(cloud, cam, budget=50)
    assert np.allclose(again, color, atol=1e-6)
    assert focal > 0


def test_render_supersampling_keeps_energy():
    cam = camera()
    cloud = one_gaussian([0.3, -0.2, 0], 0.25, [0.9, 0.9, 0.9], 0.9)
    _, c1 = render(cloud, cam)
    _, c2 = render(cloud, cam, supersample=3)
    assert abs(c1.sum() - c2.sum()) / c1.sum() < 0.03


def test_visibility_under_a_roof():
    rng = np.random.default_rng(5)
    floor = np.concatenate([rng.uniform(-10, 10, (20000, 2)), np.zeros((20000, 1))], 1)
    roof = np.concatenate([rng.uniform(-3, 3, (4000, 2)), np.full((4000, 1), 5.0)], 1)
    xyz = np.concatenate([floor, roof]).astype(np.float32)
    vis = shading.visibility(xyz, np.ones(len(xyz), np.float32), (0, 0, 1), pixel=0.5)
    under = np.all(np.abs(floor[:, :2]) < 2.0, axis=1)
    clear = np.any(np.abs(floor[:, :2]) > 4.5, axis=1)
    assert vis[:20000][under].max() == 0.0
    assert vis[:20000][clear].min() == 1.0
    assert vis[20000:].min() == 1.0


def test_bake_shows_each_side_of_a_sheet_in_its_own_colour():
    n = 400
    rng = np.random.default_rng(6)
    xyz = np.concatenate([rng.uniform(-5, 5, (n, 2)), np.zeros((n, 1))], 1)
    axes = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    sheet = Splats.make(xyz, axes, np.full((n, 3), 0.3), albedo=(0.8, 0.1, 0.1), albedo_back=(0.1, 0.1, 0.8), two_sided=True)
    light = shading.Lighting(lights=[shading.DirectionalLight((0, 0, 1), (2, 2, 2))], bounce=0.0)
    coefs = shading.bake(sheet, light, degree=3)
    above = sh.evaluate(coefs, np.tile([0.0, 0.0, -1.0], (n, 1)))  # camera above looks down
    below = sh.evaluate(coefs, np.tile([0.0, 0.0, 1.0], (n, 1)))
    assert np.all(above[:, 0] > above[:, 2] + 0.2)  # red front, lit by the light
    assert np.all(below[:, 2] > below[:, 0])  # blue back
    assert above[:, 0].mean() > below[:, 2].mean()  # and the lit side is the brighter one
