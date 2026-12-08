import numpy as np
import pytest

from gsflower import cli, lily
from gsflower.cloud import GaussianCloud
from gsflower.render import orbit, render


@pytest.fixture(scope="module")
def built():
    return cli.build_cloud(quality=0.12, seed=3, degree=1, up="-y", unit=0.01, log=lambda message: None)


def test_model_is_well_formed():
    model, anchors, counts = lily.build(quality=0.12, seed=3)
    assert sum(counts.values()) == len(model) > 10_000
    assert set(counts) == {"flower", "buds", "stem", "leaves"}
    for name in ("xyz", "axes", "scale", "albedo", "albedo_back", "normal"):
        assert np.isfinite(getattr(model, name)).all(), name
    assert np.allclose(np.linalg.det(model.axes.astype(np.float64)), 1.0, atol=1e-4)
    assert np.allclose(np.linalg.norm(model.normal, axis=1), 1.0, atol=1e-4)
    assert model.scale.min() > 0 and model.albedo.min() >= 0
    # surface Gaussians are flat discs of about the sample spacing, never stray giants
    assert model.scale.max() < 6.0
    # the plant stands on the origin and is about as tall as a real stem of lilies
    assert abs(model.xyz[:, 2].min()) < 2.0 and 380 < model.xyz[:, 2].max() < 480
    assert set(anchors) >= {"plant", "flower", "heart"}


def test_same_seed_same_flower():
    a = lily.build(quality=0.1, seed=11)[0]
    b = lily.build(quality=0.1, seed=11)[0]
    c = lily.build(quality=0.1, seed=12)[0]
    assert np.array_equal(a.xyz, b.xyz) and np.array_equal(a.albedo, b.albedo)
    assert len(a) != len(c) or not np.array_equal(a.xyz, c.xyz)


def test_export_frame_and_file(built, tmp_path):
    cloud, meta = built
    assert cloud.degree == 1 and meta["up"] == [0, -1, 0]
    assert np.isfinite(cloud.sh).all()
    # y points down in the exported file: the top of the plant has the most negative y
    assert cloud.xyz[:, 1].min() < -3.8 and cloud.xyz[:, 1].max() < 0.05
    back = GaussianCloud.load_ply(cloud.save_ply(tmp_path / "lily.ply"))
    assert len(back) == len(cloud) and np.allclose(back.xyz, cloud.xyz)


def test_the_flower_faces_the_default_camera(built):
    cloud, meta = built
    view = meta["views"]["flower"]

    def picture(azimuth):
        cam = orbit(view["center"], view["radius"] / np.sin(np.radians(15)), azimuth, 12.0, up=meta["up"],
                    front=meta["front"], fov_y=30.0, width=160, height=160)
        return render(cloud, cam)

    front, cover = picture(0.0)
    behind, _ = picture(180.0)
    assert 0.15 < cover.mean() < 0.8  # the flower fills a good part of the frame
    redness = lambda img: float((img[..., 0] - img[..., 1]).sum())  # noqa: E731
    assert redness(front) > 1.5 * redness(behind)  # crimson faces in front, pale backs behind
