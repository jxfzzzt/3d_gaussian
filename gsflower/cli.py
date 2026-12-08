"""Command line: build the model, look at it, inspect a file.

    python -m gsflower build         [--quality 1.0] [--sh-degree 2] [--out out/lily.ply]
    python -m gsflower render        out/lily.ply --view flower --azimuth 20 --elevation 15
    python -m gsflower turntable     out/lily.ply --frames 72
    python -m gsflower info          out/lily.ply
    python -m gsflower mesh          [--detail 1.0] [--texture 2048] [--out out/lily.glb]
    python -m gsflower preview-mesh  out/lily.glb --view flower
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import lily, mesh, meshview, shading
from .cloud import GaussianCloud, rotmat_to_quat
from .render import backdrop, composite, orbit, render

# How the model's frame (z up, viewer at -y) is turned for export.  "-y" is the convention of
# 3DGS training output (COLMAP: y down, camera looking along +z), which viewers expect.
EXPORT_FRAMES = {
    "-y": {"R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "up": [0, -1, 0], "front": [0, 0, -1]},
    "+y": {"R": [[1, 0, 0], [0, 0, 1], [0, -1, 0]], "up": [0, 1, 0], "front": [0, 0, 1]},
    "+z": {"R": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "up": [0, 0, 1], "front": [0, -1, 0]},
}


def _log(message: str) -> None:
    print(message, flush=True)


def build_cloud(quality: float, seed: int, degree: int, up: str, unit: float, lighting=None, log=_log):
    """Model, light and convert the lily.  Returns the cloud and its description."""
    started = time.time()
    model, anchors, counts = lily.build(quality=quality, seed=seed, log=log)
    log(f"{len(model):,} Gaussians modelled in {time.time() - started:.0f}s; baking light")
    R = np.asarray(EXPORT_FRAMES[up]["R"], np.float64)
    coefs = shading.bake(model, lighting, degree=degree, export_rotation=R, seed=seed, log=log)
    cloud = GaussianCloud(
        xyz=((model.xyz.astype(np.float64) @ R.T) * unit).astype(np.float32),
        scale=(model.scale * unit).astype(np.float32),
        quat=rotmat_to_quat(np.einsum("ij,njk->nik", R, model.axes.astype(np.float64))).astype(np.float32),
        opacity=model.opacity,
        sh=coefs,
        normal=(model.normal.astype(np.float64) @ R.T).astype(np.float32),
    )
    meta = {
        "model": "lily",
        "gaussians": len(cloud),
        "parts": counts,
        "sh_degree": degree,
        "quality": quality,
        "seed": seed,
        "unit_mm": 1.0 / unit,
        "up": EXPORT_FRAMES[up]["up"],
        "front": EXPORT_FRAMES[up]["front"],
        "views": {
            name: {"center": (R @ np.asarray(a["center"]) * unit).tolist(), "radius": a["radius"] * unit}
            for name, a in anchors.items()
        },
    }
    return cloud, meta


def _load(path: Path):
    cloud = GaussianCloud.load_ply(path)
    side = path.with_suffix(".json")
    if side.exists():
        meta = json.loads(side.read_text())
    else:  # any 3DGS file: assume the usual frame and frame the whole thing
        lo, hi = np.percentile(cloud.xyz, 1, axis=0), np.percentile(cloud.xyz, 99, axis=0)
        meta = {"up": [0, -1, 0], "front": [0, 0, -1],
                "views": {"plant": {"center": (0.5 * (lo + hi)).tolist(), "radius": float(0.5 * np.linalg.norm(hi - lo))}}}
    return cloud, meta


def _camera(meta, args, azimuth: float):
    views = meta["views"]
    if args.view not in views:
        sys.exit(f"unknown view {args.view!r}; this file has: {', '.join(views)}")
    view = views[args.view]
    distance = view["radius"] / np.sin(np.radians(args.fov) / 2) / args.zoom
    return orbit(view["center"], distance, azimuth, args.elevation, up=meta["up"], front=meta["front"],
                 fov_y=args.fov, width=args.width or args.size, height=args.size)


def _frame(cloud, meta, args, azimuth: float) -> np.ndarray:
    cam = _camera(meta, args, azimuth)
    color, coverage = render(cloud, cam, supersample=args.ss)
    return composite(color, coverage, backdrop(cam.width, cam.height))


def cmd_build(args) -> None:
    out = Path(args.out)
    cloud, meta = build_cloud(args.quality, args.seed, args.sh_degree, args.up, args.unit)
    cloud.save_ply(out)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    _log(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(cloud):,} Gaussians, SH degree {args.sh_degree})")


def cmd_render(args) -> None:
    from PIL import Image

    cloud, meta = _load(Path(args.ply))
    started = time.time()
    image = _frame(cloud, meta, args, args.azimuth)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out)
    _log(f"wrote {out} ({image.shape[1]}x{image.shape[0]}, {time.time() - started:.1f}s)")


_worker_state: dict = {}


def _worker_init(ply: str) -> None:
    _worker_state["cloud"], _worker_state["meta"] = _load(Path(ply))


def _worker_frame(job):
    args, azimuth = job
    return _frame(_worker_state["cloud"], _worker_state["meta"], args, azimuth)


def cmd_turntable(args) -> None:
    import multiprocessing as mp

    import imageio_ffmpeg

    azimuths = [args.azimuth + 360.0 * i / args.frames for i in range(args.frames)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = (args.width or args.size) // 2 * 2
    args.size, args.width = args.size // 2 * 2, width
    writer = imageio_ffmpeg.write_frames(str(out), (width, args.size), fps=args.fps, quality=8, macro_block_size=2)
    writer.send(None)
    started = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init, initargs=(args.ply,)) as pool:
        for i, image in enumerate(pool.imap(_worker_frame, [(args, a) for a in azimuths])):
            writer.send(np.ascontiguousarray(image).tobytes())
            if (i + 1) % 8 == 0 or i + 1 == args.frames:
                _log(f"  frame {i + 1}/{args.frames} ({time.time() - started:.0f}s)")
    writer.close()
    _log(f"wrote {out}")


def cmd_mesh(args) -> None:
    started = time.time()
    parts, anchors = lily.design(args.seed)
    built = []
    for i, part in enumerate(parts):
        built.append(mesh.mesh_part(part, args.detail, args.texture))
        if (i + 1) % 10 == 0 or i + 1 == len(parts):
            _log(f"  {i + 1}/{len(parts)} parts meshed and textured ({time.time() - started:.0f}s)")
    every = np.concatenate([m.positions for m in built])
    views = {"plant": lily.whole(every.min(axis=0), every.max(axis=0)), **anchors}
    views = {name: {"center": mesh.model_to_gltf(v["center"]), "radius": v["radius"] * mesh.METRE} for name, v in views.items()}
    out = mesh.write_glb(args.out, built, views=views)
    vertices, triangles = sum(len(m.positions) for m in built), sum(len(m.triangles) for m in built)
    maps = sum(1 + (m.normal_map is not None) for m in built)
    _log(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(built)} objects, {vertices:,} vertices, "
         f"{triangles:,} triangles ({triangles // 2:,} quads), {maps} textures")


def cmd_preview_mesh(args) -> None:
    from PIL import Image

    objects, extras = meshview.read_glb(args.glb)
    meta = {"up": [0, 1, 0], "front": [0, 0, 1], "views": extras.get("views", {})}
    if not meta["views"]:
        every = np.concatenate([o["positions"] for o in objects])
        meta["views"] = {"plant": lily.whole(every.min(axis=0), every.max(axis=0))}
        args.view = "plant"
    started = time.time()
    cam = _camera(meta, args, args.azimuth)
    color, coverage = meshview.draw(objects, cam, supersample=args.ss)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(composite(color, coverage, backdrop(cam.width, cam.height))).save(out)
    _log(f"wrote {out} ({cam.width}x{cam.height}, {time.time() - started:.1f}s)")


def cmd_info(args) -> None:
    cloud, meta = _load(Path(args.ply))
    lo, hi = cloud.xyz.min(axis=0), cloud.xyz.max(axis=0)
    _log(f"{len(cloud):,} Gaussians, SH degree {cloud.degree}")
    _log(f"bounds  {np.round(lo, 3).tolist()} .. {np.round(hi, 3).tolist()}")
    _log(f"scale   median {np.median(cloud.scale.max(axis=1)):.5f}, largest {cloud.scale.max():.5f}")
    _log(f"opacity mean {cloud.opacity.mean():.3f}")
    for name, count in meta.get("parts", {}).items():
        _log(f"  {name:8s} {count:,}")
    _log(f"views   {', '.join(meta['views'])}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="gsflower", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="model the lily and write a 3DGS .ply")
    p.add_argument("--out", default="out/lily.ply")
    p.add_argument("--quality", type=float, default=1.0, help="density of Gaussians; their number grows with its square")
    p.add_argument("--sh-degree", type=int, default=2, choices=[0, 1, 2, 3], help="0 = fixed colours; higher keeps view-dependent light")
    p.add_argument("--seed", type=int, default=7, help="another seed grows another individual")
    p.add_argument("--up", default="-y", choices=list(EXPORT_FRAMES), help="world axis that points up in the file")
    p.add_argument("--unit", type=float, default=0.01, help="scene units per millimetre")
    p.set_defaults(run=cmd_build)

    def camera_options(p, what: str = "ply") -> None:
        p.add_argument(what)
        p.add_argument("--view", default="flower", help="named place to look at (see `info`)")
        p.add_argument("--azimuth", type=float, default=0.0)
        p.add_argument("--elevation", type=float, default=12.0)
        p.add_argument("--zoom", type=float, default=1.0)
        p.add_argument("--fov", type=float, default=30.0)
        p.add_argument("--size", type=int, default=1000, help="image height in pixels")
        p.add_argument("--width", type=int, default=0, help="image width (default: square)")
        p.add_argument("--ss", type=int, default=2, help="supersampling factor")

    p = sub.add_parser("render", help="render one picture of a .ply")
    camera_options(p)
    p.add_argument("--out", default="out/render.png")
    p.set_defaults(run=cmd_render)

    p = sub.add_parser("turntable", help="render a full turn as an .mp4")
    camera_options(p)
    p.add_argument("--out", default="out/turntable.mp4")
    p.add_argument("--frames", type=int, default=72)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--workers", type=int, default=2, help="parallel renderers; each holds the whole model in memory")
    p.set_defaults(run=cmd_turntable, size=720, ss=1)

    p = sub.add_parser("mesh", help="model the lily as a polygon mesh and write a .glb for Blender")
    p.add_argument("--out", default="out/lily.glb")
    p.add_argument("--detail", type=float, default=1.0, help="density of polygons; their number grows with its square")
    p.add_argument("--texture", type=int, default=2048, help="size in pixels of the largest textures")
    p.add_argument("--seed", type=int, default=7, help="the same seed gives the same individual as `build`")
    p.set_defaults(run=cmd_mesh)

    p = sub.add_parser("preview-mesh", help="draw a .glb written by `mesh`, read back from the file")
    camera_options(p, "glb")
    p.add_argument("--out", default="out/mesh_preview.png")
    p.set_defaults(run=cmd_preview_mesh)

    p = sub.add_parser("info", help="describe a .ply")
    p.add_argument("ply")
    p.set_defaults(run=cmd_info)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
