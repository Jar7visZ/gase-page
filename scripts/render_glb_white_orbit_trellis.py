#!/usr/bin/env python3
"""
TRELLIS MeshRenderer textured GLB → MP4:

  - composite onto **white** background (color × mask),
  - mesh pose: rigid **Euler** (degrees) applied after centering, **world-fixed order
    Rz·Ry·Rx** → row-vertex multiply ``v @ R.T`` (tips “lying down” meshes, not just spin).
  - **vertical turntable** camera (same as ``render_utils`` yaw about +Z + fixed pitch).

Requires: CUDA, trellis under GASE/TRELLIS (nvdiffrast, etc.).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import imageio
import numpy as np
import torch
import trimesh

# GASE repo layout: .../jiaweizhang/GASE/TRELLIS
SCRIPT_DIR = Path(__file__).resolve().parent
GASE_DIR = SCRIPT_DIR.parent.parent / "GASE"
TRELLIS_DIR = GASE_DIR / "TRELLIS"
if str(TRELLIS_DIR) not in sys.path:
    sys.path.insert(0, str(TRELLIS_DIR))

os.environ.setdefault("SPCONV_ALGO", "native")

from trellis.renderers import MeshRenderer  # noqa: E402
from trellis.representations import MeshExtractResult  # noqa: E402
from trellis.utils import render_utils  # noqa: E402


def _resize_tex(img: np.ndarray, size: int = 4096) -> np.ndarray:
    """Keep sampling cheap for huge baked textures."""
    from PIL import Image

    if img is None:
        return None
    if img.dtype != np.uint8:
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img)
    m = max(pil.size)
    if m > size:
        s = size / m
        pil = pil.resize(
            (max(2, int(pil.width * s)), max(2, int(pil.height * s))),
            Image.LANCZOS,
        )
    return np.asarray(pil.convert("RGBA"))


def _uv_colors(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Per-vertex RGB in [0,1] from texture / vertex color."""
    n = len(mesh.vertices)
    if hasattr(mesh.visual, "uv") and mesh.visual.material is not None:
        mat = mesh.visual.material
        img = getattr(mat, "image", None)
        if img is None and hasattr(mat, "baseColorTexture"):
            img = mat.baseColorTexture
        if img is not None:
            img = np.asarray(img)
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)
            rgba = _resize_tex(img)
            h, w = rgba.shape[0], rgba.shape[1]
            uv = np.asarray(mesh.visual.uv, dtype=np.float64)
            u = np.clip(uv[:, 0], 0, 1)
            for v_flip in (False, True):
                v_raw = np.clip(uv[:, 1], 0, 1)
                v_coord = 1.0 - v_raw if v_flip else v_raw
                xi = (u * (w - 1)).astype(np.int32)
                yi = (v_coord * (h - 1)).astype(np.int32)
                rgb = rgba[yi, xi, :3].astype(np.float32) / 255.0
                if rgb.std() > 1e-4 or v_flip:
                    return rgb
            return rgb
    if mesh.visual.kind == "vertex" and mesh.visual.vertex_colors is not None:
        vc = np.asarray(mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
        return vc
    return np.full((n, 3), 0.72, dtype=np.float32)


def _rot_mat_axis(axis: str, deg: float) -> np.ndarray:
    """Right-handed rotation (degrees); +X rotates Y→Z, etc."""
    if abs(deg) < 1e-12:
        return np.eye(3, dtype=np.float32)
    rad = float(np.deg2rad(float(deg)))
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    if axis.lower() == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)
    if axis.lower() == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)
    if axis.lower() == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    raise ValueError(axis)


def _euler_xyz_combined_deg(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Combined R = Rz @ Ry @ Rx (applied to column vectors; rows use ``v @ R.T``)."""
    Rx = _rot_mat_axis("x", rx_deg)
    Ry = _rot_mat_axis("y", ry_deg)
    Rz = _rot_mat_axis("z", rz_deg)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _apply_mesh_euler_xyz_deg(
    verts: np.ndarray,
    vn: np.ndarray,
    rx_deg: float,
    ry_deg: float,
    rz_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate mesh (and normals) in world-fixed X→Y→Z order."""
    if max(abs(rx_deg), abs(ry_deg), abs(rz_deg)) < 1e-9:
        return verts, vn
    R = _euler_xyz_combined_deg(rx_deg, ry_deg, rz_deg)
    verts_f = verts.astype(np.float32)
    vn_f = vn.astype(np.float32)
    verts_new = verts_f @ R.T
    vn_new = vn_f @ R.T
    vn_new = vn_new / (np.linalg.norm(vn_new, axis=1, keepdims=True) + 1e-8)
    return verts_new.astype(np.float32), vn_new.astype(np.float32)


def _normalized_mesh_arrays(
    mesh: trimesh.Trimesh,
    *,
    extent_divisor: float,
    mesh_rx_deg: float = 90.0,
    mesh_ry_deg: float = 0.0,
    mesh_rz_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center, Euler XYZ tilt/spin (deg), uniform scale; UV + packed normals."""
    if hasattr(mesh, "merge_vertices"):
        mesh.merge_vertices()
    verts = mesh.vertices.astype(np.float32)
    c = (verts.min(0) + verts.max(0)) * 0.5
    verts = verts - c

    vn = mesh.vertex_normals.astype(np.float32)
    vn = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-8)
    verts, vn = _apply_mesh_euler_xyz_deg(verts, vn, mesh_rx_deg, mesh_ry_deg, mesh_rz_deg)

    extent = np.abs(verts).max()
    if extent > 1e-8:
        verts /= extent * extent_divisor

    rgb = _uv_colors(mesh)
    if rgb is None:
        rgb = np.full((len(verts), 3), 0.7, dtype=np.float32)
    attrs = np.concatenate([rgb, vn * 0.5 + 0.5], axis=1).astype(np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    return verts, faces, attrs


def _to_mer(verts: np.ndarray, faces: np.ndarray, attrs: np.ndarray) -> MeshExtractResult:
    v_t = torch.from_numpy(verts).float().cuda().contiguous()
    f_t = torch.from_numpy(faces.astype(np.int64)).int().cuda().contiguous()
    va = torch.from_numpy(attrs).float().cuda().contiguous()
    return MeshExtractResult(v_t, f_t, va)


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    scene = trimesh.load(str(path), force="scene")
    if isinstance(scene, trimesh.Scene):
        geoms = list(scene.geometry.values())
        if not geoms:
            raise ValueError(f"Empty scene: {path}")
        mesh = trimesh.util.concatenate(geoms)
    else:
        mesh = scene
    return mesh


def _turntable_extrinsics_intrinsics(
    num_frames: int,
    r: float,
    fov_deg: float,
    pitch: float = 0.32,
):
    """
    Camera on horizontal circle (yaw about +Z) with fixed elevation — matches GASE preview look.
    pitch in radians-like parameter as in render_utils (see trellis.utils.render_utils).
    """
    yaws = torch.linspace(0, 2 * 3.1415, num_frames)
    pitch_list = [float(pitch)] * num_frames
    return render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(
        yaws.tolist(), pitch_list, r, fov_deg
    )


def _composite_render(
    renderer: MeshRenderer,
    mer: MeshExtractResult,
    extr: torch.Tensor,
    intr: torch.Tensor,
    white: torch.Tensor,
) -> np.ndarray:
    res = renderer.render(
        mer, extr.squeeze(0), intr.squeeze(0), return_types=["color", "mask"]
    )
    c = res["color"].clamp(0, 1)
    m = res["mask"]
    if m.dim() == 3 and m.shape[0] == 1:
        m = m[0]
    elif m.dim() == 3:
        m = m.mean(0)
    m = m.clamp(0, 1).unsqueeze(0).expand(3, -1, -1)
    comp = c * m + white[:, None, None] * (1 - m)
    return (
        (comp.detach().cpu().numpy().transpose(1, 2, 0) * 255.0).clip(0, 255).astype(np.uint8)
    )


def _compose_panels_and_label_row(
    panel_rgbs: list[np.ndarray],
    labels_under: list[str],
    *,
    gap: int,
    corner_radius: int,
    label_band_h: int,
    caption_color: tuple[int, int, int],
    caption_font_px: int,
    font_file: Path | None,
):
    """Stitch panels + optional rounded white mask; labels under each panel (no border stroke)."""
    from PIL import Image, ImageDraw, ImageFont

    pw = panel_rgbs[0].shape[1]
    ph = panel_rgbs[0].shape[0]
    n = len(panel_rgbs)
    total_w = n * pw + (n - 1) * gap
    canvas = Image.new("RGB", (total_w, ph + label_band_h), (255, 255, 255))

    try:
        if font_file and font_file.is_file():
            font = ImageFont.truetype(str(font_file), caption_font_px)
        else:
            font = ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()

    draw = ImageDraw.Draw(canvas)

    cx = 0
    for i, tile in enumerate(panel_rgbs):
        pil_tile = Image.fromarray(tile).convert("RGB").resize((pw, ph), Image.LANCZOS)
        subt = pil_tile.convert("RGBA")
        mask = Image.new("L", (pw, ph), 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=corner_radius, fill=255)
        bg = Image.new("RGB", (pw, ph), (255, 255, 255))
        bg.paste(subt, (0, 0), mask)
        canvas.paste(bg, (cx, 0))

        if i < len(labels_under):
            lab = labels_under[i]
            try:
                bb = draw.textbbox((0, 0), lab, font=font)
                tw = bb[2] - bb[0]
                ty = ph + max(18, label_band_h // 2 - (bb[3] - bb[1]) // 2 - 12)
                tx = cx + (pw // 2) - (tw // 2) - bb[0]
                draw.text((tx, ty), lab, fill=caption_color, font=font)
            except (TypeError, ValueError):
                pass
        cx += pw + gap

    return np.asarray(canvas)


def render_glbs_white_orbit_mp4(
    glb_paths: list[Path],
    out_mp4: Path,
    *,
    num_frames: int = 90,
    resolution: int = 640,
    ssaa: int = 1,
    fps: int = 30,
    r: float = 3.25,
    fov: float = 40.0,
    extent_divisor: float = 2.12,
    labels_under: list[str] | None = None,
    label_font_path: Path | None = None,
    mesh_rx_deg: float = 90.0,
    mesh_ry_deg: float = 0.0,
    mesh_rz_deg: float = 0.0,
) -> None:
    """Render ≥1 textured GLBs. Multiple paths → triple strip with separate panels."""
    if not glb_paths:
        raise ValueError("glb_paths must be non-empty")
    print(
        "[white-orbit] mesh euler (deg, Rz·Ry·Rx):",
        f"RX={mesh_rx_deg:g} RY={mesh_ry_deg:g} RZ={mesh_rz_deg:g}",
        "→",
        out_mp4.name,
    )
    meshes: list[MeshExtractResult] = []
    for p in glb_paths:
        tm = _load_trimesh(p)
        v, f, a = _normalized_mesh_arrays(
            tm,
            extent_divisor=extent_divisor,
            mesh_rx_deg=mesh_rx_deg,
            mesh_ry_deg=mesh_ry_deg,
            mesh_rz_deg=mesh_rz_deg,
        )
        meshes.append(_to_mer(v, f, a))

    labels_under = labels_under or []
    if len(glb_paths) > 1:
        gap = max(26, resolution // 20)
        label_band_h = max(72, resolution // 8)
        if len(labels_under) != len(glb_paths):
            labels_under = (labels_under + [""] * len(glb_paths))[: len(glb_paths)]

    extrinsics, intrinsics = _turntable_extrinsics_intrinsics(num_frames, r, fov)

    renderer = MeshRenderer(
        {
            "resolution": resolution,
            "near": 1,
            "far": 100,
            "ssaa": ssaa,
        },
        device="cuda",
    )
    white = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")

    frames_uint8: list[np.ndarray] = []
    caption_rgb = (71, 85, 105)

    for extr, intr in zip(extrinsics, intrinsics):
        row_rgb: list[np.ndarray] = []
        for mer in meshes:
            row_rgb.append(_composite_render(renderer, mer, extr, intr, white))

        if len(row_rgb) == 1:
            img = row_rgb[0]
        else:
            img = _compose_panels_and_label_row(
                row_rgb,
                labels_under,
                gap=gap,
                corner_radius=max(22, resolution // 18),
                label_band_h=label_band_h,
                caption_color=caption_rgb,
                caption_font_px=max(34, resolution // 16),
                font_file=label_font_path,
            )
        frames_uint8.append(img)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), frames_uint8, fps=fps)


def render_glb_white_orbit_mp4(
    glb_path: Path,
    out_mp4: Path,
    *,
    num_frames: int = 90,
    resolution: int = 640,
    ssaa: int = 1,
    fps: int = 30,
    r: float = 3.25,
    fov: float = 40.0,
    mesh_rx_deg: float = 90.0,
    mesh_ry_deg: float = 0.0,
    mesh_rz_deg: float = 0.0,
) -> None:
    render_glbs_white_orbit_mp4(
        [glb_path],
        out_mp4,
        num_frames=num_frames,
        resolution=resolution,
        ssaa=ssaa,
        fps=fps,
        r=r,
        fov=fov,
        mesh_rx_deg=mesh_rx_deg,
        mesh_ry_deg=mesh_ry_deg,
        mesh_rz_deg=mesh_rz_deg,
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("out_mp4")
    ap.add_argument("--frames", type=int, default=90)
    ap.add_argument("--res", type=int, default=640)
    args = ap.parse_args()
    render_glb_white_orbit_mp4(
        Path(args.glb), Path(args.out_mp4), num_frames=args.frames, resolution=args.res
    )
    print("Wrote", args.out_mp4)


if __name__ == "__main__":
    main()
