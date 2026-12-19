"""Project portrait photo onto GNM v4 Head UV map & generate PBR maps + GLB.

Stages:
  1. Load fitted mesh, UDIM tiles, UVs, camera intrinsics, and input image
  2. Project input portrait pixels onto skin UDIM tile with visibility + facing weight
  3. Fill occluded areas (sides/back/under-chin) with symmetry blend + smooth inpainting
  4. Synthesize matching Skin Roughness, Skin Normal/Bump, and Iris Albedo maps
  5. Export self-contained GLB (outputs/gnm_head_textured.glb) ready for Blender/WebGL

Usage:
  python generate_textures.py --outputs_dir=outputs
"""

from __future__ import annotations

import json
from pathlib import Path

from absl import app
from absl import flags
from absl import logging
import cv2
import numpy as np
from PIL import Image
import trimesh

_OUTPUTS_DIR = flags.DEFINE_string("outputs_dir", "outputs", "Directory containing gnm_head_data.npz.")
_TEX_SIZE = flags.DEFINE_integer("tex_size", 1024, "Resolution of generated PBR UV textures.")


def _find_skin_tile(tiles: np.ndarray, tile_info: dict[str, str]) -> int:
  for tile_id_str, name in tile_info.items():
    if "SKIN" in name.upper() or "HEAD" in name.upper() or "FACE" in name.upper():
      tid = int(tile_id_str)
      if tid in tiles:
        return tid
  # Fallback: tile with the most triangles is the skin mesh
  unique, counts = np.unique(tiles, return_counts=True)
  return int(unique[np.argmax(counts)])


def _project_skin_texture(
    vertices: np.ndarray,
    normals: np.ndarray,
    triangles: np.ndarray,
    tri_uvs_local: np.ndarray,
    tri_tiles: np.ndarray,
    skin_tile: int,
    image_rgb: np.ndarray,
    camera_to_image: np.ndarray,
    tex_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
  """Rasterizes camera-projected portrait color into skin UV space."""
  h_img, w_img = image_rgb.shape[:2]
  skin_mask = tri_tiles == skin_tile
  s_tris = triangles[skin_mask]
  s_uvs = tri_uvs_local[skin_mask]  # (F, 3, 2) in [0, 1]

  # Project 3D vertices to 2D image coordinates using camera_to_image (3x3)
  K = np.asarray(camera_to_image, dtype=np.float64)
  if K.shape == (3, 4):
    proj_h = (K @ np.concatenate([vertices, np.ones((len(vertices), 1))], axis=1).T).T
  else:
    proj_h = (K @ vertices.T).T
  z_cam = np.maximum(proj_h[:, 2], 1e-6)
  px = proj_h[:, 0] / z_cam
  py = proj_h[:, 1] / z_cam

  # Build simple image-space z-buffer to avoid projecting through nose/cheeks onto ears/back
  zbuf_scale = 0.5
  zw, zh = max(1, int(w_img * zbuf_scale)), max(1, int(h_img * zbuf_scale))
  zbuf = np.full((zh, zw), np.inf, dtype=np.float32)
  ix = np.clip((px * zbuf_scale).astype(np.int32), 0, zw - 1)
  iy = np.clip((py * zbuf_scale).astype(np.int32), 0, zh - 1)
  # Rough vertex z-buffer fill (fast vectorized splat for occlusion check)
  for tri in s_tris:
    tz = float(vertices[tri, 2].mean())
    cx = int(np.clip(px[tri].mean() * zbuf_scale, 0, zw - 1))
    cy = int(np.clip(py[tri].mean() * zbuf_scale, 0, zh - 1))
    if tz < zbuf[cy, cx]:
      zbuf[cy, cx] = tz

  # Sample color & weight at each vertex
  v_rgb = np.zeros((len(vertices), 3), dtype=np.float32)
  v_wt = np.zeros((len(vertices),), dtype=np.float32)
  img_f = image_rgb.astype(np.float32)

  # Compute visibility + camera-facing normal weight
  in_bounds = (px >= 1) & (px < w_img - 1) & (py >= 1) & (py < h_img - 1) & (vertices[:, 2] > 0)
  for i in np.flatnonzero(in_bounds):
    # In camera space (+Z forward), front-facing normals have negative Z
    facing = max(0.0, float(-normals[i, 2]))
    if facing < 0.08:
      continue
    # Mild occlusion check
    vis_z = zbuf[iy[i], ix[i]]
    if np.isfinite(vis_z) and vertices[i, 2] > vis_z + 0.045:
      continue
    xi, yi = int(round(px[i])), int(round(py[i]))
    xi = max(0, min(w_img - 1, xi))
    yi = max(0, min(h_img - 1, yi))
    v_rgb[i] = img_f[yi, xi]
    v_wt[i] = facing ** 1.5

  # Estimate representative skin tone from high-weight face vertices
  good = v_wt > 0.35
  if np.any(good):
    skin_base = np.median(v_rgb[good], axis=0)
  else:
    skin_base = np.array([175.0, 132.0, 108.0], dtype=np.float32)

  # Rasterize projected 3D coordinates directly into UV space using per-pixel barycentric coords
  # This gives razor-sharp photo-quality texture with ZERO triangle faceting!
  uv_xyz = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
  uv_nrm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
  uv_cov = np.zeros((tex_size, tex_size), dtype=np.uint8)

  for f_idx in range(len(s_tris)):
    tri = s_tris[f_idx]
    uv = s_uvs[f_idx]
    # Flip V for image coordinates (top-left origin)
    u_px = uv[:, 0] * (tex_size - 1)
    v_px = (1.0 - uv[:, 1]) * (tex_size - 1)

    x0 = max(0, int(np.floor(u_px.min())))
    y0 = max(0, int(np.floor(v_px.min())))
    x1 = min(tex_size - 1, int(np.ceil(u_px.max())))
    y1 = min(tex_size - 1, int(np.ceil(v_px.max())))
    if x1 < x0 or y1 < y0:
      continue

    xs = np.arange(x0, x1 + 1, dtype=np.float32)
    ys = np.arange(y0, y1 + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    ax, ay = u_px[0], v_px[0]
    bx, by = u_px[1], v_px[1]
    cx, cy = u_px[2], v_px[2]
    denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(denom) < 1e-6:
      continue
    w0 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / denom
    w1 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / denom
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -0.02) & (w1 >= -0.02) & (w2 >= -0.02)
    if not np.any(inside):
      continue

    bw0 = np.clip(w0[inside], 0.0, 1.0)
    bw1 = np.clip(w1[inside], 0.0, 1.0)
    bw2 = np.clip(w2[inside], 0.0, 1.0)
    bsum = np.maximum(bw0 + bw1 + bw2, 1e-6)
    bw0, bw1, bw2 = bw0 / bsum, bw1 / bsum, bw2 / bsum

    pts3d = (
        bw0[:, None] * vertices[tri[0]]
        + bw1[:, None] * vertices[tri[1]]
        + bw2[:, None] * vertices[tri[2]]
    )
    ns3d = (
        bw0[:, None] * normals[tri[0]]
        + bw1[:, None] * normals[tri[1]]
        + bw2[:, None] * normals[tri[2]]
    )
    sub_y, sub_x = np.nonzero(inside)
    uv_xyz[y0 + sub_y, x0 + sub_x] = pts3d
    uv_nrm[y0 + sub_y, x0 + sub_x] = ns3d
    uv_cov[y0 + sub_y, x0 + sub_x] = 1

  # Project every covered UV texel's 3D point into the portrait image with bilinear sampling
  K = np.asarray(camera_to_image, dtype=np.float32)
  cov_mask = uv_cov > 0
  pts = uv_xyz[cov_mask]
  nrms = uv_nrm[cov_mask]
  n_len = np.linalg.norm(nrms, axis=1, keepdims=True)
  nrms = np.where(n_len > 1e-6, nrms / np.maximum(n_len, 1e-6), 0.0)

  if K.shape == (3, 4):
    ph = (K @ np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float32)], axis=1).T).T
  else:
    ph = (K @ pts.T).T
  zc = np.maximum(ph[:, 2], 1e-6)
  map_x = (ph[:, 0] / zc).astype(np.float32)
  map_y = (ph[:, 1] / zc).astype(np.float32)

  # Fast vectorized bilinear sampling (no OpenCV SHRT_MAX limit)
  sx = np.clip(map_x, 0.0, w_img - 1.001)
  sy = np.clip(map_y, 0.0, h_img - 1.001)
  x0i = sx.astype(np.int32)
  y0i = sy.astype(np.int32)
  fx = (sx - x0i)[:, None]
  fy = (sy - y0i)[:, None]
  c00 = image_rgb[y0i, x0i].astype(np.float32)
  c10 = image_rgb[y0i, x0i + 1].astype(np.float32)
  c01 = image_rgb[y0i + 1, x0i].astype(np.float32)
  c11 = image_rgb[y0i + 1, x0i + 1].astype(np.float32)
  sampled_flat = (
      (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy)
      + (c01 * (1.0 - fx) + c11 * fx) * fy
  )

  # Build UV-space validity mask (front-facing + inside portrait + not hat/collar dark spill)
  facing = np.clip(-nrms[:, 2], 0.0, 1.0)
  in_img = (map_x >= 1) & (map_x < w_img - 1) & (map_y >= 1) & (map_y < h_img - 1) & (pts[:, 2] > 0)
  # Check occlusion against sparse zbuf
  zxi = np.clip((map_x * zbuf_scale).astype(np.int32), 0, zw - 1)
  zyi = np.clip((map_y * zbuf_scale).astype(np.int32), 0, zh - 1)
  vz = zbuf[zyi, zxi]
  not_occ = (~np.isfinite(vz)) | (pts[:, 2] <= vz + 0.14)

  valid_flat = in_img & not_occ & (facing > 0.02)
  valid = np.zeros((tex_size, tex_size), dtype=bool)
  valid[cov_mask] = valid_flat

  tex = np.empty((tex_size, tex_size, 3), dtype=np.float32)
  tex[:] = skin_base[None, None, :]
  tmp = np.zeros_like(tex)
  tmp[cov_mask] = sampled_flat
  tex[valid] = tmp[valid]

  # Mirror-fill one-sided shadows/profile gently
  tex_flip = tex[:, ::-1, :]
  valid_flip = valid[:, ::-1]
  fill_mirror = (~valid) & valid_flip
  tex[fill_mirror] = tex_flip[fill_mirror]
  valid_combined = valid | valid_flip

  # Smooth inpaint remaining occluded regions (back of head / UV gutters)
  tex_u8 = np.clip(tex, 0, 255).astype(np.uint8)
  inpaint_mask = (~valid_combined).astype(np.uint8) * 255
  if np.any(inpaint_mask):
    tex_u8 = cv2.inpaint(tex_u8, inpaint_mask, inpaintRadius=12, flags=cv2.INPAINT_TELEA)

  # Gentle pore grain for photographic realism
  rng = np.random.default_rng(42)
  grain = rng.normal(0.0, 1.4, size=(tex_size, tex_size, 1)).astype(np.float32)
  tex_final = np.clip(tex_u8.astype(np.float32) + grain, 0, 255).astype(np.uint8)

  return tex_final, valid.astype(np.uint8) * 255


def _generate_roughness_map(albedo_rgb: np.ndarray) -> np.ndarray:
  gray = cv2.cvtColor(albedo_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
  # Brighter forehead/nose highlights slightly lower roughness; hair/beard rougher
  rough = 0.72 - 0.28 * np.clip(gray, 0.0, 1.0)
  rough = cv2.GaussianBlur(rough, (9, 9), 2.0)
  return np.clip(rough * 255.0, 85, 225).astype(np.uint8)


def _generate_normal_map(albedo_rgb: np.ndarray, strength: float = 1.6) -> np.ndarray:
  gray = cv2.cvtColor(albedo_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
  gray = cv2.GaussianBlur(gray, (5, 5), 1.0)
  dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) * strength
  dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) * strength
  nx = -dx
  ny = dy
  nz = np.ones_like(gray)
  norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
  normal = np.stack([nx / norm, ny / norm, nz / norm], axis=-1)
  return np.clip((normal * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)


def _generate_iris_texture(size: int = 512) -> np.ndarray:
  y, x = np.mgrid[0:size, 0:size].astype(np.float32)
  cx = cy = (size - 1) * 0.5
  dx, dy = (x - cx) / cx, (y - cy) / cy
  r = np.sqrt(dx * dx + dy * dy)
  theta = np.arctan2(dy, dx)

  # Sclera off-white base
  tex = np.full((size, size, 3), (228, 222, 214), dtype=np.float32)

  # Hazel-green/blue iris (Walter White style)
  iris_mask = r < 0.44
  fibers = 0.5 + 0.5 * np.sin(theta * 36.0 + np.sin(theta * 11.0) * 1.5)
  ring = np.clip(1.0 - np.abs(r - 0.28) / 0.16, 0.0, 1.0)
  iris_col = (
      np.array([72, 108, 102], dtype=np.float32) * (0.75 + 0.45 * fibers[..., None])
      + np.array([62, 48, 28], dtype=np.float32) * (0.45 * ring[..., None])
  )
  # Limbal dark ring
  limbal = np.clip((r - 0.37) / 0.07, 0.0, 1.0)
  iris_col = iris_col * (1.0 - 0.68 * limbal[..., None])
  tex[iris_mask] = np.clip(iris_col[iris_mask], 0, 255)

  # Pupil
  tex[r < 0.16] = (10, 10, 12)
  return tex.astype(np.uint8)


def _export_glb(
    out_path: Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    tri_uvs_local: np.ndarray,
    tri_tiles: np.ndarray,
    skin_tile: int,
    skin_albedo: np.ndarray,
    skin_roughness: np.ndarray,
    skin_normal: np.ndarray,
    iris_albedo: np.ndarray,
) -> None:
  """Exports a multi-material GLB with unwelded UV corners per UDIM tile."""
  # Center and flip to Y-up right-handed coords for standard 3D viewers (Three.js/Blender)
  verts_std = vertices.astype(np.float32).copy()
  verts_std[:, 1] *= -1.0
  verts_std[:, 2] *= -1.0
  center = 0.5 * (verts_std.min(axis=0) + verts_std.max(axis=0))
  verts_std -= center

  scene = trimesh.Scene()
  skin_img = Image.fromarray(skin_albedo)
  rough_img = Image.fromarray(skin_roughness)
  norm_img = Image.fromarray(skin_normal)
  iris_img = Image.fromarray(iris_albedo)

  for tile_id in np.unique(tri_tiles):
    mask = tri_tiles == tile_id
    t_tris = triangles[mask]
    t_uvs = tri_uvs_local[mask]
    if len(t_tris) == 0:
      continue
    # Unweld per-triangle corners so UVs never wrap across seams
    v_unw = verts_std[t_tris.reshape(-1)]
    f_unw = np.arange(len(v_unw), dtype=np.int32).reshape(-1, 3)
    uv_unw = t_uvs.reshape(-1, 2).copy()

    if tile_id == skin_tile:
      mat = trimesh.visual.material.PBRMaterial(
          name="GNM_Skin",
          baseColorTexture=skin_img,
          metallicRoughnessTexture=rough_img,
          normalTexture=norm_img,
          metallicFactor=0.0,
          roughnessFactor=0.85,
      )
      name = "gnm_skin"
    elif "EYE" in str(tile_id) or len(t_tris) in range(400, 4000):
      mat = trimesh.visual.material.PBRMaterial(
          name=f"GNM_Tile_{tile_id}",
          baseColorTexture=iris_img,
          metallicFactor=0.0,
          roughnessFactor=0.12,
      )
      name = f"gnm_tile_{tile_id}"
    else:
      mat = trimesh.visual.material.PBRMaterial(
          name=f"GNM_Tile_{tile_id}",
          baseColorFactor=[215, 200, 185, 255],
          metallicFactor=0.0,
          roughnessFactor=0.35,
      )
      name = f"gnm_tile_{tile_id}"

    mesh = trimesh.Trimesh(
        vertices=v_unw,
        faces=f_unw,
        visual=trimesh.visual.TextureVisuals(uv=uv_unw, material=mat),
        process=False,
    )
    scene.add_geometry(mesh, node_name=name)

  scene.export(str(out_path))


def main(argv) -> None:
  del argv
  out_dir = Path(_OUTPUTS_DIR.value)
  data = np.load(out_dir / "gnm_head_data.npz")
  meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
  image_rgb = np.asarray(Image.open(out_dir / "01_input.png").convert("RGB"))

  vertices = data["vertices"]
  normals = data["normals"]
  triangles = data["triangles"]
  tri_uvs_local = data["triangle_uvs_local"]
  tri_tiles = data["triangle_udim_tiles"]
  camera_to_image = data["camera_to_image"]

  skin_tile = _find_skin_tile(tri_tiles, meta.get("udim_tile_info", {}))
  logging.info("Projecting portrait onto skin UDIM tile %d...", skin_tile)

  skin_albedo, mask_u8 = _project_skin_texture(
      vertices=vertices,
      normals=normals,
      triangles=triangles,
      tri_uvs_local=tri_uvs_local,
      tri_tiles=tri_tiles,
      skin_tile=skin_tile,
      image_rgb=image_rgb,
      camera_to_image=camera_to_image,
      tex_size=_TEX_SIZE.value,
  )
  skin_roughness = _generate_roughness_map(skin_albedo)
  skin_normal = _generate_normal_map(skin_albedo)
  iris_albedo = _generate_iris_texture(512)

  Image.fromarray(skin_albedo).save(out_dir / "skin_albedo.png")
  Image.fromarray(mask_u8).save(out_dir / "skin_projection_mask.png")
  Image.fromarray(skin_roughness).save(out_dir / "skin_roughness.png")
  Image.fromarray(skin_normal).save(out_dir / "skin_normal.png")
  Image.fromarray(iris_albedo).save(out_dir / "iris_albedo.png")
  logging.info("Saved skin_albedo.png, skin_roughness.png, skin_normal.png, iris_albedo.png")

  glb_path = out_dir / "gnm_head_textured.glb"
  _export_glb(
      out_path=glb_path,
      vertices=vertices,
      triangles=triangles,
      tri_uvs_local=tri_uvs_local,
      tri_tiles=tri_tiles,
      skin_tile=skin_tile,
      skin_albedo=skin_albedo,
      skin_roughness=skin_roughness,
      skin_normal=skin_normal,
      iris_albedo=iris_albedo,
  )
  logging.info("Exported textured GLB to %s (%.2f MB)", glb_path, glb_path.stat().st_size / 1e6)


if __name__ == "__main__":
  app.run(main)
