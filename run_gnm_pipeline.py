"""End-to-end GNM Prediction pipeline for a portrait image.

Stages:
  1. Load portrait image (outputs/01_input.png)
  2. GLR face detection + 729 dense 2D landmarks (outputs/02_landmarks.png)
  3. GMR feed-forward regression + PnP init + JAX FirstOrderFitter
  4. Export fitted 3D GNM Head mesh (.obj + .npz + multi-view preview PNG)

Usage:
  python run_gnm_pipeline.py --input=input/walter_white.jpg --output_dir=outputs
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from absl import app
from absl import flags
from absl import logging
import cv2
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter
from gnm.prediction.fitter import forward
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor
from gnm.prediction.fitter.processors import gmr as gmr_processor
from gnm.prediction.fitter.processors import intrinsics
from gnm.prediction.fitter.processors import landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor
from gnm.prediction.fitter.processors import pipeline as pipeline_module
from gnm.prediction.fitter.processors import pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder
from gnm.prediction.fitter.scenarios import presets
from gnm.prediction.fitter.scenarios import scenario
from gnm.prediction.fitter.visualization import landmarks as landmarks_visualization
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax
from gnm.shape import gnm_numpy
import mediapy as media
import numpy as np

_INPUT = flags.DEFINE_string("input", "input/walter_white.jpg", "Input RGB image path.")
_OUTPUT_DIR = flags.DEFINE_string("output_dir", "outputs", "Directory to save outputs.")
_LANDMARK_PRESET = flags.DEFINE_enum(
    "landmark_preset",
    catalog.LandmarkModelPreset.EDGE_XXS.value,
    [p.value for p in catalog.LandmarkModelPreset],
    "GLR landmark preset (edge_xxs is fast on CPU; vit_large is highest accuracy).",
)
_GMR_PRESET = flags.DEFINE_enum(
    "gmr_preset",
    catalog.GMRModelPreset.VIT_LARGE.value,
    [p.value for p in catalog.GMRModelPreset],
    "GMR mesh regressor preset.",
)


def _compute_vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
  normals = np.zeros_like(vertices, dtype=np.float64)
  v0 = vertices[triangles[:, 0]]
  v1 = vertices[triangles[:, 1]]
  v2 = vertices[triangles[:, 2]]
  face_normals = np.cross(v1 - v0, v2 - v0)
  np.add.at(normals, triangles[:, 0], face_normals)
  np.add.at(normals, triangles[:, 1], face_normals)
  np.add.at(normals, triangles[:, 2], face_normals)
  lengths = np.linalg.norm(normals, axis=1, keepdims=True)
  normals = np.where(lengths > 1e-12, normals / np.maximum(lengths, 1e-12), 0.0)
  return normals.astype(np.float32)


def _render_shaded_view(
    vertices: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    width: int = 720,
    height: int = 720,
    yaw_deg: float = 0.0,
    bg_color: tuple[int, int, int] = (16, 15, 13),
    base_color: tuple[float, float, float] = (0.78, 0.72, 0.66),
) -> np.ndarray:
  """Simple fast numpy/cv2 z-buffered Blinn-Phong renderer for mesh preview."""
  verts = vertices.astype(np.float32).copy()
  norms = normals.astype(np.float32).copy()
  center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
  verts -= center

  # Flip Y and Z if camera looks down +Z (GNM camera space: +X right, +Y down, +Z forward)
  yaw = np.deg2rad(yaw_deg)
  rot = np.array([
      [np.cos(yaw), 0.0, np.sin(yaw)],
      [0.0, 1.0, 0.0],
      [-np.sin(yaw), 0.0, np.cos(yaw)],
  ], dtype=np.float32)
  verts = verts @ rot.T
  norms = norms @ rot.T

  # Center nicely in viewport
  span = float(np.max(verts.max(axis=0)[:2] - verts.min(axis=0)[:2]))
  scale = (0.78 * min(width, height)) / max(span, 1e-5)

  sx = verts[:, 0] * scale + width * 0.5
  sy = verts[:, 1] * scale + height * 0.5
  sz = verts[:, 2]

  # Sort faces back-to-front (painter's algorithm — large z is further away in camera space)
  tri_z = sz[triangles].mean(axis=1)
  order = np.argsort(-tri_z)

  canvas = np.full((height, width, 3), bg_color, dtype=np.uint8)
  # Warm Breaking Bad key light + cool fill + rim
  key_dir = np.array([-0.55, -0.45, -0.70], dtype=np.float32)
  key_dir /= np.linalg.norm(key_dir)
  fill_dir = np.array([0.65, -0.1, -0.55], dtype=np.float32)
  fill_dir /= np.linalg.norm(fill_dir)
  rim_dir = np.array([0.2, -0.4, 0.85], dtype=np.float32)
  rim_dir /= np.linalg.norm(rim_dir)
  view_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)

  base = np.array(base_color, dtype=np.float32)
  key_col = np.array([1.05, 0.88, 0.65], dtype=np.float32)
  fill_col = np.array([0.28, 0.34, 0.42], dtype=np.float32)
  rim_col = np.array([0.85, 0.62, 0.25], dtype=np.float32)

  face_normals = norms[triangles].mean(axis=1)
  fn_len = np.linalg.norm(face_normals, axis=1, keepdims=True)
  face_normals = np.where(fn_len > 1e-6, face_normals / np.maximum(fn_len, 1e-6), 0.0)

  # Backface culling in camera space (normal pointing toward -Z faces camera)
  for idx in order:
    fn = face_normals[idx]
    if fn[2] > 0.15:
      continue
    tri = triangles[idx]
    pts = np.stack([sx[tri], sy[tri]], axis=1).astype(np.int32)
    diff_k = max(0.0, float(np.dot(fn, key_dir)))
    diff_f = max(0.0, float(np.dot(fn, fill_dir)))
    rim = max(0.0, float(np.dot(fn, rim_dir))) ** 3.0
    half_v = key_dir + view_dir
    half_v /= np.linalg.norm(half_v)
    spec = max(0.0, float(np.dot(fn, half_v))) ** 24.0 * 0.18
    col = base * (0.14 + diff_k * key_col + diff_f * fill_col) + rim * rim_col * 0.45 + spec
    rgb = np.clip(col * 255.0, 0, 255).astype(np.uint8)
    cv2.fillConvexPoly(canvas, pts, color=(int(rgb[0]), int(rgb[1]), int(rgb[2])), lineType=cv2.LINE_AA)

  return canvas


def _save_obj(
    path: Path,
    vertices: np.ndarray,
    triangles: np.ndarray,
    normals: np.ndarray,
    vertex_uvs: np.ndarray | None = None,
) -> None:
  lines = ["# GNM v4 Head Mesh exported by run_gnm_pipeline.py"]
  for v in vertices:
    lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
  if vertex_uvs is not None:
    for uv in vertex_uvs:
      lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")
  for n in normals:
    lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
  if vertex_uvs is not None:
    for t in triangles + 1:
      lines.append(f"f {t[0]}/{t[0]}/{t[0]} {t[1]}/{t[1]}/{t[1]} {t[2]}/{t[2]}/{t[2]}")
  else:
    for t in triangles + 1:
      lines.append(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}")
  path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv) -> None:
  if len(argv) > 1:
    raise app.UsageError("Too many command-line arguments.")

  t0 = time.time()
  out_dir = Path(_OUTPUT_DIR.value)
  out_dir.mkdir(parents=True, exist_ok=True)

  logging.info("Loading input image: %s", _INPUT.value)
  sample = sample_data_loader.load_sample(_INPUT.value)
  if sample.scenario != scenario.Scenario.SINGLE_PERSON_IMAGE:
    raise ValueError(f"Expected SINGLE_PERSON_IMAGE, got {sample.scenario}")
  image = np.asarray(sample.images, dtype=np.uint8)
  height, width = image.shape[:2]
  media.write_image(str(out_dir / "01_input.png"), image, fmt="png")
  logging.info("Saved 01_input.png (%dx%d)", width, height)

  logging.info("Loading GLR (%s), GMR (%s), and GNM v4 Head...", _LANDMARK_PRESET.value, _GMR_PRESET.value)
  landmark_model = landmarks.LandmarkModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.LandmarkModelPreset(_LANDMARK_PRESET.value),
  )
  gmr_model = gmr.GMRModel.from_remote(
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
      preset=catalog.GMRModelPreset(_GMR_PRESET.value),
      signature="inference_with_camera_to_image",
  )
  gnm_np = gnm_loader.load_gnm_from_remote(
      gnm_numpy.GNM,
      version=gnm_numpy.GNMMajorVersion.V4,
      variant=gnm_numpy.GNMVariant.HEAD,
  )
  gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
  logging.info("Models loaded in %.1fs", time.time() - t0)

  # Run full fitting pipeline
  detector = iterative_detector.IterativeDetector(model=landmark_model)
  builder = collection_builder.CollectionBuilder.from_scenario(
      scenario.Scenario.SINGLE_PERSON_IMAGE,
      gnm_np=gnm_np,
      image_processor=sample.image_processor,
  )
  fitter = first_order_fitter.FirstOrderFitter(
      stages=presets.single_image_preset(),
      forward_fn=lambda parameters, collection: forward.landmark_fitting_forward(
          gnm_jnp=gnm_jnp,
          parameters=parameters,
          collection=collection,
      ),
      losses=face_losses.build_face_loss(gnm_np=gnm_np),
      verbose=True,
  )
  pipeline = pipeline_module.ProcessorPipeline(
      processors=(
          builder.processors[0],
          box_processor.IndependentImageBoxProcessor(detector=detector),
          landmarks_processor.DenseLandmarksProcessor(model=landmark_model, refinement_steps=0),
          *builder.processors[1:],
          landmark_weights.OutOfFrameWeightsProcessor(),
          intrinsics.IntrinsicsFromImageSizeProcessor(),
          gmr_processor.GMRProcessor(model=gmr_model, gnm_np=gnm_np),
          pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np),
          fitter,
      )
  )

  logging.info("Running GLR + GMR + JAX Fitter pipeline...")
  t1 = time.time()
  observations, fitted_parameters = pipeline.process(
      collection_module.Collection(),
      parameters_module.FittingParameters(),
  )
  logging.info("Pipeline completed in %.1fs", time.time() - t1)

  # Save Stage 2: Landmarks overlay
  lm_coords = np.asarray(observations.landmarks.points[0, 0, 0])
  links = landmark_model.decoder.metadata.connectivity
  connectivity = (
      np.asarray([[link.first, link.second] for link in links], dtype=np.int32)
      if links
      else None
  )
  lm_img = landmarks_visualization.image_with_landmarks(
      image=image,
      coordinates=lm_coords,
      connectivity=connectivity,
  )
  media.write_image(str(out_dir / "02_landmarks.png"), lm_img, fmt="png")
  logging.info("Saved 02_landmarks.png (%d landmarks)", lm_coords.shape[0])

  # Evaluate fitted 3D GNM Head mesh
  identity = np.asarray(fitted_parameters.gnm.identity.value[0, 0, 0])
  expression = np.asarray(fitted_parameters.gnm.expression.value[0, 0, 0])
  rotations = np.asarray(fitted_parameters.gnm.rotations.value[0, 0, 0])
  translation = np.asarray(fitted_parameters.gnm.translation.value[0, 0, 0])

  cam = fitted_parameters.camera
  def _val(x):
    return np.asarray(x.value if hasattr(x, "value") else x)
  fx_fy = _val(cam.focal_length).reshape(-1)
  fx = float(fx_fy[0])
  fy = float(fx_fy[1] if fx_fy.size > 1 else fx_fy[0])
  cx_cy = _val(cam.principal_point).reshape(-1)
  cx, cy = float(cx_cy[0]), float(cx_cy[1])
  camera_to_image = np.array([
      [fx, 0.0, cx],
      [0.0, fy, cy],
      [0.0, 0.0, 1.0],
  ], dtype=np.float32)

  # Evaluate fitted 3D GNM Head mesh
  eval_out = gnm_np(
      identity=identity,
      expression=expression,
      rotations=rotations,
      translation=translation,
  )
  vertices = np.asarray(eval_out, dtype=np.float32)
  # Full mesh triangles and UVs (per-triangle avoids overlapping seam artifacts)
  triangles = np.asarray(gnm_np.triangles, dtype=np.int32)
  triangle_uvs_local = np.asarray(gnm_np.triangle_uvs, dtype=np.float32)
  triangle_uvs = np.asarray(gnm_np.triangle_uvs_udim, dtype=np.float32)
  triangle_udim_tiles = np.asarray(gnm_np.triangle_udim_tiles, dtype=np.int32)
  vertex_uvs = np.asarray(gnm_np.vertex_uvs, dtype=np.float32)

  # Save UDIM tile names if available
  try:
    from gnm.shape import gnm_udim
    udim_tile_info = {str(t.value): t.name for t in gnm_udim.UdimTile}
  except Exception:
    udim_tile_info = {}

  # Log available groups/tiles for texture pipeline
  meta = {
      "input_image": _INPUT.value,
      "width": int(width),
      "height": int(height),
      "num_vertices": int(vertices.shape[0]),
      "num_triangles": int(triangles.shape[0]),
      "has_vertex_uvs": True,
      "has_triangle_uvs_udim": True,
      "udim_tiles": [int(x) for x in np.unique(triangle_udim_tiles)],
      "udim_tile_info": udim_tile_info,
      "landmark_preset": _LANDMARK_PRESET.value,
      "gmr_preset": _GMR_PRESET.value,
      "elapsed_sec": round(time.time() - t0, 2),
  }
  (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
  logging.info("Mesh stats: %s", json.dumps(meta))

  normals = _compute_vertex_normals(vertices, triangles)

  # Save raw NPZ for texture projection + GLB + Blender export
  save_dict = {
      "vertices": vertices,
      "triangles": triangles,
      "normals": normals,
      "identity": identity,
      "expression": expression,
      "rotations": rotations,
      "translation": translation,
      "camera_to_image": camera_to_image,
      "landmarks_2d": lm_coords,
      "image_size": np.array([width, height], dtype=np.int32),
      "vertex_uvs": vertex_uvs,
      "triangle_uvs_local": triangle_uvs_local,
      "triangle_uvs": triangle_uvs,
      "triangle_udim_tiles": triangle_udim_tiles,
  }
  np.savez_compressed(out_dir / "gnm_head_data.npz", **save_dict)

  # Save OBJ
  _save_obj(out_dir / "gnm_head.obj", vertices, triangles, normals, vertex_uvs)
  logging.info("Saved gnm_head.obj and gnm_head_data.npz")

  # Render Stage 3 preview strip: Front, 3/4, Side
  v_front = _render_shaded_view(vertices, triangles, normals, yaw_deg=0.0)
  v_three_q = _render_shaded_view(vertices, triangles, normals, yaw_deg=-35.0)
  v_side = _render_shaded_view(vertices, triangles, normals, yaw_deg=35.0)
  preview = np.concatenate([v_three_q, v_front, v_side], axis=1)
  media.write_image(str(out_dir / "03_gnm_head_preview.png"), preview, fmt="png")
  logging.info("Saved 03_gnm_head_preview.png (total %.1fs)", time.time() - t0)


if __name__ == "__main__":
  app.run(main)
