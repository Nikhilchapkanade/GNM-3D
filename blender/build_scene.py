"""Blender 4.4 scene builder for the GNM Breaking Bad Heisenberg 3D Head.

Usage (once Blender is installed):
  blender --background --python blender/build_scene.py -- \
    --glb outputs/gnm_head_textured.glb \
    --output_blend outputs/heisenberg_gnm.blend \
    --output_render outputs/blender_render.png
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import bpy


def _parse_args():
  argv = sys.argv
  if "--" not in argv:
    return "outputs/gnm_head_textured.glb", "outputs/heisenberg_gnm.blend", "outputs/blender_render.png"
  args = argv[argv.index("--") + 1:]
  glb = "outputs/gnm_head_textured.glb"
  blend = "outputs/heisenberg_gnm.blend"
  render = "outputs/blender_render.png"
  i = 0
  while i < len(args):
    if args[i] == "--glb" and i + 1 < len(args):
      glb = args[i + 1]; i += 2
    elif args[i] == "--output_blend" and i + 1 < len(args):
      blend = args[i + 1]; i += 2
    elif args[i] == "--output_render" and i + 1 < len(args):
      render = args[i + 1]; i += 2
    else:
      i += 1
  return glb, blend, render


def _clear_scene():
  bpy.ops.wm.read_factory_settings(use_empty=True)


def _setup_lighting():
  # Moody warm amber desert Breaking Bad studio lighting
  world = bpy.data.worlds.new("BreakingBadWorld")
  bpy.context.scene.world = world
  world.use_nodes = True
  bg = world.node_tree.nodes.get("Background")
  if bg:
    bg.inputs[0].default_value = (0.035, 0.028, 0.020, 1.0)
    bg.inputs[1].default_value = 0.7

  # Key Light (warm golden desert sun)
  bpy.ops.object.light_add(type="AREA", location=(-0.55, -0.55, 0.45))
  key = bpy.context.active_object
  key.name = "KeyLight_DesertAmber"
  key.data.energy = 18.0
  key.data.size = 0.55
  key.data.color = (1.0, 0.84, 0.62)
  key.rotation_euler = (math.radians(60), 0.0, math.radians(-42))

  # Fill Light (subtle cool shadow lift)
  bpy.ops.object.light_add(type="AREA", location=(0.65, -0.45, 0.15))
  fill = bpy.context.active_object
  fill.name = "FillLight_Cool"
  fill.data.energy = 5.5
  fill.data.size = 0.8
  fill.data.color = (0.68, 0.78, 0.95)
  fill.rotation_euler = (math.radians(78), 0.0, math.radians(52))

  # Rim Light (strong amber backlight)
  bpy.ops.object.light_add(type="SPOT", location=(0.25, 0.65, 0.45))
  rim = bpy.context.active_object
  rim.name = "RimLight_Heisenberg"
  rim.data.energy = 28.0
  rim.data.color = (1.0, 0.72, 0.32)
  rim.data.spot_size = math.radians(55)
  rim.rotation_euler = (math.radians(-62), 0.0, math.radians(160))


def _enhance_skin_material():
  for mat in bpy.data.materials:
    if "Skin" not in mat.name or not mat.use_nodes:
      continue
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
      if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.18
      if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.38, 0.22)
      if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45
      if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.48


def _setup_camera():
  bpy.ops.object.camera_add(location=(0.0, -0.58, 0.04))
  cam = bpy.context.active_object
  cam.name = "PortraitCamera"
  cam.rotation_euler = (math.radians(88), 0.0, 0.0)
  cam.data.lens = 85.0
  bpy.context.scene.camera = cam


def main():
  glb_path, blend_path, render_path = _parse_args()
  _clear_scene()

  bpy.ops.import_scene.gltf(filepath=str(Path(glb_path).resolve()))
  _enhance_skin_material()
  _setup_lighting()
  _setup_camera()

  scene = bpy.context.scene
  scene.render.engine = "CYCLES"
  scene.cycles.device = "CPU"
  scene.cycles.samples = 64
  scene.render.resolution_x = 1024
  scene.render.resolution_y = 1024
  scene.render.film_transparent = False

  Path(blend_path).parent.mkdir(parents=True, exist_ok=True)
  bpy.ops.wm.save_as_mainfile(filepath=str(Path(blend_path).resolve()))
  scene.render.filepath = str(Path(render_path).resolve())
  bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
  main()
