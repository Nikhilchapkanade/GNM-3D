# GNM-3D — Portrait to 3D Head & PBR Showcase

End-to-end **Google GNM v4** (`GNM Prediction`) pipeline that converts a portrait image (*Breaking Bad* — Walter White / Heisenberg) into a fitted anatomical 3D head mesh with camera-projected PBR textures, an interactive Three.js showcase, and a Blender 4.4 rendering script.

## 3D Textured Head Render

![Textured 3D GNM Head Showcase](outputs/04_textured_head_render.png)

## Pipeline Stages

| Stage | Output | Details |
| :--- | :--- | :--- |
| 1. Input | `outputs/01_input.png` | 2000×1333 portrait |
| 2. GLR Landmarks | `outputs/02_landmarks.png` | 729 dense facial landmarks (`edge_xxs` on CPU) |
| 3. GMR + JAX Fitter | `outputs/03_gnm_head_preview.png` | 17,821 verts · 35,324 tris · 7 UDIM tiles (`loss: 1.4867 → 0.0616`) |
| 4. Projected PBR Textures | `outputs/skin_albedo.png`, `skin_roughness.png`, `skin_normal.png`, `iris_albedo.png` | Per-pixel barycentric UV projection + feathered symmetry blending |
| 5. 3D Asset & Showcase | `outputs/04_textured_head_render.png`, `outputs/gnm_head_textured.glb`, `outputs/viewer.html`, `blender/build_scene.py` | Multi-view 3D render, GLB, Three.js viewer & Blender script |

## Stage Previews

### Dense 2D Landmarks (729 points)
![729 Landmarks](outputs/02_landmarks.png)

### Fitted 3D GNM Head Geometry
![Fitted 3D GNM Head](outputs/03_gnm_head_preview.png)

<details>
<summary>Flat Unwrapped UV Texture Maps (UDIM 1001)</summary>

| Skin Albedo UV | Skin Normal Map | Iris UV |
| :---: | :---: | :---: |
| ![Skin Albedo UV](outputs/skin_albedo.png) | ![Skin Normal Map](outputs/skin_normal.png) | ![Iris UV](outputs/iris_albedo.png) |

</details>

## Setup & Usage

```powershell
# 1. Create venv and clone upstream google/GNM
python -m venv .venv
git clone --depth 1 https://github.com/google/GNM.git
.venv\Scripts\pip install -e "GNM[predict]"

# 2. Run GNM Prediction + JAX Fitter (downloads checkpoints on first run)
.venv\Scripts\python run_gnm_pipeline.py --input=input/walter_white.jpg --output_dir=outputs --landmark_preset=edge_xxs

# 3. Project portrait onto UDIM 1001 UV, export GLB & render 3D showcase
.venv\Scripts\python generate_textures.py --outputs_dir=outputs

# 4. Launch the interactive 3D showcase
python -m http.server 8000 --directory outputs
# Open http://localhost:8000/viewer.html
```

### Blender 4.4 Scene Render (Optional)

```powershell
blender --background --python blender/build_scene.py
```

## Notes
- Built on Google's open-source [GNM Ecosystem](https://github.com/google/GNM) (Apache 2.0).
- Pass `--landmark_preset=vit_large` to `run_gnm_pipeline.py` for maximum landmark accuracy.
