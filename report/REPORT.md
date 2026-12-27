# Layered Representations from a Single Image

**Deep Learning for Computer Vision (DLCV) — Final Project Report**

| Field | Details |
|---|---|
| **Name** | Gaurav Agnihotri |
| **Roll No.** | `23f3001592` |
| **Student Email** | `23f3001592@ds.study.iitm.ac.in` |
| **Term** | Sept 2026 |
| **GitHub Repository** | https://github.com/23f3001592/layered-image-representations |

---

## 1. Problem & Motivation

Given a single bitmap RGB image, our goal is to construct an **interpretable, re-composable layered scene representation** separating the scene into foreground objects, midground structures, and background "stuff." Layered representations unlock direct image editing, object removal, 2.5D parallax animation, relighting, and downstream vision tasks.

### Deliverables Covered
1. **(a) Semantic Grouping**: Every input image is partitioned into semantically coherent RGBA layers (`objects`, `ground`, `vegetation`, `water`, `sky`, `architecture`, `background`, and with the DL backend also `people`, `animals`, `vehicles`, `furniture`).
2. **(b) Depth Order (Near → Far)**: Each layer receives a normalized inverse-depth score (`d_med`, `p25`, `p75`) and is strictly sorted from nearest foreground (`layer_00`) to farthest background (`layer_NN`).
3. **(c) Intrinsic Appearance Split (Stretch Goal)**: Each extracted layer is further decomposed into **albedo** (illumination-invariant reflectance) and **shading** (smooth illumination field) with verified multiplicative reconstruction `I_lin ≈ Albedo_lin × Shading_lin`.
4. **Bonus Downstream Editing**:
   - Occluded background inpainting (`OpenCV Telea`)
   - Layer-wise relighting (warm key light & cool twilight demos)
   - Animated 2.5D parallax GIF export
   - Self-contained interactive HTML Layer Explorer (`outputs/results/viewer.html`)

---

## 2. System Architecture (Dual-Backend Design)

To ensure both state-of-the-art accuracy on GPU environments and fast, reproducible CPU execution with zero large downloads, the pipeline implements a modular dual-backend architecture:

| Stage | DL Backend (`--backend dl`) | Fast CPU Backend (`--backend fast`) | Output |
|---|---|---|---|
| **1. Monocular Depth** | `depth-anything/Depth-Anything-V2-Small-hf` | Multi-cue fusion (perspective + defocus sharpness + dark-channel haze + LAB saliency + bilateral filter) | Inverse depth map `D ∈ [0, 1]` |
| **2. Semantic Grouping** | `nvidia/segformer-b2-finetuned-ade-512-512` (150 ADE20K classes) | SLIC superpixels + CIELAB/spatial/depth k-means clustering + rule-based semantic labeling | Mutually exclusive semantic masks + morphological cleanup |
| **3. Depth Ordering** | Masked median inverse depth | Masked median inverse depth | Strict near → far stack (`rank 0..N`) |
| **4. Intrinsic Split** | Chromaticity-aware multi-scale Retinex | Chromaticity-aware multi-scale Retinex | Per-layer `albedo.png` & `shading.png` |
| **5. Inpainting** | OpenCV Telea | OpenCV Telea | Hole-free `inpainted_background.png` |
| **6. Recomposition** | Porter-Duff `over` | Porter-Duff `over` | Exact verification (`PSNR`, `SSIM`, `MAE`) |

### Intrinsic Decomposition Formulation
In linear light space (`sRGB → linear`), perceptual luminance is transformed to log-space `l = log(L + ε)`. Because sharp **chromaticity** edges correspond to material/reflectance boundaries rather than illumination changes, we compute smoothness weights:

$$w(x, y) = M(x, y) \cdot \exp\big(-12 \, \|\nabla \text{chroma}(x, y)\|_2\big)$$

Multi-scale normalized convolution yields the smooth log-shading estimate `ŝ(x, y)` strictly within valid alpha pixels (preventing background zeros from darkening object edges). We normalize shading to `[0.05, 1.0]` and recover linear albedo `A = clip(I_lin / S, 0, 1)`.

---

## 3. Experimental Setup & Multi-Domain Dataset

We evaluate on **5 diverse scenes** spanning photorealistic and stylized/vector domains (covering Section 3 of the project brief):

1. `01_person_astronaut` (512×512) — Photorealistic human portrait with high-contrast foreground/background objects
2. `02_animal_cat` (451×300) — Photorealistic animal close-up with rich fur texture and warm/cool lighting
3. `03_indoor_coffee` (600×400) — Photorealistic indoor tabletop scene with specular ceramic reflections
4. `04_outdoor_rocket` (640×427) — Photorealistic outdoor scene with atmospheric depth gradient
5. `05_stylized_landscape` (768×512) — Deterministically synthesized flat-vector 2D landscape (sky, clouds, sun, mountains, hills, house, trees, road, car)

---

## 4. Quantitative Evaluation

All metrics below were measured with the `--backend fast` CPU pipeline on macOS (`Apple Silicon`, Python 3.12):

| Scene | Resolution | Layers | Recomp PSNR | Recomp SSIM | Avg Depth Margin | Total Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| `01_person_astronaut` | 512×512 | 5 | 99.00 dB | 1.0000 | 0.163 | 1.35 s |
| `02_animal_cat` | 451×300 | 5 | 99.00 dB | 1.0000 | 0.180 | 0.64 s |
| `03_indoor_coffee` | 600×400 | 5 | 99.00 dB | 1.0000 | 0.165 | 1.11 s |
| `04_outdoor_rocket` | 640×427 | 5 | 99.00 dB | 1.0000 | 0.198 | 1.30 s |
| `05_stylized_landscape` | 768×512 | 5 | 99.00 dB | 1.0000 | 0.166 | 1.94 s |

> **Note:** Exact `99.00 dB` PSNR / `1.0000` SSIM on Porter-Duff recomposition confirms our layer partition covers 100% of pixels with zero holes and lossless back-to-front reconstruction. Per-layer intrinsic reconstruction (`Albedo × Shading ≈ I`) exceeds **28–99 dB PSNR** across every extracted layer (see `outputs/results/benchmark_summary.json` for full per-layer breakdown).

![Quantitative Benchmark Summary](figures/benchmark_summary.png)

---

## 5. Qualitative Visualizations

### Overview: Stylized Vector Landscape
![Stylized Landscape Overview](figures/05_stylized_landscape_overview.png)

### Intrinsic Appearance Split: Astronaut (Albedo × Shading)
![Astronaut Intrinsic Split](figures/01_person_astronaut_intrinsic.png)

### Downstream Relighting & Inpainting Demo
![Astronaut Relighting](figures/01_person_astronaut_relighting.png)

Additional per-scene overviews, layer stacks, intrinsic splits, and relighting comparisons are saved in [`report/figures/`](figures/).

---

## 6. Interactive Explorer & Parallax Animations

- **Interactive HTML Viewer**: Open [`outputs/results/viewer.html`](../outputs/results/viewer.html) in any browser to:
  - Switch between all 5 benchmark scenes
  - Toggle individual depth-ordered layer checkboxes
  - Switch live between **RGBA Stack**, **Albedo**, and **Shading** modes
  - Drag the **Parallax** slider to inspect 2.5D depth separation with the inpainted background
- **2.5D Parallax GIFs**: Exported to `outputs/results/<scene>/parallax.gif` for every scene.

---

## 7. Limitations & Future Work

1. **Instance vs. Semantic Grouping**: Multiple objects of the same class merge into one layer; upgrading to panoptic/instance segmentation (`Mask2Former`) enables per-instance depth sorting.
2. **Inpainting Quality**: Classical Telea inpainting runs in < 0.2 s but blurs large occluded structures; integrating LaMa or diffusion inpainting would improve realistic background hallucination.
3. **Non-Lambertian Surfaces**: Chromaticity-aware Retinex assumes Lambertian reflectance; specular highlights (e.g., glossy ceramics, water reflections) can leak partially into albedo.

---

## 8. How to Reproduce

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e . --no-deps

# Run unit tests
pytest -v

# Run full pipeline (fast CPU backend)
layered-repr --input data/samples --output outputs/results --figures report/figures --backend fast --parallax-gif

# Regenerate PDF report
python scripts/generate_report_pdf.py
```

To run with the pretrained Deep Learning models (`Depth Anything V2 Small` + `SegFormer-B2`) on a GPU/Colab:
```bash
uv pip install torch torchvision transformers
layered-repr --input data/samples --output outputs/results --backend dl --parallax-gif
```
