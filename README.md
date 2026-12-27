# Layered Representations from a Single Image

**Deep Learning for Computer Vision (DLCV) Project**

| Field | Details |
|---|---|
| **Name** | Gaurav Agnihotri |
| **Roll No.** | `23f3001592` |
| **Student Email** | `23f3001592@ds.study.iitm.ac.in` |
| **Term** | Sept 2026 |
| **GitHub Repository** | https://github.com/23f3001592/layered-image-representations |

Given a single bitmap RGB image, this project decomposes the scene into a **depth-ordered stack of semantically grouped RGBA layers**, inpaints occluded background regions for clean editing/parallax, and performs **per-layer intrinsic appearance decomposition** into **albedo (reflectance)** and **shading (illumination)**.

## Key Features & Deliverables

- **(a) Semantic Grouping**: Dense semantic segmentation via **SegFormer-B2 (ADE20K)** (`nvidia/segformer-b2-finetuned-ade-512-512`), consolidated into interpretable semantic layers (`people`, `animals`, `vehicles`, `furniture`, `vegetation`, `architecture`, `water`, `sky`, `ground`, `objects`) with morphological cleanup and edge-feathered RGBA alpha masks.
- **(b) Depth Order (Near → Far)**: Monocular inverse-depth estimation via **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`). Each semantic layer is ranked by its masked median inverse depth from `layer_00` (nearest foreground) to `layer_NN` (farthest background).
- **(c) Intrinsic Appearance Split (Stretch Goal)**: Chromaticity-aware multi-scale Retinex decomposition in linear log-luminance space splits each RGBA layer into **albedo** and **shading** maps while preserving accurate multiplicative reconstruction (`I_lin ≈ A_lin × S_lin`).
- **Background Inpainting**: Telea Navier-Stokes inpainting reconstructs occluded background behind foreground layers for hole-free editing and 2.5D parallax.
- **Downstream Demos**:
  - Exact Porter-Duff back-to-front recomposition verification (`PSNR`, `SSIM`, `MAE`, `RMSE`)
  - Layer-wise relighting (warm key light / cool twilight)
  - Animated 2.5D parallax GIF export
  - Self-contained interactive HTML Layer Explorer (`outputs/results/viewer.html`)

## Project Structure

```text
.
├── src/layered_repr/
│   ├── __init__.py
│   ├── models.py          # Depth Anything V2 & SegFormer-B2 wrappers
│   ├── decomposition.py   # Layering, depth sort, Retinex intrinsic split, inpainting, parallax
│   ├── metrics.py         # PSNR, SSIM, MAE, RMSE, depth margin
│   ├── visualize.py       # Publication figures & interactive HTML explorer
│   └── cli.py             # End-to-end CLI
├── scripts/
│   ├── generate_vector_sample.py
│   └── generate_report_pdf.py
├── tests/
│   └── test_pipeline.py
├── data/samples/          # Multi-domain benchmark images
├── outputs/results/       # Per-scene RGBA stacks, albedo/shading, parallax GIF, viewer.html
├── report/
│   ├── REPORT.md
│   ├── Project_Report.pdf
│   └── figures/
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```bash
# 1. Create environment & install dependencies
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .

# 2. Run unit tests
pytest -v

# 3. Decompose images (single file or directory)
layered-repr --input data/samples --output outputs/results --figures report/figures --parallax-gif
```

After running, open `outputs/results/viewer.html` in any browser to toggle layers, inspect depth order, switch between **RGBA / Albedo / Shading** views, and drag the interactive parallax slider.

## Report

- Full Markdown Report: [`report/REPORT.md`](report/REPORT.md)
- Formatted PDF Report: [`report/Project_Report.pdf`](report/Project_Report.pdf)

## GitHub

Target repository: `https://github.com/23f3001592/layered-image-representations`
