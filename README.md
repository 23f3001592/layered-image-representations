# Layered Representations from a Single Image

DLCV Course Project

- **Name:** Gaurav Agnihotri
- **Roll No.:** 23f3001592
- **Student Email:** 23f3001592@ds.study.iitm.ac.in
- **Term:** Sept 2026
- **GitHub:** https://github.com/23f3001592/layered-image-representations

## About the Project

Given a single RGB image, this project separates it into a stack of RGBA layers ordered from nearest to farthest. Each layer groups related pixels together, has an alpha mask, and is ordered using an estimated inverse depth map. I also added the stretch goal from the project statement: splitting each layer into albedo (base color) and shading (lighting).

Besides saving the layer images, the code also checks how closely the layers recombine to the original image (PSNR, SSIM, MAE), inpaints the background behind foreground layers, generates simple 2.5D parallax GIFs, and creates a small HTML file to toggle layers and preview them in the browser.

## Backends

The code supports two modes:

- `--backend dl` uses pretrained Hugging Face models: `depth-anything/Depth-Anything-V2-Small-hf` for depth and `nvidia/segformer-b2-finetuned-ade-512-512` for semantic segmentation.
- `--backend fast` runs on CPU without downloading large model weights, using a mix of depth cues (vertical position, sharpness, dark channel haze, color saliency) and SLIC superpixel clustering in LAB color space.

The results committed in this repo were run with `--backend fast` because PyTorch downloads were very slow on my connection (~15 KB/s). If you have `torch` and `transformers` installed (or run on Colab), you can pass `--backend dl` directly.

## Folder Layout

```text
src/layered_repr/
  models.py          depth and segmentation classes (dl and fast modes)
  decomposition.py   layering, sorting, Retinex albedo/shading, inpainting, parallax
  metrics.py         PSNR, SSIM, MAE, RMSE, depth gap
  visualize.py       matplotlib plots and viewer.html generator
  cli.py             command line script
scripts/
  prepare_samples.py
  generate_vector_sample.py
  generate_report_docx.py
  generate_report_pdf.py
tests/
  test_pipeline.py
data/samples/        5 sample images used for testing
outputs/results/     saved RGBA layers, albedo/shading, parallax GIFs, viewer.html
report/
  Project_Report.docx
  Project_Report.pdf
  REPORT.md
  figures/
```

## How to Run

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e . --no-deps

# run tests
pytest -v

# run on the sample images
layered-repr --input data/samples --output outputs/results --figures report/figures --backend fast --parallax-gif

# regenerate the Word and PDF reports
python scripts/generate_report_docx.py
python scripts/generate_report_pdf.py
```

Open `outputs/results/viewer.html` in a browser to turn layers on/off, switch between RGBA, albedo, and shading views, and move the parallax slider.

## Report

- Word document: `report/Project_Report.docx`
- PDF version (matches Word layout): `report/Project_Report.pdf`
- Markdown version: `report/REPORT.md`
