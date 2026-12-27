"""Visualization helpers: publication-grade matplotlib figures & interactive HTML viewer."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from .decomposition import LayeredScene, composite_rgba_layers, relight_layer_rgba


PALETTE = [
    (230, 57, 70),
    (69, 123, 157),
    (42, 157, 143),
    (233, 196, 106),
    (244, 162, 97),
    (131, 56, 236),
    (58, 134, 255),
    (255, 0, 110),
    (6, 214, 160),
    (142, 202, 230),
]


def _checkerboard(h: int, w: int, tile: int = 12) -> np.ndarray:
    """Create a subtle light-gray checkerboard for transparent RGBA visualization."""
    yy, xx = np.indices((h, w))
    grid = ((yy // tile) + (xx // tile)) % 2
    bg = np.where(grid[..., None] == 0, 235, 205).astype(np.uint8)
    return np.repeat(bg, 3, axis=2)


def _rgba_on_checker(rgba: np.ndarray) -> np.ndarray:
    h, w = rgba.shape[:2]
    bg = _checkerboard(h, w).astype(np.float32) / 255.0
    rgb = rgba[..., :3].astype(np.float32) / 255.0
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    comp = rgb * a + bg * (1.0 - a)
    return np.round(np.clip(comp, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_overview_figure(scene: LayeredScene, path: Path) -> None:
    """4-panel overview: Input, Semantic Groups, Depth Map, Recomposed Output."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    # 1. Input
    axes[0].imshow(scene.input_rgb)
    axes[0].set_title("Input RGB", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Semantic grouping overlay
    overlay = np.zeros_like(scene.input_rgb, dtype=np.float32)
    legend_handles = []
    for i, lyr in enumerate(scene.layers):
        color = np.array(PALETTE[i % len(PALETTE)], dtype=np.float32)
        mask = lyr.rgba[..., 3] > 180
        overlay[mask] = color
        legend_handles.append(
            Patch(facecolor=color / 255.0, label=f"L{lyr.rank}: {lyr.semantic_group} (d={lyr.depth_median:.2f})")
        )
    blend = np.clip(0.45 * scene.input_rgb.astype(np.float32) + 0.55 * overlay, 0, 255).astype(np.uint8)
    axes[1].imshow(blend)
    axes[1].set_title("Semantic Layers (Near → Far)", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    axes[1].legend(handles=legend_handles, loc="lower left", fontsize=6.5, framealpha=0.88)

    # 3. Depth map
    im = axes[2].imshow(scene.depth_map, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2].set_title("Inverse Depth (Higher = Nearer)", fontsize=11, fontweight="bold")
    axes[2].axis("off")
    cbar = plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7)

    # 4. Recomposed + metrics
    axes[3].imshow(scene.recomposed_rgb)
    m = scene.recomp_metrics
    axes[3].set_title(
        f"Recomposed (PSNR {m['psnr']:.1f} dB | SSIM {m['ssim']:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    axes[3].axis("off")

    fig.suptitle(f"Scene: {scene.image_name}  |  {len(scene.layers)} Depth-Ordered Layers", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def save_layer_stack_figure(scene: LayeredScene, path: Path) -> None:
    """Grid showing every depth-ordered RGBA layer over a transparency checkerboard."""
    n = len(scene.layers)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.4 * rows), dpi=170)
    axes_arr = np.atleast_1d(axes).reshape(-1)
    fig.patch.set_facecolor("white")

    for i, lyr in enumerate(scene.layers):
        ax = axes_arr[i]
        ax.imshow(_rgba_on_checker(lyr.rgba))
        labels_str = ", ".join(lyr.fine_labels[:2])
        ax.set_title(
            f"Rank {lyr.rank} ({'NEAR' if i == 0 else 'FAR' if i == n - 1 else 'MID'}) — {lyr.semantic_group}\n"
            f"d_med={lyr.depth_median:.2f} | area={lyr.area_ratio * 100:.1f}% | [{labels_str}]",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.axis("off")

    for j in range(n, len(axes_arr)):
        axes_arr[j].axis("off")

    fig.suptitle(f"Depth-Ordered RGBA Layer Stack — {scene.image_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=170)
    plt.close(fig)


def save_intrinsic_figure(scene: LayeredScene, path: Path) -> None:
    """3-column intrinsic decomposition figure (RGBA Layer | Albedo | Shading)."""
    chosen = [lyr for lyr in scene.layers if lyr.albedo is not None and lyr.shading is not None][:5]
    if not chosen:
        return
    rows = len(chosen)
    fig, axes = plt.subplots(rows, 3, figsize=(11.5, 3.0 * rows), dpi=165)
    axes = np.atleast_2d(axes)
    fig.patch.set_facecolor("white")

    for r, lyr in enumerate(chosen):
        axes[r, 0].imshow(_rgba_on_checker(lyr.rgba))
        axes[r, 0].set_title(f"L{lyr.rank}: {lyr.semantic_group} (RGBA)", fontsize=9.5, fontweight="bold")
        axes[r, 0].axis("off")

        axes[r, 1].imshow(lyr.albedo)
        axes[r, 1].set_title("Albedo (Reflectance)", fontsize=9.5)
        axes[r, 1].axis("off")

        axes[r, 2].imshow(lyr.shading)
        psnr_val = lyr.intrinsic_metrics.get("psnr", float("nan"))
        axes[r, 2].set_title(f"Shading (Recon PSNR: {psnr_val:.1f} dB)", fontsize=9.5)
        axes[r, 2].axis("off")

    fig.suptitle(f"Intrinsic Appearance Split (Albedo × Shading) — {scene.image_name}", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=165)
    plt.close(fig)


def save_relighting_figure(scene: LayeredScene, path: Path) -> None:
    """Demonstrate downstream layer-wise relighting and background inpainting."""
    if not scene.layers or scene.layers[0].albedo is None:
        return
    # Build two relit composites: warm golden hour & cool twilight on background/foreground
    warm_layers = []
    cool_layers = []
    for i, lyr in enumerate(scene.layers):
        alpha_u8 = lyr.rgba[..., 3]
        if i == 0:
            warm_layers.append(relight_layer_rgba(lyr.albedo, lyr.shading, alpha_u8, shading_gain=1.18, tint_rgb=(1.12, 0.96, 0.80)))
            cool_layers.append(relight_layer_rgba(lyr.albedo, lyr.shading, alpha_u8, shading_gain=0.95, tint_rgb=(0.86, 0.95, 1.15)))
        else:
            warm_layers.append(relight_layer_rgba(lyr.albedo, lyr.shading, alpha_u8, shading_gain=0.88, tint_rgb=(1.05, 0.90, 0.72)))
            cool_layers.append(relight_layer_rgba(lyr.albedo, lyr.shading, alpha_u8, shading_gain=0.72, tint_rgb=(0.70, 0.82, 1.15)))

    warm_comp = composite_rgba_layers(warm_layers)
    cool_comp = composite_rgba_layers(cool_layers)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.0), dpi=170)
    axes[0].imshow(scene.input_rgb)
    axes[0].set_title("Original Input", fontsize=10.5, fontweight="bold")
    axes[1].imshow(scene.inpainted_background)
    axes[1].set_title("Inpainted Background", fontsize=10.5, fontweight="bold")
    axes[2].imshow(warm_comp)
    axes[2].set_title("Relit: Warm Key Light", fontsize=10.5, fontweight="bold")
    axes[3].imshow(cool_comp)
    axes[3].set_title("Relit: Cool Twilight", fontsize=10.5, fontweight="bold")
    for ax in axes:
        ax.axis("off")

    fig.suptitle(f"Downstream Editing & Relighting — {scene.image_name}", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=170)
    plt.close(fig)


def save_benchmark_summary_chart(manifests: List[Dict], path: Path) -> None:
    """Create a multi-panel summary chart of metrics and runtimes across test scenes."""
    names = [m["image_name"] for m in manifests]
    recomp_psnr = [m["recomposition_metrics"]["psnr"] for m in manifests]
    recomp_ssim = [m["recomposition_metrics"]["ssim"] for m in manifests]
    intrinsic_psnr = [
        float(np.nanmean([l["intrinsic_metrics"].get("psnr", np.nan) for l in m["layers"]]))
        for m in manifests
    ]
    num_layers = [m["num_layers"] for m in manifests]

    # Average runtime breakdown
    stages = ["depth", "segmentation", "ordering", "intrinsic", "inpainting"]
    avg_times = [float(np.mean([m["timings_sec"].get(s, 0.0) for m in manifests])) for s in stages]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=180)
    fig.patch.set_facecolor("white")

    x = np.arange(len(names))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, recomp_psnr, width=w, color="#457B9D", label="RGBA Recomp PSNR")
    b2 = axes[0].bar(x + w / 2, intrinsic_psnr, width=w, color="#2A9D8F", label="Intrinsic A×S PSNR")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_ylim(0, max(max(recomp_psnr), max(intrinsic_psnr)) * 1.25)
    axes[0].set_title("Reconstruction Fidelity (PSNR)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper center", ncol=2, frameon=True)
    axes[0].grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}", ha="center", fontsize=6.5)

    bars = axes[1].bar(x, num_layers, color="#E76F51", width=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Depth-Ordered Layers")
    axes[1].set_ylim(0, max(num_layers) * 1.28)
    axes[1].set_title("Extracted Layers & Recomp SSIM", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.3)
    for bar, ssim_v in zip(bars, recomp_ssim):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.14, f"{int(bar.get_height())}\n({ssim_v:.3f})", ha="center", fontsize=7)

    colors_t = ["#264653", "#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"]
    axes[2].barh(stages, avg_times, color=colors_t)
    axes[2].set_xlabel("Mean Time per Image (s)")
    axes[2].set_xlim(0, max(avg_times) * 1.24)
    axes[2].set_title("Pipeline Runtime Breakdown", fontsize=10.5, fontweight="bold")
    axes[2].grid(axis="x", alpha=0.3)
    for i, val in enumerate(avg_times):
        axes[2].text(val + max(avg_times) * 0.02, i, f"{val:.2f}s", va="center", fontsize=8)

    fig.suptitle("Quantitative Evaluation Across Multi-Domain Benchmark Scenes", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def _img_to_data_uri(arr: np.ndarray, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    Image.fromarray(arr, mode=mode).save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{b64}"


def generate_interactive_viewer(scenes: List[LayeredScene], output_html: Path) -> Path:
    """Write a self-contained interactive HTML Layer Explorer (no server required)."""
    payload = []
    for scene in scenes:
        # Downscale slightly if large so HTML stays fast and lightweight
        scale = min(1.0, 560.0 / max(scene.width, scene.height))
        tw = int(round(scene.width * scale))
        th = int(round(scene.height * scale))

        def _resize(arr: np.ndarray, is_rgba: bool = False) -> np.ndarray:
            if scale >= 0.999:
                return arr
            mode = "RGBA" if is_rgba else "RGB"
            return np.array(Image.fromarray(arr, mode=mode).resize((tw, th), Image.Resampling.LANCZOS))

        layer_items = []
        for lyr in scene.layers:
            layer_items.append(
                {
                    "rank": lyr.rank,
                    "name": lyr.name,
                    "group": lyr.semantic_group,
                    "depth": round(lyr.depth_median, 3),
                    "area": round(lyr.area_ratio * 100.0, 1),
                    "labels": lyr.fine_labels[:3],
                    "rgba": _img_to_data_uri(_resize(lyr.rgba, is_rgba=True)),
                    "albedo": _img_to_data_uri(_resize(lyr.albedo)) if lyr.albedo is not None else "",
                    "shading": _img_to_data_uri(_resize(lyr.shading)) if lyr.shading is not None else "",
                }
            )
        payload.append(
            {
                "name": scene.image_name,
                "width": tw,
                "height": th,
                "psnr": scene.recomp_metrics["psnr"],
                "ssim": scene.recomp_metrics["ssim"],
                "bg": _img_to_data_uri(_resize(scene.inpainted_background)),
                "layers": layer_items,
            }
        )

    data_json = json.dumps(payload)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Interactive Layered Image Explorer</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); min-height: 100vh; display: flex; flex-direction: column;
  }}
  header {{
    padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 1.1rem; font-weight: 600; letter-spacing: 0.2px; }}
  .badge {{ font-size: 0.78rem; color: var(--accent); background: rgba(56,189,248,0.12); padding: 4px 10px; border-radius: 999px; }}
  main {{ display: grid; grid-template-columns: 1fr 340px; gap: 20px; padding: 20px 24px; flex: 1; }}
  @media (max-width: 900px) {{ main {{ grid-template-columns: 1fr; }} }}
  .stage-card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 14px;
  }}
  .viewport {{
    position: relative; overflow: hidden; border-radius: 10px;
    background-image: linear-gradient(45deg, #334155 25%, transparent 25%),
      linear-gradient(-45deg, #334155 25%, transparent 25%),
      linear-gradient(45deg, transparent 75%, #334155 75%),
      linear-gradient(-45deg, transparent 75%, #334155 75%);
    background-size: 20px 20px; background-position: 0 0, 0 10px, 10px -10px, -10px 0;
    box-shadow: 0 12px 30px rgba(0,0,0,0.45);
  }}
  .viewport img {{ position: absolute; top: 0; left: 0; width: 100%; height: 100%; transition: transform 0.08s linear; pointer-events: none; }}
  .controls-bar {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: center; width: 100%; }}
  select, button {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; font-size: 0.85rem; cursor: pointer;
  }}
  button.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }}
  .sidebar {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 16px;
    display: flex; flex-direction: column; gap: 12px; max-height: calc(100vh - 110px); overflow-y: auto;
  }}
  .layer-row {{
    display: flex; align-items: center; gap: 10px; padding: 10px;
    border: 1px solid var(--border); border-radius: 10px; background: rgba(15,23,42,0.55);
  }}
  .layer-row img {{ width: 52px; height: 40px; object-fit: cover; border-radius: 6px; background: #334155; }}
  .layer-meta {{ flex: 1; font-size: 0.82rem; }}
  .layer-meta strong {{ display: block; text-transform: capitalize; }}
  .layer-meta span {{ color: var(--muted); font-size: 0.74rem; }}
  label.slider {{ display: flex; align-items: center; gap: 8px; font-size: 0.82rem; color: var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>Layered Representations from a Single Image — Interactive Explorer</h1>
  <span class="badge" id="metrics-badge">PSNR -- | SSIM --</span>
</header>
<main>
  <section class="stage-card">
    <div class="controls-bar">
      <select id="scene-select"></select>
      <button id="mode-rgba" class="active">RGBA Stack</button>
      <button id="mode-albedo">Albedo</button>
      <button id="mode-shading">Shading</button>
      <label class="slider">Parallax <input type="range" id="parallax" min="-1" max="1" step="0.02" value="0" /></label>
      <label class="slider"><input type="checkbox" id="use-inpaint" checked /> Inpainted BG</label>
    </div>
    <div class="viewport" id="viewport"></div>
  </section>
  <aside class="sidebar">
    <div style="font-size:0.9rem;font-weight:600;">Depth-Ordered Layers (Near → Far)</div>
    <div id="layer-list" style="display:flex;flex-direction:column;gap:8px;"></div>
  </aside>
</main>
<script>
const SCENES = {data_json};
let currentIdx = 0;
let mode = "rgba";
let visible = [];
let parallax = 0;
let useInpaint = true;

const sceneSelect = document.getElementById("scene-select");
const viewport = document.getElementById("viewport");
const layerList = document.getElementById("layer-list");
const badge = document.getElementById("metrics-badge");
const parallaxSlider = document.getElementById("parallax");
const inpaintCb = document.getElementById("use-inpaint");

SCENES.forEach((s, i) => {{
  const opt = document.createElement("option");
  opt.value = i;
  opt.textContent = `${{s.name}} (${{s.layers.length}} layers)`;
  sceneSelect.appendChild(opt);
}});

function render() {{
  const s = SCENES[currentIdx];
  badge.textContent = `Recomp PSNR ${{s.psnr.toFixed(2)}} dB | SSIM ${{s.ssim.toFixed(4)}}`;
  viewport.style.width = `${{s.width}}px`;
  viewport.style.height = `${{s.height}}px`;
  viewport.style.maxWidth = "100%";
  viewport.innerHTML = "";

  if (useInpaint && mode === "rgba") {{
    const bg = document.createElement("img");
    bg.src = s.bg;
    viewport.appendChild(bg);
  }}

  // Draw back-to-front
  [...s.layers].reverse().forEach(l => {{
    if (!visible[l.rank]) return;
    const img = document.createElement("img");
    img.src = mode === "rgba" ? l.rgba : (mode === "albedo" ? l.albedo : l.shading);
    const shift = parallax * 26 * (l.depth - 0.15);
    img.style.transform = `translateX(${{shift.toFixed(1)}}px)`;
    viewport.appendChild(img);
  }});
}}

function renderSidebar() {{
  const s = SCENES[currentIdx];
  layerList.innerHTML = "";
  s.layers.forEach(l => {{
    const row = document.createElement("div");
    row.className = "layer-row";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = visible[l.rank];
    cb.onchange = () => {{ visible[l.rank] = cb.checked; render(); }};
    const thumb = document.createElement("img");
    thumb.src = mode === "rgba" ? l.rgba : (mode === "albedo" ? l.albedo : l.shading);
    const meta = document.createElement("div");
    meta.className = "layer-meta";
    meta.innerHTML = `<strong>L${{l.rank}} · ${{l.group}}</strong><span>d=${{l.depth}} · ${{l.area}}% · ${{l.labels.join(", ")}}</span>`;
    row.append(cb, thumb, meta);
    layerList.appendChild(row);
  }});
}}

function loadScene(idx) {{
  currentIdx = idx;
  visible = SCENES[idx].layers.map(() => true);
  parallax = 0;
  parallaxSlider.value = "0";
  renderSidebar();
  render();
}}

sceneSelect.onchange = e => loadScene(Number(e.target.value));
parallaxSlider.oninput = e => {{ parallax = Number(e.target.value); render(); }};
inpaintCb.onchange = e => {{ useInpaint = e.target.checked; render(); }};

["rgba", "albedo", "shading"].forEach(m => {{
  document.getElementById(`mode-${{m}}`).onclick = () => {{
    mode = m;
    ["rgba", "albedo", "shading"].forEach(k => document.getElementById(`mode-${{k}}`).classList.toggle("active", k === m));
    renderSidebar();
    render();
  }};
}});

loadScene(0);
</script>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")
    return output_html
