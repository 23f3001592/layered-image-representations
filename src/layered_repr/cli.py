"""Command-line interface for layered scene decomposition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import imageio.v2 as imageio
from PIL import Image

from .decomposition import LayeredDecomposer, generate_parallax_frames
from .visualize import (
    generate_interactive_viewer,
    save_benchmark_summary_chart,
    save_intrinsic_figure,
    save_layer_stack_figure,
    save_overview_figure,
    save_relighting_figure,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decompose RGB image(s) into depth-ordered semantic RGBA layers with intrinsic albedo/shading."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input image file or directory.")
    parser.add_argument("--output", type=Path, default=Path("outputs/results"), help="Output directory.")
    parser.add_argument("--figures", type=Path, default=Path("report/figures"), help="Directory for report figures.")
    parser.add_argument("--backend", choices=["auto", "dl", "fast"], default="auto", help="Model backend (dl=DepthAnythingV2+SegFormer, fast=CPU multi-cue).")
    parser.add_argument("--min-area", type=float, default=0.012, help="Minimum semantic group area ratio.")
    parser.add_argument("--max-side", type=int, default=768, help="Resize longest image side before processing.")
    parser.add_argument("--no-intrinsic", action="store_true", help="Disable intrinsic albedo/shading decomposition.")
    parser.add_argument("--parallax-gif", action="store_true", help="Export 2.5D parallax animated GIF per scene.")
    args = parser.parse_args()

    image_paths = _collect_images(args.input)
    if not image_paths:
        raise SystemExit(f"No images found at {args.input}")

    decomposer = LayeredDecomposer(
        backend=args.backend,
        min_area_ratio=args.min_area,
        compute_intrinsic=not args.no_intrinsic,
    )
    print(f"[INFO] Using backend: {decomposer.backend}")

    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    scenes = []
    manifests = []
    for img_path in image_paths:
        stem = img_path.stem
        print(f"[INFO] Processing {img_path.name} ...")
        img = Image.open(img_path)
        scene = decomposer.decompose(img, image_name=stem, max_side=args.max_side)
        scene_dir = args.output / stem
        decomposer.save_scene(scene, scene_dir)

        save_overview_figure(scene, args.figures / f"{stem}_overview.png")
        save_layer_stack_figure(scene, args.figures / f"{stem}_layers.png")
        if not args.no_intrinsic:
            save_intrinsic_figure(scene, args.figures / f"{stem}_intrinsic.png")
            save_relighting_figure(scene, args.figures / f"{stem}_relighting.png")

        if args.parallax_gif:
            frames = generate_parallax_frames(
                [l.rgba for l in scene.layers],
                [l.depth_median for l in scene.layers],
                inpainted_bg=scene.inpainted_background,
                num_frames=20,
                max_shift_px=22,
            )
            imageio.mimsave(scene_dir / "parallax.gif", frames, duration=0.07, loop=0)

        m = scene.to_manifest()
        manifests.append(m)
        scenes.append(scene)
        print(
            f"       -> {m['num_layers']} layers | Recomp PSNR={m['recomposition_metrics']['psnr']:.2f} dB "
            f"| SSIM={m['recomposition_metrics']['ssim']:.4f} | total={m['timings_sec']['total']:.2f}s"
        )

    summary_path = args.output / "benchmark_summary.json"
    summary_path.write_text(json.dumps(manifests, indent=2))
    save_benchmark_summary_chart(manifests, args.figures / "benchmark_summary.png")
    viewer_path = generate_interactive_viewer(scenes, args.output / "viewer.html")
    print(f"[DONE] Saved summary to {summary_path}")
    print(f"[DONE] Interactive Layer Explorer written to {viewer_path}")


if __name__ == "__main__":
    main()
