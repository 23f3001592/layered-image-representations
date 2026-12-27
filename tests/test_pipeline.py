"""Unit tests for core layered decomposition math and utilities."""

from __future__ import annotations

import numpy as np

from layered_repr.decomposition import (
    composite_rgba_layers,
    decompose_intrinsic_retinex,
    generate_parallax_frames,
    inpaint_background,
    relight_layer_rgba,
)
from layered_repr.metrics import compute_image_metrics, depth_separation_margin
from layered_repr.models import map_label_to_group


def test_map_label_to_group() -> None:
    assert map_label_to_group("person, individual") == "people"
    assert map_label_to_group("car, auto, automobile") == "vehicles"
    assert map_label_to_group("sofa, couch, lounge") == "furniture"
    assert map_label_to_group("dog") == "animals"
    assert map_label_to_group("sky") == "sky"
    assert map_label_to_group("tree") == "vegetation"
    assert map_label_to_group("building, edifice") == "architecture"


def test_exact_porter_duff_recomposition() -> None:
    h, w = 64, 64
    bg = np.full((h, w, 3), [30, 80, 160], dtype=np.uint8)
    fg = np.full((h, w, 3), [220, 60, 50], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[16:48, 16:48] = 255

    layer_fg = np.dstack([fg, mask])
    layer_bg = np.dstack([bg, np.full((h, w), 255, dtype=np.uint8)])

    comp = composite_rgba_layers([layer_fg, layer_bg])
    expected = bg.copy()
    expected[16:48, 16:48] = [220, 60, 50]
    metrics = compute_image_metrics(expected, comp)
    assert metrics["mae"] == 0.0
    assert metrics["psnr"] >= 90.0


def test_intrinsic_decomposition_reconstruction() -> None:
    h, w = 96, 96
    yy, xx = np.indices((h, w))
    # Smooth illumination gradient over a two-tone surface
    shading = np.clip(0.45 + 0.50 * (xx / float(w - 1)), 0.1, 1.0)
    albedo = np.zeros((h, w, 3), dtype=np.float32)
    albedo[:, :48] = [0.85, 0.25, 0.20]
    albedo[:, 48:] = [0.20, 0.55, 0.85]
    img = np.round(np.clip(albedo * shading[..., None], 0.0, 1.0) * 255.0).astype(np.uint8)
    mask = np.ones((h, w), dtype=np.float32)

    a_out, s_out, metrics = decompose_intrinsic_retinex(img, mask)
    assert a_out.shape == img.shape
    assert s_out.shape == img.shape
    assert metrics["psnr"] >= 28.0

    relit = relight_layer_rgba(a_out, s_out, np.full((h, w), 255, dtype=np.uint8), shading_gain=1.1)
    assert relit.shape == (h, w, 4)


def test_inpainting_and_parallax() -> None:
    h, w = 64, 64
    img = np.full((h, w, 3), [120, 180, 220], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.float32)
    mask[20:40, 20:40] = 1.0
    inpainted = inpaint_background(img, mask)
    assert inpainted.shape == img.shape
    assert np.allclose(inpainted.mean(), img.mean(), atol=2.0)

    fg = np.dstack([np.full((h, w, 3), 240, dtype=np.uint8), (mask * 255).astype(np.uint8)])
    bg = np.dstack([img, np.full((h, w), 255, dtype=np.uint8)])
    frames = generate_parallax_frames([fg, bg], [0.85, 0.20], inpainted_bg=inpainted, num_frames=6, max_shift_px=10)
    assert len(frames) == 6
    assert frames[0].shape == (h, w, 3)


def test_depth_separation_margin() -> None:
    assert depth_separation_margin([0.9, 0.5, 0.1]) == 0.4
    assert depth_separation_margin([0.5]) == 0.0
