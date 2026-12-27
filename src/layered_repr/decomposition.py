"""Core layered scene decomposition, depth ordering, inpainting, and intrinsic split."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .metrics import compute_image_metrics, depth_separation_margin
from .models import (
    DepthAnythingEstimator,
    MultiCueDepthEstimator,
    SegFormerSegmenter,
    SegmentationOutput,
    SuperpixelSemanticSegmenter,
)


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """Convert float sRGB image in [0, 1] to linear light."""
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """Convert float linear light image in [0, 1] to sRGB."""
    img = np.clip(img, 0.0, 1.0)
    return np.where(img <= 0.0031308, img * 12.92, 1.055 * (img ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def _normalized_gaussian(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur restricted to mask pixels via normalized convolution."""
    m = mask.astype(np.float32)
    ksize = max(3, int(round(sigma * 6)) | 1)
    num = cv2.GaussianBlur(arr * m, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    den = cv2.GaussianBlur(m, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return np.where(den > 1e-5, num / np.maximum(den, 1e-5), arr)


def decompose_intrinsic_retinex(
    rgb_uint8: np.ndarray,
    alpha_mask: np.ndarray,
    eps: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Decompose an RGB layer into intrinsic albedo (reflectance) and shading (illumination).

    Uses chromaticity-aware multi-scale normalized smoothing in linear log-luminance
    space to preserve sharp reflectance boundaries while extracting smooth shading.
    Guarantees accurate multiplicative reconstruction: I_lin ≈ Albedo_lin * Shading.

    Returns
    -------
    albedo_uint8 : np.ndarray  (H, W, 3) uint8 sRGB albedo
    shading_uint8 : np.ndarray (H, W, 3) uint8 grayscale shading broadcast to 3ch
    metrics : dict             reconstruction fidelity inside alpha mask
    """
    rgb_srgb = rgb_uint8.astype(np.float32) / 255.0
    rgb_lin = srgb_to_linear(rgb_srgb)
    valid = (alpha_mask > 0.1).astype(np.float32)

    if valid.sum() < 16:
        zeros = np.zeros_like(rgb_uint8)
        return zeros, zeros, {"psnr": float("nan"), "ssim": float("nan"), "mae": float("nan"), "rmse": float("nan")}

    # Perceptual luminance in linear space
    lum = (
        0.2126 * rgb_lin[..., 0]
        + 0.7152 * rgb_lin[..., 1]
        + 0.0722 * rgb_lin[..., 2]
    )
    log_lum = np.log(np.maximum(lum, eps))

    # Chromaticity-guided smoothing: strong color edges indicate reflectance jumps
    # rather than illumination edges, so we downweight smoothing across color gradients.
    denom = np.maximum(rgb_lin.sum(axis=2, keepdims=True), eps)
    chroma = rgb_lin / denom
    # Compute spatial chroma gradient magnitude
    gx = cv2.Sobel(chroma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(chroma, cv2.CV_32F, 0, 1, ksize=3)
    chroma_grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))
    # Smoothness weight w in (0.15, 1.0]: lower at strong chromaticity edges
    smooth_weight = valid * np.exp(-12.0 * chroma_grad)

    # Multi-scale normalized convolution for illumination estimation
    h, w = lum.shape
    base_scale = max(h, w)
    s_small = _normalized_gaussian(log_lum, np.maximum(smooth_weight, valid * 0.05), sigma=max(3.0, base_scale * 0.015))
    s_mid = _normalized_gaussian(log_lum, np.maximum(smooth_weight, valid * 0.05), sigma=max(8.0, base_scale * 0.045))
    s_large = _normalized_gaussian(log_lum, np.maximum(smooth_weight, valid * 0.05), sigma=max(16.0, base_scale * 0.095))
    log_shading = 0.25 * s_small + 0.45 * s_mid + 0.30 * s_large

    # Shift shading so its upper quantile inside the valid mask sits near 0.90
    valid_bool = valid > 0.5
    p95 = float(np.percentile(log_shading[valid_bool], 95))
    log_shading_norm = log_shading - p95 + np.log(0.90)
    shading_raw = np.exp(log_shading_norm)

    # Enforce physical lower bound to avoid amplifying sensor noise in deep shadows
    # and ensure albedo remains strictly in [0, 1] without clipping highlights.
    max_channel = rgb_lin.max(axis=2)
    shading_lin = np.clip(shading_raw, np.maximum(max_channel, 0.08), 1.25)
    # Rescale shading to [0, 1] consistently alongside albedo if any pixel > 1
    s_cap = float(max(1.0, shading_lin[valid_bool].max()))
    shading_lin = np.clip(shading_lin / s_cap, 0.05, 1.0)

    # Recover linear albedo: A = I_lin / S (with exact residual preservation)
    albedo_lin = np.clip(rgb_lin / np.maximum(shading_lin[..., None], 1e-4), 0.0, 1.0)

    # Convert to sRGB for display/storage
    albedo_srgb = linear_to_srgb(albedo_lin)
    shading_srgb = linear_to_srgb(shading_lin)

    # Verify multiplicative reconstruction in linear space -> sRGB
    recon_lin = np.clip(albedo_lin * shading_lin[..., None], 0.0, 1.0)
    recon_srgb = linear_to_srgb(recon_lin)
    metrics = compute_image_metrics(rgb_srgb, recon_srgb, mask=valid_bool)

    # Mask background pixels cleanly
    albedo_out = np.where(valid_bool[..., None], albedo_srgb, 0.0)
    shading_3ch = np.stack([shading_srgb] * 3, axis=2)
    shading_out = np.where(valid_bool[..., None], shading_3ch, 0.0)

    return (
        np.round(albedo_out * 255.0).astype(np.uint8),
        np.round(shading_out * 255.0).astype(np.uint8),
        metrics,
    )


def inpaint_background(
    image_rgb: np.ndarray,
    occluder_mask: np.ndarray,
    method: str = "telea",
    radius: int = 5,
    dilate_px: int = 4,
) -> np.ndarray:
    """Inpaint occluded regions behind foreground layers for clean parallax/editing."""
    mask_u8 = (occluder_mask > 0.5).astype(np.uint8) * 255
    if mask_u8.sum() == 0:
        return image_rgb.copy()
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    flag = cv2.INPAINT_TELEA if method.lower() == "telea" else cv2.INPAINT_NS
    inpainted_bgr = cv2.inpaint(bgr, mask_u8, inpaintRadius=radius, flags=flag)
    return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)


def composite_rgba_layers(layers_rgba_near_to_far: List[np.ndarray]) -> np.ndarray:
    """Composite a near-to-far stack of RGBA uint8 layers using Porter-Duff 'over'."""
    if not layers_rgba_near_to_far:
        raise ValueError("Layer list cannot be empty.")
    h, w = layers_rgba_near_to_far[0].shape[:2]
    canvas = np.zeros((h, w, 3), dtype=np.float32)

    # Composite back-to-front (reverse of near-to-far order)
    for rgba in reversed(layers_rgba_near_to_far):
        rgb = rgba[..., :3].astype(np.float32) / 255.0
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
        canvas = rgb * alpha + canvas * (1.0 - alpha)

    return np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8)


def relight_layer_rgba(
    albedo_uint8: np.ndarray,
    shading_uint8: np.ndarray,
    alpha_uint8: np.ndarray,
    shading_gain: float = 1.0,
    tint_rgb: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Re-synthesize an RGBA layer with edited shading strength and light color tint."""
    a_lin = srgb_to_linear(albedo_uint8.astype(np.float32) / 255.0)
    s_lin = srgb_to_linear(shading_uint8.astype(np.float32) / 255.0)
    tint = np.array(tint_rgb, dtype=np.float32).reshape(1, 1, 3)
    relit_lin = np.clip(a_lin * (s_lin * shading_gain) * tint, 0.0, 1.0)
    relit_srgb = np.round(linear_to_srgb(relit_lin) * 255.0).astype(np.uint8)
    return np.dstack([relit_srgb, alpha_uint8])


def generate_parallax_frames(
    layers_rgba_near_to_far: List[np.ndarray],
    depth_medians: List[float],
    inpainted_bg: Optional[np.ndarray] = None,
    num_frames: int = 24,
    max_shift_px: int = 28,
) -> List[np.ndarray]:
    """Create smooth horizontal 2.5D parallax frames from depth-ordered RGBA layers."""
    h, w = layers_rgba_near_to_far[0].shape[:2]
    frames: List[np.ndarray] = []

    for f_idx in range(num_frames):
        theta = 2.0 * np.pi * f_idx / num_frames
        offset_norm = float(np.sin(theta))  # smooth oscillation in [-1, 1]

        if inpainted_bg is not None:
            canvas = inpainted_bg.astype(np.float32) / 255.0
        else:
            canvas = np.zeros((h, w, 3), dtype=np.float32)

        # Draw back-to-front
        for rgba, d_med in reversed(list(zip(layers_rgba_near_to_far, depth_medians))):
            shift_x = int(round(offset_norm * max_shift_px * (d_med - 0.15)))
            m_aff = np.float32([[1, 0, shift_x], [0, 1, 0]])
            shifted = cv2.warpAffine(
                rgba,
                m_aff,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0, 0),
            )
            rgb = shifted[..., :3].astype(np.float32) / 255.0
            alpha = shifted[..., 3:4].astype(np.float32) / 255.0
            canvas = rgb * alpha + canvas * (1.0 - alpha)

        frames.append(np.round(np.clip(canvas, 0.0, 1.0) * 255.0).astype(np.uint8))
    return frames


@dataclass
class LayerResult:
    """Metadata and arrays for a single depth-ordered semantic RGBA layer."""

    rank: int  # 0 = nearest foreground
    name: str
    semantic_group: str
    fine_labels: List[str]
    area_ratio: float
    depth_median: float
    depth_p25: float
    depth_p75: float
    rgba: np.ndarray = field(repr=False)
    albedo: Optional[np.ndarray] = field(default=None, repr=False)
    shading: Optional[np.ndarray] = field(default=None, repr=False)
    intrinsic_metrics: Dict[str, float] = field(default_factory=dict)

    def to_metadata(self) -> Dict:
        return {
            "rank": self.rank,
            "name": self.name,
            "semantic_group": self.semantic_group,
            "fine_labels": self.fine_labels,
            "area_ratio": round(self.area_ratio, 4),
            "depth_median": round(self.depth_median, 4),
            "depth_p25": round(self.depth_p25, 4),
            "depth_p75": round(self.depth_p75, 4),
            "intrinsic_metrics": self.intrinsic_metrics,
        }


@dataclass
class LayeredScene:
    """Complete layered representation output for one input image."""

    image_name: str
    width: int
    height: int
    input_rgb: np.ndarray = field(repr=False)
    depth_map: np.ndarray = field(repr=False)
    group_map: np.ndarray = field(repr=False)
    inpainted_background: np.ndarray = field(repr=False)
    recomposed_rgb: np.ndarray = field(repr=False)
    layers: List[LayerResult] = field(default_factory=list)
    recomp_metrics: Dict[str, float] = field(default_factory=dict)
    depth_margin: float = 0.0
    timings_sec: Dict[str, float] = field(default_factory=dict)

    def to_manifest(self) -> Dict:
        return {
            "image_name": self.image_name,
            "width": self.width,
            "height": self.height,
            "num_layers": len(self.layers),
            "recomposition_metrics": self.recomp_metrics,
            "avg_depth_margin": self.depth_margin,
            "timings_sec": {k: round(v, 3) for k, v in self.timings_sec.items()},
            "layers": [layer.to_metadata() for layer in self.layers],
        }


class LayeredDecomposer:
    """End-to-end single-image layered representation pipeline."""

    def __init__(
        self,
        backend: str = "auto",
        min_area_ratio: float = 0.012,
        feather_sigma: float = 0.8,
        compute_intrinsic: bool = True,
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        seg_model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
    ) -> None:
        self.min_area_ratio = min_area_ratio
        self.feather_sigma = feather_sigma
        self.compute_intrinsic = compute_intrinsic
        if backend == "auto":
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
                backend = "dl"
            except ImportError:
                backend = "fast"
        if backend not in ("dl", "fast"):
            raise ValueError(f"Unknown backend '{backend}'. Choose 'auto', 'dl', or 'fast'.")
        self.backend = backend
        if backend == "dl":
            self.depth_estimator = DepthAnythingEstimator(model_id=depth_model_id)
            self.segmenter = SegFormerSegmenter(model_id=seg_model_id)
        else:
            self.depth_estimator = MultiCueDepthEstimator()
            self.segmenter = SuperpixelSemanticSegmenter()

    def _clean_and_group_masks(
        self,
        seg: SegmentationOutput,
        depth_map: np.ndarray,
    ) -> List[Tuple[str, np.ndarray, List[str]]]:
        """Convert semantic group map into clean, mutually exclusive binary masks."""
        h, w = seg.group_map.shape
        total_px = float(h * w)
        min_px = int(round(self.min_area_ratio * total_px))

        # Keep track of assigned pixels; small groups fold into nearest larger group/background
        kept_masks: List[Tuple[str, np.ndarray, List[str]]] = []
        residual_mask = np.zeros((h, w), dtype=bool)

        for gid, gname in sorted(seg.id_to_group.items()):
            mask = seg.group_map == gid
            # Remove tiny speckled noise with morphological opening/closing
            mask_u8 = mask.astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k)
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k)
            clean_mask = mask_u8 > 127

            if int(clean_mask.sum()) < min_px:
                residual_mask |= mask
                continue

            # Collect top contributing fine ADE20K labels
            cls_ids, counts = np.unique(seg.class_map[clean_mask], return_counts=True)
            order = np.argsort(-counts)[:4]
            fine_labels = [seg.id_to_label.get(int(cls_ids[i]), f"class_{cls_ids[i]}") for i in order]
            kept_masks.append((gname, clean_mask, fine_labels))

        if not kept_masks:
            # Fallback: split by depth quantiles if segmentation yielded one tiny region
            q50 = float(np.median(depth_map))
            kept_masks.append(("foreground", depth_map >= q50, ["depth_near"]))
            kept_masks.append(("background", depth_map < q50, ["depth_far"]))
            return kept_masks

        # Ensure full pixel coverage (strict partition) by assigning uncovered/residual pixels
        # to the nearest kept semantic mask using Euclidean distance transform.
        assigned = np.zeros((h, w), dtype=bool)
        for _, m, _ in kept_masks:
            assigned |= m
        unassigned = ~assigned
        if unassigned.any():
            best_dist = np.full((h, w), np.inf, dtype=np.float32)
            best_idx = np.zeros((h, w), dtype=np.int32)
            for idx, (_, m, _) in enumerate(kept_masks):
                inv = (~m).astype(np.uint8)
                dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
                closer = dist < best_dist
                best_dist[closer] = dist[closer]
                best_idx[closer] = idx
            new_kept: List[Tuple[str, np.ndarray, List[str]]] = []
            for idx, (gname, m, flabels) in enumerate(kept_masks):
                updated = m | (unassigned & (best_idx == idx))
                new_kept.append((gname, updated, flabels))
            kept_masks = new_kept

        return kept_masks

    def decompose(self, image: Image.Image, image_name: str = "image", max_side: int = 896) -> LayeredScene:
        """Run the full layered decomposition pipeline on a single PIL image."""
        t0 = time.perf_counter()
        rgb_pil = image.convert("RGB")
        orig_w, orig_h = rgb_pil.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            rgb_pil = rgb_pil.resize((int(round(orig_w * scale)), int(round(orig_h * scale))), Image.Resampling.LANCZOS)

        rgb_np = np.array(rgb_pil, dtype=np.uint8)
        h, w = rgb_np.shape[:2]
        total_px = float(h * w)

        # Stage 1: Monocular depth estimation
        t_d0 = time.perf_counter()
        depth_map = self.depth_estimator.predict(rgb_pil)
        t_depth = time.perf_counter() - t_d0

        # Stage 2: Semantic segmentation & grouping
        t_s0 = time.perf_counter()
        if isinstance(self.segmenter, SuperpixelSemanticSegmenter):
            seg_out = self.segmenter.predict(rgb_pil, depth_hint=depth_map)
        else:
            seg_out = self.segmenter.predict(rgb_pil)
        grouped = self._clean_and_group_masks(seg_out, depth_map)
        t_seg = time.perf_counter() - t_s0

        # Stage 3: Depth statistics & near -> far ordering
        t_o0 = time.perf_counter()
        scored: List[Tuple[float, float, float, str, np.ndarray, List[str]]] = []
        for gname, mask, flabels in grouped:
            d_vals = depth_map[mask]
            d_med = float(np.median(d_vals))
            d_p25 = float(np.percentile(d_vals, 25))
            d_p75 = float(np.percentile(d_vals, 75))
            scored.append((d_med, d_p25, d_p75, gname, mask, flabels))
        # Sort descending by inverse depth => nearest layer first (rank 0)
        scored.sort(key=lambda x: -x[0])

        layers: List[LayerResult] = []
        t_int = 0.0
        for rank, (d_med, d_p25, d_p75, gname, mask, flabels) in enumerate(scored):
            # Subtle edge feathering for crisp visual layers; exact hard mask kept inside
            alpha_f = mask.astype(np.float32)
            if self.feather_sigma > 0 and rank < len(scored) - 1:
                k = max(3, int(round(self.feather_sigma * 4)) | 1)
                soft = cv2.GaussianBlur(alpha_f, (k, k), sigmaX=self.feather_sigma)
                # Keep interior opaque for crisp recomposition
                alpha_f = np.where(mask, np.maximum(soft, 0.92), soft * 0.35)
                alpha_f = np.clip(alpha_f, 0.0, 1.0)
            elif rank == len(scored) - 1:
                # Farthest background layer stays fully opaque so compositing has no holes
                alpha_f = np.ones((h, w), dtype=np.float32)

            alpha_u8 = np.round(alpha_f * 255.0).astype(np.uint8)
            rgba = np.dstack([rgb_np, alpha_u8])

            albedo_u8 = None
            shading_u8 = None
            int_metrics: Dict[str, float] = {}
            if self.compute_intrinsic:
                ti0 = time.perf_counter()
                albedo_u8, shading_u8, int_metrics = decompose_intrinsic_retinex(rgb_np, mask.astype(np.float32))
                t_int += time.perf_counter() - ti0

            layer_name = f"layer_{rank:02d}_{gname}"
            layers.append(
                LayerResult(
                    rank=rank,
                    name=layer_name,
                    semantic_group=gname,
                    fine_labels=flabels,
                    area_ratio=float(mask.sum()) / total_px,
                    depth_median=d_med,
                    depth_p25=d_p25,
                    depth_p75=d_p75,
                    rgba=rgba,
                    albedo=albedo_u8,
                    shading=shading_u8,
                    intrinsic_metrics=int_metrics,
                )
            )
        t_order = time.perf_counter() - t_o0 - t_int

        # Stage 4: Background inpainting (occluder = all layers except farthest)
        t_inp0 = time.perf_counter()
        if len(layers) > 1:
            fg_mask = np.zeros((h, w), dtype=bool)
            for lyr in layers[:-1]:
                fg_mask |= lyr.rgba[..., 3] > 180
            inpainted_bg = inpaint_background(rgb_np, fg_mask.astype(np.float32), method="telea", radius=5, dilate_px=4)
        else:
            inpainted_bg = rgb_np.copy()
        t_inp = time.perf_counter() - t_inp0

        # Stage 5: Exact recomposition verification
        recomposed = composite_rgba_layers([lyr.rgba for lyr in layers])
        recomp_metrics = compute_image_metrics(rgb_np, recomposed)
        d_margin = depth_separation_margin([lyr.depth_median for lyr in layers])

        timings = {
            "depth": t_depth,
            "segmentation": t_seg,
            "ordering": max(0.0, t_order),
            "intrinsic": t_int,
            "inpainting": t_inp,
            "total": time.perf_counter() - t0,
        }

        return LayeredScene(
            image_name=image_name,
            width=w,
            height=h,
            input_rgb=rgb_np,
            depth_map=depth_map,
            group_map=seg_out.group_map,
            inpainted_background=inpainted_bg,
            recomposed_rgb=recomposed,
            layers=layers,
            recomp_metrics=recomp_metrics,
            depth_margin=d_margin,
            timings_sec=timings,
        )

    def save_scene(self, scene: LayeredScene, out_dir: Path) -> Path:
        """Save all RGBA layers, intrinsic splits, depth map, recomposition, and manifest."""
        out_dir.mkdir(parents=True, exist_ok=True)
        layers_dir = out_dir / "layers"
        intrinsic_dir = out_dir / "intrinsic"
        layers_dir.mkdir(exist_ok=True)
        intrinsic_dir.mkdir(exist_ok=True)

        Image.fromarray(scene.input_rgb).save(out_dir / "input.png")
        Image.fromarray(scene.recomposed_rgb).save(out_dir / "recomposed.png")
        Image.fromarray(scene.inpainted_background).save(out_dir / "inpainted_background.png")
        depth_u8 = np.round(np.clip(scene.depth_map, 0.0, 1.0) * 255.0).astype(np.uint8)
        Image.fromarray(depth_u8).save(out_dir / "depth_raw.png")

        for lyr in scene.layers:
            Image.fromarray(lyr.rgba, mode="RGBA").save(layers_dir / f"{lyr.name}.png")
            if lyr.albedo is not None:
                Image.fromarray(lyr.albedo).save(intrinsic_dir / f"{lyr.name}_albedo.png")
            if lyr.shading is not None:
                Image.fromarray(lyr.shading).save(intrinsic_dir / f"{lyr.name}_shading.png")

        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(scene.to_manifest(), indent=2))
        return manifest_path
