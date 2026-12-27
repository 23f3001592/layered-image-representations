"""Depth estimation and semantic segmentation backends (DL + fast CPU CV)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from skimage.segmentation import slic


# Coarse semantic grouping mapped from ADE20K class labels (case-insensitive substring match).
# Ensures interpretable layer groups aligned with the project specification:
# (people, animals, vehicles, furniture, plants/vegetation, objects, architecture/background).
SEMANTIC_GROUP_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    (
        "people",
        ("person", "people", "human", "man", "woman", "child", "pedestrian"),
    ),
    (
        "animals",
        ("animal", "dog", "cat", "bird", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe"),
    ),
    (
        "vehicles",
        (
            "car",
            "bus",
            "truck",
            "van",
            "bicycle",
            "bike",
            "motorcycle",
            "motorbike",
            "boat",
            "ship",
            "airplane",
            "train",
            "minibike",
            "scooter",
            "tram",
        ),
    ),
    (
        "furniture",
        (
            "chair",
            "sofa",
            "couch",
            "table",
            "desk",
            "bed",
            "cabinet",
            "shelf",
            "bookcase",
            "armchair",
            "stool",
            "bench",
            "ottoman",
            "wardrobe",
            "dresser",
            "swivel chair",
            "coffee table",
        ),
    ),
    (
        "vegetation",
        ("tree", "plant", "grass", "flower", "bush", "palm", "flora", "field"),
    ),
    (
        "sky",
        ("sky", "cloud"),
    ),
    (
        "water",
        ("water", "sea", "river", "lake", "pool", "ocean", "fountain", "waterfall"),
    ),
    (
        "ground",
        ("road", "sidewalk", "floor", "ground", "earth", "sand", "rug", "carpet", "path", "dirt track", "pavement"),
    ),
    (
        "architecture",
        (
            "building",
            "house",
            "wall",
            "window",
            "door",
            "ceiling",
            "fence",
            "bridge",
            "skyscraper",
            "tower",
            "column",
            "railing",
            "stairs",
            "curtain",
            "blind",
            "mountain",
            "hill",
            "rock",
        ),
    ),
]


def get_device():
    """Select best available PyTorch device (CUDA > MPS > CPU)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def map_label_to_group(label: str) -> str:
    """Map a fine-grained ADE20K class name to a coarse semantic group."""
    low = label.lower()
    for group_name, keywords in SEMANTIC_GROUP_RULES:
        for kw in keywords:
            if kw in low:
                return group_name
    return "objects"


@dataclass
class SegmentationOutput:
    """Raw semantic segmentation result."""

    class_map: np.ndarray  # (H, W) int32 ADE20K class ids
    group_map: np.ndarray  # (H, W) int32 coarse group ids
    id_to_group: Dict[int, str]
    id_to_label: Dict[int, str]
    group_to_id: Dict[str, int]


class DepthAnythingEstimator:
    """Monocular depth estimation using Depth Anything V2 Small (HuggingFace)."""

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device=None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        if self.device is None:
            self.device = get_device()
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()

    def predict(self, image: Image.Image) -> np.ndarray:
        """Predict normalized inverse depth in [0, 1] where higher = nearer."""
        import torch
        import torch.nn.functional as F

        self._load()
        orig_w, orig_h = image.size
        with torch.no_grad():
            inputs = self._processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            pred_depth = outputs.predicted_depth
            depth = F.interpolate(
                pred_depth.unsqueeze(1),
                size=(orig_h, orig_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0).squeeze(0)
            depth_np = depth.float().cpu().numpy()
        d_min = float(depth_np.min())
        d_max = float(depth_np.max())
        if d_max - d_min > 1e-6:
            depth_norm = (depth_np - d_min) / (d_max - d_min)
        else:
            depth_norm = np.zeros_like(depth_np, dtype=np.float32)
        return depth_norm.astype(np.float32)


class SegFormerSegmenter:
    """Semantic segmentation using SegFormer-B2 fine-tuned on ADE20K."""

    def __init__(
        self,
        model_id: str = "nvidia/segformer-b2-finetuned-ade-512-512",
        device=None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._processor = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        if self.device is None:
            self.device = get_device()
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForSemanticSegmentation.from_pretrained(self.model_id)
        self._model.to(self.device)
        self._model.eval()

    def predict(self, image: Image.Image) -> SegmentationOutput:
        """Predict dense semantic class map and coarse group map."""
        import torch
        import torch.nn.functional as F

        self._load()
        orig_w, orig_h = image.size
        with torch.no_grad():
            inputs = self._processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            logits = outputs.logits
            upsampled = F.interpolate(
                logits,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            class_map = upsampled.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)

        raw_id2label = getattr(self._model.config, "id2label", {})
        id_to_label = {int(k): str(v) for k, v in raw_id2label.items()}

        unique_groups = sorted({map_label_to_group(id_to_label.get(int(cid), "objects")) for cid in np.unique(class_map)})
        group_to_id = {g: idx for idx, g in enumerate(unique_groups)}
        id_to_group = {idx: g for g, idx in group_to_id.items()}

        group_map = np.zeros_like(class_map, dtype=np.int32)
        for cid in np.unique(class_map):
            group_name = map_label_to_group(id_to_label.get(int(cid), "objects"))
            group_map[class_map == cid] = group_to_id[group_name]

        return SegmentationOutput(
            class_map=class_map,
            group_map=group_map,
            id_to_group=id_to_group,
            id_to_label=id_to_label,
            group_to_id=group_to_id,
        )


class MultiCueDepthEstimator:
    """Fast CPU monocular depth estimator fusing perspective, focus, dark-channel & saliency cues.

    Outputs normalized inverse depth in [0, 1] where higher values correspond to nearer surfaces.
    """

    def predict(self, image: Image.Image) -> np.ndarray:
        rgb = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
        h, w = rgb.shape[:2]

        # 1. Vertical ground-plane perspective prior (lower pixels tend to be closer)
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        perspective = np.broadcast_to(yy, (h, w)).copy()

        # 2. Local sharpness / defocus cue (in-focus foreground has stronger high-freq energy)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        sharp = cv2.GaussianBlur(lap, (0, 0), sigmaX=max(5.0, min(h, w) * 0.04))
        s_p95 = float(np.percentile(sharp, 95))
        sharp_norm = np.clip(sharp / max(s_p95, 1e-5), 0.0, 1.0)

        # 3. Dark channel inverse (atmospheric haze increases brightness of dark channel with depth)
        dark = np.min(rgb, axis=2)
        k = max(9, int(round(min(h, w) * 0.03)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        dark_eroded = cv2.erode(dark, kernel)
        haze_inv = 1.0 - np.clip(dark_eroded, 0.0, 1.0)

        # 4. Spectral / color-contrast saliency (salient centered objects tend to be foreground)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        mean_lab = lab.mean(axis=(0, 1), keepdims=True)
        color_dist = np.linalg.norm(lab - mean_lab, axis=2)
        c_p95 = float(np.percentile(color_dist, 95))
        sal = np.clip(color_dist / max(c_p95, 1e-5), 0.0, 1.0)
        sal = cv2.GaussianBlur(sal, (0, 0), sigmaX=max(4.0, min(h, w) * 0.025))

        # Slight center bias for hero subjects
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        yy_c = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        center = np.exp(-1.2 * (xx * xx + 0.9 * yy_c * yy_c))

        depth_raw = 0.36 * perspective + 0.24 * sharp_norm + 0.18 * haze_inv + 0.16 * sal + 0.06 * center
        # Edge-preserving bilateral refinement aligned to image appearance
        guide_u8 = np.round(gray * 255.0).astype(np.uint8)
        depth_smooth = cv2.bilateralFilter(depth_raw.astype(np.float32), d=9, sigmaColor=0.18, sigmaSpace=15)
        # Re-normalize robustly
        p2, p98 = np.percentile(depth_smooth, [2, 98])
        depth_norm = np.clip((depth_smooth - p2) / max(p98 - p2, 1e-5), 0.0, 1.0)
        return depth_norm.astype(np.float32)


def _classify_region_semantic(
    rgb_region: np.ndarray,
    hsv_region: np.ndarray,
    y_mean: float,
    area_ratio: float,
    depth_med: float,
    sharpness_med: float,
) -> Tuple[str, str]:
    """Assign an interpretable semantic group and fine label to a clustered image region."""
    r, g, b = float(rgb_region[0]), float(rgb_region[1]), float(rgb_region[2])
    h_deg = float(hsv_region[0]) * 2.0  # OpenCV hue is [0, 180]
    sat = float(hsv_region[1]) / 255.0
    val = float(hsv_region[2]) / 255.0

    # Sky: high in image, bright, blueish or warm sunset/cloud
    if y_mean < 0.38 and val > 0.58 and (175 <= h_deg <= 245 or sat < 0.22):
        return "sky", "sky / upper backdrop"
    # Vegetation: predominantly green hue with noticeable saturation
    if 65 <= h_deg <= 165 and g > r * 1.04 and g > b * 1.04 and sat > 0.18:
        return "vegetation", "foliage / grass"
    # Water: lower/mid region, strongly blue/cyan
    if y_mean > 0.35 and 170 <= h_deg <= 235 and b > r * 1.12 and sat > 0.22:
        return "water", "water / reflective surface"
    # Ground / road: lower portion, relatively low saturation or large area
    if y_mean > 0.68 and area_ratio > 0.08 and sat < 0.35:
        return "ground", "ground / road / floor"
    # Foreground salient object (warm/high contrast/sharp/near)
    if depth_med >= 0.52 and (sat > 0.28 or sharpness_med > 0.35) and area_ratio < 0.48:
        if 0 <= h_deg <= 38 or h_deg >= 330:
            return "objects", "warm foreground subject"
        return "objects", "foreground subject"
    # Architecture / structured background
    if area_ratio > 0.12 and sat < 0.30:
        return "architecture", "structure / background plane"
    return "background", "midground / ambient region"


class SuperpixelSemanticSegmenter:
    """Fast CPU semantic region grouping using SLIC superpixels + CIELAB k-means."""

    def __init__(self, num_segments: int = 160, num_clusters: int = 5) -> None:
        self.num_segments = num_segments
        self.num_clusters = num_clusters

    def predict(self, image: Image.Image, depth_hint: np.ndarray | None = None) -> SegmentationOutput:
        rgb_u8 = np.array(image.convert("RGB"), dtype=np.uint8)
        rgb_f = rgb_u8.astype(np.float32) / 255.0
        lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
        gray = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2GRAY)
        sharp = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        h, w = rgb_u8.shape[:2]

        segments = slic(rgb_f, n_segments=self.num_segments, compactness=16.0, start_label=0)
        n_sp = int(segments.max()) + 1
        yy_grid, xx_grid = np.indices((h, w), dtype=np.float32)
        yy_norm = yy_grid / max(h - 1, 1)
        xx_norm = xx_grid / max(w - 1, 1)

        # Build feature vector per superpixel: [L, a, b, spatial_y, spatial_x, depth]
        feats = np.zeros((n_sp, 6), dtype=np.float32)
        for sp_id in range(n_sp):
            m = segments == sp_id
            if not m.any():
                continue
            feats[sp_id, 0] = lab[m, 0].mean() / 255.0
            feats[sp_id, 1] = lab[m, 1].mean() / 255.0 * 1.35
            feats[sp_id, 2] = lab[m, 2].mean() / 255.0 * 1.35
            feats[sp_id, 3] = yy_norm[m].mean() * 0.72
            feats[sp_id, 4] = xx_norm[m].mean() * 0.25
            feats[sp_id, 5] = (depth_hint[m].mean() * 0.65) if depth_hint is not None else 0.0

        k = min(self.num_clusters, n_sp)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.05)
        _, labels_sp, _ = cv2.kmeans(feats, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        labels_sp = labels_sp.reshape(-1)
        class_map = labels_sp[segments].astype(np.int32)

        id_to_label: Dict[int, str] = {}
        id_to_group: Dict[int, str] = {}
        group_to_id: Dict[str, int] = {}
        used_names: Dict[str, int] = {}
        group_map = np.zeros_like(class_map, dtype=np.int32)

        for cid in range(k):
            m = class_map == cid
            if not m.any():
                continue
            area_r = float(m.sum()) / float(h * w)
            d_med = float(np.median(depth_hint[m])) if depth_hint is not None else 0.5
            s_med = float(np.median(sharp[m]))
            gname, flabel = _classify_region_semantic(
                rgb_u8[m].mean(axis=0),
                hsv[m].mean(axis=0),
                float(yy_norm[m].mean()),
                area_r,
                d_med,
                s_med,
            )
            # Keep distinct clusters separate even if they share a broad semantic category
            count = used_names.get(gname, 0)
            used_names[gname] = count + 1
            unique_g = gname if count == 0 else f"{gname}_{count + 1}"

            gid = len(id_to_group)
            id_to_group[gid] = unique_g
            group_to_id[unique_g] = gid
            id_to_label[cid] = flabel
            group_map[m] = gid

        return SegmentationOutput(
            class_map=class_map,
            group_map=group_map,
            id_to_group=id_to_group,
            id_to_label=id_to_label,
            group_to_id=group_to_id,
        )
