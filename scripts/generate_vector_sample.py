"""Generate crisp stylized/vector-style sample scene with natural shading gradients."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np


def create_stylized_landscape(out_path: Path, width: int = 768, height: int = 512) -> None:
    """Create a rich flat-vector / stylized 2D landscape scene for cross-domain testing."""
    # Sky gradient
    yy = np.linspace(0, 1, height)[:, None]
    sky_top = np.array([72, 149, 239])
    sky_bot = np.array([255, 224, 178])
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    for c in range(3):
        rgb[:, :, c] = sky_top[c] * (1.0 - yy) + sky_bot[c] * yy
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")

    # Sun with soft halo
    draw.ellipse([545, 55, 675, 185], fill=(255, 235, 150, 70))
    draw.ellipse([570, 80, 650, 160], fill=(255, 210, 80, 255))

    # Stylized clouds
    for cx, cy, r in [(140, 95, 28), (170, 85, 34), (205, 98, 25), (360, 120, 24), (388, 112, 30), (418, 122, 22)]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(255, 255, 255, 235))

    # Distant mountains
    draw.polygon([(0, 310), (140, 170), (290, 290), (430, 155), (600, 275), (768, 185), (768, 360), (0, 360)], fill=(116, 136, 170, 255))
    draw.polygon([(140, 170), (185, 215), (140, 205), (105, 212)], fill=(235, 242, 250, 240))
    draw.polygon([(430, 155), (480, 205), (430, 192), (385, 200)], fill=(235, 242, 250, 240))

    # Rolling green hills
    draw.ellipse([-120, 245, 480, 480], fill=(76, 148, 92, 255))
    draw.ellipse([260, 260, 920, 500], fill=(60, 128, 78, 255))

    # Small house on midground hill
    draw.rectangle([475, 262, 575, 336], fill=(238, 225, 205, 255), outline=(90, 75, 60, 255), width=2)
    draw.polygon([(462, 265), (525, 220), (588, 265)], fill=(185, 72, 62, 255))
    draw.rectangle([512, 295, 538, 336], fill=(110, 70, 45, 255))
    draw.rectangle([488, 278, 506, 296], fill=(135, 200, 235, 255))
    draw.rectangle([544, 278, 562, 296], fill=(135, 200, 235, 255))

    # Winding road foreground
    draw.polygon([(0, 395), (768, 365), (768, 465), (0, 512)], fill=(78, 84, 92, 255))
    for x in range(20, 760, 90):
        y = int(445 - (x / 768.0) * 32)
        draw.line([(x, y), (x + 42, y - 2)], fill=(245, 210, 95, 255), width=5)

    # Stylized trees (near foreground + midground)
    for tx, ty, sc in [(95, 355, 1.05), (215, 340, 0.8), (670, 348, 1.15)]:
        tw = int(14 * sc)
        th = int(62 * sc)
        draw.rectangle([tx - tw // 2, ty - th, tx + tw // 2, ty], fill=(102, 68, 42, 255))
        draw.ellipse([tx - int(46 * sc), ty - th - int(66 * sc), tx + int(46 * sc), ty - th + int(16 * sc)], fill=(45, 125, 68, 255))
        draw.ellipse([tx - int(32 * sc), ty - th - int(58 * sc), tx + int(22 * sc), ty - th - int(6 * sc)], fill=(70, 158, 88, 235))

    # Red foreground car
    cx, cy = 300, 385
    # Shadow
    draw.ellipse([cx - 8, cy + 54, cx + 198, cy + 74], fill=(35, 38, 44, 155))
    # Car body
    draw.rounded_rectangle([cx, cy + 16, cx + 190, cy + 60], radius=14, fill=(215, 52, 52, 255))
    draw.polygon([(cx + 32, cy + 18), (cx + 58, cy - 22), (cx + 138, cy - 22), (cx + 162, cy + 18)], fill=(228, 68, 64, 255))
    # Windows
    draw.polygon([(cx + 42, cy + 14), (cx + 62, cy - 15), (cx + 96, cy - 15), (cx + 96, cy + 14)], fill=(175, 222, 248, 255))
    draw.polygon([(cx + 102, cy + 14), (cx + 102, cy - 15), (cx + 134, cy - 15), (cx + 152, cy + 14)], fill=(175, 222, 248, 255))
    # Wheels
    for wx in [cx + 42, cx + 148]:
        draw.ellipse([wx - 22, cy + 40, wx + 22, cy + 84], fill=(34, 38, 44, 255))
        draw.ellipse([wx - 10, cy + 52, wx + 10, cy + 72], fill=(205, 212, 222, 255))

    # Subtle foreground grass strip
    draw.polygon([(0, 470), (768, 445), (768, 512), (0, 512)], fill=(58, 128, 68, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved stylized vector scene to {out_path}")


if __name__ == "__main__":
    create_stylized_landscape(Path("data/samples/stylized_landscape.png"))
