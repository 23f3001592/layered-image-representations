"""Prepare a diverse multi-domain benchmark dataset in data/samples/.

Covers all domains mentioned in the project brief:
- Photorealistic people / indoor (skimage astronaut, coffee)
- Photorealistic animals (skimage chelsea / cat)
- Photorealistic outdoor street / architecture / vehicles (downloaded from Wikimedia Commons if reachable, with graceful fallback)
- Stylized / flat vector graphic landscape (deterministically synthesized)
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

from PIL import Image
from skimage import data

from generate_vector_sample import create_stylized_landscape


def _try_download(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DLCV-LayeredRepr/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read()
        dest.write_bytes(raw)
        # Validate image readability
        with Image.open(dest) as im:
            im.convert("RGB").save(dest)
        return True
    except Exception as exc:
        print(f"[WARN] Could not download {url}: {exc}")
        if dest.exists():
            dest.unlink()
        return False


def main() -> None:
    out_dir = Path("data/samples")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Photorealistic person + foreground/background objects
    Image.fromarray(data.astronaut()).save(out_dir / "01_person_astronaut.png")
    # 2. Photorealistic animal (cat)
    Image.fromarray(data.chelsea()).save(out_dir / "02_animal_cat.png")
    # 3. Photorealistic indoor tabletop / coffee
    Image.fromarray(data.coffee()).save(out_dir / "03_indoor_coffee.png")
    # 4. Photorealistic outdoor architecture / street scene (Wikimedia public domain / CC)
    street_ok = _try_download(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/New_york_times_square-terabass.jpg/800px-New_york_times_square-terabass.jpg",
        out_dir / "04_outdoor_street.jpg",
    )
    if not street_ok:
        # Fallback to skimage built-in outdoor/nature scene (hubble/rocket/camera)
        Image.fromarray(data.rocket()).save(out_dir / "04_outdoor_rocket.png")

    # 5. Stylized / vector graphic synthetic scene
    create_stylized_landscape(out_dir / "05_stylized_landscape.png")

    print("Prepared samples:")
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            with Image.open(p) as im:
                print(f"  - {p.name}: {im.size[0]}x{im.size[1]} ({im.mode})")


if __name__ == "__main__":
    main()
