"""Create new ZJU-Leaper PNG images directly from official originals at either model size."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

INDEX = Path(__file__).resolve().parents[1] / "configs/zju_png_ids.json"


def build(raw, destination, size, index=INDEX):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose an unused directory: {destination}")
    if size not in (256, 512):
        raise ValueError("Expected 256 or 512 pixels")
    classes = json.loads(index.read_text())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / "data"
        seen = set()
        for label, groups in classes.items():
            official = json.loads((raw / "ImageSets/Patterns" / (label + ".json")).read_text())
            for kind, ids in groups.items():
                pool = (set(official["normal"]["train"]) if kind == "normal"
                        else {n for names in official["defect"].values() for n in names})
                for number, key in enumerate(ids, 1):
                    if key in seen or key not in pool:
                        raise ValueError(f"Duplicate or wrong source ID: {label} {key}")
                    seen.add(key)
                    if kind == "normal":
                        target = output / "fabric/train/good/all" / (key + ".png")
                    else:
                        target = output / "fabric/test" / label / f"{number:03}.png"
                        mask = output / "fabric/ground_truth" / label / target.name
                        convert(raw / "Annotations/masks" / (key + ".png"), mask, size, mask=True)
                    convert(raw / "Images" / (key + ".jpg"), target, size)
        output.rename(destination)


def convert(source, target, size, mask=False):
    target.parent.mkdir(exist_ok=True, parents=True)
    with Image.open(source) as im:
        if im.mode != "L" or im.size != (512, 512):
            raise ValueError(f"Expected original grayscale source: {source}")
        pixels = im
        if size != 512:
            pixels = im.resize((size, size), Image.Resampling.NEAREST if mask else Image.Resampling.LANCZOS)
        if mask and size == 512:
            shutil.copyfile(source, target)
        else:
            pixels.save(target, format="PNG")
        with Image.open(target) as check:
            if check.format != "PNG" or check.mode != "L" or check.size != pixels.size or check.tobytes() != pixels.tobytes():
                raise ValueError(f"PNG roundtrip failed: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(256, 512), required=True)
    args = parser.parse_args()
    build(args.raw, args.out, args.size)
