"""Prepare native 16x16 Cookery item icons without changing the source checkout."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
SOURCE_COMMIT = "2f4e386ce23f49a385ddf003c67fc6415c55417a"
SOURCE_URL = "https://github.com/KaleidoscopeMods/KaleidoscopeCookery"
ASSET_PATH = Path("src/main/resources/assets/kaleidoscope_cookery")
NAME_OVERRIDES = {
    "cold_cut_ham_slices_gui": "cold cut ham slices",
    "kitchen_shovel_has_oil": "cooking spatula with oil",
    "kitchen_shovel_no_oil": "cooking spatula",
    "pot_has_oil": "wok with oil",
    "pot_no_oil": "empty wok",
    "raw_dough_0": "raw dough",
    "raw_dough_2": "raw dough preparation stage two",
    "raw_dough_3": "raw dough preparation stage three",
    "raw_dough_4": "raw dough preparation stage four",
    "recipe_item_has_recipe": "written recipe",
    "recipe_item_no_recipe": "blank recipe",
    "steamer_has_items": "steamer with food",
    "steamer_no_items": "empty steamer",
    "transmutation_lunch_bag_has_items": "filled transmutation lunch bag",
    "transmutation_lunch_bag_no_items": "empty transmutation lunch bag",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def source_commit(source):
    commit = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f"Expected source commit {SOURCE_COMMIT}, found {commit}")
    dirty = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain"], text=True
    )
    if dirty.strip():
        raise ValueError("Source checkout has changes; inspect them before preparing.")
    return commit


def select_images(texture_dir):
    selected, excluded, seen = [], [], {}
    for path in sorted(texture_dir.glob("*.png")):
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
            size = list(rgba.size)
            if path.name == "fruit_basket_full.png":
                reason = "3D model UV atlas, not a standalone item icon"
            elif rgba.size != (16, 16):
                reason = (
                    "not a native static 16x16 icon (animation strip or other size)"
                )
            else:
                digest = sha256(rgba.tobytes())
                if digest not in seen:
                    seen[digest] = path.name
                    selected.append((path, digest))
                    continue
                reason = f"duplicate RGBA pixels of {seen[digest]}"
        excluded.append({"file": path.name, "size": size, "reason": reason})
    if not selected:
        raise ValueError(f"No native 16x16 icons found in {texture_dir}")
    return selected, excluded


def display_name(stem, language):
    if stem in NAME_OVERRIDES:
        return NAME_OVERRIDES[stem], "manual filename/state label"
    for prefix in ("item", "block"):
        key = f"{prefix}.kaleidoscope_cookery.{stem}"
        if key in language:
            return language[key], key
    return stem.replace("_", " "), "filename fallback; review caption"


def prepare_dataset(source, destination, trigger="kc_item16"):
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing destination: {destination}"
        )
    commit = source_commit(source)
    asset_root = source / ASSET_PATH
    language = json.loads((asset_root / "lang/en_us.json").read_text(encoding="utf-8"))
    license_bytes = (source / "LICENSE-ASSETS").read_bytes()
    selected, excluded = select_images(asset_root / "textures/item")

    # Keep the unchanged alpha originals separate from the explicitly composited RGB.
    destination.mkdir(parents=True, exist_ok=False)
    rgba_dir, rgb_dir = destination / "rgba", destination / "rgb"
    rgba_dir.mkdir()
    rgb_dir.mkdir()
    samples = []
    for path, pixel_hash in selected:
        name, label_source = display_name(path.stem, language)
        caption = (
            f"{trigger}, minecraft style item icon, 16x16 pixel art, "
            f"{name.lower()}, isolated on a white background"
        )
        shutil.copy2(path, rgba_dir / path.name)
        with Image.open(path) as image:
            rgba = image.convert("RGBA")
            white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(white, rgba).convert("RGB")
            rgb.save(rgb_dir / path.name)
        caption_path = rgb_dir / f"{path.stem}.txt"
        caption_path.write_text(caption + "\n", encoding="utf-8")
        samples.append(
            {
                "file": path.name,
                "source": path.relative_to(source).as_posix(),
                "size": [16, 16],
                "source_sha256": sha256(path.read_bytes()),
                "rgba_pixels_sha256": pixel_hash,
                "rgb_sha256": sha256((rgb_dir / path.name).read_bytes()),
                "caption": caption,
                "label_source": label_source,
            }
        )

    manifest = {
        "source_repository": SOURCE_URL,
        "source_commit": commit,
        "asset_license": "CC BY-NC-SA 4.0",
        "attribution": "Copyright (c) 2025, Kaleidoscope Official Production Team",
        "native_resolution": [16, 16],
        "selected_count": len(samples),
        "excluded_count": len(excluded),
        "trigger": trigger,
        "rgb_background": [255, 255, 255],
        "resampling": "none; all selected images remain native 16x16",
        "rgba": "unchanged source PNG files",
        "rgb": "alpha composited on white; paired with UTF-8 captions",
        "status": "staged only; captions need review; no training started",
        "split": "not split; group item variants before any held-out evaluation",
        "samples": samples,
        "excluded": excluded,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (destination / "LICENSE-ASSETS.txt").write_bytes(license_bytes)
    (destination / "ATTRIBUTION.md").write_text(
        "# Kaleidoscope Cookery Native 16x16 Item Dataset\n\n"
        "Copyright (c) 2025, Kaleidoscope Official Production Team.\n\n"
        f"Source: {SOURCE_URL}\n\nCommit: `{commit}`.\n\n"
        "Asset license: CC BY-NC-SA 4.0. See LICENSE-ASSETS.txt and "
        "https://creativecommons.org/licenses/by-nc-sa/4.0/.\n\n"
        "Preparation: selected static native 16x16 item icons, removed duplicate "
        "RGBA pixels, excluded the UV atlas and animation strips, kept original "
        "PNGs in rgba/, composited white-background RGB copies in rgb/, and "
        "added captions using source item names or filename/state labels. "
        "No resampling or new image detail was introduced.\n\n"
        "RGB captions describe a white background, not transparency. Standard "
        "RGB diffusion training does not provide an alpha output channel. "
        "Review captions before training. No endorsement is implied.\n\n"
        "This staging set is for local noncommercial experimentation. Retain "
        "attribution and applicable license obligations. Model/output licensing "
        "is not determined by this preparation script.\n\n"
        "Training has not started. Current Kohya SDXL U-Net shape tests reject "
        "a native 16x16 training canvas. Choose a compatible model/canvas "
        "explicitly before connecting this staging set to a trainer.\n",
        encoding="utf-8",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=PROJECT / "dataset/source/KaleidoscopeCookery"
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=PROJECT / "dataset/prepared/cookery-16x16",
    )
    args = parser.parse_args()
    manifest = prepare_dataset(args.source.resolve(), args.destination.resolve())
    print(
        json.dumps(
            {
                "destination": str(args.destination.resolve()),
                "selected_count": manifest["selected_count"],
                "excluded_count": manifest["excluded_count"],
                "training_started": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
