"""Build a portable training ZIP from an explicit allowlist, never the full project."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("dataset/prepared/cookery-16x16")
CORE = (
    Path("cloud.py"),
    Path("CLOUD_README.md"),
    Path("requirements-cloud.txt"),
    Path("configs/native-ddpm-16.json"),
    Path("scripts/native_ddpm.py"),
)


def collect_files(root):
    root = root.resolve()
    manifest_path = root / DATASET / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["native_resolution"] != [16, 16]:
        raise ValueError("Expected a native 16x16 dataset")
    if len(manifest["samples"]) != manifest["selected_count"]:
        raise ValueError("Manifest sample count is inconsistent")
    files = list(CORE) + [
        DATASET / name
        for name in ("manifest.json", "ATTRIBUTION.md", "LICENSE-ASSETS.txt")
    ]
    for sample in manifest["samples"]:
        name = sample["file"]
        if Path(name).name != name or Path(name).suffix != ".png":
            raise ValueError(f"Invalid image basename: {name}")
        for directory, hash_key in (("rgb", "rgb_sha256"), ("rgba", "source_sha256")):
            relative = DATASET / directory / name
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"File escapes the project: {relative}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != sample[hash_key]:
                raise ValueError(f"Image hash mismatch: {relative}")
            files.append(relative)
        files.append((DATASET / "rgb" / name).with_suffix(".txt"))
    if len(files) != len(set(files)):
        raise ValueError("Duplicate archive entries")
    for relative in files:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or invalid bundle file: {relative}")
    return sorted(files), manifest["selected_count"]


def build_bundle(root, destination):
    files, count = collect_files(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    entries = {}
    with zipfile.ZipFile(
        destination, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for relative in files:
            data = (root / relative).read_bytes()
            archive.writestr(relative.as_posix(), data)
            entries[relative.as_posix()] = hashlib.sha256(data).hexdigest()
        archive.writestr(
            "bundle-manifest.json",
            json.dumps(
                {
                    "native_resolution": [16, 16],
                    "training_images": count,
                    "pretrained_weights_included": False,
                    "accounts_and_local_logs_included": False,
                    "files": entries,
                },
                indent=2,
            )
            + "\n",
        )
    return {
        "path": str(destination),
        "training_images": count,
        "bytes": destination.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/cookery-native-16-cloud.zip"
    )
    args = parser.parse_args()
    print(json.dumps(build_bundle(ROOT, args.output.resolve()), indent=2))


if __name__ == "__main__":
    main()
