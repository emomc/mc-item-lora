import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "build_cloud_bundle", ROOT / "scripts/build_cloud_bundle.py"
)
bundle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bundle)


class CloudBundleTests(unittest.TestCase):
    def test_bundle_has_only_allowlisted_files_with_exact_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "cloud.zip"
            result = bundle.build_bundle(ROOT, destination)
            self.assertEqual(result["training_images"], 171)
            expected, _ = bundle.collect_files(ROOT)
            with zipfile.ZipFile(destination) as archive:
                self.assertIsNone(archive.testzip())
                names = set(archive.namelist())
                self.assertEqual(
                    names,
                    {path.as_posix() for path in expected} | {"bundle-manifest.json"},
                )
                manifest = json.loads(archive.read("bundle-manifest.json"))
                self.assertFalse(manifest["pretrained_weights_included"])
                self.assertFalse(manifest["accounts_and_local_logs_included"])
                for name, digest in manifest["files"].items():
                    self.assertEqual(
                        hashlib.sha256(archive.read(name)).hexdigest(), digest
                    )
                self.assertEqual(
                    len(
                        [
                            name
                            for name in names
                            if "/rgb/" in name and name.endswith(".png")
                        ]
                    ),
                    171,
                )

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "existing.zip"
            destination.write_bytes(b"user file")
            with self.assertRaises(FileExistsError):
                bundle.build_bundle(ROOT, destination)
            self.assertEqual(destination.read_bytes(), b"user file")


if __name__ == "__main__":
    unittest.main()
