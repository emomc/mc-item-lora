import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/native_ddpm.py"
SPEC = importlib.util.spec_from_file_location("native_ddpm", SCRIPT)
native = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(native)
torch.set_num_threads(2)


class NativeDDPMTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = self.root / "rgb"
        self.dataset.mkdir()
        Image.new("RGB", (16, 16), (0, 127, 255)).save(self.dataset / "one.png")
        Image.new("RGB", (16, 16), (255, 127, 0)).save(self.dataset / "two.png")
        self.settings = json.loads(native.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        self.settings.update(
            dataset_dir=str(self.dataset),
            max_train_steps=2,
            batch_size=2,
            block_out_channels=[8, 16, 16],
            layers_per_block=1,
            num_train_timesteps=10,
            save_every=2,
            log_every=1,
            sample_count=1,
            num_inference_steps=2,
            num_threads=2,
        )

    def test_normalization_keeps_exact_native_pixels(self):
        images, digest = native.load_images(self.dataset, 16)
        self.assertEqual(tuple(images.shape), (2, 3, 16, 16))
        np.testing.assert_allclose(images[0, :, 0, 0], [-1, 127 / 127.5 - 1, 1])
        self.assertEqual(len(digest), 64)

    def test_mismatched_size_and_alpha_are_not_silently_converted(self):
        with self.assertRaisesRegex(ValueError, "resizing"):
            native.load_images(self.dataset, 32)
        Image.new("RGBA", (16, 16), "red").save(self.dataset / "one.png")
        with self.assertRaisesRegex(ValueError, "RGB"):
            native.load_images(self.dataset, 16)

    def test_manifest_detects_modified_pixels(self):
        native.write_json(
            self.root / "manifest.json",
            {
                "native_resolution": [16, 16],
                "samples": [
                    {"file": name, "rgb_sha256": "incorrect"}
                    for name in ("one.png", "two.png")
                ],
            },
        )
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            native.load_images(self.dataset, 16)

    def test_provenance_copies_from_the_supplied_root(self):
        source = self.root / "run"
        source.mkdir()
        destination = self.root / "samples"
        destination.mkdir()
        for name in ("ATTRIBUTION.md", "LICENSE-ASSETS.txt", "manifest.json"):
            (source / name).write_text(name, encoding="utf-8")
        native.copy_provenance(source, destination)
        for name in ("ATTRIBUTION.md", "LICENSE-ASSETS.txt", "manifest.json"):
            self.assertEqual(
                (destination / name).read_bytes(), (source / name).read_bytes()
            )

    def test_unet_supports_all_three_native_sizes(self):
        for size in (16, 32, 64):
            with self.subTest(size=size):
                settings = {**self.settings, "resolution": size}
                native.validate_settings(settings)
                model = native.build_model(settings)
                with torch.no_grad():
                    output = model(
                        torch.randn(1, 3, size, size), torch.tensor([1])
                    ).sample
                self.assertEqual(tuple(output.shape), (1, 3, size, size))

    def test_resume_matches_uninterrupted_updates_and_saves_native_png(self):
        cpu = torch.device("cpu")
        uninterrupted = self.root / "uninterrupted"
        native.train(self.settings, uninterrupted, cpu)
        checkpoint = uninterrupted / "checkpoints/step-00000002"
        original = native.UNet2DModel.from_pretrained(
            checkpoint / "unet", local_files_only=True
        )
        first = self.root / "first"
        native.train({**self.settings, "max_train_steps": 1}, first, cpu)
        resumed = self.root / "resumed"
        native.train(self.settings, resumed, cpu, first / "checkpoints/step-00000001")
        restored = native.UNet2DModel.from_pretrained(
            resumed / "checkpoints/step-00000002/unet", local_files_only=True
        )
        for key, value in original.state_dict().items():
            torch.testing.assert_close(
                value, restored.state_dict()[key], rtol=0, atol=0
            )
        sample = resumed / "samples/step-00000002/item-000.png"
        with Image.open(sample) as image:
            self.assertEqual(image.size, (16, 16))
            self.assertEqual(image.mode, "RGB")
        info = json.loads((resumed / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(info["status"], "completed")
        self.assertEqual(info["start_step"], 1)
        with self.assertRaises(FileExistsError):
            native.train(self.settings, uninterrupted, cpu)

    def test_resume_rejects_different_data_and_training_settings(self):
        output = self.root / "run"
        native.train(self.settings, output, torch.device("cpu"))
        checkpoint = output / "checkpoints/step-00000002"
        _, fingerprint = native.load_images(self.dataset, 16)
        with self.assertRaisesRegex(ValueError, "dataset"):
            native.restore_checkpoint(
                checkpoint, self.settings, "different", torch.device("cpu")
            )
        changed = {**self.settings, "learning_rate": 0.001}
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            native.restore_checkpoint(
                checkpoint, changed, fingerprint, torch.device("cpu")
            )


if __name__ == "__main__":
    unittest.main()
