import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_cookery_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_cookery_dataset", SCRIPT)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


class PrepareCookeryDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.assets = self.source / prepare.ASSET_PATH
        self.textures = self.assets / "textures/item"
        self.textures.mkdir(parents=True)
        (self.assets / "lang").mkdir()
        (self.assets / "lang/en_us.json").write_text(
            json.dumps({"item.kaleidoscope_cookery.apple": "Apple"}),
            encoding="utf-8",
        )
        (self.source / "LICENSE-ASSETS").write_text("test license\n", encoding="utf-8")
        self.apple = self.textures / "apple.png"
        Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(self.apple)
        Image.new("RGBA", (16, 16), (255, 0, 0, 128)).save(
            self.textures / "apple_duplicate.png"
        )
        Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(self.textures / "empty_cup.png")
        Image.new("RGBA", (32, 32), "red").save(self.textures / "fruit_basket_full.png")
        Image.new("RGBA", (16, 144), "blue").save(self.textures / "mystery_tea.png")

    def test_selection_excludes_atlas_strip_and_duplicate(self):
        selected, excluded = prepare.select_images(self.textures)
        self.assertEqual(
            [path.name for path, _ in selected], ["apple.png", "empty_cup.png"]
        )
        self.assertEqual(len(excluded), 3)
        self.assertIn("duplicate", excluded[0]["reason"])
        self.assertIn("UV atlas", excluded[1]["reason"])
        self.assertEqual(excluded[2]["size"], [16, 144])

    def test_preserves_native_originals_composites_alpha_and_pairs_captions(self):
        destination = self.root / "prepared"
        source_bytes = self.apple.read_bytes()
        with patch.object(prepare, "source_commit", return_value=prepare.SOURCE_COMMIT):
            manifest = prepare.prepare_dataset(self.source, destination)
        self.assertEqual(manifest["selected_count"], 2)
        self.assertEqual(manifest["excluded_count"], 3)
        self.assertEqual((destination / "rgba/apple.png").read_bytes(), source_bytes)
        self.assertEqual(self.apple.read_bytes(), source_bytes)
        with Image.open(destination / "rgb/apple.png") as image:
            self.assertEqual(image.size, (16, 16))
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.getpixel((0, 0)), (255, 127, 127))
        with Image.open(destination / "rgb/empty_cup.png") as image:
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
        caption = (destination / "rgb/apple.txt").read_text(encoding="utf-8")
        self.assertIn("kc_item16", caption)
        self.assertIn("apple", caption)
        self.assertIn("white background", caption)
        self.assertNotIn("transparent", caption)
        on_disk = json.loads(
            (destination / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(on_disk, manifest)
        self.assertEqual(
            (destination / "LICENSE-ASSETS.txt").read_bytes(),
            (self.source / "LICENSE-ASSETS").read_bytes(),
        )
        with self.assertRaises(FileExistsError):
            prepare.prepare_dataset(self.source, destination)

    def test_existing_destination_is_never_modified(self):
        destination = self.root / "existing"
        destination.mkdir()
        sentinel = destination / "user.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            prepare.prepare_dataset(self.source, destination)
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
        self.assertEqual(list(destination.iterdir()), [sentinel])

    def test_empty_source_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare.select_images(self.root)

    def test_state_label_is_not_mistaken_for_a_different_item(self):
        name, origin = prepare.display_name("pot_has_oil", {})
        self.assertEqual(name, "wok with oil")
        self.assertIn("state", origin)
        name, origin = prepare.display_name("unknown_item", {})
        self.assertEqual(name, "unknown item")
        self.assertIn("review", origin)


if __name__ == "__main__":
    unittest.main()
