"""Exercise the actual paired image and mask datasets without a GPU."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ldm.data.personalized import Personalized_mvtec_encoder, Personalized_mvtec_mask


class TrainingSplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        Path("name-anomaly.txt").write_text("fabric+a\nfabric+b\n")
        for cls in ("a", "b"):
            for directory in ("test", "ground_truth"):
                root = Path("fabric", directory, cls)
                root.mkdir(parents=True)
                for index in (10, 1, 3, 2, 6, 5, 4, 12, 8, 7, 9):
                    im = Image.new("RGB", (8, 8), (index, ord(cls), 0))
                    if directory == "ground_truth":
                        im = Image.new("L", (8, 8))
                        im.putpixel((0, 0), 255)
                    im.save(root / f"{index}.png")
        root = Path("fabric/train/good/all")
        root.mkdir(parents=True)
        Image.new("L", (8, 8), 50).save(root / "shared.png")

    def test_mask_validation_excludes_support_and_covers_next_three(self):
        train = Personalized_mvtec_mask(".", "fabric", "a", repeats=5)
        val = Personalized_mvtec_mask(".", "fabric", "a", set="val", repeats=5)
        self.assertEqual(len(train), 15)
        self.assertEqual([Path(p).stem for p in train.mask_files], ["1", "2", "3"])
        self.assertEqual([Path(p).stem for p in val.mask_files], ["4", "5", "6"])
        self.assertEqual(len(val), 3)

    def test_shared_normals_retain_class_weight_without_copying_pixels(self):
        bg = Personalized_mvtec_encoder(".", set="bg_only", size=8, repeats=2)
        val = Personalized_mvtec_encoder(".", set="validate", size=8)
        self.assertEqual((len(bg), len(val)), (16, 6))
        self.assertEqual([bg[i]["name"] for i in (6, 7)], ["fabric+a", "fabric+b"])
        self.assertTrue(np.shares_memory(bg[6]["image"], bg[7]["image"]))
        self.assertTrue(np.all(bg[6]["mask"] == 1))
        self.assertEqual(bg[0]["mask"][0, 0], 0)
        self.assertEqual(val[0]["mask"][0, 0], 1)
        self.assertEqual([Path(p).stem for p in val.img_files], ["4", "5", "6"] * 2)
        self.assertFalse(set(bg.img_files) & set(val.img_files))

    def test_reject_renamed_validation_image_in_normal_pool(self):
        from main import DataModuleFromConfig
        with Image.open("fabric/test/a/4.png") as im:
            im.save("fabric/train/good/all/copy.bmp")

        def config(split):
            return {"target": "ldm.data.personalized.Personalized_mvtec_encoder",
                    "params": {"mvtec_path": ".", "set": split, "size": 8}}

        module = DataModuleFromConfig(4, train=config("bg_only"), validation=config("validate"))
        with self.assertRaisesRegex(ValueError, "overlap"):
            module.setup()

    def test_empty_normal_pool_is_not_a_successful_stage_zero(self):
        Path("fabric/train/good/all/shared.png").unlink()
        with self.assertRaisesRegex(ValueError, "No normal"):
            Personalized_mvtec_encoder(".", set="bg_only", size=8)

    def test_one_pair_can_only_be_held_out(self):
        for directory in ("test", "ground_truth"):
            for p in Path("fabric", directory, "a").glob("*.png"):
                if p.stem != "1":
                    p.unlink()
        self.assertEqual(len(Personalized_mvtec_mask(".", "fabric", "a")), 0)
        self.assertEqual(len(Personalized_mvtec_mask(".", "fabric", "a", set="val")), 1)

    def test_generation_uses_only_the_stage_zero_normal_pool(self):
        from ldm.data.personalized import Positive_sample_with_generated_mask
        folder = Path("fabric/train/good/a")
        folder.mkdir()
        Image.new("L", (8, 8), 120).save(folder / "duplicate.png")
        masks = Path("generated_mask/fabric/a")
        masks.mkdir(parents=True)
        Image.new("L", (8, 8), 255).save(masks / "0.png")
        data = Positive_sample_with_generated_mask(".", "fabric", "a", size=8)
        self.assertEqual([Path(p).name for p in data.img_files], ["shared.png"])
        self.assertAlmostEqual(float(data[0]["image"].mean()), 50/127.5-1, places=5)
