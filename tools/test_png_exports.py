"""Keep generated images, masks and pooled normals readable across the PNG migration."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from ldm.data.dataset_paths import prepare_image_output
from unet_utils.data_loader import MVTec_Anomaly_Detection, MVTec_classification_train


class ExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(generated_data_path=root/"generated", mvtec_path=root)
        good = root/"fabric/train/good/all"
        good.mkdir(parents=True)
        Image.new("L", (8, 8), 40).save(good/"012345.png")
        self.folder = root/"generated/fabric/pattern16"
        for part in ("image", "mask"):
            prepare_image_output(self.folder/part)
        for stem in ("10", "9"):
            Image.new("RGB", (8, 8)).save(self.folder/"image"/(stem+".png"))
            Image.new("L", (8, 8), 255).save(self.folder/"mask"/(stem+".jpg"))

    def test_readers_match_numeric_stems_across_extensions(self):
        loc = MVTec_Anomaly_Detection(self.args, "fabric")
        cls = MVTec_classification_train(self.args, "fabric")
        self.assertEqual([Path(p).name for p in cls.img_paths], ["9.png", "10.png"])
        self.assertEqual(loc.img_paths[0], cls.img_paths)
        self.assertEqual([Path(p).name for p in loc.mask_paths[0]], ["9.jpg", "10.jpg"])
        self.assertEqual([Path(p).name for p in loc.good_files], ["012345.png"])

    def test_mixed_output_and_duplicate_inputs_are_rejected(self):
        prepare_image_output(self.folder/"mask", "jpg")
        with self.assertRaises(ValueError):
            prepare_image_output(self.folder/"mask")
        Image.new("RGB", (8, 8)).save(self.folder/"image/9.jpg")
        with self.assertRaises(ValueError):
            MVTec_classification_train(self.args, "fabric")
