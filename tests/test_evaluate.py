"""无网络测试，验证GT进入候选，且标签不会传给选片程序。"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prep = load(ROOT / "prepare_datasets.py", "gt_prepare")
evalmod = load(ROOT / "experiments" / "evaluate.py", "gt_evaluate")


class TestGTData(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data" / "testA"
        for gid in ("A01", "A03"):
            d = self.data / gid
            d.mkdir(parents=True)
            Image.new("RGB", (18, 12), "green").save(d / "04.png")
            Image.new("RGB", (18, 12), "blue").save(d / "GT.jpg")

    def test_gt_is_candidate_and_labels_are_separate(self):
        with patch.object(prep, "PROJECT_ROOT", self.root), patch.object(prep, "DATA_ROOT", self.root / "data"):
            prep.process_test_a()
        manifest = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        labels_path = self.root / "data" / "annotations" / "testA_gt_labels.json"
        groups = evalmod.read_manifest(self.data / "manifest.json")
        labels = evalmod.read_labels(labels_path, groups)
        self.assertEqual(len(groups), 2)
        for g in manifest["groups"]:
            self.assertEqual(len(g["images"]), 2)
            self.assertTrue(all("GT" not in x["image_path"] for x in g["images"]))
            self.assertTrue(all(x["image_path"].endswith(".png") for x in g["images"]))
            self.assertTrue(all((self.root / x["image_path"]).is_file() for x in g["images"]))
            self.assertIn(labels[g["group_id"]], {x["image_id"] for x in g["images"]})
        # 仅为单元测试构造预测，不能作为真实选片实验结果。
        pred = {gid: {"group_id": gid, "selected_image_id": labels[gid],
                      "status": "ok", "mode": "best_original", "elapsed_seconds": None}
                for gid in groups}
        metrics, _ = evalmod.evaluate(groups, labels, pred)
        self.assertEqual(metrics["evaluatable_groups"], 2)
        self.assertEqual(metrics["correct_predictions"], 2)

    def test_missing_gt_is_rejected(self):
        (self.data / "A01" / "GT.jpg").unlink()
        with patch.object(prep, "PROJECT_ROOT", self.root), patch.object(prep, "DATA_ROOT", self.root / "data"):
            with self.assertRaisesRegex(ValueError, "GT"):
                prep.process_test_a()
        self.assertFalse((self.data / "manifest.json").exists())

    def test_old_human_labels_are_rejected(self):
        fake = self.root / "old.json"
        fake.write_text(json.dumps({"schema_version": "1.0", "dataset_id": "testA", "groups": []}))
        with self.assertRaisesRegex(ValueError, "ground_truth_candidate"):
            evalmod.read_labels(fake, {"A01": {"A01_img001", "A01_img002"}})


if __name__ == "__main__":
    unittest.main()
