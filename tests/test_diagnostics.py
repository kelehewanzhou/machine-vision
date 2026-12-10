"""Diagnostics preview stays offline and preserves explicit image identity."""
from PIL import Image
import pytest

from experiments import diagnose_vlm as diagnostic
from experiments import dataset_crop_benchmark as benchmark


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    rows = []
    for index in range(2):
        path = tmp_path / f"photo{index}.png"
        Image.new("RGB", (30, 20)).save(path)
        rows.append({"group_id": "A01", "image_id": f"A01_img{index}", "image_path": path.name})
    monkeypatch.setattr(diagnostic, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostic, "read_input_groups", lambda _: ({}, [("A01", rows)]))
    return rows


def test_pair_preview_never_calls_service(dataset, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Preview must not call a service")
    monkeypatch.setattr(diagnostic.vlm_eval, "compare_images", unexpected)
    args = diagnostic.argument_parser().parse_args(["pair", "--image-id", "A01_img1"])
    assert diagnostic.run(args) is None
    assert "A01_img1" in capsys.readouterr().out
    assert diagnostic.as_candidate(dataset[0])["box"] == [0, 0, 30, 20]


def test_pair_rejects_same_image(dataset):
    args = diagnostic.argument_parser().parse_args([
        "pair", "--image-id", "A01_img0", "--other-image-id", "A01_img0"])
    with pytest.raises(ValueError):
        diagnostic.run(args)


def test_crop_benchmark_uses_manifest_including_gt_identity(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "ROOT", tmp_path)
    monkeypatch.setattr(benchmark, "read_input_groups", lambda _: ({}, [("A01", dataset)]))
    assert benchmark.load_dataset("A") == [("A01", r["image_id"], r["image_path"]) for r in dataset]
    dataset[1]["image_path"] = "../outside.png"
    with pytest.raises(ValueError):
        benchmark.load_dataset("A")
