"""五维权重搜索纯逻辑测试（无需模型/网络）。"""
from pathlib import Path
import importlib.util

PATH = Path(__file__).resolve().parents[1] / "experiments" / "search_weight_grid.py"
spec = importlib.util.spec_from_file_location("search_weight_grid", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_grid_127_choices():
    choices = module.weights_grid()
    assert len(choices) == 127
    assert len(set(values for _, values in choices)) == 127
    assert choices[0] == ("default", (0.25, 0.2, 0.15, 0.2, 0.2))
    for label, weights in choices[1:]:
        assert all(w >= 0.1 for w in weights)
        assert abs(sum(weights) - 1.0) < 1e-10
        assert label.startswith("grid_")


def test_reweight_does_not_mutate_source():
    candidate = {d + "_score": (i + 1) * 10 for i, d in enumerate(module.DIMS)}
    candidate.update({"total_score": 2.0, "effective_weights": {}, "score_status": "ok"})
    changed = module.reweight([candidate], (0.6, 0.1, 0.1, 0.1, 0.1))
    assert abs(changed[0]["total_score"] - 20.0) < 1e-10
    assert candidate["total_score"] == 2.0
    assert candidate["effective_weights"] == {}
    assert changed[0]["effective_weights"]["sharpness"] == 0.6


def test_tie_break_nearest_default():
    a = {"id": "a", "hits": 10, **dict(zip(module.DIMS, [0.6, 0.1, 0.1, 0.1, 0.1]))}
    b = {"id": "b", "hits": 10, **dict(zip(module.DIMS, list(module.DEFAULT)))}
    assert min((a, b), key=module.select_tie_key)["id"] == "b"
