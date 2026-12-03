"""通过 Tk 事件循环验收导入、正式算法、排名展示及四种导出。"""
import csv
import json
from pathlib import Path
import shutil
import time
import tkinter as tk

from PIL import Image

from src.gui.app import PhotoSelectionApp
from src.gui import app as gui_module
from src.gui.support import PROJECT_ROOT


def test_gui_complete_flow(tmp_path, monkeypatch):
    root = tk.Tk()
    root.withdraw()
    app = PhotoSelectionApp(root)
    raw_folder = PROJECT_ROOT / "data/raw" / app.group_id
    run_folder = None
    failures = []
    monkeypatch.setattr(gui_module.messagebox, "showerror", lambda *args, **kwargs: failures.append(args))
    monkeypatch.setattr(gui_module.messagebox, "showwarning", lambda *args, **kwargs: failures.append(args))

    def wait_task():
        deadline = time.monotonic() + 30
        while app.busy and time.monotonic() < deadline:
            root.update()
            time.sleep(0.01)
        assert not app.busy, "GUI 后台任务未完成"
        assert not failures, failures

    try:
        # 使用仓库的真实照片，验证外部导入时仍保留文件名和原始 ID。
        source_paths = sorted((PROJECT_ROOT / "data/testA/A01").glob("*.png"))[:2]
        app.import_paths(source_paths)
        wait_task()
        assert len(app.items) == 2
        assert app.backend_var.get() == "正式算法（真实评分）"
        app._run()
        wait_task()
        assert app.result is not None and app.result["status"] in {"ok", "partial"}
        run_folder = PROJECT_ROOT / "outputs" / app.result["data"]["run_id"]
        assert len(app.rank_tree.get_children()) == 2
        assert app.preview_image is not None
        selected_id = app.result["data"]["scene"]["selected_image_id"]
        assert selected_id in app.id_var.get()
        assert "最佳照片" in app.best_var.get()
        for kind in ("json", "csv", "best", "png"):
            path = tmp_path / (kind + (".png" if kind in {"best", "png"} else "." + kind))
            monkeypatch.setattr(gui_module.filedialog, "asksaveasfilename",
                                lambda **kwargs: str(path))
            app._export(kind)
            wait_task()
            assert path.is_file() and path.stat().st_size > 0
            assert "导出成功" in app.status_var.get()
        report = json.loads((tmp_path / "json.json").read_text(encoding="utf-8"))
        assert report["is_demo"] is False
        rows = list(csv.DictReader((tmp_path / "csv.csv").open(encoding="utf-8-sig", newline="")))
        assert len(rows) == 2
        assert sum(row["selected"] == "True" for row in rows) == 1
        selected = next(c for c in app.result["data"]["scene"]["candidates"]
                        if c["image_id"] == selected_id)
        assert Image.open(tmp_path / "best.png").size == (selected["image_width"], selected["image_height"])
    finally:
        root.destroy()
        for path, parent in ((raw_folder, PROJECT_ROOT / "data/raw"), (run_folder, PROJECT_ROOT / "outputs")):
            if path is not None and path.exists():
                assert path.resolve().is_relative_to(parent.resolve())
                shutil.rmtree(path)
