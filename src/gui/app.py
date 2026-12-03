"""Tkinter 界面与后台任务调度。Tk 控件仅在主线程访问。"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from uuid import uuid4

from PIL import Image, ImageTk

from .backends import DemoBackend, PipelineBackend
from .support import (Cancelled, DIMENSIONS, EXTENSIONS, LABELS, PROJECT_ROOT,
                      annotated_image, atomic_text, build_report, candidate_key, csv_text,
                      import_images, load_rgb, manifest, project_path, validate_display_result,
                      write_json)


class PhotoSelectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("智能选片系统 · 算法评分与排名")
        width = min(1440, root.winfo_screenwidth() - 70)
        height = min(940, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}")
        root.minsize(min(1080, width), min(720, height))
        self.group_id = "scene_" + uuid4().hex[:12]
        self.items = []
        self.thumbnails = {}
        self.report = None
        self.result = None
        self.current_candidate = None
        self.preview_image = None
        self.preview_photo = None
        self.preview_cache = None
        self.busy = False
        self.closing = False
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.controls = []
        self.score_rows = {}
        self.default_config = json.loads((PROJECT_ROOT / "configs/default.json").read_text(encoding="utf-8"))
        self.backend_var = tk.StringVar(value="正式算法（真实评分）")
        self.mode_var = tk.StringVar(value=self.default_config["mode"])
        self.topk_var = tk.StringVar(value=str(self.default_config["rank"]["top_k"]))
        self.vlm_var = tk.BooleanVar(value=self.default_config["vlm"]["enabled"])
        self.aesthetic_var = tk.BooleanVar(value=self.default_config["score"]["aesthetic_enabled"])
        self.weight_vars = {dimension: tk.StringVar(value=str(self.default_config["score"]["weights"][dimension]))
                            for dimension in DIMENSIONS}
        self.show_crop_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="准备就绪：请导入同一场景的至少两张照片。")
        self.count_var = tk.StringVar(value="0 张照片 · 文件名作为外部原图 ID")
        self.best_var = tk.StringVar(value="等待运行")
        self.id_var = tk.StringVar(value="—")
        self.reason_var = tk.StringVar(value="导入照片后点击“启动选片”，查看最佳照片、评分与候选框。")
        self.preview_var = tk.StringVar(value="图片预览")
        self._style()
        self._build()
        for variable in (self.backend_var, self.mode_var, self.topk_var, self.vlm_var,
                         self.aesthetic_var, *self.weight_vars.values()):
            variable.trace_add("write", self._parameters_changed)
        self._backend_notice()
        self._log(f"Python 环境：{sys.executable}（{sys.version.split()[0]}）")
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(80, self._poll)

    def _style(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        style.configure("TFrame", background="#f3f6fa")
        style.configure("TLabel", background="#f3f6fa", foreground="#24364b")
        style.configure("TLabelframe", background="#f3f6fa", bordercolor="#d6dfea")
        style.configure("TLabelframe.Label", background="#f3f6fa", foreground="#24364b",
                        font=("Microsoft YaHei UI", 11, "bold"))
        style.configure("TButton", padding=(10, 5))
        style.configure("Accent.TButton", background="#196dbe", foreground="white")
        style.map("Accent.TButton", background=[("active", "#135592"), ("disabled", "#a0b6cc")])
        style.configure("Treeview", rowheight=29, background="white", fieldbackground="white")
        style.configure("Import.Treeview", rowheight=64)
        style.configure("Treeview.Heading", padding=(5, 7), font=("Microsoft YaHei UI", 9, "bold"))
        style.configure("Notice.TLabel", background="#fff1d0", foreground="#775100", padding=(12, 5))
        style.configure("Best.TLabel", foreground="#126d52", font=("Microsoft YaHei UI", 15, "bold"))

    def _button(self, parent, text, command, **kwargs):
        button = ttk.Button(parent, text=text, command=command, **kwargs)
        self.controls.append((button, "normal"))
        return button

    def _combo(self, parent, variable, values):
        widget = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly")
        self.controls.append((widget, "readonly"))
        return widget

    def _build(self):
        header = tk.Frame(self.root, bg="#142c46", padx=18, pady=8)
        header.pack(fill="x")
        tk.Label(header, text="智能选片系统", bg="#142c46", fg="white",
                 font=("Microsoft YaHei UI", 17, "bold")).pack(side="left")
        tk.Label(header, text="导入照片  →  运行选片  →  查看结果  →  导出",
                 bg="#142c46", fg="#bed5ef").pack(side="right")
        self.notice = ttk.Label(self.root, style="Notice.TLabel")
        self.notice.pack(fill="x", padx=12, pady=(8, 4))
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=12, pady=6)
        left = ttk.Frame(body, width=340)
        right = ttk.Frame(body)
        body.add(left, weight=0)
        body.add(right, weight=1)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        imports = ttk.LabelFrame(left, text="1  图片导入", padding=8)
        imports.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
        toolbar = ttk.Frame(imports)
        toolbar.pack(fill="x")
        self._button(toolbar, "选择文件夹", self._choose_folder).pack(side="left")
        self._button(toolbar, "批量导入图片", self._choose_files).pack(side="left", padx=6)
        ttk.Label(imports, textvariable=self.count_var, wraplength=305).pack(anchor="w", pady=4)
        listing = ttk.Frame(imports)
        listing.pack(fill="both", expand=True)
        self.import_tree = ttk.Treeview(listing, columns=("name",), show="tree headings",
                                       style="Import.Treeview", selectmode="extended", height=4)
        self.import_tree.heading("#0", text="缩略图")
        self.import_tree.column("#0", width=82, minwidth=82, stretch=False)
        self.import_tree.heading("name", text="文件名 / 外部原图 ID")
        self.import_tree.column("name", width=210, minwidth=130)
        self.import_tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(listing, orient="vertical", command=self.import_tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.import_tree.configure(yscrollcommand=scrollbar.set)
        self.import_tree.bind("<<TreeviewSelect>>", self._import_selected)
        buttons = ttk.Frame(imports)
        buttons.pack(side="bottom", fill="x", pady=(6, 0), before=listing)
        self._button(buttons, "移除所选", self._remove_selected).pack(side="left")
        self._button(buttons, "清空本组", self._clear).pack(side="left", padx=6)

        params = ttk.LabelFrame(left, text="2  参数设置", padding=8)
        params.grid(row=1, column=0, sticky="ew", padx=(0, 8))
        params.columnconfigure(1, weight=1)
        ttk.Label(params, text="运行后端").grid(row=0, column=0, sticky="w", pady=2)
        self._combo(params, self.backend_var, ("正式算法（真实评分）", "演示数据（模拟评分）")).grid(
            row=0, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(params, text="选片模式").grid(row=1, column=0, sticky="w", pady=2)
        self._combo(params, self.mode_var, ("best_original", "best_overall")).grid(
            row=1, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(params, text="Top-K").grid(row=2, column=0, sticky="w", pady=2)
        spin = ttk.Spinbox(params, from_=2, to=10000, textvariable=self.topk_var, width=8)
        spin.grid(row=2, column=1, sticky="w", padx=8)
        self.controls.append((spin, "normal"))
        models = ttk.Frame(params)
        models.grid(row=3, column=0, columnspan=2, sticky="w", pady=2)
        check = ttk.Checkbutton(models, text="VLM 复核", variable=self.vlm_var)
        check.pack(side="left")
        self.controls.append((check, "normal"))
        check = ttk.Checkbutton(models, text="NIMA 美学", variable=self.aesthetic_var)
        check.pack(side="left", padx=8)
        self.controls.append((check, "normal"))
        ttk.Label(params, text="五维权重（总和必须为 1）").grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 2))
        weights = ttk.Frame(params)
        weights.grid(row=5, column=0, columnspan=2, sticky="ew")
        for column, (dimension, label) in enumerate(zip(DIMENSIONS, LABELS)):
            weights.columnconfigure(column, weight=1)
            ttk.Label(weights, text=label).grid(row=0, column=column, padx=2)
            spin = ttk.Spinbox(weights, from_=0, to=1, increment=0.05, width=5,
                               textvariable=self.weight_vars[dimension])
            spin.grid(row=1, column=column, padx=2, sticky="ew")
            self.controls.append((spin, "normal"))
        ttk.Label(params, text="原图模式保留全图；整体模式展示裁剪候选。",
                  wraplength=300).grid(row=6, column=0, columnspan=2, sticky="w", pady=(5, 0))

        best = ttk.LabelFrame(right, text="4  最佳照片", padding=10)
        best.pack(fill="x", pady=(0, 7))
        ttk.Label(best, textvariable=self.best_var, style="Best.TLabel").pack(anchor="w")
        id_row = ttk.Frame(best)
        id_row.pack(fill="x", pady=(5, 3))
        ttk.Label(id_row, text="原始图片 ID：").pack(side="left")
        ttk.Entry(id_row, textvariable=self.id_var, state="readonly").pack(side="left", fill="x", expand=True)
        self.reason_label = ttk.Label(best, textvariable=self.reason_var, wraplength=760, justify="left")
        self.reason_label.pack(fill="x", pady=(3, 0))
        best.bind("<Configure>", lambda event: self.reason_label.configure(wraplength=max(200, event.width - 30)))

        results = ttk.Panedwindow(right, orient="vertical")
        results.pack(fill="both", expand=True)
        preview = ttk.LabelFrame(results, text="5  图片与候选框", padding=6)
        results.add(preview, weight=3)
        preview_bar = ttk.Frame(preview)
        preview_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(preview_bar, textvariable=self.preview_var).pack(side="left")
        ttk.Checkbutton(preview_bar, text="叠加候选框", variable=self.show_crop_var,
                        command=self._draw_preview).pack(side="right")
        self.canvas = tk.Canvas(preview, background="#e3eaf2", highlightthickness=0, height=245)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self._draw_preview())
        self.notebook = ttk.Notebook(results)
        results.add(self.notebook, weight=2)
        self.rank_tree = self._make_score_tree("3  照片评分与排名")
        self.candidate_tree = self._make_score_tree("全部候选评分")
        log_frame = ttk.Frame(self.notebook)
        self.notebook.add(log_frame, text="运行日志 / 错误提示")
        self.log = tk.Text(log_frame, height=7, wrap="word", state="disabled", relief="flat")
        self.log.pack(side="left", fill="both", expand=True)
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log.yview)
        log_scroll.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=log_scroll.set)

        footer = ttk.Frame(self.root, padding=(12, 5, 12, 10))
        # 优先保留运行/导出控件的空间，高 DPI 或小屏下让中间面板收缩。
        footer.pack(side="bottom", fill="x", before=body)
        actions = ttk.Frame(footer)
        actions.pack(fill="x")
        self.run_button = self._button(actions, "启动选片", self._run, style="Accent.TButton")
        self.run_button.pack(side="left")
        self.cancel_button = ttk.Button(actions, text="取消任务", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        ttk.Label(actions, text="6  导出结果").pack(side="left", padx=(18, 8))
        self.export_buttons = []
        for name, kind in (("导出 JSON", "json"), ("导出 CSV", "csv"),
                           ("保存最佳照片", "best"), ("保存最佳框图", "png")):
            button = ttk.Button(actions, text=name, state="disabled", command=lambda k=kind: self._export(k))
            button.pack(side="left", padx=3)
            self.export_buttons.append(button)
        ttk.Label(footer, textvariable=self.status_var, anchor="w").pack(fill="x", pady=(7, 3))
        self.progress = ttk.Progressbar(footer, mode="determinate", maximum=100)
        self.progress.pack(fill="x")

    def _make_score_tree(self, title):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        columns = ("rank", "id", "crop", *DIMENSIONS, "total")
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=6, selectmode="browse")
        headings = ("排名", "文件名 / 原图 ID", "候选", *LABELS, "综合分")
        for column, heading in zip(columns, headings):
            tree.heading(column, text=heading)
            tree.column(column, width=160 if column == "id" else 69,
                        minwidth=110 if column == "id" else 55, anchor="w" if column == "id" else "center")
        vertical = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        tree.tag_configure("best", background="#d8f2e7", foreground="#12523d")
        tree.tag_configure("top", background="#e8f1ff")
        tree.bind("<<TreeviewSelect>>", lambda event, t=tree: self._score_selected(t))
        return tree

    def _backend_notice(self):
        if self.backend_var.get().startswith("演示"):
            text = "演示模式：评分和中央裁剪框均为模拟数据；未调用真实算法或 VLM。"
        else:
            text = "正式算法：主体检测 / 候选取景 → 实际评分 → 照片排名。NIMA 默认关闭，缺失维度显示 — 并重分配权重。"
        self.notice.configure(text=text)

    def _parameters_changed(self, *_):
        self._backend_notice()
        if self.result is not None:
            self._reset_result()
            self.status_var.set("参数已改变，请重新运行选片。")

    def _reset_result(self):
        self.result = self.report = None
        self.score_rows.clear()
        for tree in (self.rank_tree, self.candidate_tree):
            tree.delete(*tree.get_children())
        self.best_var.set("等待运行")
        self.id_var.set("—")
        self.reason_var.set("尚无本组照片在当前参数下的选片结果。")
        for button in self.export_buttons:
            button.configure(state="disabled")
        self.current_candidate = None
        self.preview_image = None
        self.preview_cache = None
        self.preview_var.set("图片预览")
        self._draw_preview()

    def _log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", f"[{datetime.now():%H:%M:%S}] {text}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_busy(self, busy, cancellable=False):
        self.busy = busy
        for widget, state in self.controls:
            widget.configure(state="disabled" if busy else state)
        self.cancel_button.configure(state="normal" if busy and cancellable else "disabled")
        for button in self.export_buttons:
            button.configure(state="normal" if not busy and self.report else "disabled")
        if not busy:
            self.progress.stop()
            self.progress.configure(mode="determinate")

    def _start_task(self, kind, function, cancellable=False):
        if self.busy:
            return
        self.cancel.clear()
        self._set_busy(True, cancellable)
        self.progress.configure(mode="indeterminate", value=0)
        self.progress.start(12)

        def worker():
            try:
                self.events.put(("done", kind, function()))
            except Cancelled as exc:
                self.events.put(("cancelled", kind, str(exc)))
            except Exception as exc:
                details = traceback.format_exc()
                # 只写异常信息，不落盘包含密钥的完整后端配置。
                log_path = PROJECT_ROOT / "outputs" / "gui_logs" / f"{uuid4().hex}.log"
                try:
                    atomic_text(log_path, details)
                    note = f"\n异常日志：{log_path.relative_to(PROJECT_ROOT).as_posix()}"
                except OSError:
                    note = "\n异常日志无法写入，请检查磁盘权限。"
                self.events.put(("error", kind, f"{type(exc).__name__}：{exc}{note}"))

        threading.Thread(target=worker, name=f"gui-{kind}", daemon=True).start()

    def _progress(self, current, total, text):
        self.events.put(("progress", current, total, text))

    def _poll(self):
        # 限制单轮处理数量，批量导入时仍能响应窗口事件。
        for _ in range(80):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "progress":
                _, current, total, text = event
                if total:
                    self.progress.stop()
                    self.progress.configure(mode="determinate", maximum=total, value=current)
                self.status_var.set(text)
                continue
            self._set_busy(False)
            state, kind, payload = event
            try:
                if state == "error":
                    self.status_var.set("任务失败；详情见运行日志。")
                    self._log(payload)
                    self.notebook.select(2)
                    if not self.closing:
                        messagebox.showerror("任务失败", payload, parent=self.root)
                elif state == "cancelled":
                    self.status_var.set(payload)
                    self._log(payload)
                elif kind == "import":
                    self._finish_import(payload)
                elif kind == "run":
                    self._finish_run(payload)
                elif kind == "export":
                    self.status_var.set(f"导出成功：{payload}")
                    self._log(f"导出成功：{payload}")
            except Exception as exc:
                self._reset_result()
                self._log(f"结果展示失败：{type(exc).__name__}：{exc}")
                self.status_var.set("结果展示失败，请检查运行日志和返回字段。")
            if self.closing:
                self.root.destroy()
                return
        self.root.after(80, self._poll)

    def _choose_folder(self):
        if self.busy:
            return
        folder = filedialog.askdirectory(title="选择同一场景文件夹（仅当前目录，不递归）", parent=self.root)
        if not folder:
            return
        try:
            paths = sorted((path for path in Path(folder).iterdir()
                            if path.is_file() and path.suffix.lower() in EXTENSIONS),
                           key=lambda path: path.name.casefold())
        except OSError as exc:
            messagebox.showerror("读取文件夹失败", str(exc), parent=self.root)
            return
        if not paths:
            messagebox.showinfo("没有照片", "所选文件夹中没有 JPEG / PNG 图片。", parent=self.root)
            return
        self.import_paths(paths)

    def _choose_files(self):
        if self.busy:
            return
        paths = filedialog.askopenfilenames(title="批量选择同一场景照片", parent=self.root,
                                           filetypes=[("JPEG / PNG", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths):
        """程序化导入入口，和文件对话框共用同一异步流程。"""
        if self.busy:
            return
        self._reset_result()
        sources = {item["source_key"] for item in self.items}
        group_id = self.group_id
        max_pixels = self.default_config["image"]["max_image_pixels"]
        self.status_var.set("正在验证和复制照片…")
        self._start_task("import", lambda: import_images(list(paths), group_id, sources,
                                                        self._progress, self.cancel,
                                                        max_pixels=max_pixels), cancellable=True)

    def _finish_import(self, payload):
        for item in payload["items"]:
            self.items.append(item)
            image_id = item["record"]["image_id"]
            thumb = ImageTk.PhotoImage(item["thumbnail"], master=self.root)
            self.thumbnails[image_id] = thumb
            self.import_tree.insert("", "end", iid=image_id, image=thumb,
                                    values=(item["filename"],))
        self.count_var.set(f"{len(self.items)} 张照片 · 文件名作为外部原图 ID")
        summary = (f"导入{'已取消' if payload['cancelled'] else '完成'}：新增 {len(payload['items'])} 张，"
                   f"重复 {payload['skipped']} 张，失败 {len(payload['errors'])} 张。")
        self.status_var.set(summary)
        self._log(summary)
        for error in payload["errors"]:
            self._log(error)
        if payload["errors"]:
            self.notebook.select(2)
        if self.items:
            selected = self.items[-1]["record"]["image_id"]
            self.import_tree.selection_set(selected)
            self.import_tree.see(selected)
        if payload["items"]:
            path = PROJECT_ROOT / "data" / "raw" / self.group_id / "manifest.json"
            try:
                write_json(path, {"schema_version": "1.0", "group_id": self.group_id,
                                  "images": manifest(self.items)})
            except OSError as exc:
                self._log(f"导入映射保存失败：{exc}；运行前会重新保存。")

    def _import_selected(self, _event=None):
        if self.busy:
            return
        selected = self.import_tree.selection()
        if not selected:
            return
        item = next(item for item in self.items if item["record"]["image_id"] == selected[0])
        self._show_candidate({**item["record"], "crop_id": 0,
                              "box": [0, 0, item["width"], item["height"]]}, item["filename"])

    def _remove_selected(self):
        if self.busy:
            return
        selected = set(self.import_tree.selection())
        if not selected:
            return
        self._reset_result()
        self.items = [item for item in self.items if item["record"]["image_id"] not in selected]
        for image_id in selected:
            self.import_tree.delete(image_id)
            self.thumbnails.pop(image_id, None)
        self.count_var.set(f"{len(self.items)} 张照片 · 文件名作为外部原图 ID")
        self.status_var.set("已从本组移除所选照片；重新运行以更新结果。")

    def _clear(self):
        if self.busy:
            return
        self._reset_result()
        self.items.clear()
        self.thumbnails.clear()
        self.import_tree.delete(*self.import_tree.get_children())
        self.group_id = "scene_" + uuid4().hex[:12]
        self.count_var.set("0 张照片 · 文件名作为外部原图 ID")
        self.status_var.set("已新建空场景，请导入同一场景照片。")

    def _read_config(self):
        import math

        config = deepcopy(self.default_config)
        mode = self.mode_var.get()
        if mode not in {"best_original", "best_overall"}:
            raise ValueError("请选择有效的选片模式")
        try:
            topk = int(self.topk_var.get())
            weights = {key: float(variable.get()) for key, variable in self.weight_vars.items()}
        except ValueError as exc:
            raise ValueError("Top-K 必须为整数，权重必须为数值。") from exc
        if topk < 2:
            raise ValueError("Top-K 必须至少为 2。")
        if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("权重必须为有限非负数。")
        if abs(sum(weights.values()) - 1) > 1e-6:
            raise ValueError(f"权重总和必须为 1，当前为 {sum(weights.values()):.6g}。")
        config["mode"] = mode
        config["rank"]["top_k"] = topk
        config["score"]["weights"] = weights
        config["vlm"]["enabled"] = self.vlm_var.get()
        config["score"]["aesthetic_enabled"] = self.aesthetic_var.get()
        if self.aesthetic_var.get():
            config["score"]["model_id"] = "nima"
        if self.vlm_var.get() and not self.backend_var.get().startswith("演示"):
            if not config["vlm"].get("model_id"):
                raise ValueError("VLM 未配置：请先在 configs/default.json 填写真实 model_id，设置 PHOTO_VLM_ENDPOINT 和服务密钥；关闭 VLM 可直接完成选片。")
        return config

    def _run(self):
        if self.busy:
            return
        try:
            if len(self.items) < 2:
                raise ValueError("请先导入同一场景的至少两张照片。")
            config = self._read_config()
        except ValueError as exc:
            self.status_var.set(str(exc))
            messagebox.showwarning("无法启动", str(exc), parent=self.root)
            return
        self._reset_result()
        is_demo = self.backend_var.get().startswith("演示")
        backend = DemoBackend() if is_demo else PipelineBackend()
        run_id = ("demo_" if is_demo else "gui_") + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:10]
        config["runtime"]["run_id"] = run_id
        items = list(self.items)
        records = [dict(item["record"]) for item in items]
        group_id = self.group_id
        self._log(f"启动：{run_id}，{config['mode']}，{len(items)} 张，Top-K={config['rank']['top_k']}，"
                  f"{'模拟数据' if is_demo else '正式算法'}。")
        self.status_var.set("选片运行中…")

        def work():
            write_json(PROJECT_ROOT / "data" / "raw" / group_id / "manifest.json",
                       {"schema_version": "1.0", "group_id": group_id, "images": manifest(items)})
            result = backend.run(group_id, records, config, run_id=run_id,
                                 progress=self._progress, cancel=self.cancel)
            validate_display_result(result, records, config["mode"])
            report = build_report(result, items, config, is_demo)
            write_json(PROJECT_ROOT / "outputs" / run_id / "gui_report.json", report)
            return {"result": result, "report": report}

        self._start_task("run", work, cancellable=True)

    def _finish_run(self, payload):
        result = payload["result"]
        self._log(f"{result['status']}：{result['reason']}")
        for error in result["errors"]:
            self._log(f"{error.get('code', 'UNKNOWN')} [{error.get('module', '')}]："
                      f"{error.get('message', '')} {json.dumps(error.get('context', {}), ensure_ascii=False)}")
        if result["status"] == "error":
            self.status_var.set(f"算法未产生可用结果：{result['reason']}")
            self.notebook.select(2)
            return
        self.result, self.report = result, payload["report"]
        scene = result["data"]["scene"]
        mapping = {item["record"]["image_id"]: item for item in self.items}
        candidates = {candidate_key(c): c for c in scene["candidates"]}
        ranks = {candidate_key(item): item["rank"] for item in scene["ranking"]}
        best_key = (scene["group_id"], scene["selected_image_id"], scene["selected_crop_id"])
        topk = self.report["parameters"]["top_k"]
        for tree, rows in ((self.rank_tree, [candidates[candidate_key(item)] for item in scene["ranking"]]),
                           (self.candidate_tree, scene["candidates"])):
            for index, candidate in enumerate(rows):
                key = candidate_key(candidate)
                rank = ranks.get(key)
                source = mapping[candidate["image_id"]]
                values = (rank or "—", source["filename"],
                          "原图" if candidate["crop_id"] == 0 else f"裁剪 {candidate['crop_id']}",
                          *["—" if candidate[f"{d}_score"] is None else f"{candidate[f'{d}_score']:.2f}"
                            for d in DIMENSIONS], f"{candidate['total_score']:.2f}")
                tag = "best" if key == best_key else "top" if rank and rank <= topk else ""
                iid = str(index)
                tree.insert("", "end", iid=iid, values=values, tags=(tag,))
                self.score_rows[(tree, iid)] = candidate
        source = mapping[scene["selected_image_id"]]
        prefix = "【演示】" if self.report["is_demo"] else ""
        best = candidates[best_key]
        self.best_var.set(f"{prefix}最佳照片：{source['filename']}  ·  综合分 {best['total_score']:.2f}")
        self.id_var.set(f"{source['external_image_id']}   |   内部 ID：{scene['selected_image_id']}")
        self.reason_var.set(scene["reason"])
        self._show_candidate(best, source["filename"])
        self.notebook.select(0)
        self.rank_tree.selection_set("0")
        self.progress.configure(maximum=100, value=100)
        self.status_var.set(f"{'部分完成（含降级，详见日志）' if result['status'] == 'partial' else '选片完成'}："
                            f"{len(scene['ranking'])} 张照片，{len(scene['candidates'])} 个候选。可导出结果。")
        for button in self.export_buttons:
            button.configure(state="normal")

    def _score_selected(self, tree):
        if self.busy:
            return
        selected = tree.selection()
        if selected and (tree, selected[0]) in self.score_rows:
            candidate = self.score_rows[(tree, selected[0])]
            source = next(item for item in self.items if item["record"]["image_id"] == candidate["image_id"])
            self._show_candidate(candidate, source["filename"])

    def _show_candidate(self, candidate, filename):
        try:
            path = candidate["image_path"]
            if self.preview_cache != path or self.preview_image is None:
                self.preview_image = load_rgb(project_path(path), self.default_config["image"]["max_image_pixels"])
                self.preview_cache = path
            self.current_candidate = candidate
            self.preview_var.set(f"{filename}  |  候选 {candidate['crop_id']}  |  框 {candidate['box']}")
            self._draw_preview()
        except (OSError, ValueError) as exc:
            self.preview_image = None
            self._draw_preview()
            self._log(f"图片预览失败：{exc}")

    def _draw_preview(self):
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.preview_image is None:
            self.canvas.create_text(width / 2, height / 2, text="导入照片或点击评分行查看图片",
                                    fill="#70849b", font=("Microsoft YaHei UI", 12))
            return
        display = self.preview_image.copy()
        display.thumbnail((max(1, width - 16), max(1, height - 16)), Image.Resampling.LANCZOS)
        self.preview_photo = ImageTk.PhotoImage(display, master=self.root)
        offset_x, offset_y = (width - display.width) / 2, (height - display.height) / 2
        self.canvas.create_image(offset_x, offset_y, image=self.preview_photo, anchor="nw")
        if self.show_crop_var.get() and self.current_candidate:
            x1, y1, x2, y2 = self.current_candidate["box"]
            sx, sy = display.width / self.preview_image.width, display.height / self.preview_image.height
            self.canvas.create_rectangle(offset_x + x1 * sx, offset_y + y1 * sy,
                                         offset_x + x2 * sx - 1, offset_y + y2 * sy - 1,
                                         outline="#00b884", width=3)

    def _export(self, kind):
        if self.busy or self.report is None:
            return
        run_id = self.result["data"]["run_id"]
        extension = "png" if kind == "best" else kind
        path = filedialog.asksaveasfilename(parent=self.root, title="导出选片结果",
                                           initialdir=str(PROJECT_ROOT / "outputs" / run_id),
                                           initialfile=f"{run_id}{'_best' if kind == 'best' else ''}.{extension}",
                                           defaultextension=f".{extension}",
                                           filetypes=[(extension.upper(), f"*.{extension}")])
        if not path:
            return
        report = deepcopy(self.report)

        def work():
            if kind == "json":
                write_json(path, report)
            elif kind == "csv":
                atomic_text(path, csv_text(report), encoding="utf-8-sig")
            else:
                scene = report["result"]["data"]["scene"]
                selected = next(c for c in scene["candidates"]
                                if c["image_id"] == scene["selected_image_id"]
                                and c["crop_id"] == scene["selected_crop_id"])
                if kind == "best":
                    load_rgb(project_path(selected["crop_path"])).save(path, format="PNG")
                else:
                    annotated_image(selected, report["is_demo"]).save(path, format="PNG")
            return path

        self.status_var.set("正在导出…")
        self._start_task("export", work)

    def _cancel(self):
        self.cancel.set()
        self.cancel_button.configure(state="disabled")
        self.status_var.set("正在取消；当前文件处理完成后停止…")

    def _close(self):
        if self.busy:
            self.closing = True
            self.cancel.set()
            self.status_var.set("正在等待当前算法调用结束，取消任务后关闭…")
        else:
            self.root.destroy()


def main():
    root = tk.Tk()
    PhotoSelectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
