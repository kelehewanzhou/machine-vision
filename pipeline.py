"""交付入口：python pipeline.py 启动 GUI；算法接口位于 src/pipeline.py。"""
from src.pipeline import PipelineCancelled, load_config, select_scene

__all__ = ["select_scene", "load_config", "PipelineCancelled"]

if __name__ == "__main__":
    from src.gui.app import main
    main()
