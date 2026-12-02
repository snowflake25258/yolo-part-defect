# -*- coding: utf-8 -*-
"""训练零件缺陷检测模型（YOLOv10）。

用法：
    pip install -r requirements.txt
    python train/train.py                 # 默认 300 epoch，imgsz 640
    python train/train.py --epochs 50     # 想快速看效果就减轮次

数据来自仓库自带的 data/part-defect（900 张 640 长边 JPEG，见 README「数据集」）。
CPU 也能跑，只是慢：i9-13900H 上 300 epoch 大约要 10 小时；有 GPU 会快一个数量级。
"""
import argparse
from pathlib import Path

try:
    from ultralytics import YOLOv10   # 装了 THU-MIG 的 v10 fork（提供 YOLOv10 类）
except ImportError:                  # 只用 PyPI 新版 ultralytics 时，用它加载 yolov10*.pt
    from ultralytics import YOLO as YOLOv10


ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "part-defect" / "data.yaml"))
    ap.add_argument("--weights", default="jameslahm/yolov10n", help="HuggingFace 上的权重名，或本地 yolov10*.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--name", default="part-defect")
    args = ap.parse_args()

    # v10 的权重不是 ultralytics 官方发布，要用 YOLOv10 这个类加载
    try:
        model = YOLOv10.from_pretrained(args.weights)
    except AttributeError:
        model = YOLOv10(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=0.001,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
    )
    print(f"训练完成，权重在：{ROOT / 'runs' / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
