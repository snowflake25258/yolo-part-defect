# -*- coding: utf-8 -*-
"""用训练好的权重做推理：单张 / 整个文件夹 / 视频 / 摄像头。

用法：
    python train/predict.py --weights runs/part-defect/weights/best.pt --source data/part-defect/images/test
    python train/predict.py --weights ... --source some.mp4 --show
    python train/predict.py --weights ... --source 0          # 摄像头
"""
import argparse
from pathlib import Path

import cv2
try:
    from ultralytics import YOLOv10   # 装了 THU-MIG 的 v10 fork（提供 YOLOv10 类）
except ImportError:                  # 只用 PyPI 新版 ultralytics 时，用它加载 yolov10*.pt
    from ultralytics import YOLO as YOLOv10


ROOT = Path(__file__).resolve().parents[1]
EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def predict_image(model, path, conf):
    img = cv2.imread(str(path))
    res = model(img, conf=conf)
    ann = res[0].plot()  # 画好框和置信度，返回 BGR 数组
    cv2.imshow("yolov10", ann)
    cv2.waitKey(0)
    boxes = res[0].boxes
    if boxes is not None:
        print("xyxy:", boxes.xyxy.cpu().numpy())
        print("conf:", boxes.conf.cpu().numpy())
        print("cls :", boxes.cls.cpu().numpy())


def predict_dir(model, folder, conf):
    folder = Path(folder)
    imgs = [p for p in folder.iterdir() if p.suffix.lower() in EXT]
    for p in imgs:
        res = model(str(p), conf=conf, save=True)
        print(f"{p.name}: {len(res[0].boxes)} 个目标")


def predict_video(model, video, conf):
    cap = cv2.VideoCapture(video if video != "0" else 0)
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        res = model(frame, conf=conf)
        cv2.imshow("yolov10", res[0].plot())
        if cv2.waitKey(1) == 27:  # ESC 退出
            break
    cv2.destroyAllWindows()
    cap.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "runs" / "part-defect" / "weights" / "best.pt"))
    ap.add_argument("--source", required=True, help="图片 / 文件夹 / 视频路径，或 0 表示摄像头")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLOv10(args.weights)
    src = args.source

    if src == "0":
        predict_video(model, "0", args.conf)
        return

    p = Path(src)
    if p.is_dir():
        predict_dir(model, p, args.conf)
    elif p.suffix.lower() in EXT:
        predict_image(model, p, args.conf)
    else:
        predict_video(model, str(p), args.conf)


if __name__ == "__main__":
    main()
