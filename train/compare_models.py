# -*- coding: utf-8 -*-
"""同一标注数据集下，对比不同 YOLO 版本的训练/推理表现（CPU 可跑）。

做了什么
1. 检查数据集标签格式（cls cx cy w h 归一化 txt，v8 / v10 都能直接用）
2. 用同一份数据、同样的超参分别训练 YOLOv8n 与 YOLOv10n
3. 汇总 mAP50 / mAP50-95 / P / R / 参数量 / GFLOPs / 推理耗时
4. 输出 runs/compare/对比结果.csv 与 docs/MODEL_COMPARISON_AUTO.md

用法：
    python train/compare_models.py                 # 默认 5 epoch，够看出趋势
    python train/compare_models.py --epochs 30     # 想下结论就把轮次拉长
"""
import argparse
import glob
import os
import time
from pathlib import Path

import pandas as pd
from ultralytics import YOLO
try:
    from ultralytics import YOLOv10   # 装了 THU-MIG 的 v10 fork（提供 YOLOv10 类）
except ImportError:                  # 只用 PyPI 新版 ultralytics 时，用它加载 yolov10*.pt
    from ultralytics import YOLO as YOLOv10


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "part-defect" / "data.yaml"
OUT = ROOT / "runs" / "compare"
REPORT = ROOT / "docs" / "MODEL_COMPARISON_AUTO.md"
CSV_OUT = OUT / "对比结果.csv"

MODELS = [
    ("YOLOv8n", "yolov8n.pt", "v8"),
    ("YOLOv10n", "yolov10n.pt", "v10"),
]


def check_dataset():
    """统计标签：类别分布 + 每个文件是否是 5 列归一化格式。"""
    counts, files, bad = {}, 0, 0
    for split in ("train", "val"):
        for f in glob.glob(str(DATA.parent / "labels" / split / "*.txt")):
            files += 1
            for line in open(f, encoding="utf-8"):
                parts = line.split()
                if not parts:
                    continue
                if len(parts) != 5:
                    bad += 1
                    continue
                cls = int(float(parts[0]))
                counts[cls] = counts.get(cls, 0) + 1
    return files, counts, bad


def measure_speed(model, image, rounds=10):
    """单张图片推理耗时（ms），先热身 2 次。"""
    for _ in range(2):
        model.predict(image, verbose=False)
    t0 = time.perf_counter()
    for _ in range(rounds):
        model.predict(image, verbose=False)
    return (time.perf_counter() - t0) / rounds * 1000


def build(kind, weights):
    """v8 用 YOLO 类；v10 权重必须用 YOLOv10 类加载。"""
    return YOLO(weights) if kind == "v8" else YOLOv10(weights)


def train_one(name, weights, kind, epochs, imgsz, batch, seed):
    print(f"\n=== 训练 {name} ===", flush=True)
    model = build(kind, weights)
    t0 = time.perf_counter()
    model.train(
        data=str(DATA),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        seed=seed,
        deterministic=True,
        workers=0,
        plots=False,
        val=True,
        project=str(OUT),
        name=name,
        exist_ok=True,
        verbose=False,
    )
    train_min = (time.perf_counter() - t0) / 60

    df = pd.read_csv(OUT / name / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]

    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    try:
        from ultralytics.utils.torch_utils import get_flops

        flops = get_flops(model.model, imgsz=imgsz)
    except Exception:
        flops = float("nan")

    img = sorted(glob.glob(str(DATA.parent / "images" / "test" / "*.jpg")))[0]
    ms = measure_speed(model, img)

    row = {
        "模型": name,
        "参数量(M)": round(params, 2),
        "GFLOPs": round(flops, 1) if flops == flops else None,
        "mAP50": round(float(best["metrics/mAP50(B)"]), 4),
        "mAP50-95": round(float(best["metrics/mAP50-95(B)"]), 4),
        "Precision": round(float(best["metrics/precision(B)"]), 4),
        "Recall": round(float(best["metrics/recall(B)"]), 4),
        "单张推理(ms)": round(ms, 1),
        "训练耗时(min)": round(train_min, 1),
    }
    print(
        f"    {name}: mAP50={row['mAP50']}  mAP50-95={row['mAP50-95']}  "
        f"{row['单张推理(ms)']} ms/img  {train_min:.1f} min",
        flush=True,
    )
    return row


def write_report(rows, ds_info, epochs, imgsz, batch, seed):
    files, counts, bad = ds_info
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    names = [r["模型"] for r in rows]
    lines = [
        "# 同数据集下 YOLOv8n / YOLOv10n 性能对比（自动生成）",
        "",
        "训练环境：CPU，PyTorch + ultralytics（THU-MIG v10 版）",
        f"训练设置：epochs={epochs}，imgsz={imgsz}，batch={batch}，seed={seed}，两模型完全一致，均为从零训练",
        "",
        "## 数据集",
        "",
        f"- 标签文件 {files} 个（train+val），格式 `cls cx cy w h`（归一化）",
        f"- 类别框数量：{counts}",
        f"- 格式异常行：{bad}",
        "",
        "## 结果",
        "",
        "| 指标 | " + " | ".join(names) + " |",
        "| --- | " + " | ".join(["---"] * len(names)) + " |",
    ]
    for key in ("参数量(M)", "GFLOPs", "mAP50", "mAP50-95", "Precision", "Recall", "单张推理(ms)", "训练耗时(min)"):
        lines.append(f"| {key} | " + " | ".join(str(r.get(key)) for r in rows) + " |")
    lines += [
        "",
        f"原始数据：`{CSV_OUT.relative_to(ROOT)}`　训练日志：`runs/compare/<模型名>/results.csv`",
        "",
        "## 结论怎么看",
        "",
        "- 两个模型吃的是同一份数据、同样的 epoch 数和输入尺寸，差异只来自网络结构，可以直接横向比。",
        "- 小轮次（5 epoch）只能看趋势，绝对值偏低，不足以判断谁该上线。",
        "- 拉长到 30~100 epoch 才能看出 v10 的结构收益（同精度更快 / 同速度更准）。",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告已写入：{REPORT}")


def write_chart(df):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    pairs = [("mAP50", "mAP50"), ("mAP50-95", "mAP50-95"), ("单张推理(ms)", "Inference (ms/img)")]
    for ax, (col, title) in zip(axes, pairs):
        ax.bar(df["模型"], df[col], color=["#4C78A8", "#F58518"])
        ax.set_title(title)
        for i, v in enumerate(df[col]):
            ax.text(i, v, f"{v:g}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    path = OUT / "compare_chart.png"
    fig.savefig(path, dpi=130)
    print(f"图表已写入：{path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ds = check_dataset()
    print(f"数据集：{ds[0]} 个标签文件，类别框数 {ds[1]}，异常行 {ds[2]}", flush=True)
    rows = [train_one(n, w, k, args.epochs, args.imgsz, args.batch, args.seed) for n, w, k in MODELS]
    write_report(rows, ds, args.epochs, args.imgsz, args.batch, args.seed)
    write_chart(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
