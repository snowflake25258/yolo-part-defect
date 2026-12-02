# -*- coding: utf-8 -*-
"""同一标注数据集下，对比不同 YOLO 版本的训练/推理表现（CPU 可跑）。

做了什么
1. 检查数据集标签格式（YOLOv2/v3 时代就是 cls cx cy w h 归一化 txt，v10 直接复用）
2. 用同一份数据、同样的超参分别训练 YOLOv8n 与 YOLOv10n
3. 汇总 mAP50 / mAP50-95 / P / R / 参数量 / GFLOPs / 推理耗时
4. 输出 runs/compare/对比结果.csv 和 MODEL_COMPARISON.md

用法：
    cd D:\\PycharmProjects\\newYOLO
    .\\.venv\\Scripts\\python.exe compare_models.py
"""
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)  # 让 import ultralytics 命中项目里改过的 v10 版

import pandas as pd  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DATA = os.path.join(ROOT, "datasets_new", "mydata.yaml")
OUT = os.path.join(ROOT, "runs", "compare")
REPORT = os.path.join(ROOT, "MODEL_COMPARISON.md")
CSV_OUT = os.path.join(OUT, "对比结果.csv")

EPOCHS = 5
IMGSZ = 320
BATCH = 8
SEED = 0

MODELS = [
    ("YOLOv8n", os.path.join(ROOT, "ultralytics", "cfg", "models", "v8", "yolov8n.yaml")),
    ("YOLOv10n", os.path.join(ROOT, "datasets_new", "yolov10n.yaml")),
]


def check_dataset():
    """统计标签：类别分布 + 每个文件是否是 5 列归一化格式。"""
    counts, files, bad = {}, 0, 0
    for split in ("train", "val"):
        for f in glob.glob(os.path.join(ROOT, "datasets_new", "labels", split, "*.txt")):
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


def train_one(name, cfg):
    print(f"\n=== 训练 {name} ===", flush=True)
    model = YOLO(cfg)
    t0 = time.perf_counter()
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        seed=SEED,
        deterministic=True,
        workers=0,
        plots=False,
        val=True,
        project=OUT,
        name=name,
        exist_ok=True,
        verbose=False,
    )
    train_min = (time.perf_counter() - t0) / 60

    csv_path = os.path.join(OUT, name, "results.csv")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    best = df.loc[df["metrics/mAP50-95(B)"].idxmax()]

    # 参数量 / GFLOPs
    params = sum(p.numel() for p in model.model.parameters()) / 1e6
    try:
        from ultralytics.utils.torch_utils import get_flops

        flops = get_flops(model.model, imgsz=IMGSZ)
    except Exception:
        flops = float("nan")

    img = glob.glob(os.path.join(ROOT, "datasets_new", "images", "test", "*.bmp"))[0]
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
        "权重": os.path.join("runs", "compare", name, "weights", "best.pt"),
    }
    print(f"    {name}: mAP50={row['mAP50']}  mAP50-95={row['mAP50-95']}  "
          f"{row['单张推理(ms)']} ms/img  {train_min:.1f} min", flush=True)
    return row


def write_report(rows, ds_info):
    files, counts, bad = ds_info
    os.makedirs(OUT, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(CSV_OUT, index=False, encoding="utf-8-sig")

    names = [r["模型"] for r in rows]
    lines = [
        "# 同数据集下 YOLOv8n / YOLOv10n 性能对比",
        "",
        f"训练环境：CPU（i9-13900H，20 线程），PyTorch 2.0.1+cpu，ultralytics 8.1.34（THU-MIG v10 版）",
        f"训练设置：epochs={EPOCHS}，imgsz={IMGSZ}，batch={BATCH}，seed={SEED}，两模型完全一致，均为从零训练",
        "",
        "## 数据集",
        "",
        f"- 标签文件 {files} 个（train+val），格式 `cls cx cy w h`（归一化），与 YOLOv2/v3 完全同构，v10 直接复用",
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
        f"原始数据：`{os.path.relpath(CSV_OUT, ROOT)}`　训练日志：`runs/compare/<模型名>/results.csv`",
        "",
        "## 结论怎么看",
        "",
        "- 两个模型吃的是同一份数据、同样的 epoch 数和输入尺寸，差异只来自网络结构，可以直接横向比。",
        "- 5 个 epoch 在 CPU 上只能看出“趋势”，绝对值偏低（从零训练 + 小 epoch），不能说谁更适合上线。",
        "- v10 的结构优势（SCDown / PSA / 无 NMS 的一对一头）体现在“同精度下更快”或“同速度下更准”，"
        "需要把 epoch 拉长（30~100）才能看出来。",
    ]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n报告已写入：{REPORT}")
    return df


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
    path = os.path.join(OUT, "compare_chart.png")
    fig.savefig(path, dpi=130)
    print(f"图表已写入：{path}")


def main():
    ds = check_dataset()
    print(f"数据集：{ds[0]} 个标签文件，类别框数 {ds[1]}，异常行 {ds[2]}", flush=True)
    rows = [train_one(name, cfg) for name, cfg in MODELS]
    df = write_report(rows, ds)
    write_chart(df)


if __name__ == "__main__":
    main()
