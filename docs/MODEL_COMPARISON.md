# 同数据集下 YOLOv8n / YOLOv10n 性能对比

训练环境：CPU（i9-13900H，20 线程），PyTorch 2.0.1+cpu，ultralytics 8.1.34（THU-MIG v10 版）
训练设置：epochs=5，imgsz=320，batch=8，seed=0，两模型完全一致，均为从零训练

## 数据集

- 标签文件 720 个（train+val），格式 `cls cx cy w h`（归一化），与 YOLOv2/v3 完全同构，v10 直接复用
- 类别框数量：{0: 240, 1: 538, 2: 722}
- 格式异常行：0

## 结果

| 指标 | YOLOv8n | YOLOv10n |
| --- | --- | --- |
| 参数量(M) | 3.01 | 2.71 |
| GFLOPs | 2.0 | 2.1 |
| mAP50 | 0.1714 | 0.0844 |
| mAP50-95 | 0.1096 | 0.0446 |
| Precision | 0.8683 | 0.7481 |
| Recall | 0.1 | 0.1444 |
| 单张推理(ms) | 54.2 | 90.6 |
| 训练耗时(min) | 7.4 | 10.1 |

原始数据：`docs/logs/compare/对比结果.csv`　训练日志：`runs/compare/<模型名>/results.csv`

![](logs/compare/compare_chart.png)

## 结论怎么看

- 两个模型吃的是同一份数据、同样的 epoch 数和输入尺寸，差异只来自网络结构，可以直接横向比。
- 5 个 epoch 只能看趋势，绝对值偏低（从零训练 + 小 epoch），不足以判断谁适合上线。
- **本次实测：5 epoch 内 YOLOv8n 收敛更快**（mAP50 0.1714 vs 0.0844）。原因是 v10 用“一对多 + 一对一”双分配训练，
  两个头都要学，小 epoch 下还没学出来；v8 只有一个头，同样轮数先出成绩。
- **CPU 上 v10 单张反而更慢**（54.2 vs 90.6 ms）：v10 推理时同时算 one2many（NMS 分支）和 one2one（无 NMS 分支），
  无 NMS 的省时要在 GPU 上、模型训好之后才体现。
- 逐 epoch 曲线（mAP50-95）：v8n 0 → 0.042 → 0.065 → 0.056 → 0.110；v10n 0 → 0.016 → 0.028 → 0.045 → 0.041，
  两条都还在往上走，远没收敛。要下“谁更好”的结论，epoch 至少 30～100（CPU 上约 40 分钟/模型）。

## 复现方式

```bash
# 在仓库根目录执行；数据用仓库自带的 data/part-defect（640 长边 JPEG）
python train/compare_models.py --epochs 5 --imgsz 320
```

改 `train/compare_models.py` 里的 `MODELS` 与命令行参数 `--epochs / --imgsz` 就能换模型（如 yolov8s、yolov10s）或加大轮数。
