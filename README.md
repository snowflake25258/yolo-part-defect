# 汽车零件缺陷检测工具（YOLOv10 + PyQt5）

工业现场用的零件外观质检工具：摄像头 / 视频 / 图片三路输入，实时框出**外密封圈破损**、**密封圈固定板破损**（以及合格件），并把结果计数、导出。

检测模型基于 [YOLOv10 官方实现](https://github.com/THU-MIG/yolov10)（ultralytics 框架）训练。本仓库只放**在这个项目里自己写的代码、数据和实验记录**，不含官方仓库源码。

## 做了什么

| 环节 | 内容 |
|---|---|
| 数据 | 整理并校验 720 个 YOLO 标签，统一成 `cls cx cy w h` 归一化格式；三类框数量 240 / 538 / 722，格式异常 0 行 |
| 训练 | YOLOv10b，CPU 训练 300 epoch（imgsz 640、batch 4），按验证集 mAP50 保存最优权重 |
| 评估 | 验证集 mAP50 **0.9915**、mAP50-95 0.712、精确率 0.982、召回率 0.991 |
| 对照实验 | 同数据集、同 seed、5 epoch 下 YOLOv8n vs YOLOv10n：mAP50 0.1714 vs 0.0844，CPU 单张 54.2 vs 90.6 ms |
| 界面 | PyQt5：检测跑在 QThread 子线程，`pyqtSignal` 回传帧与结果；支持模型热切换、置信度 / IoU 阈值调节 |
| 迁移实验 | 安全帽佩戴检测（helmet / head 两类），10 epoch mAP50 0.755 |

## 数据集

原始数据是现场相机直出的 **1280×1024 BMP，单张 3.9 MB，900 张共 3.4 GB** —— 远超 GitHub 单仓库的合理体积。

处理方式不是简单删除，而是**按训练实际用量重新编码**：

- 训练时 `imgsz=640`，图片本来就会被缩到 640 长边 → 存成 640 长的 JPEG，模型实际用到的像素一个不少；
- `tools/prepare_dataset.py` 完成 BMP → JPEG（q85）、标签同步、负样本补空标签、生成 `data.yaml`；
- 结果：3.4 GB → **25.8 MB**，900 张全部保留（train 630 / val 90 / test 180），标签与划分完全不变。

```
data/
  part-defect/          900 张，3 类（Pass / Outer broken / Fixed plate broken）
    images/{train,val,test}/*.jpg
    labels/{train,val,test}/*.txt      YOLO 归一化标签
    data.yaml
  helmet/               安全帽迁移实验的小样本，120/120/120，2 类（helmet / head）
    ...
```

想换成自己的数据，照这个结构放好，然后：

```bash
python tools/prepare_dataset.py --src <原始数据集根目录> \
    --dst data/part-defect --names "Pass,Outer broken,Fixed plate broken" \
    --long-side 640 --quality 85 --clean
```

## 一次要诚实说清的事

5 个 epoch 的对照实验**不足以判断哪个版本更好**：两条曲线都还在上升，v10 的双分配头（one-to-many + one-to-one）需要更多轮次才学得出来，无 NMS 的省时也要在 GPU 与充分训练后才体现。所以报告里写的是「小轮次下 v8n 更易收敛」，而不是「v10 更差」。完整数据见 [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md)。

## 实验记录（数字都能核对）

原始训练产物都放进仓库了，README 里写的指标可以逐条对回去：

| 文件 | 内容 |
|---|---|
| `docs/logs/part-defect-300e/results.csv` | 300 epoch 逐轮指标，最后一轮 mAP50 = 0.9915（正文引用的就是这个值） |
| `docs/logs/part-defect-300e/args.yaml` | 这次训练的完整超参：imgsz 640、batch 4、lr0 0.001、300 epochs |
| `docs/logs/compare/对比结果.csv` | YOLOv8n / YOLOv10n 对照汇总（含参数量、GFLOPs、推理耗时） |
| `docs/logs/compare/compare_chart.png` | 对照实验柱状图 |
| `docs/logs/helmet-10e/results.csv` | 安全帽迁移实验 10 epoch 指标（mAP50 0.755） |

`args.yaml` 里保留的是当时训练的原始绝对路径（`D:\code\...`），只作记录，不影响复现——复现请用 `data/part-defect/data.yaml`。

## 目录

```
src/
  汽车零件缺陷检测系统.py   主程序：加载模型、三路检测、结果表、导出
  UiMain.py                界面布局与控件
  图片生成视频.py           用连续帧合成演示视频
train/
  train.py                 训练入口（YOLOv10，300 epoch）
  predict.py               推理：单张 / 文件夹 / 视频 / 摄像头
  compare_models.py        YOLOv8n / YOLOv10n 对照实验，自动出 CSV + 报告 + 柱状图
  check_env.py             环境自检（torch / cv2 / ultralytics / onnxruntime）
tools/
  prepare_dataset.py       原始数据 → 可训练数据集（压缩 + 校验 + 生成 yaml）
data/                      压缩后的数据集（见上）
docs/
  MODEL_COMPARISON.md      对照实验原始数据与结论
```

## 快速开始

```bash
pip install -r requirements.txt

pip install -r requirements.txt           # 0) 依赖（YOLOv10 的装法见文件内注释）
python train/check_env.py                 # 1) 环境自检
python train/train.py --epochs 50         # 2) 训练（CPU 也能跑，慢）
python train/predict.py --source data/part-defect/images/test   # 3) 批量推理
python src/汽车零件缺陷检测系统.py          # 4) 打开桌面工具
```

模型权重（`*.pt`）体积较大不进仓库；桌面工具默认读 `runs/part-defect/weights/best.pt`，按自己的路径改 `DEFAULT_MODEL` 一行即可，也可以在界面里手动选择 `.pt`。

## 技术栈

Python、PyTorch、Ultralytics（YOLOv8 / YOLOv10）、OpenCV、PyQt5、NumPy

## 致谢

检测框架与预训练权重来自 [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)（AGPL-3.0）与 [ultralytics](https://github.com/ultralytics/ultralytics)。本仓库只包含应用层代码、数据配置与实验记录。
