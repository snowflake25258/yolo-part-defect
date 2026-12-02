# 汽车零件缺陷检测工具（YOLOv10 + PyQt5）

工业现场用的零件外观质检工具：摄像头 / 视频 / 图片三路输入，实时框出**外密封圈破损**、**密封圈固定板破损**，并把结果计数、导出。

检测模型基于 [YOLOv10 官方实现](https://github.com/THU-MIG/yolov10)（ultralytics 框架）训练，本仓库只放**本人在这个项目里写的代码与实验记录**，不含官方仓库源码与数据集图片。

## 做了什么

| 环节 | 内容 |
|---|---|
| 数据 | 整理并校验 720 个 YOLO 标签，统一成 `cls cx cy w h` 归一化格式；三类框数量 240 / 538 / 722，格式异常 0 行 |
| 训练 | YOLOv10b，CPU 训练 300 epoch（imgsz 640、batch 4），按验证集 mAP50 保存最优权重 |
| 评估 | 验证集 mAP50 **0.9915**、mAP50-95 0.712、精确率 0.982、召回率 0.991 |
| 对照实验 | 同数据集、同 seed、5 epoch 下 YOLOv8n vs YOLOv10n：mAP50 0.1714 vs 0.0844，CPU 单张 54.2 vs 90.6 ms |
| 界面 | PyQt5：检测跑在 QThread 子线程，`pyqtSignal` 回传帧与结果；支持模型热切换、置信度 / IoU 阈值调节 |
| 其它 | 安全帽佩戴检测（helmet / head 两类）迁移实验，10 epoch mAP50 0.755 |

## 一次要诚实说清的事

5 个 epoch 的对照实验**不足以判断哪个版本更好**：两条曲线都还在上升，v10 的双分配头（one-to-many + one-to-one）需要更多轮次才学得出来，无 NMS 的省时也要在 GPU 与充分训练后才体现。所以报告里写的是「小轮次下 v8n 更易收敛」，而不是「v10 更差」。完整数据见 [`docs/MODEL_COMPARISON.md`](docs/MODEL_COMPARISON.md)。

## 目录

```
src/
  汽车零件缺陷检测系统.py   主程序：加载模型、三路检测、结果表、保存
  UiMain.py                界面布局与控件
  图片生成视频.py           用连续帧合成演示视频
train/
  compare_models.py         YOLOv8n / YOLOv10n 对照实验（一次跑完并汇总 CSV + 报告）
  check_env.py              环境自检（torch / cv2 / ultralytics / onnxruntime）
  mydata.yaml               3 类缺陷数据集配置
  ttrain.py / ppredict.py   训练与预测入口
  helmet/                   安全帽检测（2 类）的训练/预测脚本与数据配置
docs/
  MODEL_COMPARISON.md       对照实验原始数据与结论
```

## 快速开始

```bash
pip install -r requirements.txt

# 1) 环境自检
python train/check_env.py

# 2) 训练（把 mydata.yaml 里的路径改成自己的数据集）
python train/ttrain.py

# 3) 打开工具
python src/汽车零件缺陷检测系统.py
```

模型权重（`*.pt`）与数据集图片体积较大，不随仓库提供；`src/汽车零件缺陷检测系统.py` 里的 `DEFAULT_MODEL` 指向 `datasets_new/runs/detect/train/weights/best.pt`，按自己的路径改一行即可。

## 技术栈

Python、PyTorch、Ultralytics（YOLOv8 / YOLOv10）、OpenCV、PyQt5、NumPy

## 致谢

检测框架与预训练权重来自 [THU-MIG/yolov10](https://github.com/THU-MIG/yolov10)（AGPL-3.0）与 [ultralytics](https://github.com/ultralytics/ultralytics)。本仓库只包含应用层代码、训练配置与实验记录。
