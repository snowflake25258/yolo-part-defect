"""
汽车零件缺陷检测系统 - 主程序
基于YOLOv10的目标检测工具，支持图片、视频、摄像头实时检测
使用PyQt5构建GUI界面，多线程处理检测任务避免界面卡顿
"""
import sys
import cv2
import numpy as np  # 数值计算库，处理图像数组
from PyQt5.QtWidgets import (QApplication, QMessageBox, QFileDialog,
                             QMainWindow, QWidget, QTableWidgetItem)  # PyQt5界面组件
from PyQt5.QtCore import QThread, pyqtSignal, Qt  # 线程和信号机制
from ultralytics import YOLOv10 as YOLO  # 必须用 YOLOv10 类：用 YOLO 类加载 v10 权重会报 'dict' has no attribute 'shape'
from UiMain import UiMainWindow  # 导入UI界面定义
import time  # 时间控制
from PyQt5 import QtCore, QtGui, QtWidgets  # PyQt5核心组件
import os  # 文件路径处理

# 默认模型：本机训练好的 best.pt（相对本文件定位，换电脑不用改路径）
DEFAULT_MODEL = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "..", "datasets_new", "runs", "detect", "train", "weights", "best.pt")
)


class DetectionThread(QThread):
    """
    检测线程类，继承QThread实现异步检测
    避免检测任务阻塞主线程导致界面无响应
    """
    # 定义信号：传递原始帧、检测后帧、检测结果列表
    frame_received = pyqtSignal(np.ndarray, np.ndarray, list)
    # 定义信号：线程完成通知
    finished_signal = pyqtSignal()

    def __init__(self, model, source, conf, iou, parent=None):
        """
        初始化检测线程
        :param model: 加载好的YOLO模型实例
        :param source: 检测源（图片路径/视频路径/摄像头编号）
        :param conf: 置信度阈值
        :param iou: IoU阈值
        :param parent: 父对象
        """
        super().__init__(parent)
        self.model = model  # YOLO模型
        self.source = source  # 检测源
        self.conf = conf  # 置信度阈值
        self.iou = iou  # IoU阈值
        self.running = True  # 线程运行状态标记

    def run(self):
        """
        线程执行入口，处理不同类型的检测源
        支持：摄像头(整数)、视频文件(mp4/avi/mov)、图片文件
        """
        try:
            # 处理摄像头/视频源
            if isinstance(self.source, int) or self.source.endswith(('.mp4', '.avi', '.mov')):
                # 打开视频/摄像头
                cap = cv2.VideoCapture(self.source)
                # 循环读取帧直到停止或流结束
                while self.running and cap.isOpened():
                    ret, frame = cap.read()  # 读取单帧
                    if not ret:  # 读取失败则退出循环
                        break

                    # 保存原始帧副本（避免后续处理修改原始数据）
                    original_frame = frame.copy()

                    # 执行YOLO检测
                    results = self.model(frame, conf=self.conf, iou=self.iou)
                    # 绘制检测框和标签到帧上
                    annotated_frame = results[0].plot()

                    # 解析检测结果
                    detections = []
                    for result in results:
                        for box in result.boxes:
                            class_id = int(box.cls)  # 类别ID
                            class_name = self.model.names[class_id]  # 类别名称
                            confidence = float(box.conf)  # 置信度
                            x, y, w, h = box.xywh[0].tolist()  # 中心坐标+宽高
                            detections.append((class_name, confidence, x, y))

                    # 发送信号更新UI
                    self.frame_received.emit(
                        cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB),  # 转换为RGB格式（Qt显示要求）
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        detections
                    )

                    # 控制检测帧率（约30fps），避免处理过快
                    time.sleep(0.03)

                cap.release()  # 释放视频/摄像头资源

            # 处理图片文件
            else:
                frame = cv2.imread(self.source)  # 读取图片
                if frame is not None:
                    original_frame = frame.copy()
                    # 执行检测
                    results = self.model(frame, conf=self.conf, iou=self.iou)
                    annotated_frame = results[0].plot()

                    # 解析检测结果
                    detections = []
                    for result in results:
                        for box in result.boxes:
                            class_id = int(box.cls)
                            class_name = self.model.names[class_id]
                            confidence = float(box.conf)
                            x, y, w, h = box.xywh[0].tolist()
                            detections.append((class_name, confidence, x, y))

                    # 发送信号更新UI
                    self.frame_received.emit(
                        cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB),
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        detections
                    )

        except Exception as e:
            """捕获检测过程中的异常并提示"""
            print(f"Detection error: {e}")
            QMessageBox.critical(None, "检测错误", f"检测过程中出现错误：{str(e)}")
        finally:
            # 发送线程完成信号
            self.finished_signal.emit()

    def stop(self):
        """停止检测线程"""
        self.running = False


class MainWindow(QtWidgets.QMainWindow):
    """
    主窗口类，负责UI交互和业务逻辑整合
    """
    def __init__(self, parent=None):
        """初始化主窗口"""
        super(MainWindow, self).__init__(parent)

        # 1. 初始化UI界面
        self.ui = UiMainWindow()
        self.ui.setupUi(self)

        # 2. 绑定按钮点击事件
        self.ui.image_btn.clicked.connect(self.detect_image)  # 图片检测按钮
        self.ui.video_btn.clicked.connect(self.detect_video)  # 视频检测按钮
        self.ui.camera_btn.clicked.connect(self.detect_camera)  # 摄像头检测按钮
        self.ui.stop_btn.clicked.connect(self.stop_detection)  # 停止检测按钮
        self.ui.save_btn.clicked.connect(self.save_result)  # 保存结果按钮
        self.ui.model_btn.clicked.connect(self.select_model_file)  # 模型选择按钮

        # 初始化业务变量
        self.model = None  # YOLO模型实例
        self.detection_thread = None  # 检测线程实例
        self.current_image = None  # 当前显示的原始图片
        self.current_result = None  # 当前检测结果
        self.video_writer = None  # 视频写入器（保存检测后的视频）
        self.is_camera_running = False  # 摄像头运行状态
        self.is_video_running = False  # 视频运行状态
        self.last_detection_result = None  # 最后一帧检测结果（用于保存）
        self.selected_model_path = None  # 选中的模型文件路径

        # 启动时先把默认模型加载好，免得一上来点“图片检测”被提示“请先选择模型”
        if os.path.exists(DEFAULT_MODEL):
            self.selected_model_path = DEFAULT_MODEL
            self.load_model(DEFAULT_MODEL)
            self.ui.model_path_label.setText(os.path.basename(DEFAULT_MODEL))

    def select_model_file(self):
        """
        打开文件对话框选择本地YOLO模型文件（.pt）
        更新模型路径显示并加载模型
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择YOLO模型文件", "", "PyTorch模型文件 (*.pt);;所有文件 (*.*)"
        )
        if file_path:
            self.selected_model_path = file_path
            # 仅显示文件名（简化界面）
            self.ui.model_path_label.setText(os.path.basename(file_path))
            # 加载选中的模型
            self.load_model(file_path)

    def load_model(self, model_path=None):
        """
        加载YOLO模型
        :param model_path: 模型文件路径（可选）
        """
        try:
            if model_path:
                self.model = YOLO(model_path)  # 加载指定路径模型
            elif self.selected_model_path:
                self.model = YOLO(self.selected_model_path)  # 加载已选中的模型
            else:
                # 加载默认模型（本机训练好的 best.pt；换电脑只改这一行）
                self.model = YOLO(DEFAULT_MODEL)

            # 更新状态栏提示
            self.ui.update_status(
                f"模型加载成功：{os.path.basename(self.selected_model_path) if self.selected_model_path else '默认模型'}"
            )
        except Exception as e:
            # 模型加载失败提示
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}")
            self.ui.update_status("模型加载失败")

    def detect_image(self):
        """
        图片检测流程
        1. 检查模型状态 2. 选择图片文件 3. 启动检测线程 4. 更新状态
        """
        # 检查模型是否已加载
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先选择并加载模型！")
            return

        # 检查是否有正在运行的检测任务
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        # 打开文件对话框选择图片
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)"
        )

        if file_path:
            self.ui.clear_results()  # 清空之前的检测结果
            # 读取并转换图片格式（用于显示）
            self.current_image = cv2.imread(file_path)
            self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            # 显示原始图片
            self.ui.display_image(self.ui.original_image_label, self.current_image)

            # 获取UI设置的置信度和IoU阈值
            conf = self.ui.confidence_spinbox.value()
            iou = self.ui.iou_spinbox.value()

            # 创建并启动检测线程
            self.detection_thread = DetectionThread(self.model, file_path, conf, iou)
            self.detection_thread.frame_received.connect(self.on_frame_received)
            self.detection_thread.finished_signal.connect(self.on_detection_finished)
            self.detection_thread.start()

            # 更新状态栏
            self.ui.update_status(f"正在检测图片: {os.path.basename(file_path)}")

    def detect_video(self):
        """
        视频检测流程
        1. 检查模型状态 2. 选择视频文件 3. 初始化视频保存器 4. 启动检测线程
        """
        # 检查模型是否已加载
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先选择并加载模型！")
            return

        # 检查是否有正在运行的检测任务
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        # 打开文件对话框选择视频
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov)"
        )

        if file_path:
            self.ui.clear_results()  # 清空之前的检测结果
            self.is_video_running = True  # 标记视频检测状态

            # 获取视频属性（用于保存结果视频）
            cap = cv2.VideoCapture(file_path)
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 视频宽度
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 视频高度
            fps = cap.get(cv2.CAP_PROP_FPS)  # 视频帧率
            cap.release()  # 释放临时视频对象

            # 创建结果保存目录
            save_dir = "results"
            os.makedirs(save_dir, exist_ok=True)
            # 生成带时间戳的保存文件名（避免重复）
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(save_dir, f"result_{timestamp}.mp4")

            # 初始化视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 视频编码格式
            self.video_writer = cv2.VideoWriter(save_path, fourcc, fps, (frame_width, frame_height))

            # 获取UI设置的置信度和IoU阈值
            conf = self.ui.confidence_spinbox.value()
            iou = self.ui.iou_spinbox.value()

            # 创建并启动检测线程
            self.detection_thread = DetectionThread(self.model, file_path, conf, iou)
            self.detection_thread.frame_received.connect(self.on_frame_received)
            self.detection_thread.finished_signal.connect(self.on_detection_finished)
            self.detection_thread.start()

            # 更新状态栏
            self.ui.update_status(f"正在检测视频: {os.path.basename(file_path)}")

    def detect_camera(self):
        """
        摄像头实时检测流程
        1. 检查模型状态 2. 初始化摄像头状态 3. 启动检测线程
        """
        # 检查模型是否已加载
        if self.model is None:
            QMessageBox.warning(self, "警告", "请先选择并加载模型！")
            return

        # 检查是否有正在运行的检测任务
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        self.ui.clear_results()  # 清空之前的检测结果
        self.is_camera_running = True  # 标记摄像头检测状态

        # 获取UI设置的置信度和IoU阈值
        conf = self.ui.confidence_spinbox.value()
        iou = self.ui.iou_spinbox.value()

        # 创建并启动检测线程（默认使用摄像头0）
        self.detection_thread = DetectionThread(self.model, 0, conf, iou)
        self.detection_thread.frame_received.connect(self.on_frame_received)
        self.detection_thread.finished_signal.connect(self.on_detection_finished)
        self.detection_thread.start()

        # 更新状态栏
        self.ui.update_status("正在从摄像头检测...")

    def stop_detection(self):
        """
        停止当前检测任务
        1. 停止检测线程 2. 释放视频写入器 3. 重置运行状态 4. 更新状态栏
        """
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()  # 停止线程
            self.detection_thread.quit()  # 退出线程事件循环
            self.detection_thread.wait()  # 等待线程结束

        # 释放视频写入器资源
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        # 重置运行状态标记
        self.is_camera_running = False
        self.is_video_running = False
        # 更新状态栏
        self.ui.update_status("检测已停止")

    def on_frame_received(self, original_frame, result_frame, detections):
        """
        接收检测帧信号的回调函数
        1. 更新UI显示 2. 保存检测结果 3. 写入视频帧（如果是视频检测）
        :param original_frame: 原始帧（RGB格式）
        :param result_frame: 检测后帧（RGB格式）
        :param detections: 检测结果列表 [(类别名, 置信度, X, Y), ...]
        """
        # 更新原始图像和检测结果图像显示
        self.ui.display_image(self.ui.original_image_label, original_frame)
        self.ui.display_image(self.ui.result_image_label, result_frame)

        # 保存最后一帧检测结果（用于保存功能）
        self.last_detection_result = result_frame

        # 清空表格并更新检测结果
        self.ui.clear_results()
        for class_name, confidence, x, y in detections:
            self.ui.add_detection_result(class_name, confidence, x, y)

        # 视频检测时写入帧到结果视频
        if self.video_writer:
            self.video_writer.write(cv2.cvtColor(result_frame, cv2.COLOR_RGB2BGR))

    def on_detection_finished(self):
        """
        检测线程完成的回调函数
        根据检测类型更新状态栏提示
        """
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
            self.ui.update_status("视频检测完成，结果已保存到results文件夹")
        elif self.is_camera_running:
            self.ui.update_status("摄像头检测已停止")
        else:
            self.ui.update_status("图片检测完成")

    def save_result(self):
        """
        保存检测结果
        1. 检查是否有可保存的结果 2. 创建保存目录 3. 根据检测类型保存图片/截图
        """
        if self.last_detection_result is None:
            QMessageBox.warning(self, "警告", "没有可保存的检测结果")
            return

        # 创建保存目录
        save_dir = "results"
        os.makedirs(save_dir, exist_ok=True)
        # 生成带时间戳的文件名
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        if self.is_camera_running or self.is_video_running:
            # 摄像头/视频检测：保存当前帧为截图
            save_path = os.path.join(save_dir, f"snapshot_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.last_detection_result, cv2.COLOR_RGB2BGR))
            self.ui.update_status(f"截图已保存: {save_path}")
        else:
            # 图片检测：保存检测结果图片
            save_path = os.path.join(save_dir, f"result_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.last_detection_result, cv2.COLOR_RGB2BGR))
            self.ui.update_status(f"检测结果已保存: {save_path}")

    def closeEvent(self, event):
        """
        窗口关闭事件重写
        确保关闭窗口时停止所有检测任务，释放资源
        :param event: 关闭事件对象
        """
        self.stop_detection()  # 停止检测
        event.accept()  # 接受关闭事件


if __name__ == "__main__":
    """程序入口"""
    # 创建Qt应用程序实例
    app = QApplication(sys.argv)
    # 设置应用程序样式（Fusion样式跨平台一致性更好）
    app.setStyle("Fusion")
    # 创建主窗口实例
    window = MainWindow()
    # 显示主窗口
    window.show()
    # 运行应用程序事件循环
    sys.exit(app.exec_())