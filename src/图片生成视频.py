import cv2
import os
import numpy as np
from pathlib import Path


def get_image_paths(folder_path, extensions=['.jpg', '.bmp', '.png']):
    """获取指定文件夹内所有图片的路径"""
    image_paths = []
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        # 只处理文件且后缀符合要求
        if os.path.isfile(file_path) and Path(file).suffix.lower() in extensions:
            image_paths.append(file_path)
    # 按文件名排序（保证拼接顺序可预测）
    image_paths.sort()
    return image_paths


def resize_images_to_same_height(images, target_height):
    """将所有图片调整为相同高度，宽度按比例缩放"""
    resized_images = []
    for img in images:
        height, width = img.shape[:2]
        # 计算缩放比例
        scale = target_height / height
        new_width = int(width * scale)
        # 调整尺寸
        resized_img = cv2.resize(img, (new_width, target_height), interpolation=cv2.INTER_AREA)
        resized_images.append(resized_img)
    return resized_images


def create_sliding_video(image_folder, output_video="output_slide.mp4",
                         target_height=720, slide_speed=5, fps=30):
    """
    创建图片横向拼接的滑动视频
    :param image_folder: 图片文件夹路径
    :param output_video: 输出视频路径
    :param target_height: 视频画面高度（宽度自动适配）
    :param slide_speed: 滑动速度（像素/帧，值越大滑动越快）
    :param fps: 视频帧率
    """
    # 1. 检查文件夹是否存在
    if not os.path.exists(image_folder):
        print(f"错误：文件夹 {image_folder} 不存在！")
        return

    # 2. 读取所有图片
    image_paths = get_image_paths(image_folder)
    if not image_paths:
        print("错误：指定文件夹内未找到图片！")
        return

    images = []
    for path in image_paths:
        # 解决中文路径问题
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"警告：无法读取图片 {path}，已跳过")
            continue
        images.append(img)

    if len(images) == 0:
        print("错误：没有可处理的图片！")
        return

    # 3. 统一图片高度并横向拼接
    resized_images = resize_images_to_same_height(images, target_height)
    # 横向拼接所有图片
    panorama = np.hstack(resized_images)
    panorama_height, panorama_width = panorama.shape[:2]

    # 4. 设置视频参数（固定尺寸，避免适配问题）
    video_width = 1920  # 固定视频宽度
    video_height = target_height

    # 确保全景图宽度至少等于视频宽度
    if panorama_width < video_width:
        print(f"警告：拼接后的图片宽度({panorama_width})小于视频宽度({video_width})，将填充空白")
        # 创建空白画布，将全景图居中
        canvas = np.zeros((video_height, video_width, 3), dtype=np.uint8)
        x_start = (video_width - panorama_width) // 2
        canvas[:, x_start:x_start + panorama_width] = panorama
        panorama = canvas
        panorama_width = video_width

    # 5. 强制转换全景图格式为uint8（关键修复：避免数据类型错误）
    panorama = panorama.astype(np.uint8)

    # 6. 创建视频写入器（增加兼容性配置）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_video = os.path.abspath(output_video)
    # 关键：强制指定帧尺寸为 (video_width, video_height)，且确认是整数
    video_writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (int(video_width), int(video_height)),  # 确保是整数尺寸
        isColor=True  # 显式指定彩色视频
    )

    if not video_writer.isOpened():
        print("错误：无法创建视频写入器！尝试修复：")
        # 备选方案：更换编码格式
        fourcc = cv2.VideoWriter_fourcc(*'avc1')  # H264编码
        video_writer = cv2.VideoWriter(
            output_video,
            fourcc,
            fps,
            (int(video_width), int(video_height)),
            isColor=True
        )
        if not video_writer.isOpened():
            print("1. 输出路径是否有权限写入：", os.path.dirname(output_video))
            print("2. OpenCV 编码支持：尝试更换输出格式为 .avi")
            return

    # 7. 生成滑动帧（核心修复：逐帧校验）
    print(f"开始生成视频，总长度：{panorama_width} 像素，滑动速度：{slide_speed} 像素/帧")
    max_x = panorama_width - video_width
    current_x = 0
    frame_count = 0

    while current_x <= max_x:
        # 严格控制截取范围，避免越界
        current_x = min(current_x, max_x)  # 防止超出最大值
        end_x = current_x + video_width

        # 截取帧并强制对齐尺寸
        frame = panorama[:, current_x:end_x].copy()  # 深拷贝避免内存问题

        # 三重校验：尺寸、数据类型、通道数
        if frame.shape[0] != video_height or frame.shape[1] != video_width:
            # 重新创建标准尺寸帧
            frame = np.zeros((int(video_height), int(video_width), 3), dtype=np.uint8)
            # 计算有效显示区域
            display_width = min(panorama_width - current_x, video_width)
            frame[:, :display_width] = panorama[:, current_x:current_x + display_width]

        # 确保是3通道彩色图
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        # 强制转换为uint8（OpenCV要求）
        frame = frame.astype(np.uint8)

        # 写入视频（增加异常捕获）
        try:
            video_writer.write(frame)
        except Exception as e:
            print(f"帧 {frame_count} 写入失败：{e}")
            print(f"帧尺寸：{frame.shape}，目标尺寸：({video_width}, {video_height})")
            break

        # 移动滑动位置（浮点兼容）
        current_x += slide_speed
        frame_count += 1

        # 显示进度（每1秒显示一次）
        if frame_count % fps == 0:
            progress = (current_x / max_x) * 100 if max_x > 0 else 100
            print(f"进度：{progress:.1f}% | 已生成 {frame_count} 帧")

    # 额外添加5秒最后画面
    last_frame = panorama[:, max_x:max_x + video_width].copy()
    # 修复最后一帧尺寸
    if last_frame.shape[1] != video_width:
        last_frame = np.pad(last_frame, ((0, 0), (0, video_width - last_frame.shape[1]), (0, 0)), mode='constant')
    last_frame = last_frame.astype(np.uint8)

    for _ in range(int(fps * 5)):  # 5秒结尾
        video_writer.write(last_frame)

    # 8. 安全释放资源
    video_writer.release()
    cv2.destroyAllWindows()
    print(f"视频生成完成！")
    print(f"输出路径：{output_video}")
    print(f"总帧数：{frame_count + int(fps * 5)} | 视频时长：{(frame_count + int(fps * 5)) / fps:.2f} 秒")


if __name__ == "__main__":
    # ==================== 配置参数 ====================
    # 默认用仓库自带的测试集；想换目录就传参：python src/图片生成视频.py <图片目录> <输出视频>
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    IMAGE_FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        _ROOT, "data", "part-defect", "images", "test"
    )
    OUTPUT_VIDEO = sys.argv[2] if len(sys.argv) > 2 else "test_video.mp4"
    TARGET_HEIGHT = 720
    SLIDE_SPEED = 6  # 建议先降速测试：改为2
    FPS = 30
    # ==================================================

    # 执行视频生成
    create_sliding_video(
        image_folder=IMAGE_FOLDER,
        output_video=OUTPUT_VIDEO,
        target_height=TARGET_HEIGHT,
        slide_speed=SLIDE_SPEED,
        fps=FPS
    )