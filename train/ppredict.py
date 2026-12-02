from ultralytics import YOLOv10
import glob
import os
import cv2
model = YOLOv10(r'D:\PycharmProjects\newYOLO\datasets_new\runs\detect\train\weights\best.pt')  # load an official model
def image_load(image_path):
    frame=cv2.imread(image_path)
    res = model(frame)
    ann = res[0].plot()  #在原始图像上绘制检测框、类别标签和置信度，返回带标注的 BGR 图像数组（可直接用 cv2.imshow 显示）。
    cv2.imshow("yolov10_image", ann)
    cv2.waitKey(0)
    boxes = res[0].boxes  # 获取检测框数据
    if boxes is not None:
        # 转成 numpy 数组方便处理
        xyxy = boxes.xyxy.cpu().numpy()  # 左上右下坐标
        conf = boxes.conf.cpu().numpy()  # 置信度
        cls = boxes.cls.cpu().numpy()  # 类别 ID
        print(xyxy,conf,cls)
    # res[0].save("output.jpg")  # 保存标注图
def images_load(images_path):
    imgs = glob.glob(os.path.join(images_path, '*.bmp'))
    for img in imgs:
        model.predict(img, save=True)
def video_load(video_path):
    # 测试视频存放目录
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            res = model(frame)
            ann = res[0].plot()
            cv2.imshow("yolov10_video", ann)
            if cv2.waitKey(1)== 27:
                break
    cv2.destroyAllWindows()
    cap.release()

if __name__ == '__main__':
    #单张图片
    image_load(r'D:\PycharmProjects\newYOLO\datasets_new\images\train\c41.bmp')
    #文件夹
    images_load(r'D:\PycharmProjects\newYOLO\lingjianjiance\tu')
    #视频
    # video_load(0)
    video_load(r'D:\PycharmProjects\newYOLO\lingjianjiance\test_video.mp4')
