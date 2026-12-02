# from ultralytics import YOLO
# import glob
# import os
#
# # Load a model
# model = YOLO(r'E:\code\pythonProject\yolov8\ultralytics-main\mydata\runs\detect\train\weights\best.pt')  # load an official model
#
# # Predict with the model
# imgpath = r'E:\tu\apple leave\zpredict0'
# imgs = glob.glob(os.path.join(imgpath, '*.jpg'))
# for img in imgs:
#     model.predict(img, save=True)
#




from ultralytics import YOLO
import glob
import os
import cv2

# Load a model
model = YOLO(r'D:\code\yolov10\yolov10-main\anquanmao\runs\detect\train\weights\best.pt')  # load an official model


def image_load(image_path):
    frame=cv2.imread(image_path)
    res = model(frame)
    ann = res[0].plot()
    cv2.imshow("yolov8_image", ann)
    cv2.waitKey(0)


def images_load(images_path):
    imgs = glob.glob(os.path.join(images_path, '*.jpg'))
    for img in imgs:
        model.predict(img, save=True)


def video_load(video_path):
    # 测试视频存放目录
    cap = cv2.VideoCapture(video_path)
    # 调用设备自身摄像头
    # cap = cv2.VideoCapture(0) # -1
    # 设置视频尺寸
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),)
    # 第一个参数是将检测视频存储的路径
    # out = cv2.VideoWriter('save.mp4', cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), 40, size)
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            res = model(frame)
            ann = res[0].plot()
            cv2.imshow("yolov8_video", ann)
            # out.write(ann)
            if cv2.waitKey(1)== 27:
                break
    cv2.destroyAllWindows()
    cap.release()

if __name__ == '__main__':
    #单张图片
    # image_load(r'D:\code\yolov10\yolov10-main\anquanmao\images\val\hard_hat_workers136.png')
    #文件夹
    # images_load(r'E:\apple leave\Mosaic')
    #视频
    video_load(0)