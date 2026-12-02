from ultralytics import YOLO

if __name__ == '__main__':
    # modelpath = r'D:\Yolov8\yolov8-detect-pt\yolov8s.pt'

    model = YOLO('yolov8.yaml')  # load a pretrained model (recommended for training)
    # Train the model
    model.train(data=r'D:\code\yolov10\yolov10-main\anquanmao\mydata.yaml',epochs=10,batch=8)