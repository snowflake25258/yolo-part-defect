from ultralytics import YOLO

if __name__ == '__main__':
    # modelpath = r'D:\Yolov8\yolov8-detect-pt\yolov8s.pt'

    model = YOLO(r'D:\PycharmProjects\newYOLO\datasets_new\yolov10n.yaml')  # load a pretrained model (recommended for training)
    # Train the model
    model.train(data=r'D:\PycharmProjects\newYOLO\datasets_new\mydata.yaml',lr0=0.001,epochs=3,batch=4)








'''
YOLOv10 并非 Ultralytics 官方 YOLO 系列的一部分，而是清华大学团队（THU-MIG）发布的独立版本。
Ultralytics 官方最新稳定版本是 YOLOv8，因此直接从 ultralytics 导入 YOLOv10 会失败。解决方式如下，但测试后发现会爆虚拟内存。
# pip install -q git+https://github.com/THU-MIG/yolov10.git
'''
# pip install -q git+https://github.com/THU-MIG/yolov10.git
# from ultralytics import YOLOv10
# import warnings
# warnings.filterwarnings('ignore')
# # 模型配置文件
# model_yaml_path = r"yolov10n.yaml"
# #数据集配置文件
# data_yaml_path = r'mydata.yaml'
# #预训练模型
# pre_model_name = 'yolov10n.pt'
# if __name__ == '__main__':
#     # #加载预训练模型
#     # model = YOLOv10(model_yaml_path).load(pre_model_name)
#     # 不加载预训练模型
#     model = YOLOv10(model_yaml_path)
#     #训练模型
#     results = model.train(data=data_yaml_path,
#                           # imgsz=640,
#                           epochs=2,
#                           batch=4,
#                           # workers=0,
#                           # optimizer='SGD',  # using SGD
#                           # amp=False,  # 如果出现训练损失为Nan可以关闭amp
#                           project='runs/V10train',
#                           name='exp',
#                           )