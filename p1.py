from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # Load YOLOv8 nano model`
model.train(data="D:/project/shoplifting_dataset1/data.yaml", epochs=50, imgsz=640, workers=0,batch=4,device="cpu")