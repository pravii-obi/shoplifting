from ultralytics import YOLO

# Load the last checkpoint
model = YOLO("D:/project/runs/detect/train5/weights/last.pt")  

# Resume training
model.train(data="D:/project/shoplifting_dataset1/data.yaml", epochs=50, imgsz=640)