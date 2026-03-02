from ultralytics import YOLO

# Load the trained YOLOv8 model
model = YOLO(r"D:\project\runs\detect\train6\weights\best.pt")  # Replace with your trained model path

# Specify the dataset path (Choose one)
#dataset_path_1 = "shoplifting_dataset/data.yaml"
dataset_path_2 = "shoplifting_dataset1/data.yaml"

# Evaluate on both datasets separately
#print("\nEvaluating on shoplifting_dataset...")
#metrics1 = model.val(data=dataset_path_1, split="val")
#print(f"mAP@50: {metrics1.box.map50:.4f}, Precision: {metrics1.box.precision:.4f}, Recall: {metrics1.box.recall:.4f}")

print("\nEvaluating on shoplifting_dataset1...")
metrics2 = model.val(data=dataset_path_2, split="val")
print(f"mAP@50: {metrics2.box.map50:.4f}, Precision: {metrics2.box.precision:.4f}, Recall: {metrics2.box.recall:.4f}")