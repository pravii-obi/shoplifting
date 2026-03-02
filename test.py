import cv2
import torch
from ultralytics import YOLO

# Load YOLOv8 model (Replace with your trained model path)
model_path = r"D:\project\runs\detect\train6\weights\best.pt"
model = YOLO(model_path)  # Load model

# Load video (Replace with your actual video file)
video_path = r"D:\project\sample1.mp4"
cap = cv2.VideoCapture(video_path)

# Check if video file is opened correctly
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define video writer (to save output video with detections)
output_path = r"D:\project\output1.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or error in reading frames.")
        break

    # Perform YOLO inference
    results = model(frame)

    # Draw bounding boxes on detected objects
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Get box coordinates
            conf = box.conf[0].item()  # Confidence score
            cls = int(box.cls[0].item())  # Class index
            label = f"{model.names[cls]} {conf:.2f}"  # Label

            # Set different colors for normal and shoplifting
            if model.names[cls].lower() == "shoplifting":
                color = (0, 0, 255)  # Red for shoplifting
            else:
                color = (255, 0, 0)  # Blue for normal activity

            # Draw bounding box and label
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Write frame to output video
    out.write(frame)

    # Display the video with detections
    cv2.imshow("Shoplifting Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print("Processing completed. Output saved at:", output_path)