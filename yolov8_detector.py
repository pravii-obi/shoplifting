import cv2
import time
import os
from ultralytics import YOLO
from datetime import datetime

model = YOLO('weights/best.pt')  # You can use yolov8s.pt or others

def detect_video(video_path, save_path='static/results'):
    cap = cv2.VideoCapture(video_path)
    
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = 20  # fallback to default

    name = os.path.basename(video_path)
    out_path = os.path.join(save_path, f"result_{name}")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    total_frames = 0
    total_detections = 0
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()

        detections = len(results[0].boxes)
        total_detections += detections
        total_frames += 1

        out.write(annotated_frame)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    end_time = time.time()
    avg_fps = total_frames / (end_time - start_time + 1e-6)

    stats = {
        'total_frames': total_frames,
        'total_detections': total_detections,
        'avg_fps': avg_fps
    }

    return out_path, stats

def detect_webcam(save_path='static/results'):
    cap = cv2.VideoCapture(0)
    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = 25

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_path = os.path.join(save_path, f'result_webcam_{timestamp}.mp4')
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    total_frames = 0
    total_detections = 0
    start_time = time.time()

    while total_frames < 200:  # Record for a few seconds only
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated = results[0].plot()
        detections = len(results[0].boxes)
        total_detections += detections
        total_frames += 1
        out.write(annotated)

    cap.release()
    out.release()
    end_time = time.time()

    avg_fps = total_frames / (end_time - start_time)
    log_detection_stats('webcam', total_frames, total_detections, avg_fps)

    return out_path, {
        'total_frames': total_frames,
        'total_detections': total_detections,
        'avg_fps': round(avg_fps, 2)
    }

def log_detection_stats(source, frames, detections, fps):
    with open('logs/detection_log.txt', 'a') as f:
        f.write(f"{datetime.now()} | Source: {source} | Frames: {frames} | Detections: {detections} | FPS: {fps:.2f}\n")