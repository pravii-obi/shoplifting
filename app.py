import os
import time
from flask import Flask, render_template, request, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2

app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER

model = YOLO('weights/best.pt')  # Use your custom model here if needed

def detect_objects(video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return None, None

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    total_detections = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            total_detections += 1
            frame = cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    end_time = time.time()

    stats = {
        'frames': frame_count,
        'fps': fps,
        'duration': round(end_time - start_time, 2),
        'detections': total_detections
    }
    return output_path, stats

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return redirect(request.url)
    file = request.files['video']
    if file.filename == '':
        return redirect(request.url)

    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(input_path)

    output_filename = f"processed_{filename}"
    output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)
    processed_path, stats = detect_objects(input_path, output_path)

    return render_template('result.html', video_filename=output_filename, stats=stats)

@app.route('/webcam')
def webcam_detection():
    output_path = os.path.join(app.config['PROCESSED_FOLDER'], 'webcam_result.mp4')
    cap = cv2.VideoCapture(0)
    fps = 20
    width = int(cap.get(3))
    height = int(cap.get(4))
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_count = 0
    total_detections = 0
    start_time = time.time()

    for _ in range(100):  # Capture 100 frames
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)[0]
        for r in results.boxes.data.tolist():
            x1, y1, x2, y2, conf, cls = r
            total_detections += 1
            frame = cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255,0,0), 2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    end_time = time.time()

    stats = {
        'frames': frame_count,
        'fps': fps,
        'duration': round(end_time - start_time, 2),
        'detections': total_detections
    }

    return render_template('result.html', video_filename='webcam_result.mp4', stats=stats)

@app.route('/video/<filename>')
def video(filename):
    return send_file(os.path.join(app.config['PROCESSED_FOLDER'], filename))

if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(PROCESSED_FOLDER, exist_ok=True)
    app.run(debug=True)