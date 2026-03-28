from ultralytics import YOLO
import cv2
import os

# Create output folder if it does not exist
os.makedirs("output", exist_ok=True)

# Load YOLO model
model = YOLO("yolov8n.pt")

# Input video path
input_video = "input/test.mp4"
output_video = "output/detected_video.mp4"

# Open input video
cap = cv2.VideoCapture(input_video)

if not cap.isOpened():
    print(f"Error: Could not open video file: {input_video}")
    exit()

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Define video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video, fourcc, fps, (frame_width, frame_height))

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection on current frame
    results = model(frame)

    # Plot annotated frame
    annotated_frame = results[0].plot()

    # Write frame to output video
    out.write(annotated_frame)

    frame_count += 1
    print(f"Processed frame {frame_count}", end="\r")

# Release resources
cap.release()
out.release()

print(f"\nVideo detection completed. Check {output_video}")