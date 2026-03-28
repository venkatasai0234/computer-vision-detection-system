from ultralytics import YOLO
import cv2
import os

os.makedirs("output", exist_ok=True)

model = YOLO("yolov8n.pt")
results = model("input/test.jpg")

for result in results:
    annotated_frame = result.plot()
    cv2.imwrite("output/detected.jpg", annotated_frame)

print("Detection completed. Check output/detected.jpg")
