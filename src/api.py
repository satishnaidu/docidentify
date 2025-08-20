from fastapi import FastAPI, UploadFile, File
import cv2
import numpy as np
from ultralytics import YOLO
from src.utils import preprocess_image

app = FastAPI()
model = YOLO('models/identity_doc_yolov8.pt')

@app.post("/detect/")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = preprocess_image(img)
    results = model(img)
    detections = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = 'Passport' if cls == 0 else 'ID Card'
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append({"label": label, "bbox": [x1, y1, x2, y2]})
    return {"detections": detections}
