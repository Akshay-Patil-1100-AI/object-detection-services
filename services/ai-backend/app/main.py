import io
import os
import uuid
from typing import List
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from PIL import Image
import numpy as np
import cv2
from ultralytics import YOLO

MODEL_NAME = os.getenv("MODEL_NAME", "yolov3")
DEVICE = os.getenv("DEVICE", "cpu")
OUTPUT_DIR = "/data/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="AI Backend - Object Detection (YOLOv3)", version="1.0.0")

model = None
def load_model():
    global model
    if model is None:
        # Load YOLOv3 pretrained weights (COCO dataset)
        model = YOLO("yolov3.pt")
    return model

@app.get("/health")
def health():
    try:
        load_model()
        return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "detail": str(e)})

class Detection(BaseModel):
    bbox: List[float]   # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str

class InferenceResponse(BaseModel):
    id: str
    width: int
    height: int
    detections: List[Detection]
    output_image_path: str
    output_json_path: str

def draw_boxes(img_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_bgr, (x1, y1 - th - 4), (x1 + tw + 2, y1), (0, 255, 0), -1)
        cv2.putText(img_bgr, label, (x1, y1 - 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img_bgr

@app.post("/infer", response_model=InferenceResponse)
async def infer(file: UploadFile = File(...)):
    try:
        load_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load failed: {e}")

    # Read image bytes
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    img = Image.open(io.BytesIO(data)).convert("RGB")
    width, height = img.size

    # Run inference
    results = model.predict(img, imgsz=640, device=DEVICE)

    detections: List[Detection] = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = model.names[cls]
            det = Detection(
                bbox=[x1, y1, x2, y2],
                confidence=conf,
                class_id=cls,
                class_name=name
            )
            detections.append(det)

    # Draw boxes
    img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    img_bgr = draw_boxes(img_bgr, detections)

    # Save outputs
    uid = str(uuid.uuid4())[:8]
    out_img_path = os.path.join(OUTPUT_DIR, f"{uid}_det.jpg")
    out_json_path = os.path.join(OUTPUT_DIR, f"{uid}_det.json")

    cv2.imwrite(out_img_path, img_bgr)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "id": uid,
                "width": width,
                "height": height,
                "detections": [d.model_dump() for d in detections],
                "output_image_path": out_img_path,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return InferenceResponse(
        id=uid,
        width=width,
        height=height,
        detections=detections,
        output_image_path=out_img_path,
        output_json_path=out_json_path,
    )
