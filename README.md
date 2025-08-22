# Microservice Object Detection (YOLOv3, CPU)

Two microservices:
- **AI Backend** (FastAPI): runs YOLOv3 via `torch.hub` (ultralytics/yolov3), returns detections as JSON, and saves an annotated image + JSON.
- **UI Backend** (FastAPI): simple uploader that forwards images to the AI backend and serves the resulting files.

## Prerequisites
- Docker & Docker Compose

## Quick Start
```bash
docker compose up --build
```
Open http://localhost:8000 and upload an image.

Outputs are written to `./data/outputs`:
- `<id>_det.jpg` (annotated image with bounding boxes)
- `<id>_det.json` (structured JSON with detections)

## API
- UI:
  - `POST /detect` (multipart/form-data: `file`) → forwards to AI and returns combined JSON + file URLs.
- AI:
  - `GET /health` → model status
  - `POST /infer` (multipart/form-data: `file`) → detection JSON + paths

## Notes
- Runs on **CPU** by default (no GPU required).
- Model is downloaded at runtime the first time via `torch.hub` from `ultralytics/yolov3`.
- Both services share `./data` volume for easy file access.

## References
- Ultralytics YOLOv3: https://github.com/ultralytics/yolov3
- FastAPI: https://fastapi.tiangolo.com/
- PyTorch: https://pytorch.org/
