# Design & Implementation Notes

## Architecture
- **UI Backend**: Accepts image uploads, persists the raw upload in `/data/uploads`, forwards the same bytes to the AI backend, and returns a merged response including static URLs to the saved outputs.
- **AI Backend**: Loads YOLOv3 on startup using `torch.hub` (`ultralytics/yolov3`) with CPU. On `/infer`, runs the model, formats predictions into a clean JSON schema, draws bounding boxes with OpenCV, and saves:
  - Annotated image: `/data/outputs/<id>_det.jpg`
  - JSON: `/data/outputs/<id>_det.json`

## JSON Schema
```json
{
  "id": "abcd1234",
  "width": 1280,
  "height": 720,
  "detections": [
    {
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.87,
      "class_id": 0,
      "class_name": "person"
    }
  ],
  "output_image_path": "/data/outputs/abcd1234_det.jpg",
  "output_json_path": "/data/outputs/abcd1234_det.json"
}
```

## Why FastAPI?
- Simple async file handling and type-safe models (Pydantic v2)
- Easy to serve static files + templated HTML for a minimal UI

## Dockerization
- `ai-backend` installs `git` so `torch.hub` can pull the `ultralytics/yolov3` repo.
- Both containers expose ports (8001 AI, 8000 UI) and mount `./data` to `/data`.
- Health check for AI backend ensures the model can load.

## CPU Considerations
- Torch defaults to CPU as configured; this repo avoids any CUDA-only ops.
- Inference size set to 640 for a balance between speed and accuracy on CPU.

## Test Locally (without UI)
```bash
# AI health
curl http://localhost:8001/health

# Detect via AI directly
curl -F "file=@/path/to/image.jpg" http://localhost:8001/infer

# Via UI (returns URLs to outputs)
curl -F "file=@/path/to/image.jpg" http://localhost:8000/detect
```

## Trade-offs & Future Work
- Could switch to a packaged model (e.g., YOLOv5/8 via `ultralytics` PyPI) to avoid `torch.hub` git pulls.
- Add batching and concurrency controls, plus input size validation and rate-limiting.
- Store results in a database and add metadata (requester, timestamps).
- Add unit tests and CI workflow.
