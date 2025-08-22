import os
import shutil
import uuid
from typing import Optional

import requests
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request

DATA_DIR = "/data"
UPLOADS = os.path.join(DATA_DIR, "uploads")
OUTPUTS = os.path.join(DATA_DIR, "outputs")
os.makedirs(UPLOADS, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)

AI_BACKEND_URL = os.getenv("AI_BACKEND_URL", "http://ai-backend:8001")

app = FastAPI(title="UI Backend - Uploader", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=OUTPUTS), name="outputs")
templates = Jinja2Templates(directory=os.path.join(os.path.dirname(__file__), "templates"))

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    # Save upload
    uid = str(uuid.uuid4())[:8]
    fname = f"{uid}_{file.filename}"
    fpath = os.path.join(UPLOADS, fname)
    with open(fpath, "wb") as out:
        shutil.copyfileobj(file.file, out)

    # Forward to AI backend
    with open(fpath, "rb") as f:
        files = {"file": (file.filename, f, file.content_type or "application/octet-stream")}
        r = requests.post(f"{AI_BACKEND_URL}/infer", files=files, timeout=120)

    if r.status_code != 200:
        return JSONResponse(status_code=r.status_code, content={"error": r.text})

    result = r.json()
    # Build URLs for convenience
    image_url = f"/outputs/{os.path.basename(result['output_image_path'])}"
    json_url = f"/outputs/{os.path.basename(result['output_json_path'])}"
    result["output_image_url"] = image_url
    result["output_json_url"] = json_url

    return result

# Simple download endpoints (optional)
@app.get("/download/image/{name}")
def download_image(name: str):
    path = os.path.join(OUTPUTS, name)
    return FileResponse(path)

@app.get("/download/json/{name}")
def download_json(name: str):
    path = os.path.join(OUTPUTS, name)
    return FileResponse(path, media_type="application/json")
