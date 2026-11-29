# web.py
# Serves the HTML page (index.html) plus a small JSON API that uses the model from app.py.
# Run:  python web.py   then open http://127.0.0.1:7860
# The original Gradio UI is also available at http://127.0.0.1:7860/gradio

import csv
import io
import os
from datetime import datetime

import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image

import gradio as gr
import app as core  # loads the model (if deepfake_cnn.h5 exists) and defines predict_probs/verdict

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BYTES = 10 * 1024 * 1024

api = FastAPI(title="Deepfake Image Checker")


@api.get("/")
def page():
    return FileResponse(os.path.join(HERE, "index.html"))


@api.get("/status")
def status():
    return {"model_loaded": core.model is not None, "message": core.model_error or "ready"}


@api.post("/api/check")
async def check(file: UploadFile = File(...), threshold: float = Form(0.5)):
    if core.model is None:
        return JSONResponse({"error": core.model_error}, status_code=503)
    data = await file.read()
    if len(data) > MAX_BYTES:
        return JSONResponse({"error": "File is larger than 10 MB."}, status_code=413)
    try:
        img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    except Exception:
        return JSONResponse({"error": "That file is not a readable image."}, status_code=400)
    _, p_fake = core.predict_probs(img)
    threshold = min(max(threshold, 0.05), 0.95)
    return {
        "verdict": core.verdict(p_fake, threshold),
        "p_fake": round(p_fake, 4),
        "p_real": round(1 - p_fake, 4),
        "threshold": threshold,
    }


@api.post("/api/feedback")
async def feedback(actual: str = Form(...), verdict: str = Form(...), p_fake: float = Form(...)):
    if actual not in ("Real", "Fake"):
        return JSONResponse({"message": "Choose Real or Fake."}, status_code=400)
    new_file = not os.path.exists(core.FEEDBACK_PATH)
    with open(core.FEEDBACK_PATH, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["time", "model_verdict", "p_fake", "actual"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), verdict, round(p_fake, 4), actual])
    return {"message": "Saved. Thanks, this helps track accuracy."}


# Keep the Gradio UI available under /gradio
app = gr.mount_gradio_app(api, core.demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", 7860)))
