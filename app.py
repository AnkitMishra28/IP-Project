import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from inference import SITInference


app = FastAPI(title="SIT MRI API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "sit_model.pth")
_infer = None


@app.on_event("startup")
def load_model():
    global _infer
    try:
        _infer = SITInference(MODEL_PATH)
    except Exception as exc:
        # Keep API alive for /health with startup error details.
        _infer = exc


@app.get("/health")
def health():
    if isinstance(_infer, Exception):
        return {"status": "error", "detail": str(_infer)}
    return {"status": "ok"}


@app.post("/predict", response_class=Response)
async def predict(file: UploadFile = File(...)):
    if isinstance(_infer, Exception):
        raise HTTPException(status_code=500, detail=f"Model not loaded: {_infer}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    try:
        out_png = _infer.predict_image(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(content=out_png, media_type="image/png")
