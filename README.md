# SIT MRI Deployment

This folder contains a production-ready FastAPI service for your SIT model from the notebook.

## Prerequisites
- Recommended runtime: Python 3.11 for a clean install from `requirements.txt`.
- On Python 3.14, some pinned scientific wheels may fail to install from source.
- Required model artifact: `sit_model.pth` from your trained notebook.

## 1) Export trained weights from notebook
After training finishes in your notebook, run this cell:

```python
torch.save(model.state_dict(), "/kaggle/working/sit_model.pth")
print("Saved /kaggle/working/sit_model.pth")
```

Download `sit_model.pth` and place it in this folder.

## 2) Run locally

```powershell
cd C:/Users/am280/Downloads/sit_deploy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MODEL_PATH = "sit_model.pth"
uvicorn app:app --host 0.0.0.0 --port 8000
```

If you are running directly with an existing Python 3.14 interpreter and get a multipart import error, install it in that interpreter:

```powershell
"C:/Program Files/Python314/python.exe" -m pip install python-multipart
```

Health check:

```powershell
curl http://127.0.0.1:8000/health
```

Predict (returns PNG image bytes):

```powershell
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@C:/path/to/mri.png" --output out.png
```

## 3) Deploy with Docker

```powershell
cd C:/Users/am280/Downloads/sit_deploy
docker build -t sit-mri-api .
docker run -p 8000:8000 -e MODEL_PATH=sit_model.pth sit-mri-api
```

## 4) Deploy to Render
1. Push this folder to GitHub.
2. Create a new Render Web Service from repo.
3. Render will detect `render.yaml`.
4. Ensure `sit_model.pth` is available in the container image (commit if small) or mount persistent storage and set `MODEL_PATH` accordingly.

## API
- `GET /health`
- `POST /predict` with multipart form field name `file`

## Verified status on this machine
- API startup works.
- `GET /health` currently reports missing weights until `sit_model.pth` is placed in this folder.
- Final deploy is complete once the trained checkpoint is copied here and `GET /health` returns `{"status":"ok"}`.
