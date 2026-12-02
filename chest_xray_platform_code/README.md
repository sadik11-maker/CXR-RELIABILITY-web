# Chest X-ray Reliability Audit — Web Application Code

This is a starter web application scaffold designed to sit beside your existing research folders and notebooks.
It does not modify `cache/`, `runs/`, `runs_v2/`, `data/`, `figures/`, or your notebooks.

## Architecture
- `frontend/`: Next.js + TypeScript + Tailwind frontend (deploy to Vercel)
- `backend/`: FastAPI backend (deploy separately on a Python-capable host)
- The FastAPI API uses the notebook-derived inference pipeline in `../../app/`, calibrated seed-0 checkpoints from `runs/`, and the Grad-CAM implementation from `app/gradcam.py`.

## 1. Start the backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```
Backend docs: http://127.0.0.1:8000/docs

## 2. Start the frontend
Open a second terminal:
```bash
cd frontend
npm install
copy .env.example .env.local
npm run dev
```
Open http://localhost:3000

## 3. API routes
- `GET /api/health`, `/api/models`, `/api/findings`, `/api/metrics`, `/api/calibration`
- `POST /api/predict` for calibrated probabilities from a selected model or four-model ensemble
- `POST /api/explain` for a selected-finding Grad-CAM overlay

Only the four implemented CNNs and their ensemble are exposed. Hybrid models and DICOM uploads are not enabled in this app.

## 4. Deploy

### Vercel frontend
Import the GitHub repository in Vercel and set **Root Directory** to
`chest_xray_platform_code/frontend`. Set `NEXT_PUBLIC_API_BASE_URL` to the public
Render service URL, then deploy.

### Render API
Create a Render Blueprint from the repository root using `render.yaml`. Set
`CORS_ORIGINS` to the deployed Vercel origin. The model weights are excluded from
Git; put the four seed-0 `best.pt` files into a private ZIP and set
`CXR_MODEL_ARCHIVE_URL` to its private download URL. Include the three-seed
`metrics.json` files in the same ZIP to populate the results pages. The Render
service downloads artifacts to its persistent disk at startup. Without the
archive, it starts but keeps inference disabled. Create the expected archive with
`python chest_xray_platform_code/backend/package_model_artifacts.py`; the default
output is `external/cxr_model_artifacts.zip` and is intentionally git-ignored.

## Medical/research notice
This is a research demonstration, not a medical device. Outputs must not be used for diagnosis, treatment, or clinical decisions. An X-ray should be interpreted by a qualified radiologist.
