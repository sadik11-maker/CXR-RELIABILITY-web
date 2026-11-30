# Chest X-ray Reliability Audit — Web Application Code

This is a starter web application scaffold designed to sit beside your existing research folders and notebooks.
It does not modify `cache/`, `runs/`, `runs_v2/`, `data/`, `figures/`, or your notebooks.

## Architecture
- `frontend/`: Next.js + TypeScript + Tailwind frontend (deploy to Vercel)
- `backend/`: FastAPI backend (deploy separately on a Python-capable host)
- Model inference is deliberately not fabricated. Until the trained checkpoint files and notebook model-loading code are connected, `/api/predict` returns HTTP 503.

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

## 3. Connect your notebooks and trained models
1. Keep your research notebooks and artifact folders in your existing project root.
2. Copy the relevant model classes and preprocessing functions from your notebooks into `backend/model_adapter.py`.
3. Set `CXR_PROJECT_ROOT` to the absolute path of your research project root.
4. Update `MODEL_CHECKPOINTS` in `backend/model_adapter.py` to match your actual checkpoint layout.
5. Implement `load_model()` and `predict_image()` using the exact preprocessing and checkpoint-loading code from your notebooks.
6. Do not report fabricated probabilities. Test each architecture against notebook outputs before enabling inference.

## 4. Vercel deployment
Deploy only the `frontend/` directory as the Vercel project root.
Set the environment variable:
`NEXT_PUBLIC_API_BASE_URL=https://YOUR-BACKEND-DOMAIN`
Deploy the FastAPI `backend/` separately and set its allowed frontend origin in `CORS_ORIGINS`.

## Medical/research notice
This is a research demonstration, not a medical device. Outputs must not be used for diagnosis, treatment, or clinical decisions. An X-ray should be interpreted by a qualified radiologist.
