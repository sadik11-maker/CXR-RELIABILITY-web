# CXR reliability demo (research prototype, not a medical device)

Run from the project root, with the project `.venv` active:

    pip install -r app/requirements.txt     # only needed once (gradio was added to .venv)
    python app/app.py                       # then open http://127.0.0.1:7860

- Uses the GPU if available, otherwise the CPU. Models load on first use (seed-0 weights from `runs/`).
- Offline: Gradio analytics are off and the server binds to 127.0.0.1 only.
- Gradio writes uploads to its temp cache while handling them; the app asks it to delete them after 60 s. Nothing else is stored.
- `calibration.py` refits the temperatures (`calibration.json`). `make_samples.py` rebuilds `samples/`.
- `check_preprocessing.py` re-runs the preprocessing/logit check (result: `PREPROCESSING_CHECK.md`).
- Files: `app.py` (UI), `inference.py` (preprocess, models, calibration, ensemble), `gradcam.py`.
