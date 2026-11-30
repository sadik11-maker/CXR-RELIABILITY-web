# Reliability Audit of CXR Models (NIH ChestX-ray14)

## Project status (against "Reliability Audit of CXR Models Major Work Topics.pdf")

Notebooks: `Sadik.ipynb` (single split, baselines, 3 seeds, Grad-CAM, calibration) and
`CXR_Audit_01_CV.ipynb` (frozen protocol + patient-level 5-fold CV, Topics 2 and 3).
Last updated: 2026-10-19. New: `CXR_Audit_02_CAM.ipynb` (Topics 8 and 9, self-contained).

### Done
- **Topic 1:** adjust the title and claims as the PDF suggests (drop "first CAM benchmark", drop shortcuts as novel, do not claim hybrid gains); re-run the search before submission.
- **Topic 1, literature search:** `literature/Literature_Search_CXR_Reliability_Audit.pdf` (8 pages; 15 closest papers with what each lacks, novelty assessment, suggested title and claim changes) and 31 open-access papers in `literature/papers/`. Not exhaustive (no PubMed/Scopus/IEEE access); re-run before submission. Papers marked "abstract only" in the PDF could not be downloaded (Zain 2026, Shu 2026, DARC 2026).
- **Topic 2, data and protocol:** train_val/test list checks, `BBox_List_2017.csv`, `cxr_audit/protocol.json` frozen, `folds.npz` saved.
- **Topic 3, cross-validation:** patient-level multilabel-stratified 5-fold CV, ~10% early-stopping holdout per fold.
  All 25 runs (EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny, Hybrid A x 5 folds) finished (`cxr_audit/cv_runs/`).
  Aggregation cells and `fig_cv_vs_test.png` exist.
- **Topic 4, baselines:** metadata-only, frozen DenseNet121 linear probe, HOG/LBP/GLCM + LR / gradient boosting / random forest.
- **Topic 5, Hybrid A:** class-query transformer decoder on ConvNeXt-Tiny, trained in CV. Cell added to `Sadik.ipynb` to train it with seeds 0-2
  All three seeds finished (`runs/hybrid_a_raw_s0..s2`).
- **Topic 5, Hybrid C / D and ablation chain:** `CXR_Audit_07_HybridCD.ipynb` (done, 3 seeds each; 3 of 6 runs were continued after early stopping cut them off at epoch 4). C = Hybrid A + handcrafted-feature token; D = C + metadata token and direct logit path (deliberate shortcut). Test AUROC: ConvNeXt 0.812, A 0.791, C 0.781, D 0.780 (each added step is at or below the previous). Metadata is used (permuting it costs D 0.017 AUROC) but adds no AUROC; D localizes worse than C in all 3 seeds (pointing -0.046), so the RQ4 pattern is half there (localization falls, AUROC does not rise).
- **Topic 6, calibration and shift:** `CXR_Audit_03_Calibration.ipynb`: ECE (adaptive bins), Brier and predicted vs actual prevalence (OOF vs test), temperature and per-class scaling fitted on pooled OOF logits, BBSE and EM prior-shift correction (with a synthetic label-shift check of the code and a diagnostic oracle), per-class reliability diagrams, and the CV-to-test drop decomposed by importance-reweighting to the test age/sex/view/follow-up mix. Not done: conformal prediction.
- **Topic 7, chest-drain check:** `CXR_Audit_06_ChestTube.ipynb` using the public NEATX annotations (1,760 of 2,665 test pneumothorax images). All 15 models score drain-positive images higher (AUROC gap +0.10 to +0.14, CIs exclude 0, holds inside each view); without lungs the drain group keeps more of its score, clearest for ConvNeXt-Tiny. Severity is an unresolved confounder, so results are consistent with, not proof of, drain reliance.
- **Topic 7, shortcut analysis:** `CXR_Audit_04_Shortcuts.ipynb`: metadata-only AUROC, AP/PA and sex gaps with bootstrap CIs; image interventions on the 15 seed runs (lung only, background only, periphery masked, bright markers removed, with matched controls) using a pretrained lung segmenter (torchxrayvision PSPNet, installed by the notebook); per-model shortcut-reliance scores saved to `cache/shortcuts/reliance.csv`. Not done: Group-DRO.
- **Topic 8, CAM generation:** Grad-CAM, Grad-CAM++, HiResCAM, LayerCAM (plus all four at an earlier 14x14 layer) for all five models
  and seeds 0-2, on the 983 test-set boxes. Logits not sigmoid, eval mode, per-architecture target layer. Maps cached at native
  resolution in `cache/cams/`. All code and results are in `CXR_Audit_02_CAM.ipynb`.
- **Topic 9, evaluation:** plausibility (pointing, energy, enrichment, IoU, pixel AUC), faithfulness (deletion/insertion AUC, average
  drop/increase; seed 0), Adebayo cascading randomization (seed 0), cross-seed stability, center-Gaussian and random baselines,
  with/without Cardiomegaly, per finding, by box size, true-positive subset, image-level bootstrap CIs, paired Wilcoxon + Holm.
- **Topic 10 (partial), RQ4:** `CXR_Audit_05_RQ4.ipynb`: shortcut-reliance vs localization correlations across models (15 runs), across findings (centered, with/without Cardiomegaly) and across CAM methods, Hybrid A vs ConvNeXt-Tiny (seed-matched), and plausible vs faithful (RQ3 figure). Finding so far: weak, inconsistent link (only pointing accuracy), not enough to claim RQ4. Hybrid D comparison is in notebook 07. Not done: fold-level analysis.
- **Topic 13, write-up plan:** `writing/Paper_Outline_and_Evidence_Map.pdf` (6 pages): paper structure, methods settings, per-RQ safe claims with numbers and source notebook, claims to avoid, figure/table inventory, limitations draft, release checklist, pre-writing to-do list, draft abstract.
- **Topic 13, figures:** every figure cell in notebooks 02 to 07 saves a 300 dpi PNG to `figures/`; `CXR_Audit_08_Figures.ipynb` makes the protocol diagram (`figures/protocol_diagram.png/.pdf`) and lists which figures exist.
- **Topic 9, fill-strategy check:** `CXR_Audit_02_CAM.ipynb` section 12 (blurred vs mean-grey vs black fill, 300 pairs, seed 0): every method beats the random map under all fills; method order is stable except for EfficientNet-B0.
- **Topic 9, confidence vs localization:** `CXR_Audit_05_RQ4.ipynb` section 6: higher score for the annotated finding goes with better localization in all 15 runs (within-finding Spearman 0.22 to 0.35), also among true positives and after adjusting for box size.
- **Topic 13 (partial):** CV-vs-test figure; demo UI in `app/` (spec below).

### Left to do

- **Topic 2:** Hugging Face dataset vs official lists check; supervisor sign-off on the 14-class scope; CAM storage layout.
- **Topic 3:** confirm the hyperparameters were tuned once and frozen; confirm aggregation tables (fold-wise and pooled OOF AUROC, bootstrap CIs, drop with CI, paired tests with Holm).
- **Topic 5:** nothing required; optional: tune the added branches, faithfulness (deletion/insertion) for C and D.
- **Topic 6:** optional conformal prediction coverage / risk-coverage curves.
- **Topic 7:** optional Group-DRO / reweighting; a stronger drain test would need drain boxes or segmentations (NEATX gives only the side).
- **Topic 8:** CAMs from the 5-fold CV checkpoints (only seed runs done); optional XGradCAM / ScoreCAM; 512-px input for Nodule and Pneumothorax.
- **Topic 9:** ROAD; lung-mask prior baseline (needs lung masks); cross-fold map stability; faithfulness for seeds 1 and 2.
- **Topic 10:** faithfulness for seeds 1-2 and CAM/shortcut runs on the 5-fold CV models to widen n.
- **Topic 11:** external validation (apply for CheXpert, VinDr-CXR, PadChest, MIMIC-CXR access early).
- **Topic 12:** optional extensions (foundation-model probes, clean labels, more seeds, high-res maps).
- **Topic 13:** remaining figures (reliability diagrams, CAM examples, plausible-vs-faithful and shortcut-vs-localization scatters), write-up, open benchmark release.

### Must-have items still open
None of the original must-haves are missing now: literature search, 5-fold CV, hybrid A, four CAM methods, deletion/insertion, with/without Cardiomegaly and bootstrap statistics are done. The remaining work is the write-up, Hybrid C/D, and external validation.

### Next phase candidates
external validation access (Topic 11), then the write-up and figures (Topic 13).

---

# CXR Reliability Demo: build spec for Claude Code

You are building a small local web app (the "UI") for my final-year design project:
**Reliability Audit of ML and DL Models for Chest X-ray Classification on NIH ChestX-ray14**.
Read this whole file first. Do the work inside the existing project folder and do not retrain anything.

## 1. Goal

A user uploads a chest X-ray (PNG/JPG). The app shows, for the 14 NIH findings:

1. Calibrated probabilities from a chosen model.
2. A Grad-CAM heatmap overlay for any finding the user selects.
3. Honest reliability information (warnings, model agreement, known weak findings).

It is a **research prototype, not a diagnostic tool**. This must be visible on every screen.

## 2. Project layout (already exists, read-only unless stated)

Project root: `~/project/sadik_work_motherbord/` (call it `ROOT`). Python 3.14, torch 2.14 (CUDA), torchvision 0.29, `.venv` in ROOT.

```
ROOT/Sadik.ipynb                      # source of truth for preprocessing, model building, Grad-CAM code
ROOT/cache/splits.npz                 # Y, train, val, test, patient, ...
ROOT/runs/<arch>_raw_s<seed>/         # best.pt, val_logits.npy, test_logits.npy, val_rows.npy, test_rows.npy, metrics.json
ROOT/nih/data/                        # dataset + BBox_List_2017.csv
```

Architectures available (seeds 0, 1, 2 each): `convnext_tiny`, `densenet121`, `resnet50`, `efficientnet_b0`.
Put all new code in `ROOT/app/` and do not modify anything else.

## 3. Things you MUST read from the notebook, not guess

Open `Sadik.ipynb` and copy the logic exactly from:

- The **core training cell** (defines `build_model`, `prep`, `MEAN`/`STD`, `macro_auc`): model construction (new 14-output head), grayscale to 3-channel handling, normalization, input size 224.
- The **cache-building cell** (creates `cache/nb/raw224.npy`): how a 1024px PNG becomes a 224px uint8 array (resize method, any cropping). The app must preprocess uploads identically, otherwise predictions are wrong.
- The **Grad-CAM cell**: `forward_maps(model, arch, x)` and `gradcam_batch(model, arch, x, cls)`. Reuse that logic (relu of gradient-weighted last feature map, bilinear upsample 7x7 to 224, per-map max normalization).
- Inspect what `best.pt` contains (state dict or wrapped dict) before loading.

Class order (14 outputs, multi-label, sigmoid): take it from the notebook's `CLASSES` variable. Do not retype it from memory.

Write a short `app/PREPROCESSING_CHECK.md` stating what you found, then verify: take 5 test images from `ROOT/nih/data`, run them through the app pipeline and confirm the logits match `runs/<arch>_raw_s0/test_logits.npy` for those rows (use `test_rows.npy` to find the row; row order is sorted filename) within 1e-2. If they do not match, fix preprocessing before building any UI.

## 4. Calibration

- For each model, fit **one temperature T on the validation logits** (`val_logits.npy`, labels from `cache/splits.npz` at `val_rows.npy`) by minimizing BCE. Save to `app/calibration.json`. (Measured temperatures are about 1.0, so this is a small correction; still do it.)
- Show calibrated probabilities as percentages with a bar per finding, sorted descending.
- Known behaviour to surface in the UI as a note: the models **under-predict Pneumothorax and Hernia** (predicted/actual prevalence about 0.6 on the shifted test set), and Infiltration has the weakest AUROC (about 0.66 to 0.70). Mark these three findings with a "low reliability" badge and a tooltip.

## 5. Features

1. **Upload** a PNG/JPG, plus a "Use sample image" dropdown (6 to 8 test-set images with bounding boxes, saved to `app/samples/`; include the ground-truth label and, if one exists, the expert box).
2. **Model selector**: ConvNeXt-Tiny (default), DenseNet121, ResNet50, EfficientNet-B0, and "Ensemble (mean of the 4 models, seed 0)".
3. **Probabilities panel** (calibrated), with the low-reliability badges.
4. **Grad-CAM panel**: dropdown of findings (default = top predicted); overlay on the image with an opacity slider. When a sample has an expert box, draw it as a dashed rectangle. For models other than the selected one this is not needed.
5. **Model agreement strip**: for the top 3 findings, show each of the 4 models' calibrated probability so the user can see disagreement (a simple small table).
6. **Input sanity check**: warn (do not block) if the image is not roughly grayscale, is tiny (<200 px side), or looks lateral. A simple heuristic is fine and must be described as such in the UI.
7. **About tab**: one paragraph on the project, the AUROC table (read from the `metrics.json` files: 3-seed mean per model), the statement "NIH labels are NLP-mined (about 90% accurate)", and the limitations in section 8.

## 6. Tech and constraints

- **Gradio** (preferred) or Streamlit. Single command to run: `python app/app.py`, serving on `127.0.0.1`.
- Runs on the local GPU (RTX 4060 8 GB) with CPU fallback. Load models lazily and cache them; keep at most the selected model plus ensemble members in memory (use `torch.no_grad()` for inference, bf16 autocast on CUDA is fine).
- Everything offline. No uploads leave the machine. Do not log or store uploaded images; keep them in memory only.
- Keep the code in a few small files: `app/app.py` (UI), `app/inference.py` (preprocess, model loading, calibration, ensemble), `app/gradcam.py`, `app/calibration.py` (fits and saves T), `app/requirements.txt`.
- Do not add dependencies that are not needed. `gradio` and `opencv-python`/`Pillow` are acceptable.

## 7. UI and wording rules

- A permanent banner: **"Research prototype. Not a medical device. Not for diagnosis or clinical decisions."**
- Plain, short English. No claims like "detects disease"; say "model estimates".
- Probabilities are labelled "calibrated model estimate (NIH ChestX-ray14)".
- The Grad-CAM panel carries a note: "Heatmaps show where the model's last conv layer responds. In our audit the peak lands inside the expert box only 36 to 46% of the time overall (Cardiomegaly about 98%, Nodule about 6%). Do not read it as an explanation of the diagnosis."
- Clean, minimal layout; works at 1280 px width. Light and dark friendly.

## 8. Limitations text for the About tab (use as written)

- Trained and tested on NIH ChestX-ray14 only; labels are NLP-mined, not radiologist-confirmed.
- The official test set is a different population from training (more follow-up scans, more Pneumothorax), so reported AUROC dropped about 0.03 from validation to test.
- Calibration was fitted on validation data and is imperfect on shifted data.
- Heatmaps are coarse (7x7 feature map upsampled).
- No external hospital validation.

## 9. Definition of done

1. `python app/app.py` starts the app with no errors.
2. The logit-match check in section 3 passes for all four architectures (seed 0).
3. A sample image with an expert box shows probabilities, a Grad-CAM overlay and the dashed box.
4. The banner, low-reliability badges and the About tab are present.
5. `app/README_APP.md` explains how to run it, in under 20 lines.
6. Final message lists what you built, what you verified (with numbers from the match check) and anything you could not verify.

Do not retrain models, do not change `Sadik.ipynb`, and do not delete anything. Ask me only if a file named above is missing.
