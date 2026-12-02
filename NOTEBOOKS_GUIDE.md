# Notebook guide: what each notebook does, cell by cell

Auto-summarised from the notebooks themselves (markdown headings, leading comments, function names, files written). Cell numbers are the **1-based position** in the notebook, counting text and code cells, so they match what you see scrolling down. "text" = markdown cell, "code" = code cell. Check [README.md](README.md) for the live project status.

## Order of the chain

| # | Notebook | Job |
|---|---|---|
| – | [Sadik.ipynb](Sadik.ipynb) | Original single split: baselines, 4 CNNs x 3 seeds, Hybrid A, Grad-CAM |
| 01 | [CXR_Audit_01_CV.ipynb](CXR_Audit_01_CV.ipynb) | Frozen protocol, patient-level 5-fold CV, CV vs official test |
| 02 | [CXR_Audit_02_CAM.ipynb](CXR_Audit_02_CAM.ipynb) | Four CAM methods, plausibility (box) and faithfulness, sanity checks |
| 03 | [CXR_Audit_03_Calibration.ipynb](CXR_Audit_03_Calibration.ipynb) | Calibration, prior shift, drop decomposition |
| 04 | [CXR_Audit_04_Shortcuts.ipynb](CXR_Audit_04_Shortcuts.ipynb) | Shortcut tests: lung masking, markers, view, metadata |
| 05 | [CXR_Audit_05_RQ4.ipynb](CXR_Audit_05_RQ4.ipynb) | Shortcut reliance vs localization (joins 02 and 04) |
| 06 | [CXR_Audit_06_ChestTube.ipynb](CXR_Audit_06_ChestTube.ipynb) | Chest-drain check for Pneumothorax (NEATX) |
| 07 | [CXR_Audit_07_HybridCD.ipynb](CXR_Audit_07_HybridCD.ipynb) | Hybrid C / D and the ablation chain |
| 08 | [CXR_Audit_08_Figures.ipynb](CXR_Audit_08_Figures.ipynb) | Protocol diagram and figure index |
| 09 | [CXR_Audit_09_ReportPDF.ipynb](CXR_Audit_09_ReportPDF.ipynb) | Report PDF assembly |
| 10 | [CXR_Audit_10_Roadmap.ipynb](CXR_Audit_10_Roadmap.ipynb) | External validation only: NIH-trained models from runs/ on VinDr-CXR, CheXpert, MIMIC-CXR, MS-CXR, PadChest (AUROC, calibration, CAM localization); no training |

## CXR_Audit_01_CV.ipynb  (15 cells)

_Covers: frozen protocol, patient-level multilabel-stratified 5-fold CV on the train/val portion, five models (EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny, Hybrid A), OOF/test logits, pooled OOF AUROC with_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability Audit of CXR Models — Notebook 01: Protocol + 5-fold CV (Topics 2 and 3)** — Covers: frozen protocol, patient-level multilabel-stratified 5-fold CV on the train/val portion, five models (EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny, Hybrid A), OOF/test logits, pooled OOF AUROC with |
| 2 | code | 1. Environment, paths, switches |
| 3 | code | 2. Frozen protocol (Topic 2). Written once; later runs are checked against it |
| 4 | code | 3. Data audit (Topic 2) |
| 5 | code | 4. Patient-level multilabel-stratified 5-fold CV + early-stopping holdout inside each training fold — writes `PKG / "folds.npz"` |
| 6 | code | 5. Models, training loop (same recipe as the earlier single-split notebook) — defines BatchLoader, prep, augment, macro_auc, build_cnn; **trains models**; writes `out / "oof_logits.npy"`, `out / "oof_rows.npy"`, `out / "test_logits.npy"` |
| 7 | text | **Smoke test (run once with SMOKE = True)** — One epoch on 3,000 images per model, fold 0 only. It should finish in roughly 10 minutes on a T4. AUROC will be low; it only proves the pipeline works. Then set SMOKE = False in cell 1, Restart runtime and run all cells up to here… |
| 8 | code | 6. Run: smoke test or full CV (resumable: finished folds are skipped, interrupted ones resume) |
| 9 | text | **Aggregation: AUROC with patient-level bootstrap CIs, CV-to-test drop, paired tests** — Works on whatever folds exist (full results need all 5 folds for all 5 models; partial results are labelled). |
| 10 | code | 7. Statistics helpers — defines boot_auc_matrix, point_auc, ci, ece_adaptive, holm |
| 11 | code | 8. Collect results |
| 12 | code | 9. Table 1: pooled OOF AUROC vs official-test AUROC, with the drop (RQ1) |
| 13 | code | 10. Paired model comparison on pooled OOF macro-AUROC (paired patient bootstrap + Nadeau-Bengio), Holm |
| 14 | code | 11. Figure: CV vs test AUROC (protocol figure #2) — writes `OUT / "fig_cv_vs_test.png"`, `OUT / "table1_cv_vs_test.csv"`, `OUT / "table2_pairwise.csv"` |
| 15 | code | 12. COPY EVERYTHING BELOW THIS LINE AND SEND IT TO ME |

## CXR_Audit_02_CAM.ipynb  (51 cells)

_Four CAM methods (Grad-CAM, Grad-CAM++, HiResCAM, LayerCAM) on the five models (EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny, Hybrid A), evaluated on the 983 expert boxes of the official test set. - Plausibility (does the…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 02, CAM generation, plausibility and faithfulness (Topics 8 and 9)** — Four CAM methods (Grad-CAM, Grad-CAM++, HiResCAM, LayerCAM) on the five models (EfficientNet-B0, ResNet50, DenseNet121, ConvNeXt-Tiny, Hybrid A), evaluated on the 983 expert boxes of the official test set. - Plausibility (does the… |
| 2 | text | **0. Code** — Imports and the functions used below. Run these cells first; sections 1 to 12 only call them. |
| 3 | text | **0a. Imports, paths and constants** |
| 4 | code | Code for: 0a. Imports, paths and constants — defines label |
| 5 | text | **0b. Models and checkpoints** |
| 6 | code | x: (B,1,H,W) float in [0,1] -> ImageNet-normalised 3 channels (same as training). — defines prep, build_cnn, _sincos_2d, HybridA, run_name |
| 7 | text | **0c. Boxes and images** |
| 8 | code | One entry per (image, finding) with a box, all from the official test set. Boxes of a finding on an image are united into one mask drawn at 224x224 (originals are 1024 px, so the scale is 224/1024). S — defines get_raw, load_pairs, stack_images, stack_masks |
| 9 | text | **0d. CAM methods** |
| 10 | code | A: activations, G: d(class logit)/dA, both (B,C,h,w). Returns (B,h,w), ReLU applied. — defines cam_from_AG, compute_cams, run_cams, upsample, baseline_maps; writes `d / f"{k}.npy"`, `d / "logit.npy"` |
| 11 | text | **0e. Plausibility metrics (does the map land in the box)** |
| 12 | code | maps (N,224,224) >= 0, masks (N,224,224) bool. Pointing hit, energy in box, enrichment, IoU, pixel AUC. — defines plausibility |
| 13 | text | **0f. Faithfulness metrics (does the map reflect what the model used)** |
| 14 | code | x (n,1,224,224) in [0,1]; cls (n,). Sigmoid probability of the target class. — defines _probs, faithfulness |
| 15 | text | **0g. Per-run pipeline (cached)** |
| 16 | code | Per-class probability threshold maximising Youden's J on the validation set of this run (for the TP subset). — defines youden_thresholds, evaluate_run |
| 17 | text | **0h. Statistics** |
| 18 | code | 95% CI of the mean of col, bootstrapping over images (an image can carry several findings). — defines boot_ci, holm, paired_wilcoxon |
| 19 | text | **0i. Sanity checks** |
| 20 | code | Parameterised leaf modules in forward order, plus the model's own direct parameters (class head of Hybrid A). — defines randomizable_units, randomize_last, sanity_cascade, stability |
| 21 | code | Code for: 0i. Sanity checks (continued) |
| 22 | text | **1. Generate maps and scores** — Per model and seed: the four methods at the last feature map (7x7) and one stage earlier (14x14, for small findings), plus the two baselines. Maps are cached at native resolution (cache/cams/) and the per-pair scores in results/ca… |
| 23 | code | Code for: 1. Generate maps and scores |
| 24 | text | **2. Load results** |
| 25 | code | Code for: 2. Load results — defines summ, table |
| 26 | text | **3. Main table (seed 0)** — Plausibility and faithfulness for every model and method, next to the two no-model baselines. Read the baselines first: a method is only informative where it beats them. Deletion AUC: lower is more faithful. Insertion AUC: higher … |
| 27 | code | Code for: 3. Main table (seed 0) |
| 28 | text | **Plausibility over three seeds** — Mean pointing accuracy and energy in box over seeds 0 to 2, with the seed-to-seed standard deviation. |
| 29 | code | Code for: Plausibility over three seeds |
| 30 | text | **4. With and without Cardiomegaly** — Cardiomegaly boxes are large and central, so they raise every plausibility score. Reported with it, without it, and Cardiomegaly alone (seed 0, the four main methods and the center-Gaussian baseline). |
| 31 | code | Code for: 4. With and without Cardiomegaly |
| 32 | text | **5. Per finding** — Pointing accuracy per finding for each model, Grad-CAM, with the center-Gaussian baseline for comparison. |
| 33 | code | Code for: 5. Per finding |
| 34 | text | **6. By box size** — Boxes are split into tertiles by area (small, medium, large). Small findings (Nodule, Mass) are the hardest to localize with a 7x7 map; the earlier-layer LayerCAM (14x14) is the one meant to help there. |
| 35 | code | Code for: 6. By box size |
| 36 | text | **7. True-positive subset versus all** — True positive = the model's score for the annotated finding is above that class's Youden threshold on the validation set. A map for a finding the model did not detect says little about what it used. |
| 37 | code | Code for: 7. True-positive subset versus all |
| 38 | text | **8. Paired tests between methods** — Paired Wilcoxon signed-rank test on the per-pair score, each method against Grad-CAM, Holm-corrected within each model and metric. Grad-CAM and HiResCAM are mathematically identical whenever the head is global-average-pool then li… |
| 39 | code | Code for: 8. Paired tests between methods |
| 40 | text | **9. Sanity check: cascading weight randomization (Adebayo et al.)** — The last k layers (counted from the output) are re-initialised, k growing from 0 to all. Spearman rank correlation with the original map, averaged over 150 pairs. A method that reflects the trained model should lose the correlatio… |
| 41 | code | Code for: 9. Sanity check: cascading weight randomization (Adebayo et al.) — writes `"figures/nb02_9_sanity_check_cascading_weight_random.png"` |
| 42 | text | **10. Stability across seeds** — Pearson correlation between the maps of the same model trained with different seeds, for the same image and finding. High values mean the model attends to the same regions regardless of the seed. |
| 43 | code | Code for: 10. Stability across seeds |
| 44 | text | **11. Examples: successes and failures** — For one model, the true-positive pairs where Grad-CAM puts the most (top row) and the least (bottom row) energy inside the box. White contour = expert box. |
| 45 | code | Code for: 11. Examples: successes and failures — writes `"figures/nb02_11_examples_successes_and_failures.png"` |
| 46 | text | **11b. Export Grad-CAM and Grad-CAM++ overlays as separate images** — One PNG per (image, finding) box of the test set for the model chosen below, written to figures/gradcam/ and figures/gradcampp/ (one folder per method). Each image is the chest X-ray with the map (jet, alpha 0.4, per-map max norma… |
| 47 | code | img (224,224) uint8, heat (224,224) in 0..1, mask (224,224) bool -> RGB uint8 at SCALE x. — defines overlay_png |
| 48 | text | **12. Does the faithfulness result depend on the fill strategy?** — The deletion/insertion numbers above replace removed pixels with a blurred copy of the image. Published work shows that faithfulness rankings can change with the replacement (Poolpol et al. 2026; Hsieh et al. 2026, see literature/… |
| 49 | code | Code for: 12. Does the faithfulness result depend on the fill strategy? |
| 50 | code | faithfulness gain over the random-map baseline of the SAME fill: gain = (deletion AUC of random - deletion AUC of the method) + (insertion AUC of the method - insertion AUC of random) |
| 51 | text | **13. Reading the results** — - Baselines first. The boxes are mostly central, so a centered Gaussian already scores well on pixel AUC and energy. Report the gap to it, not the raw number. - Plausible is not faithful. Compare a method's plausibility ranking wi… |

## CXR_Audit_03_Calibration.ipynb  (27 cells)

_Uses the 5-fold CV results from CXR_Audit_01_CV.ipynb (cxr_audit/cv_runs/): out-of-fold (OOF) logits for the 86,497 train/val images and test logits for the 25,593 official-test images, for all five models. 1. Raw calibration: ECE…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 03, calibration and distribution shift (Topic 6)** — Uses the 5-fold CV results from CXR_Audit_01_CV.ipynb (cxr_audit/cv_runs/): out-of-fold (OOF) logits for the 86,497 train/val images and test logits for the 25,593 official-test images, for all five models. 1. Raw calibration: ECE… |
| 2 | text | **0. Setup and functions** |
| 3 | code | Code for: 0. Setup and functions |
| 4 | code | metrics — defines ece_adaptive, macro_ece, brier, macro_auc, prev_abs_err |
| 5 | code | drop decomposition: importance weights for the metadata shift — defines meta_features, importance_weights, ess, boot_auc_matrix |
| 6 | text | **1. Load the CV results** — OOF logits are pooled over the 5 folds (each image scored by the model that did not train on its patient). Test logits are kept per fold model, so calibration fitted on single-model OOF logits is applied to single-model test logit… |
| 7 | code | Code for: 1. Load the CV results |
| 8 | text | **2. Raw calibration: in-distribution vs shifted** — ECE (adaptive bins) and Brier score, macro over the 14 classes. prev_err is the mean absolute gap between mean predicted probability and actual prevalence. For the test set the values are the mean over the 5 fold models, with the … |
| 9 | code | Code for: 2. Raw calibration: in-distribution vs shifted |
| 10 | text | **3. Recalibration fitted on pooled OOF logits** — - Temperature: one T for all classes, minimising the log loss on the OOF logits. - Per-class scaling: sigmoid(a_k z + b_k) with its own slope and bias per class (Platt scaling on the logit). Both are monotone per class, so per-cla… |
| 11 | code | Code for: 3. Recalibration fitted on pooled OOF logits — defines probs |
| 12 | text | **4. Prior-shift correction** — The official test set has more follow-up scans and a different disease mix, so the base rates differ from the training data (table in section 1). Two label-free estimators of the test prevalence per class, both starting from the p… |
| 13 | code | Probabilities for one test logit matrix z under every prior-shift variant, plus the prevalence estimates. — defines shift_variants |
| 14 | text | **Check: do the estimators work under a pure label shift?** — Before reading the numbers above, a test of the code itself. Take the OOF data, resample it so that one class has a different prevalence while everything else about that class is unchanged (a pure label shift by construction), and… |
| 15 | code | Code for: Check: do the estimators work under a pure label shift? |
| 16 | text | **Prevalence per class: source, estimated, true** — For the chosen model (ARCH_FIG): the source (OOF) prevalence, the EM and BBSE estimates of the test prevalence, the true test prevalence, and the mean predicted probability before and after the shift. |
| 17 | code | Code for: Prevalence per class: source, estimated, true |
| 18 | text | **5. Reliability diagrams** — Per class, on the official test set, for ARCH_FIG: raw, per-class scaling (fitted on OOF), and per-class scaling plus EM prior-shift correction. Equal-count bins (10); the five fold models' test predictions are stacked. A curve on… |
| 19 | code | Code for: 5. Reliability diagrams — defines reliability; writes `f"figures/nb03_reliability_{arch}.png"` |
| 20 | text | **6. Drop decomposition (RQ1): how much of the CV-to-test drop is metadata shift?** — Importance weights make the OOF data look like the test set in age, sex, view and follow-up number (a logistic domain classifier on spline features, weights normalised and clipped at the 99.5th percentile). The reweighted OOF AURO… |
| 21 | code | Code for: 6. Drop decomposition (RQ1): how much of the CV-to-test drop is metadata shift? |
| 22 | code | Code for: 6. Drop decomposition (RQ1): how much of the CV-to-test drop is metadata shift? (continued) |
| 23 | text | **One variable at a time** — Reweighting to the test distribution of only one variable (or all four), for each model: the reweighted OOF AUROC and the share of the drop it explains (point estimates). Effects are not additive, since the variables are correlate… |
| 24 | code | Code for: One variable at a time |
| 25 | text | **Calibration under the same reweighting** — ECE and Brier of the raw predictions on the reweighted OOF data, next to the real test values. If the reweighted OOF numbers move toward the test numbers, metadata shift explains part of the calibration change too. |
| 26 | code | Code for: Calibration under the same reweighting |
| 27 | text | **7. Reading the results** — - Raw calibration is good in-distribution (macro ECE about 0.007 to 0.010) and about twice as bad on the shifted test set (about 0.014 to 0.023). Hybrid A has the lowest raw test ECE; compare the gap with the fold SD in section 2 … |

## CXR_Audit_04_Shortcuts.ipynb  (30 cells)

_Does a model reach its AUROC by looking at the lungs, or at something else (view, text markers, devices, the background)? Indirect evidence (section 1): metadata-only AUROC, and the AP vs PA and sex subgroup gaps of each model._

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 04, shortcut analysis (Topic 7)** — Does a model reach its AUROC by looking at the lungs, or at something else (view, text markers, devices, the background)? Indirect evidence (section 1): metadata-only AUROC, and the AP vs PA and sex subgroup gaps of each model. |
| 2 | text | **0. Setup and functions** |
| 3 | code | Code for: 0. Setup and functions |
| 4 | code | models (identical to the training notebooks) — defines prep, build_cnn, _sincos_2d, HybridA, run_name |
| 5 | code | lung segmentation and image interventions — defines lung_masks, bright_markers, make_variant |
| 6 | code | metrics and patient-level bootstrap — defines macro_auc, boot_auc_matrix |
| 7 | text | **1. Data, models and the evaluated test subset** — Labels, patients and metadata come from cache/index.csv; the official test set is the set of rows saved with each run (test_rows.npy). The image interventions use a fixed random subset of test patients (TEST_FRAC), so that 15 mode… |
| 8 | code | Code for: 1. Data, models and the evaluated test subset |
| 9 | text | **2. Indirect evidence** — Metadata-only AUROC: gradient boosting on age, sex, view and follow-up number only (trained on the train split, scored on the test set). Anything the image models score above this is not explained by these four variables, and anyt… |
| 10 | code | Code for: 2. Indirect evidence |
| 11 | code | Code for: 2. Indirect evidence (continued) — defines subgroup_gap |
| 12 | text | **3. Lung segmentation** — Lungs are segmented once for the evaluated subset and cached. The mask is dilated by 3 pixels before use, so the lung boundary is not cut. Look at the overlay and the area statistics before trusting anything that follows. |
| 13 | code | Code for: 3. Lung segmentation — writes `SC / "lung_rows.npy"`, `"figures/nb04_3_lung_segmentation.png"` |
| 14 | text | **4. Interventions: what each one changes** — Share of pixels modified and share of images affected, per variant. markers_removed is deliberately small: it only touches bright objects, so check that the control (the same pixels moved to a random place) is the same size. |
| 15 | code | Code for: 4. Interventions: what each one changes — writes `"figures/nb04_4_interventions_what_each_one_changes.png"` |
| 16 | text | **5. Score every model on every variant** — Cached per run and variant in cache/shortcuts/. The orig variant is scored again with the same code, and checked against the logits saved at training time. |
| 17 | code | Code for: 5. Score every model on every variant |
| 18 | code | Code for: 5. Score every model on every variant (continued) |
| 19 | text | **Drop under masking, against its control** — Drop = AUROC(original) minus AUROC(masked), with a patient-level bootstrap CI (the original and the masked scores are paired on the same resamples). net = drop under the real mask minus drop under its control: how much of the loss… |
| 20 | code | Code for: Drop under masking, against its control — defines boot_macro |
| 21 | text | **Without lungs, and with only the lungs** — kept = (AUROC under the variant - 0.5) / (AUROC original - 0.5): the share of above-chance performance that remains. background only keeps everything except the lungs: a high value means the model scores well from non-lung content… |
| 22 | code | Code for: Without lungs, and with only the lungs |
| 23 | text | **Per class** — Original, background-only and periphery-masked AUROC for each finding (mean over models and seeds). Pneumothorax is included because it is the class where treatment devices are the classic shortcut; the chest-tube check itself nee… |
| 24 | code | Code for: Per class |
| 25 | text | **Is the background signal just the view?** — Background-only AUROC is close to what metadata alone reaches, and AP and PA films differ in disease mix and in how the body is framed. If the non-lung signal were only a view cue, it would vanish inside each view. Same scores, co… |
| 26 | code | Code for: Is the background signal just the view? |
| 27 | text | **6. Shortcut-reliance score per model** — For each run: the net drop under periphery masking and under marker removal (beyond the control), the share of above-chance AUROC kept without lungs, the PA-AP gap, the sex gap, and the metadata-only AUROC as a reference. Saved to… |
| 28 | code | Code for: 6. Shortcut-reliance score per model — writes `CACHE / "shortcuts" / "reliance.csv"`, `CACHE / "shortcuts" / "per_class_auc.csv"` |
| 29 | text | **7. Pneumothorax chest-tube check: not done** — The standard check is to compare Pneumothorax performance on images with and without a chest drain: a model that scores well mostly on drain-positive images is reading the treatment. NIH ChestX-ray14 has no chest-tube labels, and … |
| 30 | text | **8. Reading the results** — Numbers are from the run with 40% of the test patients (10,030 images); the macro-AUROC of the original images is 0.80 to 0.82 for every model. - Without the lungs the models keep a third to a half of their above-chance performanc… |

## CXR_Audit_05_RQ4.ipynb  (21 cells)

_RQ4: do models that rely more on shortcuts localize worse? This notebook only combines results already computed elsewhere, so nothing here is retrained:_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 05, shortcut reliance vs localization (Topic 10, RQ4) and plausible vs faithful (RQ3)** — RQ4: do models that rely more on shortcuts localize worse? This notebook only combines results already computed elsewhere, so nothing here is retrained: |
| 2 | text | **0. Setup and load** |
| 3 | code | Code for: 0. Setup and load |
| 4 | code | correlation helpers — defines corr, corr_table |
| 5 | text | **1. Across models** — One row per run. Shortcut scores: bg_kept (share of the above-chance AUROC kept with the lungs removed) and PA_minus_AP (the view gap), from notebook 04. Localization scores for the primary method (Grad-CAM): pointing accuracy, en… |
| 6 | code | Code for: 1. Across models — defines run_scores |
| 7 | code | Code for: 1. Across models (continued) |
| 8 | code | Code for: 1. Across models (continued) — writes `"figures/nb05_1_across_models.png"` |
| 9 | text | **2. Across findings** — For each (model, finding with boxes): the shortcut score is how much of that finding's above-chance AUROC the model keeps with the lungs removed (bg_kept_cls, from the per-class table of notebook 04); the localization score is the… |
| 10 | code | Code for: 2. Across findings |
| 11 | code | Code for: 2. Across findings (continued) — defines finding_corr |
| 12 | code | the same, one architecture at a time (its 3 seeds x 8 findings pooled, finding-centered) — writes `"figures/nb05_2_across_findings.png"` |
| 13 | text | **3. Hybrid A against its own backbone** — The closest available version of "does a different model design raise AUROC while localization falls?". Hybrid A is ConvNeXt-Tiny plus a class-query transformer head, so the two share the backbone and training recipe. Seed-matched… |
| 14 | code | Code for: 3. Hybrid A against its own backbone |
| 15 | text | **4. Plausible vs faithful (RQ3)** — For seed 0 (where faithfulness was computed): per (model, method), the plausibility (energy in box, pointing) against the faithfulness gain over the random-map baseline. A positive correlation would mean plausible maps tend to be … |
| 16 | code | Code for: 4. Plausible vs faithful (RQ3) — writes `"figures/nb05_4_plausible_vs_faithful_rq3.png"` |
| 17 | text | **5. Is the result specific to Grad-CAM?** — The across-models correlation of bg_kept with pointing accuracy and energy for each CAM method (all seeds). |
| 18 | code | Code for: 5. Is the result specific to Grad-CAM? |
| 19 | text | **6. Does confidence go with localization?** — Saporta et al. (Nature Machine Intelligence 2022, see literature/) found that a model's confidence correlated positively with how well Grad-CAM localized a finding. The probability of the annotated class is already stored for ever… |
| 20 | code | within-finding ranks of score and localization, both adjusted for the within-finding rank of the box area |
| 21 | text | **7. Reading the results** — Spearman correlations with bootstrap CIs over runs; the p-values are not corrected for the roughly 50 correlations shown, so treat them as descriptive. RQ4 (do models that rely more on non-lung content localize worse?): weak and i… |

## CXR_Audit_06_ChestTube.ipynb  (20 cells)

_A chest drain (tube) is placed to treat a pneumothorax, so images with a drain are mostly pneumothorax images. A model can therefore score pneumothorax by detecting the drain instead of the air in the pleural space. This is the be…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 06, the Pneumothorax chest-drain check (Topic 7)** — A chest drain (tube) is placed to treat a pneumothorax, so images with a drain are mostly pneumothorax images. A model can therefore score pneumothorax by detecting the drain instead of the air in the pleural space. This is the be… |
| 2 | text | **0. Setup and functions** |
| 3 | code | Code for: 0. Setup and functions |
| 4 | code | models (identical to the training notebooks) and prediction — defines prep, build_cnn, _sincos_2d, HybridA, run_name |
| 5 | code | lung segmentation and the two lung interventions (as in notebook 04) — defines lung_masks, make_variant, boot_auc |
| 6 | text | **1. Data: the NEATX annotations and how much of the test set they cover** — Downloaded once into cache/neatx/. Drain is the aggregated label (annotators agree 96.5%, see below); Drain_Location_a1/a2 give the side only, there are no boxes. |
| 7 | code | Code for: 1. Data: the NEATX annotations and how much of the test set they cover |
| 8 | text | **2. Evidence A: Pneumothorax AUROC with and without a drain** — For each model: AUROC of (a) all pneumothorax positives, (b) drain-positive images only, (c) no-drain positives only, each against all pneumothorax-negative test images (about 23,000 images). gap = (b) minus (c), with a patient-le… |
| 9 | code | Code for: 2. Evidence A: Pneumothorax AUROC with and without a drain — defines grp_auc |
| 10 | text | **Is it the view?** — AP films are more often drain images and are sicker. The same comparison inside PA-only and AP-only images (the negatives are restricted to the same view). |
| 11 | code | Code for: Is it the view? |
| 12 | text | **Score distributions** — Mean predicted Pneumothorax probability on the three groups, per architecture (mean over seeds): a shortcut model gives drain images much higher scores, but so would a model that sees bigger pneumothoraces. |
| 13 | code | Code for: Score distributions |
| 14 | text | **3. Lung segmentation for the intervention images** — For Evidence B: every annotated test image (1,760) plus N_NEG random pneumothorax-negative test images as the shared reference (fixed seed, patient structure kept for the bootstrap). Lungs are segmented once and cached. |
| 15 | code | Code for: 3. Lung segmentation for the intervention images — writes `SC / "rows.npy"`, `"figures/nb06_3_lung_segmentation_for_the_interventi.png"` |
| 16 | text | **4. Evidence B: what survives without the lungs** — The 15 models re-scored on the original, lung-only and background-only versions of these images. The AUROC of each positive group against the shared negatives is computed per model and variant; kept is the share of above-chance AU… |
| 17 | code | Code for: 4. Evidence B: what survives without the lungs |
| 18 | code | Code for: 4. Evidence B: what survives without the lungs (continued) — defines auc_g |
| 19 | code | patient-level CI of the background-only gap (drain group minus no-drain group), per run — writes `"figures/nb06_4_evidence_b_what_survives_without_the.png"` |
| 20 | text | **5. Reading the results** — Numbers from the run on the 15 fine-tuned models, 1,760 annotated test images (1,021 with a drain, 739 without) against all pneumothorax-negative test images. Read together with the limits at the top (severity confounding, negativ… |

## CXR_Audit_07_HybridCD.ipynb  (27 cells)

_Builds on the Hybrid A of Sadik.ipynb (ConvNeXt-Tiny backbone + 14 learnable class queries + a transformer decoder) and adds the two models of the plan, then reports the whole chain. Steps 3 and 4 are trained here with exactly the…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 07, Hybrid C, Hybrid D and the ablation chain (Topic 5, RQ4)** — Builds on the Hybrid A of Sadik.ipynb (ConvNeXt-Tiny backbone + 14 learnable class queries + a transformer decoder) and adds the two models of the plan, then reports the whole chain. Steps 3 and 4 are trained here with exactly the… |
| 2 | text | **0. Setup and functions** |
| 3 | code | Code for: 0. Setup and functions |
| 4 | code | data: images, labels, split, handcrafted features, metadata |
| 5 | code | batches, augmentation, preprocessing (as in Sadik.ipynb) — defines BatchLoader, prep, augment, macro_auc |
| 6 | code | models — defines _sincos_2d, HybridCD, build_cnn, make_model, run_dir |
| 7 | code | training (the run_experiment recipe of Sadik.ipynb; resumable) — defines train_run; **trains models**; writes `out / "val_logits.npy"`, `out / "test_logits.npy"`, `out / "val_rows.npy"` |
| 8 | text | **1. Sanity checks before training** — - Hybrid A with the new class must reproduce the saved Hybrid A exactly (same parameter names, same logits), so steps 2, 3 and 4 differ only by the added inputs. - Hybrid C and D must start equal to Hybrid A in structure (extra to… |
| 9 | code | Code for: 1. Sanity checks before training |
| 10 | text | **2. Train Hybrid C and Hybrid D** — About 45 to 50 minutes per run on an RTX 4060 (like Hybrid A), so about 5 hours for 3 seeds of both. Resumable: if the kernel stops, run the cell again and it continues from the last epoch. With SMOKE = True this is a one-epoch pi… |
| 11 | code | Code for: 2. Train Hybrid C and Hybrid D — **trains models** |
| 12 | text | **2b. Continue runs that early stopping cut off** — With patience = 3, three of the six runs (Hybrid C seed 0, Hybrid D seeds 0 and 1) stopped after epoch 4 with their best epoch at 1. Every other hybrid run shows the same early dip in validation AUROC (epochs 2 to 4, while the lea… |
| 13 | code | Code for: 2b. Continue runs that early stopping cut off — **trains models** |
| 14 | text | **3. The ablation chain** — For every step and seed: parameters, training time, peak VRAM, inference speed, best epoch, validation and test macro-AUROC (from each run's metrics.json). Steps 1 and 2 were trained in Sadik.ipynb. |
| 15 | code | Code for: 3. The ablation chain |
| 16 | text | **Test calibration and subgroup gap** — Macro ECE (adaptive bins) and Brier score on the official test set, and the PA-minus-AP AUROC gap, from each run's saved test logits. The same step-by-step comparison as the AUROC, for RQ2. |
| 17 | code | Code for: Test calibration and subgroup gap — defines ece_adaptive |
| 18 | text | **4. Does the added input matter? Test-time ablations** — Same trained model, same test images, one input removed: - Hybrid D, metadata permuted across test images (breaks the link between a patient's metadata and image) and replaced by the average patient (all zeros after standardisatio… |
| 19 | code | Code for: 4. Does the added input matter? Test-time ablations |
| 20 | text | **5. Localization (Grad-CAM family) for every step** — Same protocol as notebook 02: the raw logit of the annotated class, eval mode, the last backbone feature map (7x7) upsampled to 224x224, the 983 (image, finding) pairs with expert boxes of the official test set. Plausibility only … |
| 21 | code | Code for: 5. Localization (Grad-CAM family) for every step — defines load_pairs, target_layer, cam_from_AG, cams_for, plausibility |
| 22 | code | Code for: 5. Localization (Grad-CAM family) for every step (continued) |
| 23 | text | **6. RQ4: Hybrid D against its baseline, Hybrid C** — Seed-matched differences (D minus C, and D minus A for reference) in test AUROC, calibration and localization. The question from the plan: does AUROC rise while localization falls? A patient-level bootstrap CI is given for the AUR… |
| 24 | code | Code for: 6. RQ4: Hybrid D against its baseline, Hybrid C — defines boot_macro_auc |
| 25 | code | Code for: 6. RQ4: Hybrid D against its baseline, Hybrid C (continued) — defines pair_boot |
| 26 | code | Code for: 6. RQ4: Hybrid D against its baseline, Hybrid C (continued) — writes `"figures/nb07_6_rq4_hybrid_d_against_its_baseline_hy.png"` |
| 27 | text | **7. Reading the results** — Numbers are mean over seeds 0 to 2 (SD in brackets), after the three early-stopped runs were continued to the full 10 epochs (section 2b). Every added input is evaluated with the same recipe, with no tuning. The chain (test macro-… |

## CXR_Audit_08_Figures.ipynb  (7 cells)

_1. Protocol diagram (the one figure of the plan that no analysis notebook produces): the data split, the folds, the early-stopping holdout, the untouched test set and which analysis answers which research question. Saved to figure…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 08, figures for the paper** — 1. Protocol diagram (the one figure of the plan that no analysis notebook produces): the data split, the folds, the early-stopping holdout, the untouched test set and which analysis answers which research question. Saved to figure… |
| 2 | text | **1. Protocol diagram** |
| 3 | code | Code for: 1. Protocol diagram — defines box, arrow; writes `FIG / "protocol_diagram.png"`, `FIG / "protocol_diagram.pdf"` |
| 4 | text | **2. Figure index** — What each analysis notebook saves into figures/ when its cells are run (300 dpi PNG). A row marked "missing" means that notebook's figure cell has not been run since the save line was added. |
| 5 | code | Code for: 2. Figure index |
| 6 | text | **3. Full pipeline** — One picture of all the work: data and literature, protocol and preprocessing, models trained, the audit notebooks, and the results and deliverables per research question. Saved to figures/full_pipeline.png (300 dpi) and figures/fu… |
| 7 | code | Code for: 3. Full pipeline — defines pbox; writes `FIG / "full_pipeline.png"`, `FIG / "full_pipeline.pdf"` |

## CXR_Audit_09_ReportPDF.ipynb  (6 cells)

_Builds writing/CXR_Audit_Final_Report.pdf from files the other notebooks already saved (no training here): 1. Final methodology diagram (full pipeline + protocol diagram) and a methods summary._

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 09, final report PDF** — Builds writing/CXR_Audit_Final_Report.pdf from files the other notebooks already saved (no training here): 1. Final methodology diagram (full pipeline + protocol diagram) and a methods summary. |
| 2 | code | Code for: Reliability audit of CXR models: Notebook 09, final report PDF — defines deep, auc_vec, thresholds |
| 3 | code | page helpers (A4 landscape) — defines text_page, image_page, table_page |
| 4 | code | hybrid architecture diagrams — defines hbox, harrow, hybrid_page |
| 5 | code | ROC and confusion-matrix pages — defines roc_panel, cm_page |
| 6 | code | assemble the PDF |

## CXR_Audit_10_Roadmap.ipynb  (23 cells)

_The task (from the roadmap, Step 2): 1. Apply for access early: CheXpert, VinDr-CXR, PadChest, MIMIC-CXR (some need PhysioNet credentialing)._

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: Notebook 10, external validation** — The task (from the roadmap, Step 2): 1. Apply for access early: CheXpert, VinDr-CXR, PadChest, MIMIC-CXR (some need PhysioNet credentialing). |
| 2 | text | **1. Access checklist (do this first; credentialing takes time)** — Check the current access terms and the data-use agreement yourself; the names and steps below are what the roadmap lists. Put each dataset in its own folder under external/ exactly as above, then run the notebook from the top. |
| 3 | code | Code for: 1. Access checklist (do this first; credentialing takes time) |
| 4 | code | Code for: 1. Access checklist (do this first; credentialing takes time) (continued) |
| 5 | code | metrics — defines ece_adaptive, fit_temperature, fit_affine, prep |
| 6 | code | Hybrid A (no extra input), C (+ handcrafted token) and D (+ metadata token and direct logit path); as in notebook 07. — defines _sincos_2d, HybridCD, build_cnn, make_model, fwd |
| 7 | text | **2. Label mapping NIH to external (written down, only genuine overlaps)** — Used: Atelectasis, Cardiomegaly, Consolidation, Effusion, Pneumothorax, Pleural thickening, Fibrosis, Nodule/Mass (the NIH Nodule and Mass classes merged by taking the larger score), plus Edema and Pneumonia where the dataset has … |
| 8 | code | unified classes: name -> (NIH classes it is scored with, per-dataset external label) — defines unify; writes `OUT / "label_mapping.csv"` |
| 9 | text | **3. Loaders: one DataFrame per dataset (image path, cluster id, mapped labels with NaN for unknown / uncertain, boxes)** — External images are converted to uint8 grayscale (DICOM: rescale, MONOCHROME1 inverted, 0.5 to 99.5 percentile window), squashed to 224x224 with INTER_AREA like the NIH images, and cached in cache/external_val/<dataset>/. If a set… |
| 10 | code | Any image to uint8 grayscale. DICOM (needs pydicom): rescale, MONOCHROME1 inverted, 0.5 to 99.5 percentile window. — defines read_gray, _find, _need, load_vindr, _chex_labels; writes `d / "raw224.npy"`, `d / "W.npy"`, `d / "H.npy"` |
| 11 | code | optional: ~100 open-access external images (Indiana University chest X-ray collection via NLM Open-i) A different institution from NIH, openly downloadable without credentials (records are marked CC B — defines download_openi; writes `dest / "labels.csv"`, `"Indiana University Chest X-ray Collection` |
| 12 | code | a synthetic stand-in in the VinDr-CXR file format, only for testing the code path (CXR_MOCK=1) — defines make_mock_vindr; writes `root / "image_labels_test.csv"`, `root / "annotations_test.csv"` |
| 13 | text | **4. NIH-trained models and their logits on every external set** — The models are the finished runs of notebooks 01 to 09 in runs/ (checkpoint best.pt, selected on NIH validation AUROC). Logits are cached per dataset and model in cache/external_val/. A checkpoint that does not load is reported an… |
| 14 | code | Runs that load (checked once); returned as rows with .run .arch .tag .seed .dir. — defines registry, model_from_run, predict_arr, ext_models, ext_logits |
| 15 | text | **5. AUROC and calibration on the external sets** — Per model and class: AUROC with a cluster bootstrap CI (patients where known), next to the NIH-test AUROC of the same unified class (the drop is what the external set adds). Calibration: ECE (adaptive bins) and Brier of the raw pr… |
| 16 | code | Validation logits of the run (the NIH data its calibration is fitted on) in unified classes, with unified labels. — defines nih_val_unified, nih_test_auc, refit_ece |
| 17 | code | AUROC and patient/cluster bootstrap CI (cluster = patient where known, else the image). — defines auc_boot; writes `OUT / "per_class.csv"`, `OUT / "summary_by_run.csv"`, `OUT / "summary_by_arch.csv"` |
| 18 | code | reliability diagrams (best model by validation AUROC) and the NIH-fit vs raw ECE, per class — writes `FIG / f"reliability_{name}.png"` |
| 19 | text | **6. Localization: CAM plausibility on external boxes (VinDr-CXR, MS-CXR)** — Same metrics and baselines as notebook 02: pointing hit, energy in the box, enrichment and IoU; Grad-CAM, Grad-CAM++, HiResCAM and LayerCAM on the last feature map, against a centre-Gaussian and a random 7x7 map that use no model.… |
| 20 | code | x (B,1,224,224) in [0,1] on DEV; raw logit of class cls (not the sigmoid), eval mode. {method: (B,h,w)} and the target logits. — defines forward_logits, target_layer, cam_from_AG, compute_cams, upsample; writes `OUT / "cam_plausibility.csv.gz"` |
| 21 | text | **7. Status and summary** — status.csv says which dataset ran; summary.md is a plain-text table of the numbers to paste into the paper, with the warnings that must travel with them. |
| 22 | code | Code for: 7. Status and summary — writes `OUT / "status.csv"`, `"\n".join(L` |
| 23 | text | **8. What only a person can do** — - Access requests and data-use agreements (section 1); keep the dates of the requests for the paper. - Check the label mapping against each dataset's documentation, especially PadChest label strings and the VinDr-CXR Nodule/Mass c… |

## Sadik.ipynb  (66 cells)

_This notebook holds the first round of experiments: data checks, baselines, four fine-tuned CNNs with three seeds, Hybrid A, a first calibration and shift analysis, and a Grad-CAM localization check against the expert boxes. Patie…_

| Cell | Type | What it does |
|---|---|---|
| 1 | text | **Reliability audit of CXR models: single-split experiments (NIH ChestX-ray14)** — This notebook holds the first round of experiments: data checks, baselines, four fine-tuned CNNs with three seeds, Hybrid A, a first calibration and shift analysis, and a Grad-CAM localization check against the expert boxes. Patie… |
| 2 | text | **1. Environment and paths** — Python, torch and GPU versions, and the project paths (DATA, CACHE, RUNS). |
| 3 | code | Code for: 1. Environment and paths |
| 4 | code | Code for: 1. Environment and paths (continued) |
| 5 | text | **2. Metadata, official split and patient-level validation split** — Reads Data_Entry_2017_v2020.csv, matches it to the images on disk, applies the official train_val_list / test_list, lists the cache, fixes the 14 class columns, and cuts a patient-level 10% validation set out of train_val (seed 42… |
| 6 | code | Code for: 2. Metadata, official split and patient-level validation split — defines norm |
| 7 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) |
| 8 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) |
| 9 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) |
| 10 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) |
| 11 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) — writes `CACHE / "index.csv"` |
| 12 | code | Code for: 2. Metadata, official split and patient-level validation split (continued) |
| 13 | text | **3. Metadata-only check (early look)** — Gradient boosting on age, sex, view and follow-up number only, scored on the validation set. This shows how much of the signal metadata alone carries. |
| 14 | code | Code for: 3. Metadata-only check (early look) |
| 15 | text | **4. Preprocessed cache checks** — Confirms the cached arrays (raw224, clahe224, DenseNet121 features) line up with the image list and the original PNGs, and checks the folds and out-of-fold predictions from the earlier CLAHE run. |
| 16 | code | Code for: 4. Preprocessed cache checks — writes `CACHE / "index.csv"` |
| 17 | code | Code for: 4. Preprocessed cache checks (continued) |
| 18 | text | **5. Distribution shift between train and test: view mix and bounding boxes** — How much of the train-to-test prevalence gap is explained by the AP/PA mix, and where the expert boxes in BBox_List_2017.csv fall (they should be test images only). |
| 19 | code | Code for: 5. Distribution shift between train and test: view mix and bounding boxes |
| 20 | code | Code for: 5. Distribution shift between train and test: view mix and bounding boxes (continued) |
| 21 | text | **6. Frozen splits and classical baselines** — Saves cache/splits.npz (labels and train/val/test rows), then runs two baselines: a frozen DenseNet121 with a linear probe (raw and CLAHE images) and metadata-only models. Scores are saved in runs/. |
| 22 | code | Code for: 6. Frozen splits and classical baselines — writes `CACHE / "splits.npz"` |
| 23 | code | Code for: 6. Frozen splits and classical baselines (continued) — defines macro_auc, probe; writes `RUNS / f"lr_{name}_val.npy"`, `RUNS / f"lr_{name}_test.npy"` |
| 24 | code | Code for: 6. Frozen splits and classical baselines (continued) — writes `RUNS / f"meta_{name}_test.npy"` |
| 25 | text | **7. Fine-tuning pipeline** — - GPU speed and memory benchmark for the four architectures. - Training code: batch loader, model builder, augmentation, run_experiment (AdamW, warmup + cosine, early stopping on validation macro-AUROC, resumable). |
| 26 | code | Code for: 7. Fine-tuning pipeline — **trains models** |
| 27 | code | Thread-prefetched batches straight from the uint8 memmap (no worker processes -> safe in a notebook). — defines BatchLoader, build_model, prep, augment, macro_auc; **trains models**; writes `out / "val_logits.npy"`, `out / "test_logits.npy"`, `out / "val_rows.npy"` |
| 28 | code | Code for: 7. Fine-tuning pipeline (continued) |
| 29 | text | **8. Fine-tuning, seed 0 (four CNNs) and first comparison** — Full 10-epoch runs on the whole train split with seed 0, then the first comparison against the baselines. |
| 30 | code | Code for: 8. Fine-tuning, seed 0 (four CNNs) and first comparison |
| 31 | text | **Results table** — Summary of every finished run in runs/ (parameters, best epoch, validation and test macro-AUROC, time, VRAM, inference speed). |
| 32 | code | Code for: Results table |
| 33 | text | **DenseNet121 vs baselines** — Patient-level bootstrap CIs on test macro-AUROC, calibration and prevalence shift, and the view/sex subgroup check. |
| 34 | code | Code for: DenseNet121 vs baselines — defines ece, bce, sub |
| 35 | text | **ResNet50, EfficientNet-B0, ConvNeXt-Tiny (seed 0)** |
| 36 | code | Code for: ResNet50, EfficientNet-B0, ConvNeXt-Tiny (seed 0) |
| 37 | code | Code for: ResNet50, EfficientNet-B0, ConvNeXt-Tiny (seed 0) (continued) |
| 38 | code | Code for: ResNet50, EfficientNet-B0, ConvNeXt-Tiny (seed 0) (continued) |
| 39 | text | **Four-model comparison** — Test macro-AUROC with bootstrap CIs and paired differences, temperature scaling fitted on validation and applied to test, and subgroup AUROC. The paired differences capture test-set sampling noise only, not training-seed noise (se… |
| 40 | code | Code for: Four-model comparison — defines ece |
| 41 | text | **Prior-shift diagnostic** — Predicted versus actual prevalence on the test set, and a diagnostic correction that uses test labels, so it is for analysis only and not a valid result. |
| 42 | code | Code for: Prior-shift diagnostic |
| 43 | code | Code for: Prior-shift diagnostic (continued) |
| 44 | text | **9. Extra seeds (1 and 2)** — The same four CNNs with seeds 1 and 2. The seed changes the random head initialization, batch order and augmentation; the data split stays fixed. This measures training-seed noise, which the test-set bootstrap above does not. |
| 45 | code | Code for: 9. Extra seeds (1 and 2) |
| 46 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 47 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 48 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 49 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 50 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 51 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 52 | code | Code for: 9. Extra seeds (1 and 2) (continued) |
| 53 | text | **10. Bounding-box masks** — Builds one 224x224 mask per (image, finding) from BBox_List_2017.csv, using the same resize as the images. All boxed images are test images (asserted), so the models have not seen them. |
| 54 | code | Code for: 10. Bounding-box masks |
| 55 | text | **11. Hybrid A, three seeds** — ConvNeXt-Tiny backbone plus 14 learnable class queries and a transformer decoder, with the same recipe as the CV notebook (head learning rate x5). Trains seeds 0, 1 and 2 through run_experiment. |
| 56 | code | Hybrid A (ConvNeXt-Tiny + class-query transformer decoder), — defines backbone_of, sincos_2d, HybridA |
| 57 | text | **12. Grad-CAM evaluation against the boxes** — Grad-CAM helpers per architecture and plausibility metrics (pointing hit, energy in box, enrichment, IoU at several thresholds) with image-level bootstrap CIs, then run on the four CNNs (seed 0) next to the baseline maps. Hybrid A… |
| 58 | code | Return (logits, last feature map A before pooling), written out per architecture. — defines load_model, forward_maps, gradcam_batch, cams_for, eval_maps |
| 59 | code | Code for: 12. Grad-CAM evaluation against the boxes (continued) |
| 60 | text | **13. Handcrafted-feature baselines (HOG, LBP, GLCM)** — - Feature extraction (cached in cache/nb/hc_feats.npy) - Shared setup and scoring helpers |
| 61 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) — defines feats_one, feats_chunk |
| 62 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) (continued) — defines auc14, save_scores; writes `RUNS/f"ml_{name}_val.npy"`, `RUNS/f"ml_{name}_test.npy"` |
| 63 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) (continued) |
| 64 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) (continued) |
| 65 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) (continued) |
| 66 | code | Code for: 13. Handcrafted-feature baselines (HOG, LBP, GLCM) (continued) — defines dl |
