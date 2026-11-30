# External validation of the NIH-trained models: summary

Models: ConvNeXt-Tiny, DenseNet121, ResNet50, EfficientNet-B0, Hybrid A, seeds [0, 1, 2], trained on NIH ChestX-ray14 only (notebooks 01 to 09). Inference only. **MOCK RUN: synthetic stand-in, not real external data.**

## AUROC and calibration (mean over seeds, then over classes with >= 5 positives and negatives)

| dataset | model | classes | AUROC ext | AUROC NIH (same classes) | drop | ECE raw | ECE NIH-Platt | ECE small-sample refit |
|---|---|---|---|---|---|---|---|---|
| vindr | ConvNeXt-Tiny | 8 | 0.812 | 0.810 | -0.002 | 0.039 | 0.038 | nan |
| vindr | DenseNet121 | 8 | 0.797 | 0.807 | +0.010 | 0.040 | 0.041 | nan |
| vindr | EfficientNet-B0 | 8 | 0.785 | 0.796 | +0.011 | 0.039 | 0.037 | nan |
| vindr | Hybrid A | 8 | 0.805 | 0.796 | -0.009 | 0.039 | 0.040 | nan |
| vindr | ResNet50 | 8 | 0.810 | 0.805 | -0.006 | 0.039 | 0.040 | nan |

## Localization on external boxes (pointing hit, energy in box)

| dataset | model | method | pointing | energy |
|---|---|---|---|---|
| vindr | convnext_tiny | center_gaussian | 1.000 | 0.544 |
| vindr | convnext_tiny | gradcam | 0.593 | 0.511 |
| vindr | convnext_tiny | gradcampp | 0.605 | 0.492 |
| vindr | convnext_tiny | hirescam | 0.593 | 0.511 |
| vindr | convnext_tiny | layercam | 0.605 | 0.491 |
| vindr | convnext_tiny | random_map | 0.185 | 0.281 |
| vindr | densenet121 | center_gaussian | 1.000 | 0.544 |
| vindr | densenet121 | gradcam | 0.593 | 0.419 |
| vindr | densenet121 | gradcampp | 0.864 | 0.470 |
| vindr | densenet121 | hirescam | 0.593 | 0.425 |
| vindr | densenet121 | layercam | 0.877 | 0.437 |
| vindr | densenet121 | random_map | 0.185 | 0.281 |
| vindr | hybrid_a | center_gaussian | 1.000 | 0.544 |
| vindr | hybrid_a | gradcam | 0.790 | 0.452 |
| vindr | hybrid_a | gradcampp | 0.741 | 0.431 |
| vindr | hybrid_a | hirescam | 0.827 | 0.695 |
| vindr | hybrid_a | layercam | 0.815 | 0.691 |
| vindr | hybrid_a | random_map | 0.185 | 0.281 |
| vindr | resnet50 | center_gaussian | 1.000 | 0.544 |
| vindr | resnet50 | gradcam | 0.568 | 0.558 |
| vindr | resnet50 | gradcampp | 0.519 | 0.566 |
| vindr | resnet50 | hirescam | 0.568 | 0.558 |
| vindr | resnet50 | layercam | 0.519 | 0.566 |
| vindr | resnet50 | random_map | 0.185 | 0.281 |

## Must travel with these numbers
- One external set with mapped labels does not show general external validity.
- Labels were mapped by hand (label_mapping.csv); only genuine overlaps are scored. Uncertain CheXpert/MIMIC labels were excluded.
- Calibration maps for the NIH-fit columns come from NIH validation data only; the refit column uses external labels.
- Localization is only meaningful against the centre-Gaussian and random-map baselines.
