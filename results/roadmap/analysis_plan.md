# Analysis plan (frozen with protocol v2)

```

PRIMARY analyses (one Holm family, alpha = 0.05; every other analysis is exploratory and labelled so):
  P1  Long recipe, test macro-AUROC, seed-matched paired patient-level bootstrap: Hybrid A - ConvNeXt-T, Hybrid C - ConvNeXt-T, Hybrid D - ConvNeXt-T.
  P2  Option A (shortcut-aware training): masked minus baseline background-only retention score (superiority, expected < 0).
  P3  Option A: masked minus baseline AUROC on the external set, non-inferiority with margin -0.01 (NIH test AUROC when no external set is available).
  P4  Follow-up-scan test (6.4): change in prevalence-estimation error of EM after matching the NIH pool to the test follow-up mix.
EXPLORATORY: all per-class results, localization and faithfulness comparisons, label-noise sensitivity, drain matching, Option B, the loss ablation, 512 px, extra seeds.
PRE-REGISTERED hypothesis for Option A: masking the input to the lungs reduces background-only retention without lowering external AUROC
  (retention = macro (AUROC_background-only - 0.5) / (AUROC_original - 0.5); background-only images are fed to every model without its mask transform).
  Supported only if the paired CI of P2 excludes 0 on the negative side AND the lower CI bound of P3 is above -0.01.
All shortcut results are reported as correlational and consistent with, not proof of, reliance.

```
