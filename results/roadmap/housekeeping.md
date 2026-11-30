# Housekeeping (roadmap step 0)

## Counts

| index | official list | HF dataset card | used here | missing locally |
|---|---|---|---|---|
| train_val | 86524 | 86524 | 86497 | 27 |
| test | 25596 | 25596 | 25593 | 3 |

Missing locally: 27 train_val files and 3 test files.

- 00004288_000.png
- 00004298_000.png
- 00004577_003.png
- 00004583_002.png
- 00004735_007.png
- 00004857_047.png
- 00004965_006.png
- 00004975_006.png
- 00005099_002.png
- 00005395_004.png
- 00005395_010.png
- 00005502_007.png
- 00005502_013.png
- 00005512_007.png
- 00005766_001.png
- 00005776_001.png
- 00005782_000.png
- 00005792_000.png
- 00005868_002.png
- 00005878_002.png
- 00005910_002.png
- 00006296_021.png
- 00006296_035.png
- 00006307_003.png
- 00006317_003.png
- 00006411_022.png
- 00006580_000.png
- 00004381_048.png
- 00005089_002.png
- 00005089_016.png

## Per-image prevalence (this protocol)

| index | train_val images | train_val % | test images | test % |
|---|---|---|---|---|
| Atelectasis | 8279 | 9.569999694824219 | 3278 | 12.8100004196167 |
| Cardiomegaly | 1705 | 1.9700000286102295 | 1068 | 4.170000076293945 |
| Effusion | 8657 | 10.010000228881836 | 4657 | 18.200000762939453 |
| Infiltration | 13777 | 15.930000305175781 | 6112 | 23.8799991607666 |
| Mass | 4034 | 4.659999847412109 | 1748 | 6.829999923706055 |
| Nodule | 4707 | 5.440000057220459 | 1623 | 6.340000152587891 |
| Pneumonia | 875 | 1.0099999904632568 | 555 | 2.1700000762939453 |
| Pneumothorax | 2636 | 3.049999952316284 | 2665 | 10.40999984741211 |
| Consolidation | 2852 | 3.299999952316284 | 1815 | 7.090000152587891 |
| Edema | 1375 | 1.590000033378601 | 925 | 3.609999895095825 |
| Emphysema | 1423 | 1.649999976158142 | 1093 | 4.269999980926514 |
| Fibrosis | 1251 | 1.4500000476837158 | 435 | 1.7000000476837158 |
| Pleural_Thickening | 2241 | 2.5899999141693115 | 1143 | 4.46999979019165 |
| Hernia | 141 | 0.1599999964237213 | 86 | 0.3400000035762787 |

Note: the `freq` column of the Hugging Face dataset card is the share of label occurrences, not per-image prevalence; do not quote it as prevalence. Per-image prevalence is in the table above.

## Attribution text

**Data attribution.** This work uses the NIH ChestX-ray14 dataset (112,120 frontal-view chest radiographs of 30,805 patients), provided by the NIH Clinical Center and available at https://nihcc.app.box.com/v/ChestXray-NIHCC. Please cite: X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri and R. M. Summers, "ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases," CVPR 2017. We acknowledge the NIH Clinical Center for making the dataset available. Image labels are NLP-mined from radiology reports (estimated accuracy above 90%), not radiologist-confirmed.
