# Preprocessing check

## What the notebook does (Sadik.ipynb)
- **Classes** (cell 6, `CLASSES`): Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural_Thickening, Hernia. Multi-label, sigmoid.
- **Cache building**: the code that *wrote* `cache/nb/raw224.npy` is not in the notebook (only `preprocess_DONE.json`). Cell 10 verifies it against the PNGs with `cv2.imread(..., IMREAD_GRAYSCALE)` then `cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)`; no crop, plain squash to 224x224. The app uses exactly this. Confirmed below (pixel-identical).
- **Model input** (cell 18): uint8 /255 -> expand to 3 channels -> ImageNet mean/std -> channels_last. Evaluation used bf16 autocast on CUDA; the app does the same.
- **Models** (cell 18, `build_model`): torchvision `get_model(arch, weights=None)` with the last Linear replaced by a 14-output head. `best.pt` is a plain state dict (not wrapped), loaded with `load_state_dict`.
- **Grad-CAM** (cell 38): `forward_maps` / `gradcam_batch` copied unchanged (fp32, relu of gradient-weighted last feature map, bilinear upsample to 224; the app additionally scales each map to max 1).
- **Boxes**: `BBox_List_2017.csv` coordinates are in 1024-px space; the notebook scales by 224/1024 per axis. Raw files on disk are full resolution (about 2500-3000 px), so the app maps boxes as `x/1024` of the displayed image width/height.

## Verification (`python app/check_preprocessing.py`, 5 test images: rows 4, 38207, 63509, 91083, 112089)
    pixels: max |app - raw224| over 5 images = 0  PASS
    convnext_tiny    max |logit diff| = 0.0312 (1.0 bf16 ulp), max probability diff = 0.00121
    densenet121      max |logit diff| = 0.0625 (2.0 bf16 ulp), max probability diff = 0.00171
    resnet50         max |logit diff| = 0.0312 (3.0 bf16 ulp), max probability diff = 0.00298
    efficientnet_b0  max |logit diff| = 0.0625 (2.0 bf16 ulp), max probability diff = 0.00179

**The 1e-2 logit tolerance in the spec is NOT met** (0.03 to 0.06). Why this is not a preprocessing error:
- The app's 224x224 arrays are bit-identical to the cached ones, so the model sees the same input.
- The saved logits come from bf16 autocast. bf16 has about 3 significant digits, so for logits of size 4 to 10 the spacing is 0.03 to 0.06. Re-running the original code path on the cached rows (batch of 128, bf16) still differs from the saved file by up to 0.0625. fp32 is further off (up to 0.37 for ResNet50).
- The effect on what the user sees is at most 0.3 percentage points of probability.
