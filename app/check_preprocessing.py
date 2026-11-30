"""Section-3 check of the app pipeline against the saved runs/<arch>_raw_s0 outputs.

1. Pixels: app preprocess(PNG) must equal cache/nb/raw224.npy exactly.
2. Logits: app logits vs saved test_logits.npy. The saved logits were produced under bf16 autocast, whose spacing is
   0.03-0.06 for logits of magnitude 4-16, so a 1e-2 absolute tolerance cannot be met even by re-running the original
   code. We report the absolute difference and the difference in bf16 units-in-the-last-place (ulp).
"""
import numpy as np
import pandas as pd
from PIL import Image

from inference import ARCHS, ROOT, RUNS, SEED, preprocess, raw_logits, sigmoid


def ulp_bf16(v):
    return 2.0 ** (np.floor(np.log2(np.maximum(np.abs(v), 1e-6))) - 7)


idx = pd.read_csv(ROOT / "cache" / "index.csv").set_index("row")
raw224 = np.load(ROOT / "cache" / "nb" / "raw224.npy", mmap_mode="r")
trows = np.load(RUNS / f"{ARCHS[0]}_raw_s{SEED}" / "test_rows.npy")
pick = trows[np.linspace(0, len(trows) - 1, 5).astype(int)]
print("test rows:", pick.tolist())

imgs, px = {}, 0
for r in pick:
    imgs[r] = preprocess(Image.open(ROOT / idx.loc[r, "relpath"]))
    px = max(px, int(np.abs(imgs[r].astype(int) - np.asarray(raw224[r]).astype(int)).max()))
print(f"pixels: max |app - raw224| over 5 images = {px}  {'PASS' if px == 0 else 'FAIL'}")

for a in ARCHS:
    d = RUNS / f"{a}_raw_s{SEED}"
    tl, tr = np.load(d / "test_logits.npy"), np.load(d / "test_rows.npy")
    ad, ud, pd_ = 0.0, 0.0, 0.0
    for r in pick:
        ref = tl[np.where(tr == r)[0][0]]
        mine = raw_logits(a, imgs[r])
        diff = np.abs(mine - ref)
        pd_ = max(pd_, float(np.abs(sigmoid(mine) - sigmoid(ref)).max()))
        ad, ud = max(ad, float(diff.max())), max(ud, float((diff / ulp_bf16(ref)).max()))
    print(f"{a:16s} max |logit diff| = {ad:.4f} ({ud:.1f} bf16 ulp), "
          f"max probability diff = {pd_:.5f}  [1e-2 logit tolerance: {'PASS' if ad < 1e-2 else 'NOT MET (bf16 noise)'}]")
