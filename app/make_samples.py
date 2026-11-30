"""Pick 8 test-set images that have expert boxes (one per finding, fixed seed) and copy them to app/samples/."""
import json
import shutil

import numpy as np
import pandas as pd

from inference import APP, CLASSES, ROOT

idx = pd.read_csv(ROOT / "cache" / "index.csv")
bb = pd.read_csv(ROOT / "nih" / "data" / "BBox_List_2017.csv").iloc[:, :6]
bb.columns = ["image", "finding", "x", "y", "w", "h"]
bb["finding"] = bb["finding"].replace({"Infiltrate": "Infiltration"})
bb = bb.merge(idx[["image", "relpath", "split", "labels", "view", "width", "height"]], on="image")
assert (bb.split == "test").all()

rng = np.random.default_rng(0)
out = []
for f in ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax"]:
    names = sorted(bb.loc[bb.finding == f, "image"].unique())
    img = names[rng.integers(len(names))]
    g = bb[bb.image == img]
    fn = f"{f.lower()}_{img}"
    shutil.copy(ROOT / g.relpath.iloc[0], APP / "samples" / fn)
    out.append(dict(file=fn, image=img, finding=f, ground_truth=g.labels.iloc[0].split("|"),
                    size=[int(g.width.iloc[0]), int(g.height.iloc[0])],
                    boxes=[dict(finding=r.finding, x=r.x, y=r.y, w=r.w, h=r.h) for r in g.itertuples()]))
json.dump(out, open(APP / "samples" / "samples.json", "w"), indent=1)
for o in out:
    print(o["file"], o["ground_truth"], len(o["boxes"]), "box(es)", o["size"])
