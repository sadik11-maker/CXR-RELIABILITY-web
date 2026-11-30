"""Fit one temperature T per model on validation logits (BCE) and save app/calibration.json."""
import json

import numpy as np
from scipy.optimize import minimize_scalar

from inference import APP, ARCHS, RUNS, SEED, ROOT, sigmoid


def bce(z, y):
    # stable: log(1+e^z) - y*z
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_T(logits, y):
    r = minimize_scalar(lambda lt: bce(logits / np.exp(lt), y), bounds=(-2, 2), method="bounded")
    return float(np.exp(r.x))


def main():
    Y = np.load(ROOT / "cache" / "splits.npz")["Y"].astype(np.float64)
    out = {}
    for a in ARCHS:
        d = RUNS / f"{a}_raw_s{SEED}"
        z = np.load(d / "val_logits.npy").astype(np.float64)
        y = Y[np.load(d / "val_rows.npy")]
        T = fit_T(z, y)
        out[a] = dict(T=T, val_bce_before=bce(z, y), val_bce_after=bce(z / T, y))
        print(f"{a:16s} T={T:.4f}  val BCE {out[a]['val_bce_before']:.5f} -> {out[a]['val_bce_after']:.5f}")
    json.dump(out, open(APP / "calibration.json", "w"), indent=2)


if __name__ == "__main__":
    main()
