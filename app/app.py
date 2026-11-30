"""CXR reliability demo (research prototype). Run: python app/app.py  ->  http://127.0.0.1:7860"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")          # fully offline

import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import gradio as gr
import numpy as np
from PIL import Image

from gradcam import all_cams
from inference import (APP, ARCH_LABEL, ARCHS, CLASSES, ENSEMBLE, RUNS, SEED, calibrated_probs, preprocess,
                       to_gray_uint8)

SAMPLES = {s["file"]: s for s in json.load(open(APP / "samples" / "samples.json"))}
LOW_RELIABILITY = {
    "Pneumothorax": "Models under-predict this finding: predicted/actual prevalence is about 0.6 on the shifted test set.",
    "Hernia": "Models under-predict this finding: predicted/actual prevalence is about 0.6 on the shifted test set. Very rare class.",
    "Infiltration": "Weakest AUROC of the 14 findings (about 0.66 to 0.70 on the test set).",
}
MODEL_CHOICES = [("ConvNeXt-Tiny", "convnext_tiny"), ("DenseNet121", "densenet121"), ("ResNet50", "resnet50"),
                 ("EfficientNet-B0", "efficientnet_b0"), ("Ensemble (mean of the 4 models, seed 0)", ENSEMBLE)]
DISPLAY = 512
GRADCAM_NOTE = ("Heatmaps show where the model's last conv layer responds. In our audit the peak lands inside the "
                "expert box only 36 to 46% of the time overall (Cardiomegaly about 98%, Nodule about 6%). "
                "Do not read it as an explanation of the diagnosis.")

CSS = """
<style>
.cxr-banner{background:rgba(220,38,38,.14);border:1px solid rgba(220,38,38,.55);border-radius:8px;padding:10px 14px;
  font-weight:600;text-align:center}
.cxr-note{font-size:.88em;opacity:.8;margin:4px 0}
.cxr-warn{background:rgba(245,158,11,.16);border:1px solid rgba(245,158,11,.6);border-radius:6px;padding:6px 10px;margin:4px 0;font-size:.9em}
.cxr-ok{opacity:.75;font-size:.9em}
.cxr-row{display:grid;grid-template-columns:150px 1fr 56px;gap:8px;align-items:center;margin:3px 0}
.cxr-track{background:rgba(128,128,128,.22);border-radius:4px;height:14px;overflow:hidden}
.cxr-bar{background:#3b82f6;height:100%}
.cxr-pct{text-align:right;font-variant-numeric:tabular-nums}
.cxr-badge{display:inline-block;margin-left:6px;padding:0 6px;border-radius:9px;font-size:.72em;cursor:help;
  background:rgba(245,158,11,.22);border:1px solid rgba(245,158,11,.7)}
table.cxr{border-collapse:collapse;width:100%;font-size:.9em}
table.cxr th,table.cxr td{border-bottom:1px solid rgba(128,128,128,.3);padding:4px 8px;text-align:right}
table.cxr th:first-child,table.cxr td:first-child{text-align:left}
.cxr-sp{font-weight:600}
</style>
"""
BANNER = f"{CSS}<div class='cxr-banner'>Research prototype. Not a medical device. Not for diagnosis or clinical decisions.</div>"


def nice(c):
    return c.replace("_", " ")


# ---------- input sanity check (simple heuristics; described as such in the UI) ----------
def sanity_check(img):
    warns = []
    w, h = img.size
    a = np.asarray(img.convert("RGB")).astype(np.int16)
    if np.abs(a[..., 0] - a[..., 1]).mean() + np.abs(a[..., 1] - a[..., 2]).mean() > 12:
        warns.append("Image has strong colour. Chest X-rays are normally grayscale; this may not be an X-ray.")
    if min(w, h) < 200:
        warns.append(f"Image is small ({w}x{h}px). The model works at 224px, but fine detail will be missing.")
    g = preprocess(img).astype(np.float32)
    if np.corrcoef(g.ravel(), g[:, ::-1].ravel())[0, 1] < 0.0:
        warns.append("Left-right symmetry is very low. This may be a lateral (side) view or a rotated image; "
                     "the models were trained on frontal views.")
    return warns


def sanity_html(warns):
    body = "".join(f"<div class='cxr-warn'>{html.escape(x)}</div>" for x in warns) or \
        "<div class='cxr-ok'>No input warnings.</div>"
    return (body + "<div class='cxr-note'>Input check = simple heuristics (colour, size, left-right symmetry). "
            "It can miss problems and give false alarms. It never blocks the analysis.</div>")


# ---------- rendering ----------
def probs_html(p):
    rows = []
    for j in np.argsort(-p):
        c = CLASSES[j]
        badge = (f"<span class='cxr-badge' title='{html.escape(LOW_RELIABILITY[c])}'>low reliability</span>"
                 if c in LOW_RELIABILITY else "")
        rows.append(f"<div class='cxr-row'><div>{nice(c)}{badge}</div>"
                    f"<div class='cxr-track'><div class='cxr-bar' style='width:{p[j] * 100:.1f}%'></div></div>"
                    f"<div class='cxr-pct'>{p[j] * 100:.1f}%</div></div>")
    return ("<div class='cxr-note'>Calibrated model estimate (NIH ChestX-ray14). Each finding is scored on its own; "
            "values do not add up to 100%.</div>" + "".join(rows))


def agreement_html(all_p, order_by):
    top = np.argsort(-all_p[order_by])[:3]
    head = "".join(f"<th>{ARCH_LABEL[a]}</th>" for a in ARCHS)
    rows = []
    for j in top:
        v = [all_p[a][j] for a in ARCHS]
        rows.append(f"<tr><td>{nice(CLASSES[j])}</td>" + "".join(f"<td>{x * 100:.1f}%</td>" for x in v) +
                    f"<td class='cxr-sp'>{(max(v) - min(v)) * 100:.1f} pts</td></tr>")
    return (f"<table class='cxr'><tr><th>Top 3 findings</th>{head}<th>Spread (max - min)</th></tr>{''.join(rows)}</table>"
            "<div class='cxr-note'>A large spread means the models disagree, so treat that estimate with extra caution.</div>")


def dashed_rect(img, p0, p1, color, dash=10, gap=7, th=2):
    (x0, y0), (x1, y1) = p0, p1
    for (a, b) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        L = max(int(np.hypot(b[0] - a[0], b[1] - a[1])), 1)
        d = np.array(b, float) - np.array(a, float)
        for s in range(0, L, dash + gap):
            e = min(s + dash, L)
            cv2.line(img, tuple((np.array(a) + d * s / L).astype(int)), tuple((np.array(a) + d * e / L).astype(int)), color, th)


def render_cam(state, finding, opacity):
    if not state:
        return None
    j = CLASSES.index(finding)
    cam = cv2.resize(state["cams"][j], (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(state["gray"], cv2.COLOR_GRAY2RGB)
    out = cv2.addWeighted(base, 1 - opacity, heat, opacity, 0)
    for b in state["boxes"]:                       # box coordinates are in 1024-px space, as in the notebook
        s = DISPLAY / 1024
        p0, p1 = (int(b["x"] * s), int(b["y"] * s)), (int((b["x"] + b["w"]) * s), int((b["y"] + b["h"]) * s))
        dashed_rect(out, p0, p1, (255, 255, 255))
        cv2.putText(out, nice(b["finding"]), (p0[0] + 3, max(p0[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def sample_info(name):
    if not name or name not in SAMPLES:
        return ""
    s = SAMPLES[name]
    boxes = ", ".join(sorted({nice(b["finding"]) for b in s["boxes"]}))
    return (f"<div class='cxr-note'><b>Sample (NIH test set):</b> NIH labels: {html.escape(', '.join(nice(x) for x in s['ground_truth']))}. "
            f"Expert box for: {html.escape(boxes)} (white dashed rectangle in the heatmap).</div>")


# ---------- events ----------
def analyze(img, sample, model):
    empty = (None, "", "", "", gr.update(choices=[], value=None), None)
    if img is None:
        return empty
    x224 = preprocess(img)
    all_p = calibrated_probs(x224)
    cam_arch = "convnext_tiny" if model == ENSEMBLE else model
    p = all_p[model]
    top = CLASSES[int(np.argmax(p))]
    gray = cv2.resize(to_gray_uint8(img), (DISPLAY, DISPLAY), interpolation=cv2.INTER_AREA)
    state = dict(gray=gray, cams=all_cams(cam_arch, x224), boxes=SAMPLES[sample]["boxes"] if sample in SAMPLES else [])
    note = ("<div class='cxr-note'>Heatmaps for the ensemble use ConvNeXt-Tiny.</div>" if model == ENSEMBLE else "")
    return (state, sanity_html(sanity_check(img)) + sample_info(sample) + note, probs_html(p), agreement_html(all_p, model),
            gr.update(choices=[(nice(c), c) for c in CLASSES], value=top), render_cam(state, top, 0.4))


def load_sample(name):
    return Image.open(APP / "samples" / name).convert("L") if name else None


def about_html():
    rows = {}
    for a in ARCHS:
        ms = [json.load(open(RUNS / f"{a}_raw_s{s}" / "metrics.json")) for s in range(3)]
        rows[a] = dict(val=[m["val_macro_auc"] for m in ms], test=[m["test_macro_auc"] for m in ms],
                       cls=np.mean([[m["test_auc"][c] for c in CLASSES] for m in ms], axis=0))
    ms = lambda v: f"{np.mean(v):.3f} &plusmn; {np.std(v, ddof=1):.3f}"
    cells = lambda key: "".join(f"<td>{ms(rows[a][key])}</td>" for a in ARCHS)
    head = "".join(f"<th>{ARCH_LABEL[a]}</th>" for a in ARCHS)
    t1 = (f"<table class='cxr'><tr><th>Macro AUROC (mean &plusmn; sd, 3 seeds)</th>{head}</tr>"
          f"<tr><td>Validation</td>{cells('val')}</tr>"
          f"<tr><td>Test (official split)</td>{cells('test')}</tr></table>")
    body = "".join(f"<tr><td>{nice(c)}{' *' if c in LOW_RELIABILITY else ''}</td>" +
                   "".join(f"<td>{rows[a]['cls'][j]:.3f}</td>" for a in ARCHS) + "</tr>" for j, c in enumerate(CLASSES))
    t2 = f"<table class='cxr'><tr><th>Test AUROC per finding (3-seed mean)</th>{head}</tr>{body}</table>"
    return f"""
<p>This is the demo for the final-year design project <b>Reliability Audit of ML and DL Models for Chest X-ray
Classification on NIH ChestX-ray14</b>. It shows what four fine-tuned CNNs estimate for 14 findings, how well those
estimates are calibrated, where a Grad-CAM heatmap points, and where the models are known to be weak. Nothing leaves
this computer, and uploaded images are not saved by the app.</p>
{t1}<br>{t2}
<div class='cxr-note'>* marked "low reliability" in the app. Test-set AUROC is lower than validation because the official
test split is a different population (see limitations).</div>
<p><b>NIH labels are NLP-mined (about 90% accurate).</b> They come from text mining of radiology reports, not from a radiologist looking at each image.</p>
<h4>Limitations</h4>
<ul>
<li>Trained and tested on NIH ChestX-ray14 only; labels are NLP-mined, not radiologist-confirmed.</li>
<li>The official test set is a different population from training (more follow-up scans, more Pneumothorax), so reported AUROC dropped about 0.03 from validation to test.</li>
<li>Calibration was fitted on validation data and is imperfect on shifted data.</li>
<li>Heatmaps are coarse (7x7 feature map upsampled).</li>
<li>No external hospital validation.</li>
</ul>
<p class='cxr-note'>Calibration: one temperature per model, fitted on validation logits (see app/calibration.json). Ensemble = mean of the four calibrated probabilities (seed 0 models).</p>
"""


def build():
    with gr.Blocks(title="CXR reliability demo", delete_cache=(60, 60)) as demo:
        gr.HTML(BANNER)
        state = gr.State(None)
        with gr.Tabs():
            with gr.Tab("Analyze"):
                with gr.Row():
                    with gr.Column(scale=4):
                        img = gr.Image(type="pil", label="Chest X-ray (PNG/JPG)", sources=["upload"], height=320)
                        sample = gr.Dropdown([(f"{nice(s['finding'])}: {n[len(s['finding']) + 1:-4]}", n) for n, s in SAMPLES.items()],
                                             value=None, label="Use sample image (NIH test set, with expert box)")
                        model = gr.Radio(MODEL_CHOICES, value="convnext_tiny", label="Model")
                        info = gr.HTML()
                    with gr.Column(scale=5):
                        gr.Markdown("### Probabilities")
                        probs = gr.HTML("<div class='cxr-note'>Upload an image or pick a sample.</div>")
                        gr.Markdown("### Model agreement")
                        agree = gr.HTML()
                gr.Markdown("### Grad-CAM")
                with gr.Row():
                    with gr.Column(scale=4):
                        finding = gr.Dropdown([], label="Finding (default = top predicted)")
                        opacity = gr.Slider(0, 1, value=0.4, step=0.05, label="Heatmap opacity")
                        gr.HTML(f"<div class='cxr-note'>{GRADCAM_NOTE}</div>")
                    with gr.Column(scale=5):
                        cam = gr.Image(label="Grad-CAM overlay", interactive=False, height=DISPLAY)
            with gr.Tab("About"):
                gr.HTML(about_html())

        outs = [state, info, probs, agree, finding, cam]
        img.upload(lambda: None, None, sample).then(analyze, [img, sample, model], outs)
        sample.input(load_sample, sample, img).then(analyze, [img, sample, model], outs)
        model.input(analyze, [img, sample, model], outs)
        img.clear(lambda: (None, "", "<div class='cxr-note'>Upload an image or pick a sample.</div>", "", gr.update(choices=[], value=None), None),
                  None, outs)
        finding.input(render_cam, [state, finding, opacity], cam)
        opacity.change(render_cam, [state, finding, opacity], cam)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, show_error=True)
