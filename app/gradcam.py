"""Grad-CAM, copied from Sadik.ipynb cell 38 (relu of gradient-weighted last feature map, bilinear 7x7 -> 224)."""
import numpy as np
import torch
import torch.nn.functional as F

from inference import DEV, get_model, to_tensor


def forward_maps(model, arch, x):
    """Return (logits, last feature map A before pooling), written out per architecture."""
    if arch == "densenet121":
        A = model.features(x)
        logits = model.classifier(torch.flatten(F.adaptive_avg_pool2d(F.relu(A), 1), 1))
    elif arch == "resnet50":
        h = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        A = model.layer4(model.layer3(model.layer2(model.layer1(h))))
        logits = model.fc(torch.flatten(model.avgpool(A), 1))
    elif arch == "efficientnet_b0":
        A = model.features(x)
        logits = model.classifier(torch.flatten(model.avgpool(A), 1))
    elif arch == "convnext_tiny":
        A = model.features(x)
        logits = model.classifier(model.avgpool(A))
    else:
        raise ValueError(arch)
    return logits, A


def gradcam_batch(model, arch, x, cls):
    logits, A = forward_maps(model, arch, x)
    sel = logits[torch.arange(len(cls), device=cls.device), cls].sum()
    g = torch.autograd.grad(sel, A)[0]
    cam = F.relu((g.mean(dim=(2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[:, 0]
    return cam.detach().cpu().numpy()


def all_cams(arch, x224):
    """Grad-CAM for all 14 findings at once -> (14, 224, 224), each map scaled to max 1 (fp32, as in the notebook)."""
    model = get_model(arch)
    x = to_tensor(x224).repeat(14, 1, 1, 1)
    cls = torch.arange(14, device=DEV)
    with torch.enable_grad():
        cams = gradcam_batch(model, arch, x, cls)
    return cams / (cams.max(axis=(1, 2), keepdims=True) + 1e-8)
