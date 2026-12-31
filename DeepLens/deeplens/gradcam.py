"""Grad-CAM on the last convolutional block (model.features[-1]) of any DeepLensNet architecture."""
from __future__ import annotations
import cv2
import numpy as np
import torch
import config

class GradCAM:
    """Uses a forward hook + tensor hook (avoids full-backward-hook issues with in-place SiLU)."""
    def __init__(self, model):
        self.model = model.eval(); self.acts = None; self.grads = None
        self._h = model.features[-1].register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "grads", g))

    def remove(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> np.ndarray:
        x = x.to(next(self.model.parameters()).device).requires_grad_(True)
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1))
        logits[0, class_idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1))[0].detach().cpu().numpy()
        size = x.shape[-1]
        cam = cv2.resize(cam, (size, size))
        cam -= cam.min(); cam /= (cam.max() + 1e-8)
        return cam

def overlay(rgb_224: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * rgb_224 + alpha * heat)
