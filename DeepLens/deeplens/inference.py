"""Inference: loads the champion model (MLflow logged model, falling back to the local checkpoint); never trains.

Decision pipeline: preprocessing (same function as training) -> forward pass (eval, inference_mode) -> z = logit(FAKE) - logit(REAL) ->
temperature-scaled P(FAKE) = sigmoid(z / T) -> REAL / FAKE / UNCERTAIN with thresholds chosen on validation data (all stored in the checkpoint)."""
from __future__ import annotations
import threading
from dataclasses import dataclass, field
import numpy as np
import torch
import config
from . import preprocessing as pp
from .evaluate import apply_temperature, decide
from .gradcam import GradCAM, overlay
from .info import ModelNotFoundError, best_info  # noqa: F401

SUPPORTED_TASKS = {"ai_generated": "AI-generated image detection (whole image)"}
UNSUPPORTED_TASKS = {"face_manipulation": "face-manipulation (deepfake face-swap) detection", "general_manipulation": "general image-editing / splicing detection"}


@dataclass
class Prediction:
    label: str; real_prob: float; fake_prob: float          # label: REAL | FAKE | UNCERTAIN; probabilities are temperature-calibrated
    face_rgb: np.ndarray                                    # the exact S x S RGB image that was fed to the network
    box: tuple | None = None                                # face box (face-crop models only)
    cam: np.ndarray | None = None; overlay: np.ndarray | None = None
    raw_fake_prob: float = float("nan")                     # plain softmax output before calibration
    in_domain: bool = True; reasons: list = field(default_factory=list)   # why the answer is UNCERTAIN / which limits apply


class Detector:
    def __init__(self, source: str | None = None):
        from . import registry
        try:
            self.model, self.meta, self.source = registry.load_champion(config.DEVICE, source)
        except FileNotFoundError as e:
            raise ModelNotFoundError(str(e))
        self.device = config.DEVICE
        self.size = int(self.meta.get("img_size", config.IMG_SIZE)); self.mode = self.meta.get("preprocess", "whole_image")
        self.mean, self.std = tuple(self.meta.get("mean", config.MEAN)), tuple(self.meta.get("std", config.STD))
        self.arch = self.meta.get("arch", "unknown")
        self.resize_mode = self.meta.get("resize_mode", "center_crop")
        cal, dec = self.meta.get("calibration") or {}, self.meta.get("decision") or {}
        self.temperature = float(cal.get("temperature", 1.0))
        self.t_real, self.t_fake = float(dec.get("t_real", 0.5)), float(dec.get("t_fake", 0.5))        # equal thresholds = no UNCERTAIN band
        self.domain = self.meta.get("domain") or {}
        self.tta = bool(self.meta.get("tta", False))
        self.cam = GradCAM(self.model)
        self._slots = threading.BoundedSemaphore(max(1, config.MAX_CONCURRENT_INFERENCE)); self._cam_lock = threading.Lock()   # hooks hold state: one CAM at a time

    def _z(self, x) -> float:
        """z = logit(FAKE) - logit(REAL), optionally averaged with the horizontally flipped input (test-time augmentation)."""
        with self._slots, torch.inference_mode():
            x = x.to(self.device); o = self.model(x)
            if self.tta:
                o = (o + self.model(torch.flip(x, dims=[3]))) / 2
            return float(o[0, 1] - o[0, 0])

    def check_domain(self, bgr: np.ndarray) -> list[str]:
        """Reasons why this input lies outside what the model was validated on (empty list = inside the validated domain)."""
        h, w = bgr.shape[:2]; why = []
        lo, hi = int(self.domain.get("min_side", 16)), self.domain.get("max_side")
        if config.DOMAIN_MAX_SIDE is not None:
            hi = int(config.DOMAIN_MAX_SIDE) or None
        if min(h, w) < lo:
            why.append(f"The image is very small ({w}x{h}px); the model was validated on images of at least {lo}px.")
        if hi and max(h, w) > int(hi):
            why.append(f"The image is {w}x{h}px, far larger than the {self.domain.get('validated_resolution', 'training')} images this model was validated on (up to {hi}px); "
                       "its accuracy on large photographs has not been verified.")
        if float(bgr.std()) < 2.0:
            why.append("The image is almost uniform (no visual content to analyse).")
        return why

    def predict_face(self, rgb: np.ndarray, with_cam: bool = True, box=None) -> Prediction:
        """`rgb` must already be size x size (use prepare()). Name kept for backwards compatibility."""
        x = pp.to_tensor(rgb, self.mean, self.std)                                   # [1, 3, S, S]
        z = self._z(x); pf = float(apply_temperature(z, self.temperature)); raw = float(apply_temperature(z, 1.0))
        pred = Prediction(decide(pf, self.t_real, self.t_fake), 1 - pf, pf, rgb, box, raw_fake_prob=raw)
        if with_cam:
            with self._cam_lock, torch.enable_grad():
                pred.cam = self.cam(pp.to_tensor(rgb, self.mean, self.std), class_idx=int(pf >= 0.5))   # explains the class the model leans towards
            pred.overlay = overlay(rgb, pred.cam)
        return pred

    predict_rgb = predict_face

    def prepare(self, bgr: np.ndarray):
        """Apply this model's training-time preprocessing. Returns (rgb S x S, face_box|None, n_faces|None)."""
        if self.mode == "face_crop":
            face, box, n = pp.detect_face_info(bgr)
            if face is None:
                raise ValueError("No face detected (this model expects a face crop).")
            return pp.bgr_to_rgb(pp.resize_to(face, self.size)), box, n
        return pp.prepare_whole(bgr, self.size, self.resize_mode), None, None

    def predict_bgr(self, bgr: np.ndarray, with_cam: bool = True) -> Prediction:
        """Full pipeline for a decoded image: preprocess, calibrated scores, REAL/FAKE/UNCERTAIN, domain check. Out-of-domain inputs are never forced into a class."""
        rgb, box, _ = self.prepare(bgr); pred = self.predict_face(rgb, with_cam, box)
        pred.reasons = self.check_domain(bgr); pred.in_domain = not pred.reasons
        if pred.reasons:
            pred.label = "UNCERTAIN"
        return pred

    def predict_image_bytes(self, data: bytes, with_cam=True) -> Prediction:
        return self.predict_bgr(pp.decode_image_bytes(data), with_cam)
