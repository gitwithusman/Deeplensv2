"""DeepLensNet: a CNN backbone (transfer learning) + a 2-class head (REAL=0, FAKE=1).

Tensor shapes for a batch of B RGB images of size S x S (verified by scripts/verify_shapes.py):
    input    [B, 3, S, S]      float32, normalised
    features [B, C, h, w]      C = 512 (resnet18) | 576 (mobilenet_v3_small) | 1280 (efficientnet_b0), h = w = S/32
    pooled   [B, C]            global average pooling over h x w
    logits   [B, 2]            raw class scores; softmax(logits) -> [P(REAL), P(FAKE)]
"""
from __future__ import annotations
import logging
import torch
import torch.nn as nn
from torchvision import models
import config

log = logging.getLogger("deeplens.model")


# ImageNet weights are fetched from timm's GitHub release assets (hash-checked by torch.hub) and mapped onto the torchvision backbones
# below, because download.pytorch.org is not reachable everywhere. `_map_timm` proves shape-for-shape agreement before anything is loaded;
# scripts/audit_pipeline.py documents the numerical equivalence check against the original timm models.
_GH = "https://github.com/huggingface/pytorch-image-models/releases/download/"
PRETRAINED_URLS = {"resnet18": _GH + "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth",
                   "mobilenet_v3_small": _GH + "v0.1-weights/mobilenetv3_small_100_lamb-266a294c.pth",
                   "efficientnet_b0": _GH + "v0.1-weights/efficientnet_b0_ra-3dd342df.pth"}
_BN_EPS = {"resnet18": 1e-5, "mobilenet_v3_small": 1e-5, "efficientnet_b0": 1e-5}          # eps the weights were trained with
_HEAD_PREFIX = {"resnet18": ("fc.",), "mobilenet_v3_small": ("classifier.", "conv_head."), "efficientnet_b0": ("classifier.",)}   # ImageNet heads are not used
# (efficientnet: timm keeps the final 1x1 conv + BN outside its blocks while torchvision puts them in `features`, so they are kept here)


def _map_timm(src: dict, features: nn.Module, arch: str) -> dict:
    """Map a timm state dict onto `features` by order and shape (identical layer order in both implementations). Raises on any mismatch."""
    s = [(k, v) for k, v in src.items() if not k.startswith(_HEAD_PREFIX[arch]) and not k.endswith("num_batches_tracked")]
    t = [(k, v) for k, v in features.state_dict().items() if not k.endswith("num_batches_tracked")]
    if len(s) != len(t) or any(a[1].shape != b[1].shape for a, b in zip(s, t)):
        raise ValueError(f"pretrained layout mismatch ({len(s)} vs {len(t)} tensors)")
    return {tk: sv for (tk, _), (_, sv) in zip(t, s)}


def _load_pretrained(arch: str, features: nn.Module) -> bool:
    url = PRETRAINED_URLS.get(arch)
    if not url:
        return False
    sd = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True, file_name=url.rsplit("/", 1)[1], weights_only=True)
    features.load_state_dict(_map_timm(sd, features, arch), strict=True)
    for m in features.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eps = _BN_EPS[arch]
    return True


def _backbone(arch: str, pretrained: bool):
    """Returns (feature_extractor, out_channels, pretrained_loaded)."""
    if arch not in config.ARCHS:
        raise ValueError(f"Unknown architecture '{arch}'. Choose one of {config.ARCHS}.")
    m = {"resnet18": models.resnet18, "mobilenet_v3_small": models.mobilenet_v3_small, "efficientnet_b0": models.efficientnet_b0}[arch](weights=None)
    feats, ch = ((nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4), 512) if arch == "resnet18"
                 else (m.features, 576 if arch == "mobilenet_v3_small" else 1280))
    loaded = False
    if pretrained:
        try:
            loaded = _load_pretrained(arch, feats)
        except Exception as e:      # no internet / hash or layout mismatch: fall back to random init and say so (logged to MLflow as pretrained_loaded)
            log.warning("Pretrained weights for %s unavailable (%s: %s). Using random initialisation.", arch, type(e).__name__, str(e)[:100])
    return feats, ch, loaded


class DeepLensNet(nn.Module):
    def __init__(self, arch: str = config.DEFAULT_ARCH, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.arch = arch
        self.features, channels, self.pretrained_loaded = _backbone(arch, pretrained)   # feature extraction layers
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(channels, 2))  # classification head -> 2 logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B,3,S,S] -> [B,2]
        f = self.features(x)
        return self.classifier(torch.flatten(self.pool(f), 1))


def build_model(arch: str = config.DEFAULT_ARCH, pretrained: bool = True, dropout: float = 0.3) -> DeepLensNet:
    return DeepLensNet(arch, pretrained, dropout)


def trace_shapes(model: DeepLensNet, batch: int = 4, size: int = config.IMG_SIZE) -> dict:
    """Run one real forward pass and report every intermediate tensor shape."""
    model.eval()
    with torch.no_grad():
        x = torch.zeros(batch, 3, size, size); f = model.features(x); p = torch.flatten(model.pool(f), 1); z = model.classifier(p)
    return {"input": list(x.shape), "features": list(f.shape), "pooled": list(p.shape), "logits": list(z.shape)}


def save_checkpoint(model: DeepLensNet, path, meta: dict):
    torch.save({"state_dict": model.state_dict(), "meta": meta}, str(path))


def load_checkpoint(path=config.BEST_CKPT, device=config.DEVICE):
    ck = torch.load(str(path), map_location=device, weights_only=False)
    m = ck["meta"]
    net = build_model(m.get("arch", config.DEFAULT_ARCH), pretrained=False, dropout=m.get("dropout", 0.3))
    net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), m
