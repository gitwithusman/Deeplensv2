"""Execute real forward passes and print every tensor shape (used in docs/VIVA.md)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch, config
from deeplens.model import build_model, trace_shapes

if __name__ == "__main__":
    for arch in config.ARCHS:
        m = build_model(arch, pretrained=False); n = sum(p.numel() for p in m.parameters())
        s = trace_shapes(m, batch=32, size=224)
        print(f"{arch:20s} params={n/1e6:5.2f}M  input {s['input']} -> features {s['features']} -> pooled {s['pooled']} -> logits {s['logits']}")
    m.eval(); x = torch.randn(32, 3, 224, 224)
    with torch.no_grad(): p = torch.softmax(m(x), 1)
    print("softmax rows sum to 1:", bool(torch.allclose(p.sum(1), torch.ones(32), atol=1e-5)), "| probs shape", list(p.shape))
