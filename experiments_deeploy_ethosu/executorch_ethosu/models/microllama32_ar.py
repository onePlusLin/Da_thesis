import sys
sys.path.insert(0, "/tmp/et_models")
import torch, torch.nn as nn
from microllama_common import MicroLlamaBlock

class MicroLlamaAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([MicroLlamaBlock(64, 16, 192) for _ in range(2)])
    def forward(self, x, k0, v0, k1, v1):
        x, nk0, nv0 = self.layers[0](x, k0, v0)
        x, nk1, nv1 = self.layers[1](x, k1, v1)
        return x, nk0, nv0, nk1, nv1

ModelUnderTest = MicroLlamaAR().eval()
ModelInputs = (
    torch.randn(1, 1, 64),
    torch.randn(1, 16, 32, 4), torch.randn(1, 16, 32, 4),
    torch.randn(1, 16, 32, 4), torch.randn(1, 16, 32, 4),
)
