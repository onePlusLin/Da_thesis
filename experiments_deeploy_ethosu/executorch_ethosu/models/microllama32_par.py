import sys
sys.path.insert(0, "/tmp/et_models")
import torch, torch.nn as nn
from microllama_common import MicroLlamaBlock

class MicroLlamaPar(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([MicroLlamaBlock(64, 16, 192) for _ in range(2)])
    def forward(self, x):
        for l in self.layers:
            x, _, _ = l(x)
        return x

ModelUnderTest = MicroLlamaPar().eval()
ModelInputs = (torch.randn(1, 32, 64),)
