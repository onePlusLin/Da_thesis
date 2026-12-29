import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerBlock(nn.Module):
    def __init__(self, d_model=256, n_heads=4, d_ff=1024):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        x = x + self.ff2(F.relu(self.ff1(h2)))
        return x

class MiniViT4L(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([TransformerBlock(256, 4, 1024) for _ in range(4)])
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return x

ModelUnderTest = MiniViT4L().eval()
ModelInputs = (torch.randn(1, 64, 256),)
