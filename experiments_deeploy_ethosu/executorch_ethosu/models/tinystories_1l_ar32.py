import torch
import torch.nn as nn
import torch.nn.functional as F

class DecoderARBlock(nn.Module):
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

    def forward(self, x, k_cache, v_cache):
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k_new = self.k_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v_new = self.v_proj(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = torch.cat([k_cache, k_new], dim=2)
        v = torch.cat([v_cache, v_new], dim=2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        x = x + self.ff2(F.relu(self.ff1(h2)))
        return x, k, v

ModelUnderTest = DecoderARBlock(256, 4, 1024).eval()
ModelInputs = (torch.randn(1, 1, 256), torch.randn(1, 4, 32, 64), torch.randn(1, 4, 32, 64))
