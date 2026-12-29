import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight

class MicroLlamaBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=16, d_ff=192):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5
        self.norm1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x, k_cache=None, v_cache=None):
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.wq(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(h).reshape(B, S, self.n_heads, self.d_head).transpose(1, 2)
        if k_cache is not None:
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
        x = x + self.wo(out)
        h2 = self.norm2(x)
        # SwiGLU with Hardswish (matching Deeploy microLlama)
        ff = self.w2(F.hardswish(self.w1(h2)) * self.w3(h2))
        x = x + ff
        return x, k, v
