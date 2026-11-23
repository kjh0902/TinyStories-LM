import math

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        f = x.float()
        return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.hq, self.hkv, self.dh = cfg["query_heads"], cfg["kv_heads"], cfg["head_dim"]
        assert self.hq * self.dh == cfg["dim"] and self.hq % self.hkv == 0
        self.q = nn.Linear(cfg["dim"], self.hq * self.dh, bias=False)
        self.k = nn.Linear(cfg["dim"], self.hkv * self.dh, bias=False)
        self.v = nn.Linear(cfg["dim"], self.hkv * self.dh, bias=False)
        self.out = nn.Linear(cfg["dim"], cfg["dim"], bias=False)

    def forward(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q(x).view(b, t, self.hq, self.dh).transpose(1, 2)
        k = self.k(x).view(b, t, self.hkv, self.dh).transpose(1, 2)
        v = self.v(x).view(b, t, self.hkv, self.dh).transpose(1, 2)
        c, s = cos.to(q.dtype), sin.to(q.dtype)
        qrot = torch.cat((-q[..., self.dh // 2:], q[..., :self.dh // 2]), dim=-1)
        krot = torch.cat((-k[..., self.dh // 2:], k[..., :self.dh // 2]), dim=-1)
        q, k = q * c + qrot * s, k * c + krot * s
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True, enable_gqa=True)
        return self.out(y.transpose(1, 2).reshape(b, t, self.hq * self.dh))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.gate = nn.Linear(cfg["dim"], cfg["ffn_dim"], bias=False)
        self.up = nn.Linear(cfg["dim"], cfg["ffn_dim"], bias=False)
        self.down = nn.Linear(cfg["ffn_dim"], cfg["dim"], bias=False)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        f = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(f)) * self.up(f))


class LanguageModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embedding = nn.Embedding(cfg["vocab_size"], cfg["dim"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["layers"])])
        self.norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.head = nn.Linear(cfg["dim"], cfg["vocab_size"], bias=False)
        self.head.weight = self.embedding.weight
        self.recurrence = False
        freq = 1.0 / cfg["rope_theta"] ** (torch.arange(0, cfg["head_dim"], 2).float() / cfg["head_dim"])
        angles = torch.outer(torch.arange(cfg["context"]).float(), freq)
        angles = torch.cat((angles, angles), dim=-1)[None, None]
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)
        nn.init.normal_(self.embedding.weight, std=0.02)
        for block in self.blocks:
            for module in block.modules():
                if isinstance(module, nn.Linear):
                    std = 0.02 / math.sqrt(2 * (cfg["layers"] + 2)) if module in (block.attn.out, block.down) else 0.02
                    nn.init.normal_(module.weight, std=std)

    def forward(self, ids):
        x = self.embedding(ids)
        c, s = self.rope_cos[:, :, :ids.size(1)], self.rope_sin[:, :, :ids.size(1)]
        for i, block in enumerate(self.blocks):
            x = block(x, c, s)
            if self.recurrence and i == 7:
                x = self.blocks[6](x, c, s)
                x = self.blocks[7](x, c, s)
        return self.head(self.norm(x))
