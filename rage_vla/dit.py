"""Flow-matching Diffusion Transformer (DiT2) for RAGE-VLA (s1 and n1)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLS = 34       # 33 object classes + gripper
N_OBJ = 16       # max object slots
N_WRIST = 8      # wrist bottleneck tokens
D_WRIST = 32
D_PROP = 8       # eef pos (3) + axis-angle (3) + gripper fingers (2)
D_ACT = 7        # delta-eef (6) + gripper (1)
H = 20           # action chunk horizon (first 10 executed per replan)
D_CLIP = 512

PRESETS2 = {
    "512x20": (512, 20, 8, 4),   # n1 (~101M DiT)
    "512x18": (512, 18, 8, 4),
    "512x14": (512, 14, 8, 2),
    "384x12": (384, 12, 6, 2),   # s1 (~35M DiT)
    "256x16": (256, 16, 4, 2),
}


def fourier(x: torch.Tensor, n: int = 8) -> torch.Tensor:
    """Encode 3D coordinates (..., 3) into octave sin/cos features (..., 3*2*n)."""
    f = (2.0 ** torch.arange(n, device=x.device, dtype=x.dtype)) * math.pi
    a = x.unsqueeze(-1) * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


def mod(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class Attn(nn.Module):
    def __init__(self, d: int, heads: int, cross: bool = False):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.qn = nn.LayerNorm(d // heads)
        self.kn = nn.LayerNorm(d // heads)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, d = x.shape
        q = self.q(x).view(B, L, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q), self.kn(k)
        am = None if mask is None else mask[:, None, None, :]
        return self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(B, L, d))


class BlockS(nn.Module):
    """DiT block with adaLN-single (shared modulation + learned per-block offset)."""

    def __init__(self, d: int, heads: int, ratio: int = 4):
        super().__init__()
        ln = lambda: nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.n1, self.n2, self.n3 = ln(), ln(), ln()
        self.sa = Attn(d, heads)
        self.ca = Attn(d, heads, True)
        self.mlp = nn.Sequential(
            nn.Linear(d, ratio * d),
            nn.GELU(approximate="tanh"),
            nn.Linear(ratio * d, d),
        )
        self.table = nn.Parameter(torch.zeros(9 * d))

    def forward(self, x: torch.Tensor, m: torch.Tensor, ctx: torch.Tensor, cmask: torch.Tensor) -> torch.Tensor:
        a1, b1, g1, a2, b2, g2, a3, b3, g3 = (m + self.table).chunk(9, -1)
        h = mod(self.n1(x), a1, b1)
        x = x + g1.unsqueeze(1) * self.sa(h, h)
        h = mod(self.n2(x), a2, b2)
        x = x + g2.unsqueeze(1) * self.ca(h, ctx, cmask)
        h = mod(self.n3(x), a3, b3)
        return x + g3.unsqueeze(1) * self.mlp(h)


class CtxLayer(nn.Module):
    """Pre-norm self-attention layer for mixing context tokens before DiT cross-attention."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.a = Attn(d, heads)
        self.mlp = nn.Sequential(
            nn.Linear(d, 4 * d),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * d, d),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.n1(x)
        x = x + self.a(h, h, mask)
        return x + self.mlp(self.n2(x))


class DiT2(nn.Module):
    def __init__(self, d: int = 512, depth: int = 20, heads: int = 8, ctx_layers: int = 4, horizon: int = H):
        super().__init__()
        self.d = d
        self.H = horizon
        self.cls_emb = nn.Embedding(N_CLS, d)
        self.obj_mlp = nn.Sequential(nn.Linear(3 * 2 * 8 + 3, d), nn.GELU(), nn.Linear(d, d))
        self.wrist_in = nn.Linear(D_WRIST, d)
        self.wrist_pos = nn.Parameter(torch.randn(1, N_WRIST, d) * 0.02)
        self.prop_in = nn.Sequential(nn.Linear(D_PROP, d), nn.GELU(), nn.Linear(d, d))
        self.img_n, self.txt_n = nn.LayerNorm(D_CLIP), nn.LayerNorm(D_CLIP)
        self.img_in, self.txt_in = nn.Linear(D_CLIP, d), nn.Linear(D_CLIP, d)
        self.type_emb = nn.Parameter(torch.randn(5, d) * 0.02)
        self.ctx = nn.ModuleList([CtxLayer(d, heads) for _ in range(ctx_layers)])
        self.ctx_n = nn.LayerNorm(d)
        self.act_in = nn.Linear(D_ACT, d)
        self.act_pos = nn.Parameter(torch.randn(1, self.H, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([BlockS(d, heads) for _ in range(depth)])
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 9 * d))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)
        self.out_n = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.out_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, D_ACT)
        for m in (self.out_ada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def context(self, b: dict, drop: dict | None = None):
        B = len(b["prop"])
        dev = b["prop"].device
        mo = b["obj_cls"] >= 0
        o = (
            self.cls_emb(b["obj_cls"].clamp(min=0))
            + self.obj_mlp(torch.cat([fourier(b["obj_feat"][..., :3]), b["obj_feat"][..., 3:]], -1))
            + self.type_emb[0]
        )
        w = self.wrist_in(b["wrist"]) + self.wrist_pos + self.type_emb[1]
        p = (self.prop_in(b["prop"]) + self.type_emb[2]).unsqueeze(1)
        im = (self.img_in(self.img_n(b["img"])) + self.type_emb[3]).unsqueeze(1)
        tx = (self.txt_in(self.txt_n(b["txt"])) + self.type_emb[4]).unsqueeze(1)

        one = lambda: torch.ones(B, 1, dtype=torch.bool, device=dev)
        mw = torch.ones(B, N_WRIST, dtype=torch.bool, device=dev)
        mi, mt = one(), one()
        if drop is not None:
            mo = mo & ~drop["obj"][:, None]
            mw = mw & ~drop["wrist"][:, None]
            mi = mi & ~drop["img"][:, None]
            mt = mt & ~drop["txt"][:, None]

        x = torch.cat([o, w, p, im, tx], 1)
        m = torch.cat([mo, mw, one(), mi, mt], 1)
        for l in self.ctx:
            x = l(x, m)
        return self.ctx_n(x), m

    def temb(self, tau: torch.Tensor) -> torch.Tensor:
        f = torch.exp(-math.log(10000) * torch.arange(128, device=tau.device) / 128)
        a = (tau[:, None] * 1000) * f
        return self.t_mlp(torch.cat([a.sin(), a.cos()], -1))

    def forward(self, x: torch.Tensor, tau: torch.Tensor, ctx: torch.Tensor, cmask: torch.Tensor) -> torch.Tensor:
        h = self.act_in(x) + self.act_pos
        c = self.temb(tau)
        m = self.ada(c)
        for blk in self.blocks:
            h = blk(h, m, ctx, cmask)
        sh, sc = self.out_ada(c).chunk(2, -1)
        return self.out(mod(self.out_n(h), sh, sc))

    @torch.no_grad()
    def sample(self, b: dict, steps: int = 10, noise: torch.Tensor | None = None) -> torch.Tensor:
        ctx, m = self.context(b)
        B = len(b["prop"])
        x = torch.randn(B, self.H, D_ACT, device=ctx.device) if noise is None else noise
        for i in range(steps):
            tau = torch.full((B,), i / steps, device=x.device)
            x = x + self(x, tau, ctx, m) / steps
        return x


def build2(preset: str = "512x20", **kw) -> DiT2:
    d, L, h, c = PRESETS2[preset]
    return DiT2(
        kw.get("d", d),
        kw.get("depth", L),
        kw.get("heads", h),
        kw.get("ctx_layers", c),
        kw.get("horizon", H),
    )
