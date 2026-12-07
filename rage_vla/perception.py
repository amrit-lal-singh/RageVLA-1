"""Perception adapters on frozen DINOv3 ViT-B/16 for RAGE-VLA (agentview Head3 + WristNet)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from .dit import N_OBJ
from .symmetry import kind

S_CELL = 8.0
WRIST_IN_DIM = 768
WRIST_NC = 36
DEFAULT_DINO = "facebook/dinov3-vitb16-pretrain-lvd1689m"


class Res(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1)
        self.b = nn.Conv2d(c, c, 3, padding=1)
        self.n = nn.GroupNorm(8, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.b(F.gelu(self.a(F.gelu(self.n(x)))))


class Head3(nn.Module):
    """Agentview CenterNet-style 3D object + gripper head (32x32 grid, 8 px cells)."""

    def __init__(self, k: int, nl: int, d: int = 768, pc: int = 96, c1: int = 128, c2: int = 64):
        super().__init__()
        self.norm = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(nl)])
        self.proj = nn.ModuleList([nn.Conv2d(d, pc, 1) for _ in range(nl)])
        self.fuse = nn.Conv2d(pc * nl, c1, 1)
        self.b1 = nn.Sequential(*[Res(c1) for _ in range(4)])
        self.up = nn.Conv2d(c1, c2, 3, padding=1)
        self.skip = nn.Conv2d(pc, c2, 1)
        self.b2 = nn.Sequential(*[Res(c2) for _ in range(2)])
        self.out_n = nn.GroupNorm(8, c2)
        self.hm = nn.Conv2d(c2, k, 1)
        self.off = nn.Conv2d(c2, 2, 1)
        self.yaw = nn.Conv2d(c2, 2, 1)
        self.z = nn.Conv2d(c2, 1, 1)

    def forward(self, fs: list[torch.Tensor]):
        p = [pr(n(f.float())) for f, n, pr in zip(fs, self.norm, self.proj)]
        h = self.b1(self.fuse(torch.cat(p, 1)))
        h = self.up(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)) + self.skip(
            F.interpolate(p[0], scale_factor=2, mode="bilinear", align_corners=False)
        )
        h = F.gelu(self.out_n(self.b2(h)))
        return self.hm(h), self.off(h), self.yaw(h), self.z(h)


class WristNet(nn.Module):
    """Wrist-view bottleneck encoder (256 patch tokens -> 8x32 bottleneck)."""

    def __init__(self, nq: int = 8, dq: int = 32, d: int = 256, hires: bool = False):
        super().__init__()
        self.hires = hires
        self.inp = nn.Linear(WRIST_IN_DIM, d)
        self.pos = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        enc_layer = lambda: nn.TransformerEncoderLayer(
            d, 4, 2 * d, 0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        dec_layer = lambda: nn.TransformerDecoderLayer(
            d, 4, 2 * d, 0.0, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(enc_layer(), 2, enable_nested_tensor=False)
        self.q = nn.Parameter(torch.randn(1, nq, d) * 0.02)
        self.pool = nn.TransformerDecoder(dec_layer(), 2)
        self.to_b = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dq), nn.LayerNorm(dq))
        self.from_b = nn.Linear(dq, d)
        self.bpos = nn.Parameter(torch.randn(1, nq, d) * 0.02)
        self.dq = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        self.dec = nn.TransformerDecoder(dec_layer(), 2)
        self.out_n = nn.LayerNorm(d)
        self.cls = nn.Linear(d, WRIST_NC)
        self.dep = nn.Linear(d, 1)
        if hires:
            self.up = nn.Sequential(
                nn.ConvTranspose2d(d, 96, 2, 2),
                nn.GELU(),
                nn.ConvTranspose2d(96, 48, 2, 2),
                nn.GELU(),
                nn.Conv2d(48, 1, 3, padding=1),
            )

    def encode(self, tok: torch.Tensor) -> torch.Tensor:
        return self.to_b(self.pool(self.q.expand(len(tok), -1, -1), self.enc(self.inp(tok) + self.pos)))

    def forward(self, tok: torch.Tensor):
        z = self.encode(tok)
        h = self.out_n(self.dec(self.dq.expand(len(z), -1, -1), self.from_b(z) + self.bpos))
        hi = self.up(h.transpose(1, 2).reshape(len(h), -1, 16, 16))[:, 0] if self.hires else None
        return self.cls(h), self.dep(h)[..., 0], hi


@torch.no_grad()
def decode_peaks(out, thr: float = 0.3, max_obj: int = N_OBJ):
    """Decode Head3 outputs into top-scoring peaks [b, cls, u, v, score, ang, z] and slot ranks."""
    hm, off, yaw, z = out
    p = torch.sigmoid(hm.float())
    mp = F.max_pool2d(p, 3, 1, 1)
    pk = ((p == mp) & (p > thr)).nonzero()
    b, c, y, x = pk.unbind(1)
    sc = p[b, c, y, x]
    u = (x + off[b, 0, y, x].float()) * S_CELL
    v = (y + off[b, 1, y, x].float()) * S_CELL
    ang = torch.atan2(yaw[b, 0, y, x].float(), yaw[b, 1, y, x].float())
    zz = z[b, 0, y, x].float()

    P = torch.stack([b.float(), c.float(), u, v, sc, ang, zz], 1)
    i1 = torch.sort(-sc, stable=True).indices
    i2 = torch.sort(b[i1], stable=True).indices
    order = i1[i2]
    P = P[order]
    bb = b[order]

    cnt = torch.bincount(bb, minlength=len(hm))
    start = torch.cumsum(cnt, 0) - cnt
    rank = torch.arange(len(bb), device=bb.device) - start[bb]
    keep = rank < max_obj
    return P[keep].cpu().numpy(), rank[keep].cpu().numpy()


class TokenBuilder3:
    """Shared DINOv3 perception pipeline for agentview objects and wrist bottleneck tokens."""

    def __init__(
        self,
        agent_ckpt: str,
        wrist_ckpt: str,
        dino: str = DEFAULT_DINO,
        dev: str = "cuda",
        thr: float = 0.3,
    ):
        self.dev = dev
        self.thr = thr
        dtype = torch.float16 if str(dev).startswith("cuda") else torch.float32
        self.dtype = dtype

        self.dino = AutoModel.from_pretrained(dino).to(dev).to(dtype).eval()
        self.nreg = 1 + getattr(self.dino.config, "num_register_tokens", 0)
        self.D = self.dino.config.hidden_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

        ca = torch.load(agent_ckpt, map_location=dev, weights_only=False)
        self.classes = ca["classes"]
        self.layers = [int(x) for x in ca["args"]["layers"].split(",")]
        self.head = Head3(len(self.classes) + 1, len(self.layers), self.D).to(dev).eval()
        self.head.load_state_dict(ca["state"])
        self.ykind = np.array([{"round": 0, "two_fold": 1, "asymmetric": 2}[kind(n)] for n in self.classes] + [1])

        cw = torch.load(wrist_ckpt, map_location=dev, weights_only=False)
        wa = cw["args"]
        self.wnet = WristNet(wa["nq"], wa["dq"], wa["d"], wa.get("hires", False)).to(dev).eval()
        self.wnet.load_state_dict(cw["state"])

    def _hidden(self, x: torch.Tensor):
        x = ((x.permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std).to(self.dtype)
        return self.dino(pixel_values=x, output_hidden_states=True).hidden_states

    @torch.inference_mode()
    def objects_fast(self, imgs, K, c2w, base, bs: int = 64):
        if not torch.is_tensor(imgs):
            imgs = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev)
        B = len(imgs)
        K = np.broadcast_to(np.asarray(K, np.float64), (B, 3, 3))
        c2w = np.broadcast_to(np.asarray(c2w, np.float64), (B, 4, 4))
        base = np.broadcast_to(np.asarray(base, np.float64), (B, 3))
        cls = np.full((B, N_OBJ), -1, np.int64)
        feat = np.zeros((B, N_OBJ, 6), np.float32)

        Ps, Rs = [], []
        use_amp = str(self.dev).startswith("cuda")
        for s in range(0, B, bs):
            hs = self._hidden(imgs[s : s + bs])
            n = len(hs[0])
            fs = [hs[l][:, self.nreg :].transpose(1, 2).reshape(n, self.D, 16, 16) for l in self.layers]
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out = self.head(fs)
            P, r = decode_peaks(out, self.thr, N_OBJ)
            P[:, 0] += s
            Ps.append(P)
            Rs.append(r)

        P = np.concatenate(Ps)
        rk = np.concatenate(Rs)
        if len(P) == 0:
            return cls, feat

        b = P[:, 0].astype(np.int64)
        c = P[:, 1].astype(np.int64)
        u = P[:, 2].astype(np.float64)
        v = P[:, 3].astype(np.float64)
        zz = P[:, 6].astype(np.float64)

        d = np.einsum("mj,mij->mi", np.stack([u, v, np.ones_like(u)], 1), np.linalg.inv(K)[b])
        dw = np.einsum("mj,mij->mi", d, c2w[b, :3, :3])
        o = c2w[b, :3, 3]
        w = o + dw * ((zz - o[:, 2]) / dw[:, 2])[:, None] - base[b]

        rnd = self.ykind[c] == 0
        sn = np.where(rnd, 0.0, np.sin(P[:, 5]))
        cs = np.where(rnd, 1.0, np.cos(P[:, 5]))
        cls[b, rk] = c
        feat[b, rk] = np.concatenate([w, sn[:, None], cs[:, None], P[:, 4:5]], 1)
        return cls, feat

    @torch.inference_mode()
    def wrist_fast(self, imgs, bs: int = 128) -> torch.Tensor:
        if not torch.is_tensor(imgs):
            imgs = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev)
        out = []
        use_amp = str(self.dev).startswith("cuda")
        for s in range(0, len(imgs), bs):
            x = ((imgs[s : s + bs].permute(0, 3, 1, 2).float() / 255.0 - self.mean) / self.std).to(self.dtype)
            tok = self.dino(pixel_values=x).last_hidden_state[:, self.nreg :].float()
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out.append(self.wnet.encode(tok).float())
        return torch.cat(out)
