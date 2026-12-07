#!/usr/bin/env python3
"""Wrist-module training v4: DINOv3 ViT-B/16 on the NATIVE 256 wrist render (img256.npy), images in RAM, time budget, best_val/best_test/best_train/ep/last checkpoints.
Model = WristNet of v3 unchanged except the input projection (768 -> d).

OLD DOCSTRING (v3):
Wrist-module training v3 (data = pack_both from scripts/prep: 256-px render resized to 224, per-cell labels + 64x64 depth).
CHANGE vs train_wrist2: --depth-mask all (default) trains depth on EVERY valid surface incl. the gripper fingers and the held / near-gripper object (dmask_all / mask64_all);
--depth-mask strict reproduces the old masking. Validation always also reports depth on the old strict cells (comparable to v2) and separately on gripper blocks and near-gripper (held) blocks.
frozen DINOv2-small -> trained encoder -> attention pooling -> BOTTLENECK (nq x dq) -> decoder -> per-cell class + depth [+ optional 4x4 sub-cell depth = 64x64 map].
Images are memory-mapped from disk (prefetch thread); labels live on the GPU.  Logged: runs/wrist_2_<name>/metrics.csv, summary.json, curves.png.
Usage: train_wrist3.py --name e3_all --d 256 --nq 8 --dq 32 --hires --epochs 30  (--depth-mask strict for the old masking)
Old usage: train_wrist2.py --name e0_main --d 256 --nq 8 --dq 32 --epochs 12 [--hires]"""
import argparse, hashlib, json, math, os, queue, sys, threading, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]; PK = ROOT / "outputs" / "wrist_data" / "pack_both"; NC = 36
sys.path.insert(0, str(Path(__file__).parent)); import wb


class WristNet(nn.Module):
    def __init__(s, nq=8, dq=32, d=256, hires=False):
        super().__init__(); s.hires = hires
        s.inp = nn.Linear(IN_DIM, d); s.pos = nn.Parameter(torch.randn(1, 256, d) * 0.02)
        L = lambda: nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True, activation="gelu")
        D = lambda: nn.TransformerDecoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(L(), 2, enable_nested_tensor=False)
        s.q = nn.Parameter(torch.randn(1, nq, d) * 0.02); s.pool = nn.TransformerDecoder(D(), 2)
        s.to_b = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dq), nn.LayerNorm(dq)); s.from_b = nn.Linear(dq, d); s.bpos = nn.Parameter(torch.randn(1, nq, d) * 0.02)
        s.dq = nn.Parameter(torch.randn(1, 256, d) * 0.02); s.dec = nn.TransformerDecoder(D(), 2)
        s.out_n = nn.LayerNorm(d); s.cls = nn.Linear(d, NC); s.dep = nn.Linear(d, 1)
        if hires:   # every 16x16 cell is refined into a 4x4 block of depths -> 64x64 map (two x2 up-convolutions, then a 3x3 conv)
            s.up = nn.Sequential(nn.ConvTranspose2d(d, 96, 2, 2), nn.GELU(), nn.ConvTranspose2d(96, 48, 2, 2), nn.GELU(), nn.Conv2d(48, 1, 3, padding=1))
    def encode(s, tok):                       # (B,256,384) DINOv2 patch tokens -> (B,nq,dq) bottleneck: what the DiT consumes
        return s.to_b(s.pool(s.q.expand(len(tok), -1, -1), s.enc(s.inp(tok) + s.pos)))
    def forward(s, tok):
        z = s.encode(tok); h = s.out_n(s.dec(s.dq.expand(len(z), -1, -1), s.from_b(z) + s.bpos))
        hi = s.up(h.transpose(1, 2).reshape(len(h), -1, 16, 16))[:, 0] if s.hires else None
        return s.cls(h), s.dep(h)[..., 0], hi     # (B,256,NC), (B,256) log-depth, (B,64,64) log-depth or None


IN_DIM = 768
DINO = "facebook/dinov3-vitb16-pretrain-lvd1689m"


class Backbone:
    def __init__(s, dev="cuda"):
        from transformers import AutoModel
        s.m = AutoModel.from_pretrained(DINO).to(dev).half().eval(); s.nreg = 1 + s.m.config.num_register_tokens
        s.f = torch.compile(lambda x: s.m(pixel_values=x).last_hidden_state)                     # frozen backbone, compiled
        s.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); s.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    @torch.no_grad()
    def __call__(s, x):                        # x (B,3,256,256) float 0-1, the NATIVE wrist render (no resize) -> (B,256,768) fp16 patch tokens (CLS + 4 registers dropped)
        with torch.no_grad(): return s.f(((x - s.mean) / s.std).half())[:, s.nreg:]


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2**20


LAB = ("cls", "pur", "dep", "dmask_all", "dmask", "dep64", "mask64_all", "mask64", "grip64", "near64")


def load_pack(p, n_max, margin):
    """images READ INTO RAM (not the page cache: nothing can evict them); labels in RAM in their compact on-disk dtypes, moved to the GPU per batch"""
    p = Path(p); mm = np.load(p / "img256.npy", mmap_mode="r"); N = len(mm) if not n_max else min(n_max, len(mm)); need = N * mm[0].nbytes / 2**30 + N * 27e3 / 2**30
    if mem_avail_gb() < need + margin: raise SystemExit(f"not enough RAM for {p.name}: need {need:.0f}+{margin:.0f} GB, available {mem_avail_gb():.0f} GB")
    img = np.empty((N,) + mm.shape[1:], np.uint8); t = time.time()
    for i in range(0, N, 4096):
        img[i:i + 4096] = mm[i:min(i + 4096, N)]
        if i % (4096 * 16) == 0: print(f"  RAM load {p.name}: {i}/{N} rows, {i * mm[0].nbytes / max(time.time() - t, 1e-3) / 1e6:.0f} MB/s", flush=True)
    L = {k: np.ascontiguousarray(np.load(p / f"{k}.npy", mmap_mode="r")[:N]) for k in LAB}; keys = json.load(open(p / "keys.json"))[:N]
    print(f"loaded {p.name}: {N} rows in {time.time() - t:.0f}s", flush=True); return img, L, keys


def main(a):
    dev = "cuda"; torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
    img, L, keys = load_pack(a.pack, a.max_frames, a.ram_margin_gb); N = len(img)
    tval = np.array([int(hashlib.md5(("|".join(k[:2])).encode()).hexdigest(), 16) % 20 == 0 for k in keys]); tr = np.nonzero(~tval)[0]
    vi = np.sort(np.random.RandomState(0).permutation(np.nonzero(tval)[0])[:a.val_frames]); tsub = np.sort(np.random.RandomState(1).permutation(tr)[:a.train_eval])
    T = load_pack(a.test_pack, 0, 1) if a.test_pack else None
    print(f"frames {N}: train {len(tr)}, val {int(tval.sum())} (eval on {len(vi)}), test {len(T[0]) if T else 0}", flush=True)
    cnt = np.bincount(L["cls"][tr[::7]].reshape(-1).astype(np.int64), minlength=NC).astype(np.float64) + 1; w = np.sqrt(cnt.sum() / cnt); w = torch.tensor(np.clip(w / w.mean(), 0.2, 8.0), dtype=torch.float32, device=dev)

    def lab(src, b):
        Lx = src[1]; g = lambda k: torch.from_numpy(Lx[k][b]).to(dev, non_blocking=True)
        d = dict(cls=g("cls").long().reshape(len(b), 256), pur=g("pur").reshape(len(b), 256), dep=g("dep").float().reshape(len(b), 256), msk=g("dmask_all" if a.depth_mask == "all" else "dmask").reshape(len(b), 256).bool(),
                 dep64=g("dep64").float(), msk64=g("mask64_all" if a.depth_mask == "all" else "mask64").bool(), smsk64=g("mask64").bool(), grip64=g("grip64").bool(), near64=g("near64").bool())
        d["logd"] = torch.log(d["dep"].clamp(0.02, 3.0)); d["logd64"] = torch.log(d["dep64"].clamp(0.02, 3.0)); return d

    bb = Backbone(dev); net = WristNet(a.nq, a.dq, a.d, a.hires).to(dev); npar = sum(p.numel() for p in net.parameters()); net_c = torch.compile(net)
    print("attention kernel:", bb.m.config._attn_implementation, flush=True)
    enc_par = sum(p.numel() for n, p in net.named_parameters() if n.split(".")[0] in ("inp", "pos", "enc", "q", "pool", "to_b"))
    print(f"trainable params {npar:,} (encoder side used by the DiT: {enc_par:,})", flush=True)
    run = ROOT / "runs" / f"wrist_4_{a.name}"; run.mkdir(parents=True, exist_ok=True); (run / "model.txt").write_text(str(net) + f"\nparams {npar}\nencoder params {enc_par}\nbackbone {DINO}\nargs {vars(a)}\n")
    wb.init(a, f"wrist_4_{a.name}", dict(vars(a), params=npar, enc_par=enc_par, n_frames=N, n_train=len(tr), n_val=int(tval.sum())))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.05, fused=True)
    feats = lambda x: bb(x.permute(0, 3, 1, 2).float() / 255).float()           # native 256, no photometric augmentation

    def evaluate(src, idx):
        net.eval(); ca = n = co = nco = 0; d16, d64, d64s, d64g, d64n = [], [], [], [], []
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for i in range(0, len(idx), 256):
                b = idx[i:i + 256]; x = torch.from_numpy(src[0][b]).to(dev); y = lab(src, b); lc, ld, hi = net_c(feats(x)); pr = lc.argmax(-1); gd = y["pur"] >= 192
                ca += ((pr == y["cls"]) & gd).sum().item(); n += gd.sum().item(); ob = gd & (y["cls"] >= 2); co += ((pr == y["cls"]) & ob).sum().item(); nco += ob.sum().item()
                d16.append((torch.exp(ld.float()) - y["dep"]).abs()[y["msk"]] * 100); e64 = (torch.exp(hi.float()) - y["dep64"]).abs() * 100
                d64.append(e64[y["msk64"]]); d64s.append(e64[y["smsk64"]]); d64g.append(e64[y["grip64"] & y["msk64"]]); d64n.append(e64[y["near64"] & y["msk64"]])
        net.train(); c = lambda v: torch.cat(v); md = lambda t: t.median().item() if len(t) else float("nan"); d16, d64, d64s, d64g, d64n = map(c, (d16, d64, d64s, d64g, d64n))
        return dict(cell_acc=ca / max(n, 1), object_cell_acc=co / max(nco, 1), d16_mae=d16.mean().item(), d16_med=md(d16), d64_mae=d64.mean().item(), d64_med=md(d64),
                    strict_d64_mae=d64s.mean().item(), strict_d64_med=md(d64s), gripper_d64_med=md(d64g), held_d64_med=md(d64n))

    csvf = open(run / "metrics.csv", "w"); cols = ("cell_acc", "object_cell_acc", "d16_mae", "d16_med", "d64_mae", "d64_med", "strict_d64_mae", "strict_d64_med", "gripper_d64_med", "held_d64_med")
    csvf.write("step,epoch,minutes,lr,loss,split," + ",".join(cols) + "\n"); best = dict(val=1e9, test=1e9, train=1e9); best_ep = dict(val=0.0, test=0.0, train=0.0); spe = len(tr) // a.bs; gs = 0; total = None; t_train = time.time(); t_start = time.time(); budget = a.minutes * 60
    SRC = (img, L)

    best_ep = dict(val=0.0, test=0.0, train=0.0)

    def do_eval(ep_f, loss):
        res = dict(val=evaluate(SRC, vi)); res.update(test=evaluate(T, np.arange(len(T[0])))) if T else None
        for k, r in res.items():
            csvf.write(f"{gs},{ep_f:.2f},{(time.time() - t0) / 60:.1f},{opt.param_groups[0]['lr']:.2e},{loss:.4f},{k}," + ",".join(f"{r[c]:.4f}" for c in cols) + "\n")
            if r["d64_mae"] < best[k]:
                best[k] = r["d64_mae"]; best_ep[k] = ep_f; torch.save(dict(state=net.state_dict(), args=vars(a), step=gs, epoch=ep_f, metrics=r), run / f"best_{k}.pt")
        csvf.flush(); wb.log({f"{k}/{m}": v for k, r in res.items() for m, v in r.items()}, gs)
        print(f"[ep {ep_f:.2f} | {(time.time() - t0) / 60:.1f} min] " + " | ".join(f"{k}: acc {r['cell_acc']:.3f} obj {r['object_cell_acc']:.3f} d64 {r['d64_mae']:.2f}/{r['d64_med']:.2f}cm" for k, r in res.items()), flush=True)

    ep = 0; eval_every = max(1, spe // a.evals_per_epoch); done = False; rl = 0.0; nl = 0
    while not done:
        order = np.random.permutation(tr)
        for i in range(spe):
            if gs == 50: t_train = time.time()                    # speed is measured on steps 50-150 (after torch.compile has warmed up)
            if total is None and gs == 150:
                sps = 100 / (time.time() - t_train); total = int(sps * (budget - (time.time() - t_start))) + gs
                print(f"speed {sps * a.bs:.0f} frames/s -> {total} steps = {total / spe:.2f} epochs in the {a.minutes:.0f} min budget", flush=True)
            T_ = total or 10**9; wu = max(1, int(a.warmup * T_)); lr = a.lr * (gs / wu if gs < wu else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (gs - wu) / max(1, T_ - wu)))))   # warmup, cosine to 1% of peak
            for g_ in opt.param_groups: g_["lr"] = lr
            b = np.sort(order[i * a.bs:(i + 1) * a.bs]); x = torch.from_numpy(img[b]).to(dev, non_blocking=True); y = lab(SRC, b)
            with torch.autocast("cuda", torch.bfloat16): lc, ld, hi = net_c(feats(x))
            lcls = F.cross_entropy(lc.float().reshape(-1, NC), y["cls"].reshape(-1), weight=w); m = y["msk"]
            ldep = (ld.float() - y["logd"]).abs()[m].mean() if m.any() else ld.sum() * 0; m6 = y["msk64"]; lhi = (hi.float() - y["logd64"]).abs()[m6].mean() if m6.any() else hi.sum() * 0
            loss = lcls + a.wdep * (ldep + lhi)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); gs += 1; rl += loss.item(); nl += 1
            if gs % 200 == 0: wb.log({"train/loss": loss.item(), "train/cls": lcls.item(), "train/dep": ldep.item(), "train/hi": lhi.item(), "train/lr": lr}, gs)
            if gs % eval_every == 0 or (total and gs >= total): do_eval(gs / spe, rl / max(nl, 1)); rl = 0.0; nl = 0
            if total and gs >= total: done = True; break
            if gs % eval_every == 0 and gs / spe - best_ep["val"] >= a.patience: print(f"early stop: no better val for {a.patience} epochs", flush=True); done = True; break
        ep += 1
        if not done and ep % a.save_every == 0: torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), args=vars(a), step=gs, total=total, epoch=ep, best=best), run / f"ep{ep:03d}.pt")
    torch.save(dict(state=net.state_dict(), opt=opt.state_dict(), args=vars(a), step=gs, total=total, epoch=gs / spe, best=best), run / "last.pt")   # optimizer state kept: continuable
    json.dump(dict(name=a.name, params=npar, encoder_params=enc_par, minutes=(time.time() - t0) / 60, steps=gs, epochs=gs / spe, best=best, args=vars(a)), open(run / "summary.json", "w"), indent=1)
    wb.finish(summary=dict(best_val_d64_mae=best["val"], best_test_d64_mae=best["test"], params=npar)); print("done", run, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--test-pack", default="")
    ap.add_argument("--nq", type=int, default=8); ap.add_argument("--dq", type=int, default=32); ap.add_argument("--d", type=int, default=256); ap.add_argument("--hires", action="store_true")
    ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=1.4e-3); ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--wdep", type=float, default=2.0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=1); ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better val score"); ap.add_argument("--evals-per-epoch", type=int, default=1); ap.add_argument("--val-frames", type=int, default=3000); ap.add_argument("--train-eval", type=int, default=2000)
    ap.add_argument("--ram-margin-gb", type=float, default=15); ap.add_argument("--depth-mask", default="all", choices=["all", "strict"]); wb.add_args(ap)
    main(ap.parse_args())
