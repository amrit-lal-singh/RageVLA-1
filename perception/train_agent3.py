#!/usr/bin/env python3
"""Agentview object head v3: frozen DINOv3 ViT-B/16 on the NATIVE 256 render (16x16 tokens, no resize) -> deep conv head with skip connections
(~0.9M, no attention, no learned absolute positions) predicting at 32x32 (8 px cells: the same output grid / decode as v2, so two close objects
still get separate peaks). Targets, losses and metrics are train_agent2's (CenterNet heatmap 33 classes + gripper, offset, yaw, height z).

Data: a render_pack pack (agent_img.npy + agent_labels.pkl + keys.json), the images READ INTO RAM once (not the page cache: other processes or
later reads cannot evict them). Validation = md5('stem|job|attempt') % 20 == 0 (as everywhere); test = another pack (e.g. 300 unseen trajectories).
Training runs for a TIME budget (--minutes): throughput is measured on the first steps, the cosine schedule is then fixed to fit the budget.
Checkpoints in runs/agent_3_<name>/: best_val.pt, best_test.pt, best_train.pt, ep<N>.pt every --save-every epochs, last.pt (+ metrics.csv, W&B).
usage: train_agent3.py --name b1 --pack PACK --test-pack TESTPACK --minutes 30"""
import argparse, hashlib, json, math, os, pickle, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(ROOT / "scripts" / "wrist"))
import wb

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--pack", required=True); ap.add_argument("--test-pack", default="")
ap.add_argument("--dino", default="facebook/dinov3-vitb16-pretrain-lvd1689m"); ap.add_argument("--layers", default="4,8,12")
ap.add_argument("--minutes", type=float, default=30); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2.8e-3); ap.add_argument("--warmup", type=float, default=0.05)
ap.add_argument("--save-every", type=int, default=1); ap.add_argument("--check-targets", action="store_true"); ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without a better val score"); ap.add_argument("--evals-per-epoch", type=int, default=1); ap.add_argument("--val-frames", type=int, default=3000); ap.add_argument("--train-eval", type=int, default=2000)
ap.add_argument("--vis-min", type=int, default=30); ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--ram-margin-gb", type=float, default=15); ap.add_argument("--seed", type=int, default=0)
wb.add_args(ap); ap.set_defaults(wandb_project="vla-agent"); a = ap.parse_args(); dev = "cuda"; torch.manual_seed(a.seed); np.random.seed(a.seed); t0 = time.time()
run = ROOT / "runs" / f"agent_3_{a.name}"; run.mkdir(parents=True, exist_ok=True); S = 8.0; G = 32


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2**20


def load_pack(p, n_max=0):
    p = Path(p); mm = np.load(p / "agent_img.npy", mmap_mode="r"); N = len(mm) if not n_max else min(n_max, len(mm)); need = N * mm[0].nbytes / 2**30
    if mem_avail_gb() < need + a.ram_margin_gb: raise SystemExit(f"not enough RAM for {p.name}: need {need:.0f}+{a.ram_margin_gb:.0f} GB, available {mem_avail_gb():.0f} GB")
    img = np.empty((N,) + mm.shape[1:], np.uint8); ch = 4096; t = time.time()
    for i in range(0, N, ch):
        img[i:i + ch] = mm[i:min(i + ch, N)]
        if i % (ch * 16) == 0: print(f"  RAM load {p.name}: {i}/{N} rows, {i * mm[0].nbytes / max(time.time() - t, 1e-3) / 1e6:.0f} MB/s", flush=True)
    L = pickle.load(open(p / "agent_labels.pkl", "rb")); keys = json.load(open(p / "keys.json"))[:N]
    print(f"loaded {p.name}: {N} rows, {need:.1f} GB in {time.time() - t:.0f}s", flush=True)
    return img, L["labels"][:N], L["eef"][:N], L["meta"][:N], L["classes"], keys


img, labels, eef, meta, classes, keys = load_pack(a.pack, a.max_frames); N = len(img); K = len(classes); GK = K
SYM = {"round": 0, "two_fold": 1, "asymmetric": 2}; cs = {}
for lab in labels:
    for o in lab: cs[o["c"]] = SYM[o["sym"]]
ykind = [cs.get(i, 2) for i in range(K)] + [1]
tval = np.array([int(hashlib.md5(("|".join(k[:2])).encode()).hexdigest(), 16) % 20 == 0 for k in keys]); tr = np.nonzero(~tval)[0]
vi = np.sort(np.random.RandomState(0).permutation(np.nonzero(tval)[0])[:a.val_frames]); tsub = np.sort(np.random.RandomState(1).permutation(tr)[:a.train_eval])
T = load_pack(a.test_pack) if a.test_pack else None
print(f"frames {N}: train {len(tr)}, val {int(tval.sum())} (eval on {len(vi)}), test {len(T[0]) if T else 0}; classes {K}+gripper", flush=True)


def yaw_of(q):
    w, x, y, z = q; return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def peaks(objs, ee):
    out = []
    for o in objs:
        if not o.get("inview", True): continue
        if o["vis"] >= a.vis_min: out.append((o["c"], o["u"], o["v"], o["z"], o["yaw"], ykind[o["c"]], 1))
        elif o["vis"] > 0: out.append((o["c"], o["u"], o["v"], o["z"], o["yaw"], ykind[o["c"]], 0))
    if ee and ee["in_frame"]:
        if ee["grip_px"] >= a.vis_min: out.append((GK, ee["u"], ee["v"], ee["pos"][2], yaw_of(ee["quat"]), 1, 1))
        elif ee["grip_px"] > 0: out.append((GK, ee["u"], ee["v"], ee["pos"][2], 0.0, 1, 0))
    return out


yy, xx = np.mgrid[0:G, 0:G]
def target(objs, ee):
    hm = np.zeros((K + 1, G, G), np.float32); aux = np.zeros((6, G, G), np.float32); msk = np.zeros((G, G), np.float32); ign = np.zeros((K + 1, G, G), np.float32)
    for c, u, v, z, yaw, k, mode in peaks(objs, ee):
        cx, cy = u / S, v / S; ix, iy = int(np.clip(cx, 0, G - 1)), int(np.clip(cy, 0, G - 1))
        if mode == 0: ign[c, max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2] = 1; continue
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * 0.8 ** 2)); hm[c] = np.maximum(hm[c], g); hm[c, iy, ix] = 1.0
        ang = {0: 0.0, 1: 2 * yaw, 2: yaw}[k]; aux[:, iy, ix] = [cx - ix, cy - iy, np.sin(ang), np.cos(ang), z, 0.0 if k == 0 else 1.0]; msk[iy, ix] = 1
    return hm, aux, msk, ign


def pack_peaks(lab, ee, M=24):
    """per row: up to M peaks [c, u, v, z, yaw, k, mode, valid] (float32) -> targets are built on the GPU per batch"""
    P = np.zeros((len(lab), M, 8), np.float32)
    for j in range(len(lab)):
        pk = peaks(lab[j], ee[j])[:M]
        if pk: P[j, :len(pk), :7] = np.array(pk, np.float32); P[j, :len(pk), 7] = 1
    return P


t_pk = time.time(); PK_TR = torch.from_numpy(pack_peaks(labels, eef)).to(dev); print(f"peak table {tuple(PK_TR.shape)} on the GPU in {time.time() - t_pk:.0f}s", flush=True)
GY, GX = torch.meshgrid(torch.arange(G, device=dev), torch.arange(G, device=dev), indexing="ij")


def target_gpu(P):
    """P (B,M,8) -> hm (B,K+1,G,G), aux (B,6,G,G), msk (B,G,G), ign (B,K+1,G,G): identical rules to target() (gaussian sigma 0.8 at the peak cell, peak = 1, 3x3 ignore band)"""
    B, M, _ = P.shape; c = P[..., 0].long(); cx = P[..., 1] / S; cy = P[..., 2] / S; ix = cx.clamp(0, G - 1).long(); iy = cy.clamp(0, G - 1).long()
    pos = (P[..., 7] > 0) & (P[..., 6] > 0); neg = (P[..., 7] > 0) & (P[..., 6] == 0)
    g = torch.exp(-((GX[None, None] - ix[..., None, None]) ** 2 + (GY[None, None] - iy[..., None, None]) ** 2).float() / (2 * 0.8 ** 2)) * pos[..., None, None]
    hm = torch.zeros(B, K + 1, G, G, device=dev); hm.scatter_reduce_(1, c[..., None, None].expand(B, M, G, G), g, "amax")
    bi = torch.arange(B, device=dev)[:, None].expand(B, M)
    hm[bi[pos], c[pos], iy[pos], ix[pos]] = 1.0
    box = ((GX[None, None] - ix[..., None, None]).abs() <= 1) & ((GY[None, None] - iy[..., None, None]).abs() <= 1) & neg[..., None, None]
    ign = torch.zeros(B, K + 1, G, G, device=dev); ign.scatter_reduce_(1, c[..., None, None].expand(B, M, G, G), box.float(), "amax")
    k = P[..., 5]; yaw = P[..., 4]; ang = torch.where(k == 0, torch.zeros_like(yaw), torch.where(k == 1, 2 * yaw, yaw))
    vals = torch.stack([cx - ix, cy - iy, torch.sin(ang), torch.cos(ang), P[..., 3], (k != 0).float()], -1)
    aux = torch.zeros(B, 6, G, G, device=dev); msk = torch.zeros(B, G, G, device=dev)
    b_, iy_, ix_ = bi[pos], iy[pos], ix[pos]; aux[b_, :, iy_, ix_] = vals[pos]; msk[b_, iy_, ix_] = 1
    return hm, aux, msk, ign


# ---------------------------------------------------------------- model
from transformers import AutoModel
dino = AutoModel.from_pretrained(a.dino).to(dev).half().eval(); LAY = [int(x) for x in a.layers.split(",")]; NREG = 1 + dino.config.num_register_tokens; D = dino.config.hidden_size
for p_ in dino.parameters(): p_.requires_grad_(False)
_dfwd = torch.compile(lambda x: dino(pixel_values=x, output_hidden_states=True).hidden_states)   # frozen backbone, compiled
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


@torch.no_grad()
def feats(x):        # (B,256,256,3) uint8 on gpu -> list of (B,768,16,16) fp16, one per selected layer (native 256, no resize, no photometric aug)
    x = ((x.permute(0, 3, 1, 2).float() / 255 - mean) / std).half(); hs = _dfwd(x)
    return [hs[l][:, NREG:].transpose(1, 2).reshape(len(x), D, 16, 16) for l in LAY]


class Res(nn.Module):
    def __init__(s, c): super().__init__(); s.a = nn.Conv2d(c, c, 3, padding=1); s.b = nn.Conv2d(c, c, 3, padding=1); s.n = nn.GroupNorm(8, c)
    def forward(s, x): return x + s.b(F.gelu(s.a(F.gelu(s.n(x)))))


class Head(nn.Module):
    """per-layer LayerNorm+1x1 proj -> fuse 128 @16x16 -> 4 residual blocks -> x2 upsample (+ skip from the shallowest layer) -> 64 @32x32 -> 2 residual blocks -> heads"""
    def __init__(s, k, nl, d=D, pc=96, c1=128, c2=64):
        super().__init__(); s.norm = nn.ModuleList([nn.GroupNorm(1, d) for _ in range(nl)]); s.proj = nn.ModuleList([nn.Conv2d(d, pc, 1) for _ in range(nl)])
        s.fuse = nn.Conv2d(pc * nl, c1, 1); s.b1 = nn.Sequential(*[Res(c1) for _ in range(4)])
        s.up = nn.Conv2d(c1, c2, 3, padding=1); s.skip = nn.Conv2d(pc, c2, 1); s.b2 = nn.Sequential(*[Res(c2) for _ in range(2)]); s.out_n = nn.GroupNorm(8, c2)
        s.hm = nn.Conv2d(c2, k, 1); s.off = nn.Conv2d(c2, 2, 1); s.yaw = nn.Conv2d(c2, 2, 1); s.z = nn.Conv2d(c2, 1, 1); nn.init.constant_(s.hm.bias, -2.19)
    def forward(s, fs):
        p = [pr(n(f.float())) for f, n, pr in zip(fs, s.norm, s.proj)]; h = s.b1(s.fuse(torch.cat(p, 1)))
        h = s.up(F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)) + s.skip(F.interpolate(p[0], scale_factor=2, mode="bilinear", align_corners=False))
        h = F.gelu(s.out_n(s.b2(h))); return s.hm(h), s.off(h), s.yaw(h), s.z(h)


head = Head(K + 1, len(LAY)).to(dev); npar = sum(p.numel() for p in head.parameters()); head_c = torch.compile(head)
print("attention kernel:", dino.config._attn_implementation, flush=True)
(run / "model.txt").write_text(f"{head}\nparams {npar}\nbackbone {a.dino} layers {LAY}\nargs {vars(a)}\nclasses {classes} + gripper\n"); print(f"head params {npar:,}", flush=True)
def decode(out, thr=0.3, max_obj=12):
    hm, off, yaw, z = out
    p = torch.sigmoid(hm)[0]
    mp = F.max_pool2d(p[None], 3, 1, 1)[0]
    pk = ((p == mp) & (p > thr)).nonzero().cpu().numpy()
    res = []
    for c, y, x in pk:
        res.append(dict(
            cls=int(c),
            u=float((x + off[0, 0, y, x].item()) * 8.0),
            v=float((y + off[0, 1, y, x].item()) * 8.0),
            score=float(p[c, y, x].item()),
            yaw=float(np.arctan2(yaw[0, 0, y, x].item(), yaw[0, 1, y, x].item())),
            z=float(z[0, 0, y, x].item()),
        ))
    return sorted(res, key=lambda r: -r["score"])[:max_obj]


def focal(logit, gt, ign):
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4); pos = gt.eq(1).float(); keep = 1 - ign
    return -((pos * (1 - p) ** 2 * torch.log(p)).sum() + ((1 - pos) * (1 - gt) ** 4 * p ** 2 * torch.log(1 - p) * keep).sum()) / pos.sum().clamp(min=1)


def batch(src, idx):
    im, lab, ee = src
    Tg = [target(lab[j], ee[j]) for j in idx]
    return torch.from_numpy(im[idx]).to(dev, non_blocking=True), *[torch.from_numpy(np.stack([t[k] for t in Tg])).to(dev) for k in range(4)]


def ray_plane(Kc, c2w, uv, z):
    d = np.linalg.inv(Kc) @ np.array([uv[0], uv[1], 1.0]); dw = c2w[:3, :3] @ d; o = c2w[:3, 3]; return o + dw * ((z - o[2]) / dw[2])


def evaluate(src, idx):
    """train_agent2's metric: a GT object (vis >= 30, in view) is found if a same-class peak lies within 24 px (3 cells); position error = xy of the ray-plane decode"""
    im, lab, ee, mt = src; head.eval(); R = dict(tot=0, found=0, oe=[], fe=[], ze=[], gv=0, gf=0, ge=[], ga=0, gfp=0, fp=0, n=0)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]; out = [o.float() for o in head_c(feats(torch.from_numpy(im[b]).to(dev)))]
            for r, j in enumerate(b):
                preds = decode(tuple(o[r:r + 1] for o in out)); Kc, c2w = np.array(mt[j]["K"]), np.array(mt[j]["c2w"]); used = set(); R["n"] += 1; e = ee[j]
                for o in lab[j]:
                    if o["vis"] < a.vis_min or not o.get("inview", True): continue
                    R["tot"] += 1; cand = [(np.hypot(p["u"] - o["u"], p["v"] - o["v"]), q) for q, p in enumerate(preds) if p["cls"] == o["c"] and q not in used]
                    if not cand: continue
                    dm, q = min(cand)
                    if dm >= 24: continue
                    R["found"] += 1; used.add(q); p = preds[q]; w = ray_plane(Kc, c2w, (p["u"], p["v"]), p["z"])
                    (R["fe"] if o["kind"] == "fixture" else R["oe"]).append(np.linalg.norm(w[:2] - np.array(o["pos"])[:2]) * 100); R["ze"].append(abs(p["z"] - o["pos"][2]) * 100)
                gp = [(q, p) for q, p in enumerate(preds) if p["cls"] == GK]
                if e["in_frame"] and e["grip_px"] >= a.vis_min:
                    R["gv"] += 1; cand = [(np.hypot(p["u"] - e["u"], p["v"] - e["v"]), q, p) for q, p in gp if q not in used]
                    if cand:
                        dm, q, p = min(cand, key=lambda t: t[0])
                        if dm < 24: R["gf"] += 1; used.add(q); R["ge"].append(np.linalg.norm(ray_plane(Kc, c2w, (p["u"], p["v"]), p["z"])[:2] - np.array(e["pos"])[:2]) * 100)
                elif not e["in_frame"] or e["grip_px"] == 0: R["ga"] += 1; R["gfp"] += int(len(gp) > 0)
                R["fp"] += len(preds) - len(used)
    head.train(); m = lambda x: float(np.median(x)) if len(x) else float("nan"); q9 = lambda x: float(np.percentile(x, 90)) if len(x) else float("nan")
    return dict(found=R["found"] / max(R["tot"], 1), obj_med=m(R["oe"]), obj_p90=q9(R["oe"]), fix_med=m(R["fe"]), fix_p90=q9(R["fe"]), z_med=m(R["ze"]),
                grip_found=R["gf"] / max(R["gv"], 1), grip_med=m(R["ge"]), grip_fp_hidden=R["gfp"] / max(R["ga"], 1), false_peaks=R["fp"] / max(R["n"], 1), n_obj=R["tot"])


if a.check_targets:          # GPU targets == CPU targets on random rows
    rr = np.sort(np.random.RandomState(5).choice(N, 64, replace=False)); g4 = target_gpu(PK_TR[torch.from_numpy(rr).to(dev)])
    c4 = [torch.from_numpy(np.stack([target(labels[j], eef[j])[k] for j in rr])).to(dev) for k in range(4)]
    print("target check max abs diff (hm, aux, msk, ign):", [float((x - y).abs().max()) for x, y in zip(g4, c4)], flush=True); sys.exit()


# ---------------------------------------------------------------- train (time budget)
wb.init(a, f"agent_3_{a.name}", dict(vars(a), params=npar, n_frames=N, n_train=len(tr), n_val=int(tval.sum())))
opt = torch.optim.AdamW(head.parameters(), a.lr, weight_decay=1e-4, fused=True); SRC = (img, labels, eef); EV = (img, labels, eef, meta)
TS = (T[0], T[1], T[2], T[3]) if T else None; tidx = np.arange(len(T[0])) if T else None
spe = len(tr) // a.bs; budget = a.minutes * 60; t_train = time.time(); t_start = time.time(); gs = 0; total = None; best = dict(val=-1, test=-1, train=-1); best_ep = dict(val=0.0, test=0.0, train=0.0)
csvf = open(run / "metrics.csv", "w"); csvf.write("step,epoch,minutes,lr,loss,split,found,obj_med,obj_p90,fix_med,fix_p90,z_med,grip_found,grip_med,grip_fp_hidden,false_peaks\n")


def score(r): return r["found"] - 0.01 * r["obj_p90"]          # model selection: found rate first, p90 position error as tie-break


def do_eval(ep_f, loss):
    res = dict(val=evaluate(EV, vi)); res.update(test=evaluate(TS, tidx)) if TS else None          # once per epoch, never on train
    for k, r in res.items():
        csvf.write(f"{gs},{ep_f:.2f},{(time.time() - t0) / 60:.1f},{opt.param_groups[0]['lr']:.2e},{loss:.4f},{k}," + ",".join(f"{r[x]:.4f}" for x in ("found", "obj_med", "obj_p90", "fix_med", "fix_p90", "z_med", "grip_found", "grip_med", "grip_fp_hidden", "false_peaks")) + "\n")
        if score(r) > best[k]:
            best[k] = score(r); best_ep[k] = ep_f; torch.save(dict(state=head.state_dict(), args=vars(a), step=gs, epoch=ep_f, metrics=r, classes=classes), run / f"best_{k}.pt")
    csvf.flush(); wb.log({f"{k}/{m}": v for k, r in res.items() for m, v in r.items()}, gs)
    print(f"[ep {ep_f:.2f} | {(time.time() - t0) / 60:.1f} min] " + " | ".join(f"{k}: found {r['found']:.3f} obj {r['obj_med']:.2f}/{r['obj_p90']:.2f} fix {r['fix_med']:.2f}/{r['fix_p90']:.2f} grip {r['grip_found']:.3f}" for k, r in res.items()), flush=True)


import threading, queue
torch.backends.cudnn.benchmark = True


def prefetch(order, nthreads=3, depth=8):
    """background threads gather the next batches from RAM into pinned memory (numpy fancy indexing releases the GIL) -> GPU copies overlap compute"""
    q = queue.Queue(depth); nb = spe; lock = threading.Lock(); nxt = [0]; ready = {}; cv = threading.Condition()
    def work():
        while True:
            with lock: i = nxt[0]; nxt[0] += 1
            if i >= nb: return
            b = np.sort(order[i * a.bs:(i + 1) * a.bs]); x = torch.from_numpy(img[b]).pin_memory()
            with cv:
                while i - emitted[0] >= depth: cv.wait()
                ready[i] = (b, x); cv.notify_all()
    emitted = [0]; ts = [threading.Thread(target=work, daemon=True) for _ in range(nthreads)]; [t.start() for t in ts]
    for i in range(nb):
        with cv:
            while i not in ready: cv.wait()
            b, x = ready.pop(i); emitted[0] = i + 1; cv.notify_all()
        yield i, b, x


ep = 0; eval_every = max(1, spe // a.evals_per_epoch); done = False; run_loss = 0.0; nl = 0
while not done:
    order = np.random.permutation(tr)
    for i, b, xb in prefetch(order):
        if gs == 50: t_train = time.time()                    # speed is measured on steps 50-150 (after torch.compile has warmed up)
        if total is None and gs == 150:                       # fix the schedule from the measured speed
            sps = 100 / (time.time() - t_train); total = int(sps * (budget - (time.time() - t_start))) + gs
            print(f"speed {sps * a.bs:.0f} frames/s -> {total} steps = {total / spe:.2f} epochs in the {a.minutes:.0f} min budget", flush=True)
        T_ = total or 10**9; wu = max(1, int(a.warmup * T_)); lr = a.lr * (gs / wu if gs < wu else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, (gs - wu) / max(1, T_ - wu)))))   # warmup, cosine to 1% of peak
        for g in opt.param_groups: g["lr"] = lr
        x = xb.to(dev, non_blocking=True); hm, aux, msk, ign = target_gpu(PK_TR[torch.from_numpy(b).to(dev)])
        with torch.autocast("cuda", torch.bfloat16): ph, po, py, pz = head_c(feats(x))
        ph, po, py, pz = ph.float(), po.float(), py.float(), pz.float(); m = msk.unsqueeze(1); den = msk.sum().clamp(min=1)
        lhm = focal(ph, hm, ign); loff = ((po - aux[:, 0:2]).abs() * m).sum() / den; lz = ((pz[:, 0] - aux[:, 4]).abs() * msk).sum() / den
        ym = (msk * aux[:, 5]).unsqueeze(1); lyaw = ((py - aux[:, 2:4]).abs() * ym).sum() / (aux[:, 5] * msk).sum().clamp(min=1)
        loss = lhm + loff + lyaw + 5 * lz
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 5.0); opt.step(); gs += 1; run_loss += loss.item(); nl += 1
        if gs % 200 == 0: wb.log({"train/loss": loss.item(), "train/lr": lr, "train/hm": lhm.item(), "train/off": loff.item(), "train/yaw": lyaw.item(), "train/z": lz.item()}, gs)
        if gs % eval_every == 0 or (total and gs >= total): do_eval(gs / spe, run_loss / max(nl, 1)); run_loss = 0.0; nl = 0
        if total and gs >= total: done = True; break
        if gs % eval_every == 0 and gs / spe - best_ep["val"] >= a.patience: print(f"early stop: no better val for {a.patience} epochs", flush=True); done = True; break
    ep += 1
    if not done and ep % a.save_every == 0: torch.save(dict(state=head.state_dict(), opt=opt.state_dict(), args=vars(a), step=gs, total=total, epoch=ep, best=best, classes=classes), run / f"ep{ep:03d}.pt")
torch.save(dict(state=head.state_dict(), opt=opt.state_dict(), args=vars(a), step=gs, total=total, epoch=gs / spe, best=best, classes=classes), run / "last.pt")   # optimizer state kept: continuable
json.dump(dict(name=a.name, params=npar, minutes=(time.time() - t0) / 60, steps=gs, epochs=gs / spe, best=best, args=vars(a)), open(run / "summary.json", "w"), indent=1)
wb.finish(summary=dict(best_val=best["val"], best_test=best["test"], params=npar)); print("done", run, flush=True)
