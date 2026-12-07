#!/usr/bin/env python3
"""Train RAGE-VLA (DiT2: s1 384x12 or n1 512x20) with flow matching on precomputed features.

Example:
  python train.py --name s1 --preset 384x12 --data-dir ./dit3_data \
      --batches b4v3:feat,b4v3_new_ise:feat,b4v3_new_hpc:feat \
      --test-batches b4v3_test_r3:feat --epochs 30 --bs 512 --lr 3e-4
"""
import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rage_vla.dit import H, PRESETS2, build2


def main():
    ap = argparse.ArgumentParser(description="Train RAGE-VLA flow-matching DiT policy")
    ap.add_argument("--name", required=True)
    ap.add_argument("--preset", default="384x12", choices=list(PRESETS2))
    ap.add_argument("--data-dir", default="./dit3_data", help="Root directory containing feature batches and lang_clip40m.npz")
    ap.add_argument("--runs-dir", default="./runs", help="Directory to save checkpoints and logs")
    ap.add_argument("--batches", default="b4v3:feat,b4v3_new_ise:feat,b4v3_new_hpc:feat", help="Comma-separated dir:featdir training batches")
    ap.add_argument("--test-batches", default="", help="Comma-separated dir:featdir held-out test batches")
    ap.add_argument("--epochs", type=float, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=1e-7)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip-grad", type=float, default=1.0)
    ap.add_argument("--p-orig", type=float, default=0.2)
    ap.add_argument("--mod-drop", type=float, default=0.1)
    ap.add_argument("--jitter", type=float, default=0.003)
    ap.add_argument("--val-samples", type=int, default=8192)
    ap.add_argument("--sample-steps", type=int, default=10)
    ap.add_argument("--evals-per-epoch", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--gpu-data", action="store_true", help="Keep all per-sample features on GPU (~5 GB)")
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--max-repeat", type=int, default=3)
    ap.add_argument("--obj-input", default="full", choices=["full", "no_pose"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases if installed")
    ap.add_argument("--wandb-project", default="rage-vla")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(min(8, os.cpu_count() or 8))

    D = Path(a.data_dir)
    run = Path(a.runs_dir) / f"dit3_{a.name}"
    run.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *x: print(f"[{(time.time() - t0) / 60:6.1f} min]", *x, flush=True)

    # ---------------------------------------------------------------- Data loading
    K = ("obj_cls", "obj_feat", "wrist", "prop", "clip40m_img", "traj_id", "t", "task_id")
    cols = {k: [] for k in K}
    A_all, off_all, len_all, val_all, test_all = [], [], [], [], []
    aoff, toff = 0, 0
    SPECS = [(x, False) for x in a.batches.split(",") if x] + [(x, True) for x in a.test_batches.split(",") if x]

    for spec, is_test in SPECS:
        bd, fd = spec.split(":")
        bdir, fdir = D / bd, D / bd / fd
        with open(bdir / "traj.json") as f:
            T = json.load(f)
        T = T["trajs"] if isinstance(T, dict) else T
        Ab = np.load(bdir / "actions.npy")
        for k in K:
            x = np.load(fdir / f"{k}.npy")
            if k == "traj_id":
                x = x.astype(np.int64) + toff
            cols[k].append(x)
        off_all.append(np.array([x["offset"] for x in T]) + aoff)
        len_all.append(np.array([x["n_steps"] for x in T]))
        val_all.append(np.array([bool(x["val"]) for x in T]))
        test_all.append(np.full(len(T), is_test))
        A_all.append(Ab)
        aoff += len(Ab)
        toff += len(T)
        log(f"{bd}/{fd}: {len(cols['t'][-1])} samples, {len(T)} trajectories, {len(Ab)} action rows")

    G = lambda k, dt: torch.from_numpy(np.ascontiguousarray(np.concatenate(cols[k]))).to(dev, dt)
    if a.gpu_data or dev == "cpu":
        C = lambda k, dt: torch.from_numpy(np.ascontiguousarray(np.concatenate(cols[k]))).to(dev, dt)
    else:
        C = lambda k, dt: torch.from_numpy(np.ascontiguousarray(np.concatenate(cols[k]))).to(dt).pin_memory()

    CPU = dict(
        obj_cls=C("obj_cls", torch.int8),
        obj_feat=C("obj_feat", torch.float16),
        wrist=C("wrist", torch.float16),
        prop=C("prop", torch.float32),
        img=C("clip40m_img", torch.float16),
    )
    traj_id, tt, task_id = G("traj_id", torch.long), G("t", torch.long), G("task_id", torch.long)
    A = torch.from_numpy(np.concatenate(A_all)).float().to(dev)
    OFF = torch.from_numpy(np.concatenate(off_all)).long().to(dev)
    LEN = torch.from_numpy(np.concatenate(len_all)).long().to(dev)

    TVAL = np.concatenate(val_all)
    L = np.load(D / "lang_clip40m.npz")
    TXT = torch.from_numpy(L["emb"]).to(dev, torch.float16 if dev == "cuda" else torch.float32)
    NV = TXT.shape[1]

    TTEST = np.concatenate(test_all)
    TVAL = TVAL & ~TTEST
    _tid = np.concatenate(cols["traj_id"])
    del cols

    N = len(tt)
    isval = TVAL[_tid]
    istest = TTEST[_tid]
    tr = np.nonzero(~isval & ~istest)[0]
    vi = np.nonzero(isval)[0]
    tei = torch.from_numpy(np.nonzero(istest)[0]).to(dev)

    rs = np.random.RandomState(1)
    vsub = torch.from_numpy(np.sort(rs.permutation(vi)[: a.val_samples])).to(dev)
    trT = np.nonzero(~TVAL & ~TTEST)[0][:: max(int((~TVAL & ~TTEST).sum()) // 3000, 1)]
    Atr = torch.cat([A[OFF[i] : OFF[i] + LEN[i]] for i in trT])
    amean, astd = Atr.mean(0), Atr.std(0).clamp(min=1e-3)
    log(f"samples {N}: train {len(tr)}, val {len(vi)}, test {len(tei)}")

    def chunk(idx):
        tid, t = traj_id[idx], tt[idx]
        j = OFF[tid][:, None] + torch.minimum(t[:, None] + torch.arange(H, device=dev), LEN[tid][:, None] - 1)
        return (A[j] - amean) / astd

    def gather(ci):
        if a.gpu_data or dev == "cpu":
            ci = ci.to(dev)
            return {k: x.index_select(0, ci) for k, x in CPU.items()}
        out = {}
        for k, x in CPU.items():
            buf = torch.empty((len(ci),) + x.shape[1:], dtype=x.dtype).pin_memory()
            torch.index_select(x, 0, ci, out=buf)
            out[k] = buf.to(dev, non_blocking=True)
        return out

    def batch(idx, train, f=None):
        if f is None:
            f = gather(idx if (a.gpu_data or dev == "cpu") else idx.cpu())
        b = dict(
            obj_cls=f["obj_cls"].long(),
            obj_feat=f["obj_feat"].float(),
            wrist=f["wrist"].float(),
            prop=f["prop"].float(),
            img=f["img"].float(),
        )
        if train:
            v = torch.where(
                torch.rand(len(idx), device=dev) < a.p_orig,
                torch.zeros(len(idx), dtype=torch.long, device=dev),
                torch.randint(1, NV, (len(idx),), device=dev),
            )
            if a.jitter > 0:
                b["obj_feat"] = b["obj_feat"].clone()
                b["obj_feat"][..., :3] += torch.randn_like(b["obj_feat"][..., :3]) * a.jitter
        else:
            v = torch.zeros(len(idx), dtype=torch.long, device=dev)
        if a.obj_input == "no_pose":
            b["obj_feat"] = b["obj_feat"].clone()
            b["obj_feat"][..., :5] = 0
        b["txt"] = TXT[task_id[idx], v].float()
        return b

    # ---------------------------------------------------------------- Model / Optimizer
    net = build2(a.preset).to(dev)
    ema = build2(a.preset).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.eval().requires_grad_(False)
    npar = sum(p.numel() for p in net.parameters())
    ema_p, net_p = list(ema.parameters()), list(net.parameters())

    dec = [p for n, p in net.named_parameters() if p.ndim >= 2 and not any(k in n for k in ("emb", "pos"))]
    nod = [p for n, p in net.named_parameters() if not (p.ndim >= 2 and not any(k in n for k in ("emb", "pos")))]
    opt = torch.optim.AdamW(
        [dict(params=dec, weight_decay=a.wd), dict(params=nod, weight_decay=0.0)],
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=(dev == "cuda"),
    )
    spe = len(tr) // a.bs
    total = int(a.epochs * spe)
    lr_at = lambda s: (
        a.lr * min(1.0, (s + 1) / a.warmup)
        if s < a.warmup
        else a.lr_min + (a.lr - a.lr_min) * 0.5 * (1 + math.cos(math.pi * min((s - a.warmup) / max(total - a.warmup, 1), 1.0)))
    )
    log(f"DiT2 {a.preset}: {npar / 1e6:.1f}M params; bs {a.bs}, {spe} steps/epoch, {total} steps")

    @torch.no_grad()
    def evaluate(model, idx):
        model.eval()
        fl, n = 0.0, 0
        err = torch.zeros(7, device=dev)
        gacc = 0.0
        for s in range(0, len(idx), 1024):
            ii = idx[s : s + 1024]
            b = batch(ii, False)
            a1 = chunk(ii)
            with torch.autocast("cuda", torch.bfloat16, enabled=(dev == "cuda")):
                ctx, m = model.context(b)
                for tau in (0.2, 0.5, 0.8):
                    x0 = torch.randn_like(a1)
                    t = torch.full((len(ii),), tau, device=dev)
                    x = (1 - tau) * x0 + tau * a1
                    fl += F.mse_loss(model(x, t, ctx, m).float(), a1 - x0, reduction="sum").item() / a1[0].numel()
                pred = model.sample(b, a.sample_steps).float()
            e = ((pred - a1) * astd).abs()
            err += e.sum((0, 1))
            n += len(ii)
            thr = (0 - amean[6]) / astd[6]
            gacc += ((pred[..., 6] > thr) == (a1[..., 6] > thr)).float().mean(1).sum().item()
        err = err / (n * H)
        model.train()
        return dict(
            flow_loss=fl / (n * 3),
            pos_mae=err[:3].mean().item(),
            rot_mae=err[3:6].mean().item(),
            grip_mae=err[6].item(),
            grip_acc=gacc / n,
        )

    def _loss(b, drop, x, tau, a1, x0):
        with torch.autocast("cuda", torch.bfloat16, enabled=(dev == "cuda")):
            ctx, m = net.context(b, drop)
            v = net(x, tau, ctx, m)
        return F.mse_loss(v.float(), a1 - x0)

    loss_fn = torch.compile(_loss, dynamic=False) if a.compile else _loss

    def train_step(ii, gs, f=None):
        B = len(ii)
        b = batch(ii, True, f)
        a1 = chunk(ii)
        drop = {k: torch.rand(B, device=dev) < a.mod_drop for k in ("obj", "wrist", "img", "txt")}
        tau = torch.sigmoid(torch.randn(B, device=dev))
        x0 = torch.randn_like(a1)
        x = (1 - tau)[:, None, None] * x0 + tau[:, None, None] * a1
        for g in opt.param_groups:
            g["lr"] = lr_at(gs)
        loss = loss_fn(b, drop, x, tau, a1, x0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net_p, a.clip_grad)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_p, net_p, 1 - min(a.ema, (1 + gs) / (10 + gs)))
        return loss, gn

    class Direct:
        def __init__(self, perm_cpu, start, n):
            self.perm, self.i, self.n = perm_cpu.to(dev), start, n
            self.q = self

        def get_nowait(self):
            return self.get()

        def get(self):
            if self.i >= self.n:
                return None
            i = self.i
            self.i += 1
            ii = self.perm[i * a.bs : (i + 1) * a.bs]
            f = gather(ii)
            ev = torch.cuda.Event() if dev == "cuda" else None
            if ev is not None:
                ev.record()
            return (i, ii, f, ev)

    class Prefetch:
        def __init__(self, perm_cpu, start, n):
            self.q = queue.Queue(a.prefetch)
            self.stream = torch.cuda.Stream()
            self.t = threading.Thread(target=self.run, args=(perm_cpu, start, n), daemon=True)
            self.t.start()

        def run(self, perm, start, n):
            for i in range(start, n):
                ci = perm[i * a.bs : (i + 1) * a.bs]
                with torch.cuda.stream(self.stream):
                    f = gather(ci)
                    ii = ci.to(dev, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record(self.stream)
                self.q.put((i, ii, f, ev))
            self.q.put(None)

    ck = torch.load(run / "ckpt.pt", map_location=dev, weights_only=False) if a.resume and (run / "ckpt.pt").exists() else None
    gs, start_ep, best, best_test = 0, 0, 1e9, 1e9
    if ck:
        net.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        gs, start_ep, best = ck["gs"], ck["epoch"], ck["best"]
        best_test = ck.get("best_test", 1e9)
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if dev == "cuda" and "rng_cuda" in ck:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        log(f"RESUMED at step {gs} (epoch {start_ep})")

    wb_run = None
    if a.wandb:
        import wandb
        wb_run = wandb.init(project=a.wandb_project, name=f"dit3_{a.name}", config=vars(a))

    def save_ckpt(ep):
        d = dict(
            model=net.state_dict(),
            ema=ema.state_dict(),
            opt=opt.state_dict(),
            gs=gs,
            epoch=ep,
            best=best,
            best_test=best_test,
            args=vars(a),
            amean=amean,
            astd=astd,
            rng_cpu=torch.get_rng_state(),
        )
        if dev == "cuda":
            d["rng_cuda"] = torch.cuda.get_rng_state()
        torch.save(d, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", run / "ckpt.pt")

    net.train()
    eval_every = max(spe // a.evals_per_epoch, 1)
    ep_float = lambda: gs / spe

    for ep in range(start_ep, math.ceil(a.epochs)):
        g = torch.Generator()
        g.manual_seed(a.seed * 1000 + ep)
        perm = torch.from_numpy(tr)[torch.randperm(len(tr), generator=g)]
        te = time.time()
        acc, na = 0.0, 0
        first = gs - ep * spe if ck and ep == start_ep else 0
        loader_cls = Direct if (a.gpu_data or dev == "cpu") else Prefetch
        pf = loader_cls(perm, max(first, 0), spe)
        last, reps, wait, nrep = None, 0, 0.0, 0

        while gs < total:
            try:
                item = pf.q.get_nowait()
            except queue.Empty:
                if last is not None and reps < a.max_repeat:
                    item = last
                    reps += 1
                    nrep += 1
                else:
                    tw = time.time()
                    item = pf.q.get()
                    wait += time.time() - tw
            else:
                reps = 0
            if item is None:
                break

            i, ii, f, ev = item
            if dev == "cuda" and ev is not None:
                cs = torch.cuda.current_stream()
                cs.wait_event(ev)
                ii.record_stream(cs)
                for x in f.values():
                    x.record_stream(cs)
            last = item

            loss, gn = train_step(ii, gs, f)
            gs += 1
            acc = acc + loss.detach()
            na += 1

            if gs % 200 == 0 and wb_run:
                wb_run.log({"train/loss": float(acc) / max(na, 1), "train/grad_norm": float(gn), "train/lr": opt.param_groups[0]["lr"], "epoch": ep_float()}, step=gs)
                acc, na = 0.0, 0
            if gs % a.ckpt_every == 0:
                save_ckpt(ep)
            if gs % eval_every == 0:
                ev_res = evaluate(ema, vsub)
                xev = evaluate(ema, tei) if len(tei) else {}
                if wb_run:
                    wb_run.log({**{f"val/{k}": v for k, v in ev_res.items()}, **{f"test/{k}": v for k, v in xev.items()}}, step=gs)
                if xev and xev["pos_mae"] + xev["rot_mae"] < best_test:
                    best_test = xev["pos_mae"] + xev["rot_mae"]
                    torch.save(dict(ema=ema.state_dict(), preset=a.preset, args=vars(a), step=gs, epoch=ep_float(), amean=amean, astd=astd, val=ev_res, test=xev), run / "best_test.pt")
                log(f"step {gs} ep {ep_float():.2f} | val flow {ev_res['flow_loss']:.4f} pos {ev_res['pos_mae']:.4f} rot {ev_res['rot_mae']:.4f} grip {ev_res['grip_acc']:.3f}")
                if ev_res["pos_mae"] + ev_res["rot_mae"] < best:
                    best = ev_res["pos_mae"] + ev_res["rot_mae"]
                    torch.save(dict(ema=ema.state_dict(), preset=a.preset, args=vars(a), step=gs, epoch=ep_float(), amean=amean, astd=astd, val=ev_res), run / "best.pt")

        save_ckpt(ep + 1)
        torch.save(dict(ema=ema.state_dict(), preset=a.preset, args=vars(a), step=gs, epoch=ep_float(), amean=amean, astd=astd), run / "last.pt")
        if a.save_every and (ep + 1) % a.save_every == 0:
            torch.save(dict(ema=ema.state_dict(), preset=a.preset, args=vars(a), step=gs, epoch=ep_float(), amean=amean, astd=astd), run / f"ep{ep + 1:03d}.pt")
        log(f"epoch {ep + 1} done in {(time.time() - te) / 60:.1f} min")
        if gs >= total:
            break

    if wb_run:
        wb_run.finish()
    log("Training complete:", run)


if __name__ == "__main__":
    main()
