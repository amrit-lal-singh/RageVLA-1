#!/usr/bin/env python3
"""Render wrist-camera (robot0_eye_in_hand, 256x256, like the agentview) training frames + per-cell labels from the subsampled simulator states in
outputs/wrist_data/wrist_bundle (made by server_extract.py: augmented farm trajectories + original LIBERO demos).

Per frame, with the cell grid = the 16x16 DINOv2 patch grid of the 224-px upscaled image (8x8 original pixels per cell):
  img   (224,224,3) uint8 = the 256x256 render resized to 224 (INTER_AREA), upright (same convention as sim.render(...)[::-1])
  cls   (16,16) uint8   majority label of the cell: 0 scene/table, 1 robot/gripper, 2+k object class k (classes_train.json), 35 other object
  pur   (16,16) uint8   share of the cell's pixels with that label (0-255)
  dep   (16,16) float16 mean z-depth (m, along the optical axis) of the cell's pixels of the majority label
  dmask (16,16) bool    depth supervised here: not gripper, not an object near the gripper (held / being grasped), purity >= 0.75, finite depth
Visibility comes from MuJoCo's segmentation render, so occlusion by the arm, the fingers or a held object is handled automatically.
  dep64/mask64 (64,64) the same depth + validity at 4x4-pixel blocks (the higher-resolution depth target)
Usage: render_wrist.py [--workers 6] [--limit N]"""
import argparse, glob, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")
BUNDLE = ROOT / "outputs" / "wrist_data" / "wrist_bundle"; OUT = ROOT / "outputs" / "wrist_data" / "frames256"
SIZE, G, CAM, IN = 256, 16, "robot0_eye_in_hand", 224; OTHER = 35; NEAR = 0.07   # IN = what DINOv2 sees: the 256 render resized to 224 (cv2 INTER_AREA) -> 16x16 patches of 14 px; NEAR: objects within 7 cm of the grip site get no depth loss (held / being grasped)


def setup():
    import torch
    _o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})


class WristLab:
    def __init__(self, ad, classes):
        import mujoco
        self.mj = mujoco; self.ad = ad; e = ad.e; self.sim = ad.sim; m = self.m = self.sim.model._model; self.d = self.sim.data._data
        self.names = list(e.objects_dict) + list(e.fixtures_dict); self.nobj = len(e.objects_dict)
        base = [n.rsplit("_", 1)[0] if n.rsplit("_", 1)[-1].isdigit() else n for n in self.names]
        self.cmap = np.zeros(256, np.uint8); self.cmap[1] = 1
        for k, c in enumerate(base): self.cmap[k + 2] = 2 + classes.index(c) if c in classes else OTHER
        self.root = [int(e.obj_body_id[n]) for n in self.names]; par = m.body_parentid; trees = []
        for r in self.root:
            s = {r}
            for i in range(m.nbody):
                j = i
                while j != 0 and j not in s: j = par[j]
                if j in s: s.add(i)
            trees.append(s)
        b2l = {b: k + 2 for k, t in enumerate(trees) for b in t}
        robot = {i for i in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(("robot", "gripper", "mount"))}
        self.lut = np.array([b2l.get(int(m.geom_bodyid[g]), 1 if int(m.geom_bodyid[g]) in robot else 0) for g in range(m.ngeom)], np.uint8)
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[0] = 0; self.opt.geomgroup[1] = 1
        self.rend = mujoco.Renderer(m, SIZE, SIZE)
        self.cid = m.camera(CAM).id; self.site = ad.site

    def frame(self):
        mj, m, d, r = self.mj, self.m, self.d, self.rend
        mj.mj_forward(m, d); r.update_scene(d, camera=CAM, scene_option=self.opt); img = r.render().copy()
        r.enable_segmentation_rendering(); r.update_scene(d, camera=CAM, scene_option=self.opt); seg = r.render()[..., 0].astype(np.int32); r.disable_segmentation_rendering()
        r.enable_depth_rendering(); r.update_scene(d, camera=CAM, scene_option=self.opt); dep = r.render().copy(); r.disable_depth_rendering()
        inst = np.where(seg >= 0, self.lut[np.clip(seg, 0, m.ngeom - 1)], 0).astype(np.uint8)
        eef = d.site_xpos[self.site]; near = np.zeros(256, bool)
        for k, b in enumerate(self.root[:self.nobj]): near[k + 2] = np.linalg.norm(d.xpos[b] - eef) < NEAR
        lab = self.cmap[inst]
        cell = self.pool(lab, dep, near[inst], 16); hi = self.pool(lab, dep, near[inst], 4)
        import cv2
        return (cv2.resize(img, (IN, IN), interpolation=cv2.INTER_AREA),) + cell + hi[2:]

    @staticmethod
    def pool(lab, dep, nearpix, c):
        """Aggregate per-pixel labels/depth over c x c blocks: majority label, its share, mean depth of the majority-label pixels, and a validity mask for depth supervision."""
        g = SIZE // c; f = lambda x: x.reshape(g, c, g, c).transpose(0, 2, 1, 3).reshape(g, g, c * c)
        L, D, N = f(lab), f(dep), f(nearpix)
        cnt = np.stack([(L == v).sum(-1) for v in range(OTHER + 1)], -1); cls = cnt.argmax(-1).astype(np.uint8); pur = cnt.max(-1) / (c * c)
        sel = (L == cls[..., None]); dm = (D * sel).sum(-1) / np.maximum(sel.sum(-1), 1); nearcell = (N & sel).sum(-1) > 0.5 * sel.sum(-1)
        ok = (cls != 1) & (pur >= 0.75) & ~nearcell & np.isfinite(dm) & (dm < 3.0)
        return cls, (pur * 255).astype(np.uint8), dm.astype(np.float16), ok


def do_file(path):
    setup()
    from augment.env_adapter import LiberoAdapter
    from libero.libero import benchmark
    classes = json.load(open(ROOT / "outputs" / "vision_data" / "classes_train.json"))
    stem = Path(path).stem; out = OUT / f"{stem}.npz"
    if out.exists(): return stem, 0, 0.0
    t0 = time.time(); z = np.load(path); S = z["S"]; meta = json.loads(str(z["meta"])); R = {k: [] for k in ("img", "cls", "pur", "dep", "dmask", "dep64", "mask64")}; info = []
    if stem.startswith("farm__"):
        suite, tid = stem[6:].rsplit("_", 1); tid = int(tid); suite = suite  # e.g. libero_10_3 -> libero_10, 3
        ad = LiberoAdapter(suite, tid, cam=SIZE); lab = WristLab(ad, classes); fix = json.loads(str(z["fix"]))
        for s, (job, k, t, fi) in zip(S, meta):
            ad.set_fixture_poses(fix[fi]); ad.set_state(s)
            for key, v in zip(R, lab.frame()): R[key].append(v)
            info.append([suite, tid, job, k, t])
    else:
        name = stem[6:]; found = None
        for suite in ("libero_10", "libero_90", "libero_spatial", "libero_object", "libero_goal"):
            ts = benchmark.get_benchmark_dict()[suite]()
            for i in range(ts.get_num_tasks()):
                if ts.get_task(i).name == name: found = (suite, i)
        if found is None: return stem, 0, 0.0   # not a standard LIBERO task (e.g. a *_SWAP demo variant): skipped
        suite, tid = found; ad = LiberoAdapter(suite, tid, cam=SIZE); models = json.loads(str(z["models"])); cur = -1
        for s, (demo, t, mi) in zip(S, meta):
            if mi != cur:
                cur = mi
                if models[mi]: ad.load_demo_model(models[mi])
                lab = WristLab(ad, classes)
            ad.set_state(s)
            for key, v in zip(R, lab.frame()): R[key].append(v)
            info.append([suite, tid, demo, 0, t])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **{k: np.stack(v) for k, v in R.items()}, info=json.dumps(info))
    try: ad.close()
    except Exception: pass
    return stem, len(S), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
    a = ap.parse_args(); files = sorted(glob.glob(str(BUNDLE / "*.npz")))
    if a.only: files = [f for f in files if a.only in f]
    if a.limit: files = files[:a.limit]
    import multiprocessing as mp
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for i, (stem, nf, dt) in enumerate(ex.map(do_file, files)):
            n += nf; print(f"[{i + 1}/{len(files)}] {stem}: {nf} frames {dt:.0f}s | total {n} frames {time.time() - t0:.0f}s", flush=True)
