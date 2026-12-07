#!/usr/bin/env python3
"""Render BOTH the wrist view and the agentview for every state of the extraction bundle and write the training labels of both adapters.
Per bundle file (outputs/wrist_data/wrist_bundle/*.npz) -> outputs/wrist_data/frames_both/<stem>.npz with
  wrist (as render_wrist256.py): img(224), cls, pur, dep, dmask, dep64, mask64 (strict masks, identical definition)
     + dmask_all (16,16) / mask64_all (64,64): valid wherever depth finite & <3 m & purity>=0.75, gripper and near-gripper (held) pixels included
     + is_gripper / is_near (16,16) and grip64 / near64 (64,64): per-cell flags (majority label is gripper / cell is mostly a near-gripper object)
     (dep/dep64 always hold the real depth of the majority label, also for gripper/held cells)
  agent_img (N,256,256,3) uint8 upright (same convention as sim.render(...)[::-1])
  agent_labels  json: per frame a list of objects in the cache_features.py format
       dict(c class id (classes_train.json, -1 if not one of the 33), u, v pixel centre of the root body, z world height, yaw (world, root body), pos xyz world, kind, name, vis (pixels
       in the agentview segmentation; train_all ignores vis<30), sym) + extras: cz camera-frame depth, vfrac (vis / pixels of the projected 2D box of the object's AABB, clipped to image), inview (centre inside image)
  agent_eef     json: per frame dict(grip_px, arm_px (agentview pixels of gripper/hand/finger geoms, of the whole robot incl. gripper), in_frame, pos xyz, quat wxyz, open (finger_joint1 - finger_joint2), fq [q1,q2], u, v, cz) end effector (grip site) in the agentview
  agent_cam     json: dict(K, c2w (OpenCV convention), w2c) once per file; world = c2w @ (cz*K^-1 [u,v,1], 1)
  info, as in the wrist files.
Usage: prep_views.py --workers 8 [--limit N] [--only STR] [--thin 4 --phase-seed 0] [--part kept|rest] [--out DIR]
  --thin 4: per trajectory keep every 4th row from a random phase; the complement is rendered later with --part rest --out outputs/wrist_data/frames_both_rest"""
import argparse, glob, json, multiprocessing as mp, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "wrist")); sys.path.insert(0, str(ROOT / "scripts" / "vision"))
os.environ.setdefault("MUJOCO_GL", "egl")
BUNDLE = ROOT / "outputs" / "wrist_data" / "wrist_bundle"; OUTD = ROOT / "outputs" / "wrist_data" / "frames_both"
SIZE, OTHER, NEAR, IN = 256, 35, 0.07, 224
GL_TO_CV = np.diag([1.0, -1.0, -1.0])
CNTFILE = None   # per-file frame counters in a small memmap on /dev/shm (lock-free: each file has its own slot)
KEYS = ("img", "cls", "pur", "dep", "dmask", "dmask_all", "is_gripper", "is_near", "dep64", "mask64", "mask64_all", "grip64", "near64")


class Counter:
    def __init__(self, path, slot): self.a = np.memmap(path, dtype=np.int64, mode="r+"); self.slot = slot
    def add(self, n): self.a[self.slot] += n


def pool(lab, dep, nearpix, c):
    """Like render_wrist256.WristLab.pool, plus the 'all' mask and the gripper / near flags."""
    g = SIZE // c; f = lambda x: x.reshape(g, c, g, c).transpose(0, 2, 1, 3).reshape(g, g, c * c)
    L, D, N = f(lab), f(dep), f(nearpix)
    cnt = np.stack([(L == v).sum(-1) for v in range(OTHER + 1)], -1); cls = cnt.argmax(-1).astype(np.uint8); pur = cnt.max(-1) / (c * c)
    sel = (L == cls[..., None]); dm = (D * sel).sum(-1) / np.maximum(sel.sum(-1), 1); nearcell = (N & sel).sum(-1) > 0.5 * sel.sum(-1)
    base = (pur >= 0.75) & np.isfinite(dm) & (dm < 3.0)
    ok = base & (cls != 1) & ~nearcell; ok_all = base
    return cls, (pur * 255).astype(np.uint8), dm.astype(np.float16), ok, ok_all, cls == 1, nearcell


class BothLab:
    def __init__(self, ad, classes):
        from render_wrist256 import WristLab
        from augment.symmetry import kind as sym_kind
        import mujoco
        self.mj = mujoco; w = self.w = WristLab(ad, classes); self.ad = ad; self.m = w.m; self.d = w.d; self.rend = w.rend; self.opt = w.opt
        e = ad.e; self.kind = ["object"] * len(e.objects_dict) + ["fixture"] * len(e.fixtures_dict)
        self.base = [n.rsplit("_", 1)[0] if n.rsplit("_", 1)[-1].isdigit() else n for n in w.names]
        self.cid = [classes.index(c) if c in classes else -1 for c in self.base]; self.sym = [sym_kind(c) for c in self.base]
        m, d = self.m, self.d; mujoco.mj_forward(m, d)
        cid = m.camera("agentview").id
        c2w = np.eye(4); c2w[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ GL_TO_CV; c2w[:3, 3] = d.cam_xpos[cid]
        fy = SIZE / (2 * np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)); self.K = np.array([[fy, 0, SIZE / 2], [0, fy, SIZE / 2], [0, 0, 1.0]]); self.c2w = c2w; self.w2c = np.linalg.inv(c2w)
        self.cam = dict(K=self.K.tolist(), c2w=c2w.tolist(), w2c=self.w2c.tolist())
        self.fj = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("gripper0_finger_joint1", "gripper0_finger_joint2")]
        if min(self.fj) < 0:
            fj = [j for j in range(m.njnt) if "finger_joint" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "")]; self.fj = fj[:2]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.fj]
        bn = lambda g: (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "")
        self.gripg = np.array([bn(g).startswith("gripper") or "hand" in bn(g) or "finger" in bn(g) for g in range(m.ngeom)] + [False])   # gripper/hand/finger geoms (index -1 = background -> last entry False)
        self.armg = np.array([int(w.lut[g]) == 1 for g in range(m.ngeom)] + [False])
        # per-object geom lists for the projected AABB (visual group 1), body-local aabb corners
        self.geoms = [[g for g in range(m.ngeom) if m.geom_group[g] == 1 and int(w.lut[g]) == k + 2] for k in range(len(w.root))]
        self.corners = {}
        for k, gs in enumerate(self.geoms):
            cs = []
            for g in gs:
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                for s in np.ndindex(2, 2, 2): cs.append((g, c + h * (2 * np.array(s) - 1)))
            self.corners[k] = cs

    def proj(self, P):
        x = P @ self.w2c[:3, :3].T + self.w2c[:3, 3]; u = x @ self.K.T; return u[:, :2] / u[:, 2:3], x[:, 2]

    def frame(self):
        mj, m, d, r, w = self.mj, self.m, self.d, self.rend, self.w
        mj.mj_forward(m, d)
        # --- wrist (3 renders) ---
        r.update_scene(d, camera="robot0_eye_in_hand", scene_option=self.opt); img = r.render().copy()
        r.enable_segmentation_rendering(); r.update_scene(d, camera="robot0_eye_in_hand", scene_option=self.opt); seg = r.render()[..., 0].astype(np.int32)
        r.disable_segmentation_rendering()
        r.enable_depth_rendering(); r.update_scene(d, camera="robot0_eye_in_hand", scene_option=self.opt); dep = r.render().copy(); r.disable_depth_rendering()
        inst = np.where(seg >= 0, w.lut[np.clip(seg, 0, m.ngeom - 1)], 0).astype(np.uint8)
        eef = d.site_xpos[w.site]; near = np.zeros(256, bool)
        for k, b in enumerate(w.root[:w.nobj]): near[k + 2] = np.linalg.norm(d.xpos[b] - eef) < NEAR
        lab = w.cmap[inst]; nm = near[inst]
        c = pool(lab, dep, nm, 16); h = pool(lab, dep, nm, 4)
        import cv2
        wr0 = cv2.resize(img, (IN, IN), interpolation=cv2.INTER_AREA)
        wr = (wr0, c[0], c[1], c[2], c[3], c[4], c[5], c[6], h[2], h[3], h[4], h[5], h[6])
        # --- agentview (2 renders) ---
        r.update_scene(d, camera="agentview", scene_option=self.opt); aimg = r.render().copy()
        r.enable_segmentation_rendering(); r.update_scene(d, camera="agentview", scene_option=self.opt); s2 = r.render()[..., 0].astype(np.int32); r.disable_segmentation_rendering()
        ai = np.where(s2 >= 0, w.lut[np.clip(s2, 0, m.ngeom - 1)], 0).astype(np.uint8)
        vis = np.bincount(ai.ravel(), minlength=len(w.names) + 2)
        objs = []
        for k, b in enumerate(w.root):
            p = d.xpos[b]; uv, cz = self.proj(p[None]); R = d.xmat[b].reshape(3, 3); yaw = float(np.arctan2(R[1, 0], R[0, 0]))
            full = 0
            if self.corners[k]:
                pts = np.array([d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ cc for g, cc in self.corners[k]])
                if (self.w2c[:3, :3] @ pts.T + self.w2c[:3, 3:4])[2].min() > 0.01:
                    q, _ = self.proj(pts); x0, y0 = np.clip(q.min(0), 0, SIZE); x1, y1 = np.clip(q.max(0), 0, SIZE); full = max((x1 - x0) * (y1 - y0), 1.0)
            v = int(vis[k + 2]); u0, v0 = float(uv[0, 0]), float(uv[0, 1])
            objs.append(dict(c=self.cid[k], u=u0, v=v0, z=float(p[2]), yaw=yaw, pos=p.tolist(), kind=self.kind[k], name=self.base[k], vis=v, sym=self.sym[k], cz=float(cz[0]),
                             vfrac=float(min(1.0, v / full)) if full else 0.0, inview=bool(0 <= u0 < SIZE and 0 <= v0 < SIZE and cz[0] > 0)))
        q = np.zeros(4); mj.mju_mat2Quat(q, d.site_xmat[w.site]); uv, cz = self.proj(eef[None]); fq = [float(d.qpos[a]) for a in self.qadr]
        sg = np.where(s2 >= 0, s2, m.ngeom)
        ee = dict(grip_px=int(self.gripg[sg].sum()), arm_px=int(self.armg[sg].sum()), in_frame=bool(0 <= uv[0, 0] < SIZE and 0 <= uv[0, 1] < SIZE and cz[0] > 0), pos=eef.tolist(), quat=q.tolist(), open=fq[0] - fq[1] if len(fq) == 2 else 0.0, fq=fq, u=float(uv[0, 0]), v=float(uv[0, 1]), cz=float(cz[0]))
        return wr, aimg, objs, ee


_TASKS = None
def find_task(name):
    global _TASKS
    if _TASKS is None:
        from libero.libero import benchmark
        _TASKS = {}
        for suite in ("libero_10", "libero_90", "libero_spatial", "libero_object", "libero_goal"):
            ts = benchmark.get_benchmark_dict()[suite]()
            for i in range(ts.get_num_tasks()): _TASKS[ts.get_task(i).name] = (suite, i)
    return _TASKS.get(name)


def sel_idx(stem, meta, thin, seed, part):
    """Rows to render. Group by trajectory (farm: job|attempt, orig: demo), sort by t, keep every `thin`-th row from a per-trajectory random phase (crc32 of the key + seed);
    a trajectory always keeps >= 1 row. part='rest' returns the complement (rows for a later render into frames_both_rest/)."""
    import zlib
    if thin <= 1: return list(range(len(meta))) if part == "kept" else []
    tr = {}
    for i, m in enumerate(meta):
        key = f"{stem}|{m[0]}|{m[1]}" if stem.startswith("farm__") else f"{stem}|{m[0]}"; tr.setdefault(key, []).append((m[2] if stem.startswith("farm__") else m[1], i))
    keep = []
    for key, rows in tr.items():
        rows.sort(); ph = zlib.crc32(f"{key}|{seed}".encode()) % thin; kp = [i for j, (t, i) in enumerate(rows) if j % thin == ph] or [rows[0][1]]
        keep += kp if part == "kept" else [i for t, i in rows if i not in set(kp)]
    return sorted(keep)


def do_file(job):
    r = _do_file(job)
    if r[3] and not r[3].startswith('skipped'):   # one retry from scratch (rare EGL/segmentation glitch under load)
        r2 = _do_file(job)
        if not r2[3]: return r2[:3] + ('retry ok',)
        return r2
    return r


def _do_file(job):
    path, out_dir, thin, seed, part, cpath, slot = job; CNT = Counter(cpath, slot)
    from render_wrist256 import setup
    setup(); stem = Path(path).stem; out = Path(out_dir) / f"{stem}.npz"
    if out.exists(): return stem, 0, 0.0, ""
    from augment.env_adapter import LiberoAdapter
    from libero.libero import benchmark
    classes = json.load(open(ROOT / "outputs" / "vision_data" / "classes_train.json"))
    t0 = time.time(); z = np.load(path); S = z["S"]; meta = json.loads(str(z["meta"])); idx = sel_idx(stem, meta, thin, seed, part)
    R = {k: [] for k in KEYS}; AI, AL, AE, info = [], [], [], []; lab = None; cam = None; ad = None; pend = 0

    def add(s):
        nonlocal pend
        wr, ai, objs, ee = lab.frame()
        for k, v in zip(KEYS, wr): R[k].append(v)
        AI.append(ai); AL.append(objs); AE.append(ee); pend += 1
        if pend >= 50:
            CNT.add(pend); pend = 0
    try:
        if stem.startswith("farm__"):
            if "suite" in z.files: suite, tid = str(z["suite"]), int(z["tid"])        # v2 bundles (fixture swaps, transplant / surface swap)
            else: suite, tid = stem[6:].rsplit("_", 1); tid = int(tid)
            bddl = str(z["bddl"]) if "bddl" in z.files and str(z["bddl"]) else None    # generated task file (transplant, re-target, surface swap)
            ad = LiberoAdapter(suite, tid, cam=SIZE, bddl=bddl); lab = BothLab(ad, classes); cam = lab.cam; fix = json.loads(str(z["fix"]))
            for i in idx:
                job, k, t, fi = meta[i]; ad.set_fixture_poses(fix[fi]); ad.set_state(S[i]); add(S[i]); info.append([suite, tid, job, k, t])
        else:
            found = find_task(stem[6:])
            if found is None:
                CNT.add(len(idx))
                return stem, 0, 0.0, "skipped (not a standard LIBERO task)"
            suite, tid = found; ad = LiberoAdapter(suite, tid, cam=SIZE); models = json.loads(str(z["models"])); cur = -1
            for i in idx:
                demo, t, mi = meta[i]
                if mi != cur:
                    cur = mi
                    if models[mi]: ad.load_demo_model(models[mi])
                    lab = BothLab(ad, classes); cam = lab.cam
                ad.set_state(S[i]); add(S[i]); info.append([suite, tid, demo, 0, t])
        CNT.add(pend)
        Path(out_dir).mkdir(parents=True, exist_ok=True); tmp = Path(str(out) + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **{k: np.stack(v) for k, v in R.items()}, agent_img=np.stack(AI), agent_labels=json.dumps(AL), agent_eef=json.dumps(AE), agent_cam=json.dumps(cam), info=json.dumps(info))
        os.replace(tmp, out)
        try: ad.close()
        except Exception: pass
        return stem, len(AI), time.time() - t0, ""
    except Exception:
        return stem, 0, time.time() - t0, traceback.format_exc()[-600:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--thin", type=int, default=1); ap.add_argument("--phase-seed", type=int, default=0); ap.add_argument("--part", default="kept", choices=["kept", "rest"]); ap.add_argument("--out", default=str(OUTD)); ap.add_argument("--progress", default=str(ROOT / "progress_prep.txt")); ap.add_argument("--stage", default="render"); ap.add_argument("--bundle", default=str(BUNDLE))
    a = ap.parse_args(); files = sorted(glob.glob(str(Path(a.bundle) / "*.npz")))
    if a.only: files = [f for f in files if a.only in f]
    if a.limit: files = files[::max(1, len(files) // a.limit)][:a.limit]
    files.sort(key=lambda f: -os.path.getsize(f))   # biggest first: best load balance
    ns = {f: len(sel_idx(Path(f).stem, json.loads(str(np.load(f)["meta"])), a.thin, a.phase_seed, a.part)) for f in files}; total = sum(ns.values())
    todo = [f for f in files if not (Path(a.out) / f"{Path(f).stem}.npz").exists()]; pre = total - sum(ns[f] for f in todo)
    cpath = f"/dev/shm/prep_counts_{os.getpid()}"; cnt = np.memmap(cpath, dtype=np.int64, mode="w+", shape=(len(todo) + 1,)); t0 = int(time.time()); prog = Path(a.progress); fails = []
    def wp(done): prog.write_text(f"{a.stage} {done} {total} {t0} {int(time.time())}\n")
    wp(pre); print(f"{len(files)} files, {total} states, {len(todo)} to do, {pre} already done, workers {a.workers}", flush=True)
    ex = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"))
    futs = [ex.submit(do_file, (f, a.out, a.thin, a.phase_seed, a.part, cpath, j)) for j, f in enumerate(todo)]; seen = set(); last = 0
    while len(seen) < len(futs):
        time.sleep(1)
        if time.time() - last >= 5: wp(pre + int(cnt.sum())); last = time.time()
        for i, fu in enumerate(futs):
            if i not in seen and fu.done():
                seen.add(i); stem, n, dt, err = fu.result(); print(f"{stem}: {n} frames {dt:.0f}s {err[-300:] if err else ''}", flush=True)
                if err and "skipped" not in err: fails.append(stem)
    wp(pre + int(cnt.sum())); ex.shutdown(); os.remove(cpath); print(f"DONE {total} states in {time.time() - t0}s; failed files: {fails}", flush=True)
