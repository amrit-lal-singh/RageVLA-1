#!/usr/bin/env python3
"""DiT data preparation, stage 0 + 1 (libero env, python 3.8): trajectory table + rendered samples.  Spec: docs/dit_design.md sections 3-4.

Stage 0 (--stage 0): builds outputs/dit_data/traj.json and outputs/dit_data/actions.npy
   original LIBERO demos  ./data/libero_demos_all/*_demo.hdf5            (states + actions; non-standard tasks, e.g. *_SWAP variants, are skipped)
   augmented successes    ~/rvla_ws/augmentation/out/farm_full/<suite>_<tid>/demo_*__{pick,dest,swap,props}__r0.{npz,json}  ('runtime' is NOT used)
   traj.json = {"args":..., "tasks":[sorted LIBERO task names], "trajs":[{id, source 'orig'|'aug', file, key, task, suite, tid, task_id, instruction, type, n_steps, offset, phase, val}]}
   (offset = row of the trajectory's first action in actions.npy (float32 (T,7), all trajectories concatenated); val = md5('stem|job|attempt') % 20 == 0, the rule of the perception trainings)
   samples = (trajectory, t) with t = phase, phase+stride, ...; phase = crc32(source|file|key) % stride (seeded per trajectory).
Stage 1 (--stage 1): renders every sample into shards outputs/dit_data/render/<source>__<task>__<part>.npz (atomic, resumable, workers, one retry per shard):
   agent_img (n,256,256,3) uint8 upright | wrist_img (n,224,224,3) uint8 upright (256 render -> INTER_AREA) | prop (n,8) f32 = [eef pos - robot base (3), eef axis-angle (3), 2 finger qpos]
   base (n,3) f32 world position of the robot base body | traj_id (n) | t (n) | K (3,3) | c2w (4,4) agentview camera (OpenCV convention, upright image) | cam_dev (max deviation of c2w in the shard)
   ground truth for checks: gt_cls (n,G) int16 (33-class id of classes_train.json, -1 = other / padding) | gt_pos (n,G,3) world | gt_uv (n,G,2) pixel | gt_yaw (n,G) | gt_vis (n,G) int32 pixels in the agentview
   segmentation (only with --gt-vis, else -1) | gt_fix (G) bool is-fixture | gt_names json list.
Usage: prep_dit_render.py --stage all --workers 20 [--tasks a,b] [--limit N]      status: PREP_PROGRESS=<out>/progress_render.txt bash scripts/prep/status.sh
       prep_dit_render.py --check-equiv --tasks <task>        compares the render path with the usual LIBERO env observation."""
import argparse, glob, hashlib, json, multiprocessing as mp, os, sys, time, traceback, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts" / "wrist"))
os.environ.setdefault("MUJOCO_GL", "egl")
HOME = Path.home()
DEMOS = HOME / "rvla_ws/data/libero_demos_all"; FARM = HOME / "rvla_ws/augmentation/out/farm_full"; OUT = ROOT / "outputs" / "dit_data"
TYPES = ("pick", "dest", "swap", "props"); SIZE, IN, GMAX = 256, 224, 40; MAX_WORKERS = 20
SUITES = ("libero_10", "libero_90", "libero_spatial", "libero_object", "libero_goal")


def setup():                      # torch.load defaults (the LIBERO init-state files are pickles); same patch as the other prep scripts
    import torch
    _o = torch.load; torch.load = lambda *a, **k: _o(*a, **{**k, "weights_only": False})


def write_progress(path, stage, done, total, t0):
    tmp = str(path) + ".tmp"; Path(tmp).write_text(f"{stage} {done} {total} {t0} {int(time.time())}\n"); os.replace(tmp, path)


# ---------------------------------------------------------------- stage 0
def libero_tasks():
    """name -> (suite, tid, language) for every standard LIBERO task."""
    from libero.libero import benchmark
    out = {}
    for suite in SUITES:
        ts = benchmark.get_benchmark_dict()[suite]()
        for i in range(ts.get_num_tasks()):
            t = ts.get_task(i); out[t.name] = (suite, i, t.language)
    return out


def is_val(stem, job, att): return int(hashlib.md5(f"{stem}|{job}|{att}".encode()).hexdigest(), 16) % 20 == 0


def stage0_task(args):
    """All trajectory entries (+ their actions) of ONE task: original demos and the selected augmented successes."""
    import h5py
    name, suite, tid, lang, farm_dir, orig_file, n_orig, n_aug, seed = args
    ents, acts = [], []
    if orig_file and n_orig:
        with h5py.File(orig_file, "r") as h:
            keys = sorted(h["data"].keys(), key=lambda k: int(k.split("_")[1]))[:n_orig]
            for k in keys:
                a = h["data"][k]["actions"][()].astype(np.float32); ns = h["data"][k]["states"].shape[0]
                assert len(a) == ns, (orig_file, k, len(a), ns)
                ents.append(dict(source="orig", file=os.path.basename(orig_file), key=k, task=name, suite=suite, tid=tid, instruction=lang, type="demo", n_steps=len(a),
                                 val=is_val(f"orig__{name}", k, 0))); acts.append(a)
    if farm_dir and n_aug:
        by = {t: [] for t in TYPES}
        for t in TYPES:
            for f in sorted(glob.glob(f"{farm_dir}/demo_*__{t}__r0.npz")):
                try: js = json.load(open(f[:-4] + ".json"))
                except Exception: continue
                ks = [x["k"] for x in js["attempts"] if x.get("success")]
                if ks: by[t].append((f, ks))
        rng = np.random.default_rng(zlib.crc32(f"{name}|{seed}".encode()))
        for t in TYPES: rng.shuffle(by[t])                                   # demos in random order within each type
        import collections
        dq = {t: collections.deque((f, list(rng.permutation(ks))) for f, ks in by[t]) for t in TYPES}; chosen = []
        while len(chosen) < n_aug and any(dq.values()):                      # round robin over types, then over the demo files of that type, one attempt per visit
            for t in TYPES:
                if dq[t] and len(chosen) < n_aug:
                    f, ks = dq[t].popleft(); chosen.append((f, int(ks.pop())))
                    if ks: dq[t].append((f, ks))
        cache = {}
        for f, k in sorted(chosen):
            if f not in cache: cache = {f: np.load(f)}
            z = cache[f]; a = z[f"a{k}"].astype(np.float32); assert len(a) == z[f"s{k}"].shape[0], (f, k)
            job = os.path.basename(f); stem = f"farm__{os.path.basename(farm_dir)}"
            ents.append(dict(source="aug", file=f"{os.path.basename(farm_dir)}/{job}", key=str(k), task=name, suite=suite, tid=tid, instruction=lang, type=job.split("__")[1], n_steps=len(a),
                             val=is_val(stem, job, k))); acts.append(a)
    return name, ents, acts


def stage0(a, out):
    setup(); tasks = libero_tasks(); names = sorted(tasks); tid_of = {n: i for i, n in enumerate(names)}
    sel = [s for s in a.tasks.split(",") if s]; ok = lambda n, d: not sel or any(s in n or s == d for s in sel)
    orig = {}
    for f in sorted(glob.glob(str(DEMOS / "*_demo.hdf5"))):
        n = os.path.basename(f)[:-10]
        if n in tasks and ok(n, "%s_%d" % tasks[n][:2]): orig[n] = f
    skipped = [os.path.basename(f) for f in glob.glob(str(DEMOS / "*_demo.hdf5")) if os.path.basename(f)[:-10] not in tasks]
    farm = {}
    for d in sorted(glob.glob(str(FARM / "*_*"))):
        base = os.path.basename(d); suite, tid = base.rsplit("_", 1)
        if suite not in SUITES or not tid.isdigit(): continue
        ts = [n for n, (s, i, _) in tasks.items() if s == suite and i == int(tid)]
        if ts and ok(ts[0], base): farm[ts[0]] = d
    jobs = [(n, *tasks[n][:2], tasks[n][2], farm.get(n), orig.get(n), a.orig_demos_per_task, a.aug_per_task, a.seed) for n in sorted(set(orig) | set(farm))]
    t0 = int(time.time()); prog = out / "progress_traj.txt"; write_progress(prog, "stage0 tasks", 0, len(jobs), t0); res = []
    with ProcessPoolExecutor(min(a.workers, MAX_WORKERS), mp_context=mp.get_context("spawn")) as ex:
        for i, r in enumerate(ex.map(stage0_task, jobs)):
            res.append(r); write_progress(prog, "stage0 tasks", i + 1, len(jobs), t0)
    trajs, acts, off = [], [], 0
    for name, ents, ac in sorted(res, key=lambda r: r[0]):
        for e, x in zip(ents, ac):
            e.update(id=len(trajs), task_id=tid_of[name], offset=off, phase=zlib.crc32(f"{e['source']}|{e['file']}|{e['key']}".encode()) % a.stride)
            off += len(x); trajs.append(e); acts.append(x)
            if a.limit and len(trajs) >= a.limit: break
        if a.limit and len(trajs) >= a.limit: break
    A = np.concatenate(acts).astype(np.float32); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "actions.npy", A)
    meta = dict(args=vars(a), tasks=names, trajs=trajs, skipped_nonstandard=skipped)
    tmp = out / "traj.json.tmp"; tmp.write_text(json.dumps(meta)); os.replace(tmp, out / "traj.json")
    ns = sum(len(range(e["phase"], e["n_steps"], a.stride)) for e in trajs)
    print(f"stage 0: {len(trajs)} trajectories ({sum(e['source'] == 'orig' for e in trajs)} orig, {sum(e['source'] == 'aug' for e in trajs)} aug), {len(A)} actions, {ns} samples at stride {a.stride}, "
          f"{sum(e['val'] for e in trajs)} val trajectories, {len(set(e['task'] for e in trajs))} tasks; skipped non-standard demo files: {len(skipped)}; {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- stage 1
def quat2axisangle(q):            # xyzw -> axis-angle, the function the standard LIBERO eval uses for robot0_eef_quat
    q = np.array(q, dtype=np.float64); q[3] = np.clip(q[3], -1.0, 1.0); den = np.sqrt(1.0 - q[3] * q[3])
    return np.zeros(3) if np.isclose(den, 0.0) else (q[:3] * 2.0 * np.arccos(q[3])) / den


class Lab:
    """Renders the standard LIBERO agentview + eye-in-hand cameras (256x256) with plain MuJoCo (same geom groups as robosuite) for the current state of the adapter."""
    def __init__(self, ad, classes, gt_vis=False, wrist_size=None):
        import mujoco
        self.wrist_size = wrist_size or IN                            # 224 (DiT v1/v2 wrist) or 256 = native render, no resize (DiT3 / wrist v4)
        self.mj = mujoco; self.ad = ad; e = ad.e; m = self.m = ad.sim.model._model; d = self.d = ad.sim.data._data
        self.opt = mujoco.MjvOption(); self.opt.geomgroup[0] = 0; self.opt.geomgroup[1] = 1
        self.rend = mujoco.Renderer(m, SIZE, SIZE); self.site = ad.site
        rb = e.robots[0]; self.eef_body = m.body(rb.robot_model.eef_name).id; self.fidx = list(rb._ref_gripper_joint_pos_indexes); self.base_id = m.body("robot0_base").id
        self.names = list(e.objects_dict) + list(e.fixtures_dict); self.nobj = len(e.objects_dict)
        base = [n.rsplit("_", 1)[0] if n.rsplit("_", 1)[-1].isdigit() else n for n in self.names]
        self.cid = np.array([classes.index(c) if c in classes else -1 for c in base], np.int16); self.root = [int(e.obj_body_id[n]) for n in self.names]
        self.gt_vis = gt_vis; self.cam_a = m.camera("agentview").id; self.cam_w = m.camera("robot0_eye_in_hand").id
        if gt_vis:                                                    # geom -> object index (+2); robot / table = 0
            par = m.body_parentid; self.lut = np.zeros(m.ngeom + 1, np.int32); trees = []
            for r in self.root:
                s = {r}
                for i in range(m.nbody):
                    j = i
                    while j != 0 and j not in s: j = par[j]
                    if j in s: s.add(i)
                trees.append(s)
            for g in range(m.ngeom):
                for k, t in enumerate(trees):
                    if int(m.geom_bodyid[g]) in t: self.lut[g] = k + 1; break

    def close(self):
        try: self.rend.close()
        except Exception: pass

    def camera(self):
        d = self.d; c2w = np.eye(4); c2w[:3, :3] = d.cam_xmat[self.cam_a].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]); c2w[:3, 3] = d.cam_xpos[self.cam_a]
        fy = SIZE / (2 * np.tan(np.deg2rad(self.m.cam_fovy[self.cam_a]) / 2)); K = np.array([[fy, 0, SIZE / 2], [0, fy, SIZE / 2], [0, 0, 1.0]]); return K, c2w

    def images(self):             # the state must be forwarded (set_state does it)
        import cv2
        r = self.rend; r.update_scene(self.d, camera="agentview", scene_option=self.opt); ai = r.render().copy()
        r.update_scene(self.d, camera="robot0_eye_in_hand", scene_option=self.opt); wi = r.render().copy()
        if self.wrist_size != SIZE: wi = cv2.resize(wi, (self.wrist_size, self.wrist_size), interpolation=cv2.INTER_AREA)
        return ai, wi

    def prop(self):
        d = self.d; base = d.xpos[self.base_id].copy(); q = d.xquat[self.eef_body]            # wxyz
        aa = quat2axisangle([q[1], q[2], q[3], q[0]]); return np.concatenate([d.site_xpos[self.site] - base, aa, d.qpos[self.fidx]]).astype(np.float32), base.astype(np.float32)

    def gt(self, K, c2w):
        d = self.d; w2c = np.linalg.inv(c2w); G = len(self.names); pos = np.array([d.xpos[b] for b in self.root]); yaw = np.array([np.arctan2(d.xmat[b][3], d.xmat[b][0]) for b in self.root])
        x = pos @ w2c[:3, :3].T + w2c[:3, 3]; uv = (x @ K.T); uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        vis = np.full(G, -1, np.int32)
        if self.gt_vis:
            r = self.rend; r.enable_segmentation_rendering(); r.update_scene(d, camera="agentview", scene_option=self.opt); s = r.render()[..., 0].astype(np.int32); r.disable_segmentation_rendering()
            idx = np.where(s >= 0, self.lut[np.clip(s, 0, self.m.ngeom - 1)], 0); vis = np.bincount(idx.ravel(), minlength=G + 1)[1:G + 1].astype(np.int32)
        return pos, uv, yaw, vis


_W = {}   # per worker process: cached adapter + lab (rebuilt when the task / source changes)


def get_adapter(tr, classes, gt_vis):
    from augment.env_adapter import LiberoAdapter
    key = (tr["source"], tr["suite"], tr["tid"], tr.get("bddl") or "", gt_vis)
    if _W.get("key") != key:
        if _W.get("lab") is not None: _W["lab"].close()
        if _W.get("ad") is not None:
            try: _W["ad"].close()
            except Exception: pass
        ad = LiberoAdapter(tr["suite"], tr["tid"], cam=SIZE, bddl=tr.get("bddl") or None); _W.update(key=key, ad=ad, lab=Lab(ad, classes, gt_vis), base_fix=ad.fixture_poses(), model_done=None)
    return _W["ad"]


def load_traj(tr, classes, gt_vis, farm, demos):
    """Sets the adapter up for a trajectory (model file / fixture poses) and returns (adapter, lab, states (T,D))."""
    ad = get_adapter(tr, classes, gt_vis)
    if tr["source"] == "orig":
        import h5py
        with h5py.File(Path(demos) / tr["file"], "r") as h:
            g = h["data"][tr["key"]]; S = g["states"][()]; mf = g.attrs["model_file"] if "model_file" in g.attrs else ""
        mf = mf.decode() if isinstance(mf, bytes) else mf
        if mf:
            ad.load_demo_model(mf); _W["lab"].close(); _W["lab"] = Lab(ad, classes, gt_vis)
    else:
        f = Path(tr.get("root") or farm) / tr["file"]; k = int(tr["key"])
        if _W.get("npz_file") != str(f): _W["npz_file"] = str(f); _W["npz"] = np.load(f); _W["js"] = {x["k"]: x for x in json.load(open(str(f)[:-4] + ".json"))["attempts"]}
        S = _W["npz"][f"s{k}"]; ad.set_fixture_poses(_W["base_fix"]); ad.set_fixture_poses(_W["js"][k].get("fixture_poses") or {})
    return ad, _W["lab"], S


def render_shard(job):
    out_path, trs, ts_list, classes, gt_vis, farm, demos, compress, cpath, slot = job
    cnt = np.memmap(cpath, dtype=np.int64, mode="r+"); setup(); import cv2; cv2.setNumThreads(1)
    t0 = time.time(); R = {k: [] for k in ("agent_img", "wrist_img", "prop", "base", "traj_id", "t", "gt_cls", "gt_pos", "gt_uv", "gt_yaw", "gt_vis")}; Ks, c2ws = [], []; pend = 0; names = None; fixf = None
    t_load = 0.0
    for tr, ts in zip(trs, ts_list):
        t1 = time.time(); ad, lab, S = load_traj(tr, classes, gt_vis, farm, demos); t_load += time.time() - t1; names = lab.names; fixf = np.arange(len(names)) >= lab.nobj
        for t in ts:
            ad.set_state(S[t]); K, c2w = lab.camera(); ai, wi = lab.images(); p, b = lab.prop(); pos, uv, yaw, vis = lab.gt(K, c2w); Ks.append(K); c2ws.append(c2w)
            for k, v in zip(R, (ai, wi, p, b, tr["id"], t, lab.cid, pos, uv, yaw, vis)): R[k].append(v)
            pend += 1
            if pend >= 25: cnt[slot] += pend; pend = 0
    cnt[slot] += pend
    n = len(R["t"]); c2w0 = c2ws[0]; dev = float(max(np.abs(c - c2w0).max() for c in c2ws)); G = len(names)
    out = dict(agent_img=np.stack(R["agent_img"]), wrist_img=np.stack(R["wrist_img"]), prop=np.stack(R["prop"]), base=np.stack(R["base"]), traj_id=np.array(R["traj_id"], np.int32), t=np.array(R["t"], np.int32),
               K=Ks[0], c2w=c2w0, cam_dev=np.float64(dev), gt_cls=np.stack(R["gt_cls"]), gt_pos=np.stack(R["gt_pos"]).astype(np.float32), gt_uv=np.stack(R["gt_uv"]).astype(np.float32),
               gt_yaw=np.stack(R["gt_yaw"]).astype(np.float32), gt_vis=np.stack(R["gt_vis"]), gt_fix=fixf, gt_names=json.dumps(names))
    if G > GMAX: print(f"WARNING {out_path}: {G} objects > {GMAX}", flush=True)
    tmp = Path(str(out_path) + ".tmp"); Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f: (np.savez_compressed if compress else np.savez)(f, **out)
    os.replace(tmp, out_path); return Path(out_path).name, n, time.time() - t0, "", t_load


def render_job(job):
    try: r = render_shard(job)
    except Exception: r = (Path(job[0]).name, 0, 0.0, traceback.format_exc()[-700:], 0.0)
    if r[3]:                                                   # one retry from scratch (rare EGL glitch under load)
        _W.clear()
        try: r = render_shard(job)[:3] + ("retry ok", 0.0)
        except Exception: r = (Path(job[0]).name, 0, 0.0, traceback.format_exc()[-700:], 0.0)
    return r


def render_bundle(jobs): return [render_job(j) for j in jobs]


def make_jobs(tj, out_dir, shard_size, stride, farm, demos, compress, gt_vis):
    classes = json.load(open(ROOT / "outputs" / "vision_data" / "classes_train.json")); by = {}
    for tr in tj["trajs"]: by.setdefault((tr["source"], tr["task"], tr.get("bddl") or ""), []).append(tr)      # generated scenes (bddl) get their own shards
    jobs = []
    for (src, task0, bddl), trs in sorted(by.items()):
        task = task0 + ("@" + Path(bddl).stem if bddl else "")
        part, cur, ts_cur, n = 0, [], [], 0
        for tr in sorted(trs, key=lambda x: x["id"]):
            ts = list(range(tr["phase"], tr["n_steps"], stride))
            if not ts: continue
            cur.append(tr); ts_cur.append(ts); n += len(ts)
            if n >= shard_size: jobs.append((str(Path(out_dir) / f"{src}__{task}__{part:03d}.npz"), cur, ts_cur, n)); part += 1; cur, ts_cur, n = [], [], 0
        if cur: jobs.append((str(Path(out_dir) / f"{src}__{task}__{part:03d}.npz"), cur, ts_cur, n))
    return classes, jobs


def stage1(a, out):
    tj = json.load(open(out / "traj.json")); rdir = out / "render"; rdir.mkdir(parents=True, exist_ok=True)
    classes, jobs = make_jobs(tj, rdir, a.shard_size, a.stride, FARM, DEMOS, a.compress, a.gt_vis)
    jobs = jobs[::a.shard_step]
    if a.shard_limit: jobs = jobs[:a.shard_limit]
    total_all = sum(j[3] for j in jobs); todo = [j for j in jobs if not os.path.exists(j[0])]; total = sum(j[3] for j in todo); w = min(a.workers, MAX_WORKERS)
    cpath = f"/dev/shm/dit_render_counts_{os.getpid()}"; cnt = np.memmap(cpath, dtype=np.int64, mode="w+", shape=(len(todo) + 1,)); t0 = int(time.time()); prog = Path(a.progress)
    stage = f"render ({total_all - total} of {total_all} samples already done)"; write_progress(prog, stage, 0, max(total, 1), t0)
    print(f"{len(jobs)} shards, {total_all} samples, {len(todo)} shards ({total} samples) to do, workers {w}", flush=True)
    fails = []; ex = ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"))
    # bundles: consecutive shards of the same (source, task) go to ONE worker, which keeps its LIBERO env/adapter between them (building it costs ~5 s per shard otherwise); biggest bundles first
    bundles = {}
    for i, j in enumerate(todo):
        key = os.path.basename(j[0]).rsplit("__", 1)[0] if a.bundle else j[0]; bundles.setdefault(key, []).append((i, j))
    bl = sorted(bundles.values(), key=lambda b: -sum(x[1][3] for x in b))
    futs = [ex.submit(render_bundle, [(j[0], j[1], j[2], classes, a.gt_vis, str(FARM), str(DEMOS), a.compress, cpath, i) for i, j in b]) for b in bl]; seen = set(); last = 0
    while len(seen) < len(futs):
        time.sleep(1)
        if time.time() - last >= 5: write_progress(prog, stage, int(cnt.sum()), max(total, 1), t0); last = time.time()
        for i, fu in enumerate(futs):
            if i not in seen and fu.done():
                seen.add(i)
                for name, n, dt, err, tl in fu.result():
                    print(f"{name}: {n} samples {dt:.1f}s (model/adapter loading {tl:.1f}s) {err[-300:] if err else ''}", flush=True)
                    if err and err != "retry ok": fails.append(name)
    write_progress(prog, stage, int(cnt.sum()), max(total, 1), t0); ex.shutdown(); os.remove(cpath)
    print(f"DONE {total} samples in {time.time() - t0:.0f}s; failed shards: {fails}", flush=True)


# ---------------------------------------------------------------- equivalence check
def check_equiv(a, out):
    """Render path vs the usual LIBERO env observation on 3 states (orig + aug): mean abs pixel difference of the agentview, wrist, and the proprio."""
    setup(); import cv2, mujoco
    tj = json.load(open(out / "traj.json")); classes = json.load(open(ROOT / "outputs" / "vision_data" / "classes_train.json")); pick = []
    for src in ("orig", "aug"):
        for tr in tj["trajs"]:
            if tr["source"] == src: pick.append(tr); break
    res = []
    for tr in pick:
        ad, lab, S = load_traj(tr, classes, False, FARM, DEMOS)
        for t in ((0, len(S) // 2) if tr["source"] == "orig" else (len(S) // 3,)):
            ad.set_state(S[t]); ai, wi = lab.images(); p, b = lab.prop()
            obs = ad.e._get_observations(force_update=True); eo = obs["agentview_image"]; wo = obs["robot0_eye_in_hand_image"]
            sr = ad.sim.render(SIZE, SIZE, camera_name="agentview")
            q = obs["robot0_eef_quat"]; pe = np.concatenate([obs["robot0_eef_pos"] - b, quat2axisangle(q), obs["robot0_gripper_qpos"]])
            md = lambda x, y: float(np.abs(x.astype(np.float32) - y.astype(np.float32)).mean())
            wo224 = cv2.resize(np.ascontiguousarray(wo[::-1]), (IN, IN), interpolation=cv2.INTER_AREA)
            res.append(dict(task=tr["task"], src=tr["source"], t=int(t), agent_vs_envobs_flipv=md(ai, eo[::-1]), agent_vs_envobs_rot180=md(ai, eo[::-1, ::-1]), agent_vs_envobs_raw=md(ai, eo),
                            agent_vs_simrender_flipv=md(ai, sr[::-1]), wrist_vs_envobs_flipv_224=md(wi, wo224), prop_max_abs_diff=float(np.abs(p - pe).max()),
                            agent_mean_pixel=float(ai.mean())))
    for r in res: print(json.dumps(r), flush=True)
    print("MEAN agentview abs diff (0-255) render path vs env obs (flipped vertically): %.4f" % np.mean([r["agent_vs_envobs_flipv"] for r in res]), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="all", choices=["0", "1", "all"]); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stride", type=int, default=8); ap.add_argument("--orig-demos-per-task", type=int, default=50); ap.add_argument("--aug-per-task", type=int, default=190)
    ap.add_argument("--tasks", default="", help="comma separated substrings of the LIBERO task name (or a farm dir name, e.g. libero_10_3)"); ap.add_argument("--limit", type=int, default=0, help="stage 0: keep only the first N trajectories")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--shard-size", type=int, default=512, help="samples per render shard (whole trajectories)"); ap.add_argument("--shard-limit", type=int, default=0); ap.add_argument("--shard-step", type=int, default=1, help="plan = shards[::step][:limit] (benchmarks / tests; the feature stage must use the same)")
    ap.add_argument("--gt-vis", action="store_true", help="also compute the visible pixel count per GT object (1 extra segmentation render per sample)"); ap.add_argument("--compress", action="store_true")
    ap.add_argument("--no-bundle", dest="bundle", action="store_false", help="one task per job instead of one worker per (source, task) bundle"); ap.add_argument("--progress", default=None); ap.add_argument("--check-equiv", action="store_true"); 
    a = ap.parse_args(); out = Path(a.out); a.progress = a.progress or str(out / "progress_render.txt"); os.nice(10)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
    out.mkdir(parents=True, exist_ok=True); (out / "render.pid").write_text(str(os.getpid()))
    if a.check_equiv: check_equiv(a, out); sys.exit(0)
    if a.stage in ("0", "all"): stage0(a, out)
    if a.stage in ("1", "all"): stage1(a, out)
