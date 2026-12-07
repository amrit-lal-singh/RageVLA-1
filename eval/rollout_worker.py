#!/usr/bin/env python3
"""Simulator worker (libero env, python 3.8). Runs its share of the evaluation jobs: for every replan it renders the standard agentview (256) + eye-in-hand (224) with plain MuJoCo (the same renderer
and geom groups the training data was made with, so no image flip is involved), sends them to the policy server with the proprioception and camera, gets a 20-step chunk, executes the first --exec steps
in LIBERO, and so on until success or the step limit. Per episode it records:
  completed  1 if the task's own success check (env.check_success) was true at any step                     -> completion score
  lifted     1 if the task's pick object rose >= --lift-cm above its start height while held (within 12 cm of the gripper) for >= 3 consecutive control steps -> lift score (null for no pick object)
  max_lift_cm, steps, seconds; optional 10 fps agentview mp4 (every 2nd control step, 20 Hz control).
jobs.json: list of dict(job_id, task (index into eval_tasks.json), mode "std"|"pro", ep, video bool). std = standard bddl + official init state #ep; pro = LIBERO-PRO initial-pose bddl, env.reset() with seed 1000+ep.
usage: rollout_worker.py --server 127.0.0.1:5555 --tasks eval_tasks.json --jobs jobs.json --shard i --nshards n --out results.jsonl --video-dir DIR"""
import argparse, json, os, re, socket, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
HERE = Path(__file__).resolve().parent
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [str(HERE), str(HERE.parents[0] / "dit")]
import numpy as np, cv2, torch
_o = torch.load; torch.load = lambda *x, **k: _o(*x, **{**k, "weights_only": False})
import wire
from augment.env_adapter import LiberoAdapter
from libero.libero.envs.env_wrapper import ControlEnv
from libero.libero import benchmark
from prep_dit_render import Lab

ap = argparse.ArgumentParser(); ap.add_argument("--server", default="127.0.0.1:5555"); ap.add_argument("--tasks", required=True); ap.add_argument("--jobs", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--soft-reset", action="store_true", help="file mode: build each env once with hard_reset=False and reuse it (reset = mj_resetData, then the init state #ep is set as before); verified by check_reset_equiv.py")
ap.add_argument("--env-cache", type=int, default=1, help="how many (env, renderer) pairs a worker keeps (LRU); >1 avoids rebuilding when it cycles through its tasks")
ap.add_argument("--wrist-size", type=int, default=224, help="224 = DiT v1/v2; 256 = native eye-in-hand render (DiT3)"); ap.add_argument("--out", required=True); ap.add_argument("--video-dir", default=""); ap.add_argument("--exec", type=int, default=10); ap.add_argument("--lift-cm", type=float, default=5.0); ap.add_argument("--max-steps", type=int, default=0, help="override the per-suite horizon (smoke tests)")
a = ap.parse_args()
TASKS = json.load(open(a.tasks)); JOBS = json.load(open(a.jobs))
JOBS = [j for j in JOBS if j["unit"] % a.nshards == a.shard] if JOBS and "unit" in JOBS[0] else JOBS[a.shard::a.nshards]   # --pass-block: whole units per worker
host, port = a.server.split(":"); sock = socket.create_connection((host, int(port))); sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class PathAdapter(LiberoAdapter):
    """LiberoAdapter for an arbitrary BDDL file (the LIBERO-PRO ones are not in the benchmark registry)."""
    def __init__(self, bddl, language, cam=256, hard_reset=True):
        self.task = SimpleNamespace(language=language); self.suite = self.task_id = None; self._bddl, self._cam, self._off = bddl, cam, False
        self.env = ControlEnv(bddl_file_name=bddl, camera_heights=cam, camera_widths=cam, has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=hard_reset)
        self.env.seed(0); self.env.reset(); self._bind(); self._resolve_roles()


MODE_DIR = {"std": "standard", "pro": "pro", "file": "file"}
_finit = {}
_ffix = {}
def file_fixtures(path):                       # json list (one per init state) of {fixture: [pos, quat]}
    if path not in _ffix: _ffix[path] = json.load(open(path))
    return _ffix[path]
def file_init_states(path):                     # LIBERO / LIBERO-PRO .pruned_init (zip with a pickled (50, n) array), loaded as LIBERO's benchmark does
    if path not in _finit: _finit[path] = torch.load(path)
    return _finit[path]


def pro_spec(bddl):
    """LIBERO-PRO initial-pose case, read from the PRO BDDL: the target object is shifted by a FIXED delta_xy (m, world frame) and rotated by yaw (rad); min norm 0.18 m."""
    t = open(bddl).read(); b = t[t.index("(:initial_pose"):][:600]
    return dict(target=re.search(r"\(:target (\S+)\)", b).group(1), delta_xy=[float(v) for v in re.search(r"\(:delta_xy (\S+) (\S+)\)", b).groups()], yaw_deg=float(np.degrees(float(re.search(r"\(:yaw (\S+)\)", b).group(1)))))



def swap_info(std_bddl, swap_bddl):
    """Which objects got a different init region in the swap file, as {object: [standard region, swapped region]}."""
    ra = lambda f: dict(re.findall(r"\(On (\S+) (\S+)\)", open(f).read()[open(f).read().index("(:init"):]))
    a, b = ra(std_bddl), ra(swap_bddl); return {k: [a[k], b.get(k)] for k in a if a[k] != b.get(k)}


def _balanced(text, i):
    d = 0
    for j in range(i, len(text)):
        d += text[j] == "("; d -= text[j] == ")"
        if d == 0: return j + 1
    raise ValueError("unbalanced")


def shifted_bddl(std_bddl, obj, dx, dy, yaw_rad, out_dir="/tmp/pro_bddl"):
    """The way the LIBERO-PRO position experiment is built (its libero_object_temp_x*/y* files): translate the target's INIT REGION in the BDDL and let LIBERO's own placement sampler put the object there
    (it rejects placements that overlap other objects, so nothing is fused). dx, dy in m (world frame), yaw_rad added to the region's yaw range (or set, if the region has none).
    Returns (new bddl path, region center before, after)."""
    t = open(std_bddl).read(); m = re.search(r"\(On %s (\S+)\)" % re.escape(obj), t[t.index("(:init"):]); full = m.group(1)
    rs = t.index("(:regions"); re_ = _balanced(t, rs); reg = t[rs:re_]; pos = None
    for mm in re.finditer(r"\((\w+)\s*\(:target (\S+)\)", reg):
        if f"{mm.group(2)}_{mm.group(1)}" == full: pos = rs + mm.start(); break
    assert pos is not None, f"region of {obj} ({full}) not found"
    blk = t[pos:_balanced(t, pos)]; rk = blk.index("(:ranges"); rb = blk[rk:_balanced(blk, rk)]
    rects = [[float(v) for v in r.split()] for r in re.findall(r"\(([-\d. e]+)\)", rb)]; c0 = np.mean([[(r[0] + r[2]) / 2, (r[1] + r[3]) / 2] for r in rects], 0)
    new_rb = "(:ranges (" + " ".join("(" + " ".join(repr(round(v, 4)) for v in (r[0] + dx, r[1] + dy, r[2] + dx, r[3] + dy)) + ")" for r in rects) + "))"
    nb = blk.replace(rb, new_rb)
    if "(:yaw_rotation" in nb:
        yk = nb.index("(:yaw_rotation"); yb = nb[yk:_balanced(nb, yk)]; yr = [float(v) for v in re.findall(r"\(([-\d. e]+)\)", yb)[0].split()]
        nb = nb.replace(yb, "(:yaw_rotation ((%r %r)))" % (round(yr[0] + yaw_rad, 4), round(yr[1] + yaw_rad, 4)))
    else: nb = nb[:-1] + "(:yaw_rotation ((%r %r))))" % (round(yaw_rad, 4), round(yaw_rad, 4))
    Path(out_dir).mkdir(parents=True, exist_ok=True); out = Path(out_dir) / (Path(std_bddl).stem + f"__{obj}_{dx:.3f}_{dy:.3f}.bddl"); out.write_text(t.replace(blk, nb))
    return str(out), c0, c0 + np.array([dx, dy])


import collections
_cache = collections.OrderedDict()                 # LRU of bddl -> (adapter, renderer)
def get_env(bddl, language):
    if bddl in _cache: _cache.move_to_end(bddl); return _cache[bddl]
    while len(_cache) >= max(1, a.env_cache):
        _, (ad, lab) = _cache.popitem(last=False); lab.close()
        try: ad.close()
        except Exception: pass
    ad = PathAdapter(bddl, language, hard_reset=not a.soft_reset); _cache[bddl] = (ad, Lab(ad, [], wrist_size=a.wrist_size))
    return _cache[bddl]


_init = {}
def init_states(t):
    if t["name"] not in _init: _init[t["name"]] = benchmark.get_benchmark_dict()[t["suite"]]().get_task_init_states(t["tid"])
    return _init[t["name"]]


TIM = dict(wait=0.0)
def ask(lab, prop, base, K, c2w, ai, wi, language):
    tw = time.time()
    try: return _ask(lab, prop, base, K, c2w, ai, wi, language)
    finally: TIM["wait"] += time.time() - tw


def _ask(lab, prop, base, K, c2w, ai, wi, language):
    wire.send(sock, dict(cmd="act", agent_img=ai, wrist_img=wi, prop=prop, K=K.astype(np.float32), c2w=c2w, base=base, instruction=language)); r = wire.recv(sock)
    if "error" in r: raise RuntimeError("server: " + r["error"])
    return r["actions"], r["ms"], r["bs"]


def frame(ai, text, ok):
    f = cv2.resize(np.ascontiguousarray(ai), (512, 512), interpolation=cv2.INTER_CUBIC); f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
    cv2.rectangle(f, (0, 0), (512, 22), (0, 0, 0), -1); cv2.putText(f, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    if ok: cv2.putText(f, "SUCCESS", (180, 270), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3, cv2.LINE_AA)
    return f


def run(job):
    t = TASKS[job["task"]]; mode = job["mode"]; ep = job["ep"]; language = t["language"]; perturb = None; t0 = time.time(); TIM["wait"] = 0.0; t_render = 0.0
    if mode == "file":                                                                                 # LIBERO-PRO table: released (or official-perturbator) bddl + its init file, state #ep
        bddl = t["bddl"]; ad, lab = get_env(bddl, language); ad.env.reset()
        if a.soft_reset: ad._bind()                                                                    # same MjSim / MjData (mj_resetData): the renderer stays valid
        else: ad._bind(); lab.close(); lab = Lab(ad, [], wrist_size=a.wrist_size); _cache[bddl] = (ad, lab)
        s_ = file_init_states(t["init"])
        if t.get("fixtures"): ad.set_fixture_poses(file_fixtures(t["fixtures"])[ep % len(s_)])          # fixture test set: fixture body poses (not in the flat state)
        ad.set_state(s_[ep % len(s_)]); perturb = dict(column=t["column"], init=t["init"])
    elif mode == "std":
        bddl = t["std_bddl"]; ad, lab = get_env(bddl, language); ad.env.reset()
        ad._bind(); lab.close(); lab = Lab(ad, [], wrist_size=a.wrist_size); _cache[bddl] = (ad, lab); s_ = init_states(t); ad.set_state(s_[ep % len(s_)])          # official init state #ep
    else:                                                                                              # "pro" = the official LIBERO-PRO position (swap) set: released swap BDDL, layout from LIBERO's own placement sampler, no extra checks
        bddl = t["swap_bddl"]; ad, lab = get_env(bddl, language); tries = 0
        while True:                                                                                    # a new seed only if LIBERO's sampler itself raises (RandomizationError)
            try: ad.env.seed(1000 + ep + 17 * tries); ad.env.reset(); ad._bind(); break
            except Exception as e:
                tries += 1
                if tries >= 15: raise RuntimeError("LIBERO placement sampler failed: " + repr(e)[:120])
        ad._bind(); lab.close(); lab = Lab(ad, [], wrist_size=a.wrist_size); _cache[bddl] = (ad, lab); ad.e.timestep = 0; ad.e.done = False
        pc = ad.pair_clearance(ad.flat_state(), distmax=0.03); allc = [v for v in pc.values()]
        perturb = dict(type="swap (official LIBERO-PRO position set)", swap_bddl=bddl, swapped=swap_info(t["std_bddl"], bddl), seed=1000 + ep + 17 * tries, placement_tries=tries + 1, min_clearance_any_pair_cm=round(100 * min(allc or [0.03]), 1))
    t_build = time.time() - t0                                                                         # env build / reset / init state (instrumentation)
    for _ in range(10): ad.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))                        # let the objects settle, as the standard LIBERO evaluation does
    pid = ad.e.obj_body_id.get(t.get("pick")) if hasattr(ad.e.obj_body_id, "get") else None; pick = t["pick"] if pid is not None else None; bx = ad.sim.data.body_xpos
    z0 = float(bx[pid][2]) if pick else None; xy0 = bx[pid][:2].copy() if pick else None; max_lift = 0.0; held = 0; lifted = False; completed = False; steps = 0; limit = a.max_steps or t["max_steps"]; infer_ms = []
    writer = None; vpath = ""
    if job.get("video") and a.video_dir:
        Path(a.video_dir).mkdir(parents=True, exist_ok=True); (Path(a.video_dir) / MODE_DIR[mode]).mkdir(parents=True, exist_ok=True); vpath = str(Path(a.video_dir) / MODE_DIR[mode] / f"{t['name'][:80]}_ep{ep}.mp4"); writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 10, (512, 512))
    cap = lambda ok: writer.write(frame(lab.images()[0], f"{mode} | {t['language'][:60]} | t={steps}", ok)) if writer else None
    cap(False)
    while steps < limit and not completed:
        tr = time.time(); K, c2w = lab.camera(); ai, wi = lab.images(); prop, base = lab.prop(); t_render += time.time() - tr
        acts, ms, bs = ask(lab, prop, base, K, c2w, ai, wi, language); infer_ms.append(ms)
        for act in acts[:a.exec]:
            u = act.astype(np.float64).copy(); u[:6] = np.clip(u[:6], -1, 1); u[6] = 1.0 if u[6] > 0 else -1.0
            ad.step(u); steps += 1
            if pick:
                p = bx[pid].copy(); lift = float(p[2] - z0); max_lift = max(max_lift, lift); near = np.linalg.norm(p - ad.eef_pose()[:3, 3]) < 0.12
                held = held + 1 if (lift >= a.lift_cm / 100 and near) else 0; lifted = lifted or held >= 3
            if ad.check_success(): completed = True
            if writer and (steps % 2 == 0 or completed): cap(completed)
            if completed or steps >= limit: break
    if writer:
        for _ in range(10): cap(completed)
        writer.release()
    return dict(job_id=job["job_id"], column=t.get("column"), name=t["name"], suite=t["suite"], mode=mode, ep=ep, completed=int(completed), lifted=(int(lifted) if pick else None), max_lift_cm=(round(max_lift * 100, 2) if pick else None),
                steps=steps, seconds=round(time.time() - t0, 1), t_build=round(t_build, 2), t_render=round(t_render, 2), t_wait=round(TIM["wait"], 2), t_sim=round(time.time() - t0 - t_build - t_render - TIM["wait"], 2), infer_ms=round(float(np.mean(infer_ms)), 1) if infer_ms else None, pick=pick, instruction=language, init_state=ep, perturbation=perturb, pick_xy0=([round(float(v), 4) for v in xy0] if pick else None), video=vpath)


STOP = Path(a.out).parent / "STOP"
for job in JOBS:
    if STOP.exists(): print("STOP file found, exiting cleanly", flush=True); break
    try: rec = run(job)
    except Exception as e:
        traceback.print_exc(); t = TASKS[job["task"]]; rec = dict(job_id=job["job_id"], column=t.get("column"), name=t["name"], suite=t["suite"], mode=job["mode"], ep=job["ep"], completed=0, lifted=0, error=repr(e)[:300]); _cache.clear()   # a failed env is dropped (rebuilt next time)
    with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
    print(rec, flush=True)
