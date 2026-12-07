#!/usr/bin/env python3
"""pipeline3 = pipeline.py for the DINOv3 perception models and b4 manifests:
  plan from an augment.b4 manifest.jsonl (--manifest; orig / tp / surf, every round): tp / surf render in their generated scene (BDDL) but the text id is the
  SOURCE task's (same instruction), so lang_clip40m.npz (paraphrases) is indexed as for the old DiT; wrist rendered at the native 256 (no resize);
  features = dit_tokens3.TokenBuilder3 (DINOv3 ViT-B/16, agentview head v3, wrist v4).  val = md5(file|key) % 20 == 0.

OLD DOCSTRING:
One-pass DiT data pipeline: trajectories -> renders (in memory) -> perception outputs + image embedding -> train-ready batch.

  [gen]   augment.farm (CPU, libero env)       -> FARM/<suite>_<tid>/demo_*__<type>__r<round>.{npz,json}   ALWAYS kept (states + actions + scene record)
  render  N CPU workers (libero env, EGL)       -> agentview 256 + eye-in-hand 224 at t = phase, phase+stride, ... (only the sampled steps; state set directly, no physics)
          frames go over a local socket, never to disk  (--save-renders writes OUT/renders/<uid>.npz, default OFF)
  gpu     one process (vla_train env)          -> agentview head (obj_cls, obj_feat), wrist model (wrist), TinyCLIP image vector (clip40m_img); prop/K/c2w from the sim
          OUT/parts/<uid>.npz per trajectory (atomic; an existing part = done, so a rerun resumes)
  final   OUT/batch/{traj.json, actions.npy, feat/<8 arrays>.npy}  = the format train_dit2.py reads (--batches <OUT>/batch:feat)
  text    NOT stored per sample: task_id indexes outputs/dit_data/lang_clip40m.npz at train time (paraphrases / a new text model need no re-run)

Feature code is the same as the policy server (dit_tokens.TokenBuilder.objects_fast / wrist_fast, CLIP bicubic 224 + CLIP mean/std); render code is prep_dit_render.load_traj / Lab
(the renderer the DiT v2 data was made with). Feature version (checkpoints, CLIP model, stride) is recorded in OUT/version.json; a different version needs a different OUT.
task_id / instruction come from the reference traj.json (b0) so ids match lang_clip40m.npz. val = md5 rule of the registry (5%).

usage (vla_train env, from the repo root on the server):
  pipeline.py run    --farm <farm dir> [--farm ...] --out outputs/pipe/<name> [--types fxtest] [--stride 8] [--workers 20] [--save-renders] [--limit N]
                     [--gen "--tasks ... --types ... --demos 0-9 --n 1 --cap 12"]   (runs augment.farm gen into the first --farm dir first)
  pipeline.py status --out outputs/pipe/<name>
  pipeline.py final  --out outputs/pipe/<name>      (run does this automatically when every part exists)"""
import argparse, glob, hashlib, json, os, queue, socket, subprocess, sys, threading, time, zlib
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; HOME = Path.home()
sys.path[:0] = [str(HERE), str(ROOT / "scripts" / "eval")]
import wire

FEAT_KEYS = ("obj_cls", "obj_feat", "wrist", "prop", "clip40m_img", "traj_id", "t", "task_id")


def args():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "status", "final", "worker"])
    ap.add_argument("--out", required=True); ap.add_argument("--farm", action="append", default=[]); ap.add_argument("--types", default="", help="comma list of aug types to include (default all)")
    ap.add_argument("--stride", type=int, default=8); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--save-renders", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gen", default="", help="extra args for augment.farm gen (writes into the first --farm dir)")
    ap.add_argument("--agent-ckpt", required=False, default=""); ap.add_argument("--wrist-ckpt", default=""); ap.add_argument("--manifest", default="")
    ap.add_argument("--clip", default="wkcn/TinyCLIP-ViT-40M-32-Text-19M-LAION400M"); ap.add_argument("--ref-tasks", default=str(ROOT / "outputs/dit_data/dit_tasks.json"))
    ap.add_argument("--max-frames", type=int, default=512, help="GPU batch (frames)"); ap.add_argument("--port", type=int, default=5591)
    ap.add_argument("--libero-python", default=str(HOME / "rvla_ws/envs/libero/bin/python")); ap.add_argument("--augment-root", default=str(HOME / "rvla_ws/augmentation"))
    ap.add_argument("--libero-root", default=str(HOME / "rvla_ws/third_party/LIBERO")); ap.add_argument("--nice", type=int, default=5)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--allow-missing", action="store_true", help="final: build the batch without trajectories whose parts are missing (persistent render errors)")
    return ap.parse_args()


def is_val(stem, job, att): return int(hashlib.md5(f"{stem}|{job}|{att}".encode()).hexdigest(), 16) % 20 == 0


def write_progress(out, stage, done, total, t0):
    p = Path(out) / "progress.txt"; tmp = str(p) + ".tmp"; Path(tmp).write_text(f"{stage} {done} {total} {t0} {int(time.time())}\n"); os.replace(tmp, p)


# ------------------------------------------------------------------ plan (trajectory units)
def make_plan(a, out):
    pf = out / "plan.json"
    if pf.exists(): return json.load(open(pf))
    ref = json.load(open(a.ref_tasks)); names = ref["tasks"]; tid_of = {n: i for i, n in enumerate(names)}; ins = {int(k): v for k, v in ref["instruction"].items()}
    bk = {(t["suite"], t["task_id"]): t["name"] for t in json.load(open(Path(a.augment_root) / "augment/task_buckets.json"))["tasks"]}
    M = Path(a.manifest).resolve(); base = M.parent; units = []
    for l in open(M):
        r = json.loads(l); name = bk[(r["suite"], int(r["task_id"]))]
        if name not in tid_of: print(f"skip {name}: not in the task table", flush=True); continue
        k = int(r["key"]); key = f"{r['file']}|{k}"; tp = r["kind"] != "orig"
        units.append(dict(uid=r["file"][:-4].replace("/", "__") + f"__k{k}", source="aug", root=str(base), file=r["file"], key=str(k),
                          suite=r["tgt_suite"] if tp else r["suite"], tid=int(r["tgt_tid"]) if tp else int(r["task_id"]), bddl=str((base / r["bddl"]).resolve()) if tp else None,
                          task=name, task_id=tid_of[name], instruction=ins[tid_of[name]], type=r["kind"], round=r.get("round", 0), n_steps=int(r["n_steps"]),
                          phase=zlib.crc32(key.encode()) % a.stride, val=int(hashlib.md5(key.encode()).hexdigest(), 16) % 20 == 0))
    units.sort(key=lambda u: (u["suite"], u["tid"], u["bddl"] or "", u["uid"]))
    if a.limit: units = units[:a.limit]
    plan = dict(stride=a.stride, units=units, tasks=names, manifest=str(M), created=int(time.time()))
    out.mkdir(parents=True, exist_ok=True); tmp = str(pf) + ".tmp"; Path(tmp).write_text(json.dumps(plan)); os.replace(tmp, pf); return plan


def make_plan_old(a, out):
    pf = out / "plan.json"
    if pf.exists(): return json.load(open(pf))
    ref = json.load(open(a.ref_traj)); names = ref["tasks"]; tid_of = {n: i for i, n in enumerate(names)}
    ins_of = {}
    for x in ref["trajs"]: ins_of.setdefault(x["task_id"], x["instruction"])
    bk = {(t["suite"], t["task_id"]): t["name"] for t in json.load(open(Path(a.augment_root) / "augment/task_buckets.json"))["tasks"]}
    types = set(a.types.split(",")) if a.types else None; units = []
    for farm in a.farm:
        farm = str(Path(farm).resolve())
        for jf in sorted(glob.glob(f"{farm}/*/demo_*__*__r*.json")):
            job = os.path.basename(jf)[:-5]; typ = job.split("__")[1]
            if types and typ not in types: continue
            J = json.load(open(jf))
            if not J.get("attempts"): continue
            suite, tid = J["index"]["task"].split("#"); tid = int(tid); name = bk[(suite, tid)]
            if name not in tid_of: print(f"skip {name}: not in the reference task table", flush=True); continue
            rel = f"{os.path.basename(os.path.dirname(jf))}/{job}.npz"
            for m in J["attempts"]:
                if not m.get("success"): continue
                k = int(m["k"]); n = int(m["n_steps"]); key = f"aug|{os.path.basename(farm)}/{rel}|{k}"
                units.append(dict(uid=f"{os.path.basename(farm)}__{rel[:-4].replace('/', '__')}__k{k}", source="aug", root=farm, file=rel, key=str(k), suite=suite, tid=tid, task=name,
                                  task_id=tid_of[name], instruction=ins_of[tid_of[name]], type=typ, n_steps=n, phase=zlib.crc32(key.encode()) % a.stride,
                                  val=is_val("pipe__" + os.path.basename(farm), job, k)))
    units.sort(key=lambda u: (u["suite"], u["tid"], u["uid"]))
    if a.limit: units = units[:a.limit]
    plan = dict(stride=a.stride, units=units, tasks=names, farms=a.farm, created=int(time.time()))
    out.mkdir(parents=True, exist_ok=True); tmp = str(pf) + ".tmp"; Path(tmp).write_text(json.dumps(plan)); os.replace(tmp, pf); return plan


def version_check(a, out):
    v = dict(agent_ckpt=a.agent_ckpt, wrist_ckpt=a.wrist_ckpt, clip=a.clip, stride=a.stride, render="prep_dit_render.Lab agentview 256 / wrist 256 native", features="dit_tokens3 DINOv3 ViT-B/16", manifest=a.manifest)
    vf = out / "version.json"
    if vf.exists():
        old = json.load(open(vf))
        if old != v: sys.exit(f"{vf} records another feature version: {old}\nuse a new --out for {v}")
    else: vf.write_text(json.dumps(v, indent=1))


# ------------------------------------------------------------------ render worker (libero env)
def worker(a):
    os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "1")
    import cv2; cv2.setNumThreads(1)
    import prep_dit_render as R
    classes = json.load(open(ROOT / "outputs/vision_data/classes_train.json"))
    s = socket.create_connection(("127.0.0.1", a.port)); s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        wire.send(s, dict(cmd="next", worker=a.worker_id)); r = wire.recv(s)
        if r.get("unit") is None: break
        u = r["unit"]; t0 = time.time()
        try:
            ad, lab, S = R.load_traj(u, classes, False, None, None); ts = list(range(u["phase"], len(S), r["stride"])); t1 = time.time()
            A, W, P, B, K, C = [], [], [], [], [], []
            for t in ts:
                ad.set_state(S[t]); k_, c_ = lab.camera(); p, b = lab.prop(); rr = lab.rend
                rr.update_scene(lab.d, camera="agentview", scene_option=lab.opt); ai = rr.render().copy(); rr.update_scene(lab.d, camera="robot0_eye_in_hand", scene_option=lab.opt); wi = rr.render().copy()
                A.append(ai); W.append(wi); P.append(p); B.append(b); K.append(k_); C.append(c_)
            msg = dict(cmd="frames", uid=u["uid"], t=np.array(ts, np.int32), agent=np.stack(A), wrist=np.stack(W), prop=np.stack(P).astype(np.float32), base=np.stack(B).astype(np.float32),
                       K=np.stack(K), c2w=np.stack(C), load_s=t1 - t0, render_s=time.time() - t1)
        except Exception as e:
            import traceback; R._W.clear(); msg = dict(cmd="error", uid=u["uid"], error=traceback.format_exc()[-600:])
        wire.send(s, msg); wire.recv(s)


# ------------------------------------------------------------------ GPU server + launcher (vla_train env)
def run(a):
    out = Path(a.out).resolve(); (out / "parts").mkdir(parents=True, exist_ok=True); os.nice(a.nice)
    if a.gen:
        assert a.farm, "--gen needs --farm (output dir of the generation)"
        env = dict(os.environ, PYTHONPATH=f".:{a.libero_root}", MUJOCO_GL="egl"); cmd = [a.libero_python, "-m", "augment.farm", "gen", "--out", str(Path(a.farm[0]).resolve())] + a.gen.split()
        print("gen:", " ".join(cmd), flush=True); t = time.time(); rc = subprocess.call(cmd, cwd=a.augment_root, env=env)
        if rc: sys.exit(f"augment.farm gen failed ({rc})")
        print(f"gen done in {time.time() - t:.0f}s", flush=True)
    version_check(a, out); plan = make_plan(a, out); units = plan["units"]; stride = plan["stride"]
    todo = [u for u in units if not (out / "parts" / f"{u['uid']}.npz").exists()]
    print(f"plan: {len(units)} trajectories, {sum(len(range(u['phase'], u['n_steps'], stride)) for u in units)} samples at stride {stride}; todo {len(todo)}", flush=True)
    if not todo: return final(a)
    if a.save_renders: (out / "renders").mkdir(exist_ok=True)

    import torch, torch.nn.functional as F
    from dit_tokens3 import TokenBuilder3
    from transformers import CLIPModel
    dev = "cuda"; t_load = time.time()
    tb = TokenBuilder3(agent_ckpt=a.agent_ckpt, wrist_ckpt=a.wrist_ckpt, dev=dev)
    cm = CLIPModel.from_pretrained(a.clip).to(dev).half().eval()
    MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)
    emb_out = lambda o: o if torch.is_tensor(o) else o.pooler_output
    print(f"models loaded in {time.time() - t_load:.0f}s", flush=True)

    @torch.inference_mode()
    def gpu(msgs):
        A = np.concatenate([m["agent"] for m in msgs]); W = np.concatenate([m["wrist"] for m in msgs]); K = np.concatenate([m["K"] for m in msgs]); C = np.concatenate([m["c2w"] for m in msgs]); B = np.concatenate([m["base"] for m in msgs])
        cls, feat = tb.objects_fast(A, K, C, B); wr = tb.wrist_fast(W).half().cpu().numpy()
        x = torch.from_numpy(A).to(dev).permute(0, 3, 1, 2).float() / 255
        x = ((F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1) - MEAN) / STD).half(); img = emb_out(cm.get_image_features(pixel_values=x)).half().cpu().numpy()
        res, o = [], 0
        for m in msgs:
            n = len(m["t"]); res.append(dict(obj_cls=cls[o:o + n].astype(np.int8), obj_feat=feat[o:o + n].astype(np.float16), wrist=wr[o:o + n], clip40m_img=img[o:o + n], prop=m["prop"], t=m["t"])); o += n
        return res

    lock = threading.Lock(); pending = list(todo); Q = queue.Queue(); stats = dict(done=0, frames=0, errors=0, render_s=0.0, load_s=0.0, gpu_s=0.0, gpu_frames=0, write_s=0.0); t0 = int(time.time())
    total = len(todo); errors = []; last_task = {}

    def gpu_loop():
        while True:
            first = Q.get(); batch = [first]; nf = len(first[0]["t"]); end = time.time() + 0.03
            while nf < a.max_frames:
                try: it = Q.get(timeout=max(0.0, end - time.time())); batch.append(it); nf += len(it[0]["t"])
                except queue.Empty: break
            t1 = time.time()
            try: res = gpu([m for m, _ in batch]); err = None
            except Exception as e: res, err = None, repr(e)[:300]; torch.cuda.empty_cache()
            stats["gpu_s"] += time.time() - t1; stats["gpu_frames"] += nf
            for i, (m, box) in enumerate(batch): box["res"] = res[i] if res else None; box["err"] = err; box["ev"].set()

    def handle(c):
        try:
            while True:
                r = wire.recv(c)
                if r["cmd"] == "next":
                    with lock:                         # task affinity: a worker keeps its task (a task switch rebuilds the simulator, ~9 s)
                        lt = last_task.get(r["worker"]); j = next((i for i, x in enumerate(pending) if (x["suite"], x["tid"], x.get("bddl")) == lt), None)
                        if j is None:                    # else the task with the most work left that no worker holds, else any
                            held = set(last_task.values()); cnt = {}
                            for x in pending: cnt[(x["suite"], x["tid"], x.get("bddl"))] = cnt.get((x["suite"], x["tid"], x.get("bddl")), 0) + 1
                            free = [t for t in cnt if t not in held]; tk = max(free or cnt, key=lambda t: cnt[t]) if cnt else None
                            j = next((i for i, x in enumerate(pending) if (x["suite"], x["tid"], x.get("bddl")) == tk), None)
                        u = pending.pop(j) if j is not None else None
                        if u: last_task[r["worker"]] = (u["suite"], u["tid"], u.get("bddl"))
                    wire.send(c, dict(unit=u, stride=stride)); continue
                if r["cmd"] == "error":
                    stats["errors"] += 1; errors.append((r["uid"], r["error"])); print("RENDER ERROR", r["uid"], r["error"][-300:], flush=True); wire.send(c, dict(ok=0)); continue
                box = dict(ev=threading.Event()); Q.put((r, box)); box["ev"].wait()
                if box["err"]: stats["errors"] += 1; print("GPU ERROR", r["uid"], box["err"], flush=True); wire.send(c, dict(ok=0)); continue
                t1 = time.time(); p = out / "parts" / f"{r['uid']}.npz"; tmp = str(p)[:-4] + ".tmp.npz"; np.savez(tmp, **box["res"]); os.replace(tmp, p)
                if a.save_renders:
                    q = out / "renders" / f"{r['uid']}.npz"; tmp = str(q)[:-4] + ".tmp.npz"; np.savez_compressed(tmp, agent_img=r["agent"], wrist_img=r["wrist"], t=r["t"]); os.replace(tmp, q)
                with lock: stats["write_s"] += time.time() - t1; stats["done"] += 1; stats["frames"] += len(r["t"]); stats["render_s"] += r["render_s"]; stats["load_s"] += r["load_s"]
                wire.send(c, dict(ok=1))
        except (ConnectionError, OSError): pass
        finally: c.close()

    threading.Thread(target=gpu_loop, daemon=True).start()
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(("127.0.0.1", a.port)); srv.listen(128)
    threading.Thread(target=lambda: [threading.Thread(target=handle, args=(srv.accept()[0],), daemon=True).start() for _ in iter(int, 1)], daemon=True).start()
    env = dict(os.environ, PYTHONPATH=f"{a.augment_root}:{a.libero_root}", MUJOCO_GL="egl", OMP_NUM_THREADS="1"); (out / "logs").mkdir(exist_ok=True)
    nw = min(a.workers, len(todo)); procs = [subprocess.Popen(["nice", "-n", str(a.nice), a.libero_python, "-u", __file__, "worker", "--out", str(out), "--port", str(a.port), "--worker-id", str(i)],
                                                              env=env, cwd=str(ROOT), stdout=open(out / "logs" / f"w{i}.log", "w"), stderr=subprocess.STDOUT) for i in range(nw)]
    tw = time.time(); last = 0
    while any(p.poll() is None for p in procs):
        time.sleep(2)
        if time.time() - last > 10:
            last = time.time(); el = time.time() - tw; write_progress(out, f"pipeline {nw} workers | {stats['frames']} frames {stats['frames'] / max(el, 1):.1f} fr/s | errors {stats['errors']}", stats["done"], total, t0)
    el = time.time() - tw; write_progress(out, "pipeline finished", stats["done"], total, t0)
    rep = dict(trajectories=stats["done"], frames=stats["frames"], errors=stats["errors"], wall_s=round(el, 1), frames_per_s=round(stats["frames"] / max(el, 1e-9), 2), workers=nw,
               cpu_render_ms_per_frame=round(1000 * stats["render_s"] / max(stats["frames"], 1), 1), cpu_load_ms_per_traj=round(1000 * stats["load_s"] / max(stats["done"], 1), 1),
               gpu_ms_per_frame=round(1000 * stats["gpu_s"] / max(stats["gpu_frames"], 1), 2), gpu_busy_frac=round(stats["gpu_s"] / max(el, 1e-9), 3), write_ms_per_traj=round(1000 * stats["write_s"] / max(stats["done"], 1), 1),
               gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), save_renders=a.save_renders, error_list=errors[:20])
    json.dump(rep, open(out / f"bench_{int(time.time())}.json", "w"), indent=1); print("BENCH", json.dumps({k: v for k, v in rep.items() if k != "error_list"}), flush=True)
    if all((out / "parts" / f"{u['uid']}.npz").exists() for u in units): final(a)
    else: print("some trajectories are missing (errors); rerun `run` to retry them, then `final`", flush=True)


# ------------------------------------------------------------------ assemble the train-ready batch
def final(a):
    out = Path(a.out).resolve(); plan = json.load(open(out / "plan.json")); units = plan["units"]; bd = out / "batch"; fd = bd / "feat"
    missing = [u["uid"] for u in units if not (out / "parts" / f"{u['uid']}.npz").exists()]
    if missing and not a.allow_missing: sys.exit(f"{len(missing)} parts missing, e.g. {missing[:3]}")
    if missing:                                            # deterministic render failures: drop them, keep a record
        print(f"--allow-missing: skipping {len(missing)} trajectories (list in {out / 'missing.json'})", flush=True); json.dump(missing, open(out / "missing.json", "w"))
        ms = set(missing); units = [u for u in units if u["uid"] not in ms]
    if (fd / "obj_cls.npy").exists(): print(f"{fd} exists (no overwrite)"); return
    fd.mkdir(parents=True, exist_ok=True); cols = {k: [] for k in FEAT_KEYS}; acts, trajs, off, cache = [], [], 0, {}
    for i, u in enumerate(units):
        f = Path(u["root"]) / u["file"]
        if str(f) not in cache: cache = {str(f): np.load(f)}
        A = cache[str(f)][f"a{u['key']}"].astype(np.float32); z = np.load(out / "parts" / f"{u['uid']}.npz"); n = len(z["t"])
        for k in ("obj_cls", "obj_feat", "wrist", "prop", "clip40m_img", "t"): cols[k].append(z[k])
        cols["traj_id"].append(np.full(n, i, np.int32)); cols["task_id"].append(np.full(n, u["task_id"], np.int32))
        trajs.append(dict(id=i, source="aug", file=u["file"], root=u["root"], key=u["key"], task=u["task"], suite=u["suite"], tid=u["tid"], task_id=u["task_id"], instruction=u["instruction"],
                          type=u["type"], round=u.get("round", 0), bddl=u.get("bddl"), n_steps=len(A), offset=off, phase=u["phase"], val=u["val"], uid=u["uid"])); off += len(A); acts.append(A)
    for k, v in cols.items(): np.save(fd / f"{k}.npy", np.concatenate(v))
    np.save(bd / "actions.npy", np.concatenate(acts)); json.dump(dict(args=dict(stride=plan["stride"], pipeline=str(out)), tasks=plan["tasks"], trajs=trajs), open(bd / "traj.json", "w"))
    N = sum(len(x) for x in cols["t"]); print(f"final: {len(trajs)} trajectories, {N} samples -> {bd} (train_dit2 --batches {bd}:feat)", flush=True)


def status(a):
    out = Path(a.out).resolve(); pf = out / "progress.txt"
    if pf.exists():
        st, done, total, t0, tl = pf.read_text().rsplit(" ", 4); done, total, t0, tl = int(done), int(total), int(t0), int(tl); rate = done / max(tl - t0, 1)
        print(f"{st}\n{done}/{total} trajectories ({100 * done / max(total, 1):.1f}%), updated {int(time.time()) - tl}s ago, ETA {(total - done) / max(rate, 1e-9) / 60:.1f} min")
    plan = json.load(open(out / "plan.json")) if (out / "plan.json").exists() else None
    if plan: print(f"parts {len(glob.glob(str(out / 'parts' / '*.npz')))} / {len(plan['units'])} | final batch: {'yes' if (out / 'batch/feat/obj_cls.npy').exists() else 'no'}")
    for b in sorted(glob.glob(str(out / "bench_*.json")))[-1:]: print(open(b).read())


if __name__ == "__main__":
    a = args(); {"run": run, "status": status, "final": final, "worker": worker}[a.cmd](a)
