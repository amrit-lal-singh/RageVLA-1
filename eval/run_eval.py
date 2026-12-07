#!/usr/bin/env python3
"""Closed-loop evaluation launcher. Starts ONE policy server on the GPU (vla_train env) and N simulator workers (libero env), waits for them, then prints/writes the two scores.
  lift score        1 if the task's pick object was lifted >= --lift-cm (default 5 cm) above its start height while held by the gripper (3 consecutive control steps), averaged over the episodes
  completion score  1 if the task's own success check became true, averaged over the episodes
for the standard LIBERO setup (official init states) and for the LIBERO-PRO initial-pose perturbation (target object shifted 18 cm + rotated 45 deg) of the SAME tasks.
usage: run_eval.py --name NAME --ckpt runs/dit_X/best.pt [--set n30|video4] [--episodes 1] [--workers 10] [--videos] [--modes std,pro]
progress: runs/eval/NAME/progress.txt ("stage done total t0 last"), status: PREP_PROGRESS=runs/eval/NAME/progress.txt bash scripts/prep/status.sh ; results: runs/eval/NAME/{results.jsonl,summary.json,videos/}
--summarize-only re-computes the summary from results.jsonl."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; HOME = Path.home()
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--ckpt", default=""); ap.add_argument("--set", default="n30", choices=["n30", "video4"]); ap.add_argument("--episodes", type=int, default=1); ap.add_argument("--ep-start", type=int, default=0, help="first episode number; the seed / start layout depends on it (ep 0 always gives the same layout)")
ap.add_argument("--workers", type=int, default=10); ap.add_argument("--videos", action="store_true"); ap.add_argument("--modes", default="std,pro", help="std | pro (LIBERO-PRO initial-pose shift from the PRO bddl)"); ap.add_argument("--lift-cm", type=float, default=5.0); ap.add_argument("--port", type=int, default=5555)
ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--summarize-only", action="store_true"); ap.add_argument("--resume", action="store_true", help="continue a stopped run of the same NAME with the same arguments: keeps results.jsonl and runs only the jobs not in it yet (errored jobs are re-run). Stop a run cleanly with: touch runs/eval/NAME/STOP (workers finish their current episode, then exit)"); ap.add_argument("--n-tasks", type=int, default=30); ap.add_argument("--only", default="", help="substring(s) (comma separated) of task names to run"); ap.add_argument("--pass-major", action="store_true", help="job order: initial state 0 of every task, then state 1, ... (results become usable after each pass)"); ap.add_argument("--libero-root", default="LIBERO", help="third_party dir of the libero package for the workers (LIBERO-PRO for the PRO table)"); ap.add_argument("--server-script", default="policy_server.py", help="policy_server2.py for DiT v2"); ap.add_argument("--tasks-json", default="", help="task list other than eval_tasks.json (e.g. eval_tasks_all40.json from select_tasks.py --all --n 40)")
ap.add_argument("--pass-block", type=int, default=0, help="K>0: like --pass-major but in blocks of K initial states; a worker runs the K states of one task back to back (one env build per K episodes, with --soft-reset). Table is balanced after every K passes")
ap.add_argument("--servers", type=int, default=1, help="identical policy servers on ports port..port+K-1 (same GPU); worker i uses server i %% K")
ap.add_argument("--max-workers", type=int, default=20, help="safety cap on --workers (raise deliberately)")
ap.add_argument("--py-vla", default=str(HOME / "rvla_ws/envs/vla_train/bin/python")); ap.add_argument("--py-lib", default=str(HOME / "rvla_ws/envs/libero/bin/python"))
ap.add_argument("--third-party", default=str(HOME / "rvla_ws/third_party"), help="dir holding LIBERO / LIBERO-PRO"); ap.add_argument("--augment-root", default=str(HOME / "rvla_ws/augmentation"))
ap.add_argument("--libero-config", default="", help="LIBERO_CONFIG_PATH for --libero-root LIBERO-PRO (default outputs/libero_pro_table/libero_config)")
ap.add_argument("--server-args", default="", help="extra args for the policy server, e.g. '--agent-ckpt X --wrist-ckpt Y'"); ap.add_argument("--worker-args", default="", help="extra args for rollout_worker.py, e.g. '--wrist-size 256'")
a = ap.parse_args(); out = ROOT / "runs" / "eval" / a.name; out.mkdir(parents=True, exist_ok=True)
assert a.workers <= a.max_workers, f"at most --max-workers {a.max_workers} workers (shared machines)"
PY_VLA = Path(a.py_vla); PY_LIB = Path(a.py_lib)
env_lib = dict(os.environ, **({"LIBERO_CONFIG_PATH": a.libero_config or str(ROOT / "outputs/libero_pro_table/libero_config")} if a.libero_root == "LIBERO-PRO" else {}), MUJOCO_GL="egl", PYTHONPATH=f"{a.third_party}/{a.libero_root}:{a.augment_root}:{ROOT}", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def summarize():
    rows = [json.loads(l) for l in open(out / "results.jsonl")] if (out / "results.jsonl").exists() else []; S = {}
    for mode in ("std", "pro", "file"):
        r = [x for x in rows if x["mode"] == mode]
        if not r: continue
        lf = [x["lifted"] for x in r if x.get("lifted") is not None]; S[mode] = dict(episodes=len(r), tasks=len({x["name"] for x in r}), lift_score=sum(lf) / max(len(lf), 1), completion_score=sum(x["completed"] for x in r) / len(r),
            errors=sum(1 for x in r if x.get("error")), mean_max_lift_cm=sum((x.get("max_lift_cm") or 0) for x in r) / len(r),
            per_suite={s: dict(n=len([x for x in r if x["suite"] == s]), lift=sum((x.get("lifted") or 0) for x in r if x["suite"] == s) / max(len([x for x in r if x["suite"] == s]), 1), completion=sum(x["completed"] for x in r if x["suite"] == s) / max(len([x for x in r if x["suite"] == s]), 1)) for s in sorted({x["suite"] for x in r})})
    (out / "summary.json").write_text(json.dumps(S, indent=1)); print(f"{'mode':5s} {'episodes':>8s} {'lift score':>11s} {'completion':>11s} {'errors':>6s}")
    for m, s in S.items(): print(f"{m:5s} {s['episodes']:8d} {s['lift_score']:11.3f} {s['completion_score']:11.3f} {s['errors']:6d}")
    for m, s in S.items():
        for k, v in s["per_suite"].items(): print(f"  {m} {k:15s} n={v['n']:3d} lift {v['lift']:.2f} completion {v['completion']:.2f}")


if a.summarize_only: summarize(); sys.exit(0)
assert a.ckpt, "--ckpt required"
tasks_json = Path(a.tasks_json) if a.tasks_json else HERE / "eval_tasks.json"
if not tasks_json.exists(): subprocess.run([str(PY_LIB), str(HERE / "select_tasks.py"), "--n", str(a.n_tasks), "--out", str(tasks_json)], env=env_lib, check=True)
T = json.load(open(tasks_json)); idx = [i for i, t in enumerate(T) if (a.set == "n30" or t.get("video4")) and (not a.only or any(o in t["name"] for o in a.only.split(",")))]
jobs = [dict(task=i, mode=m, ep=e, video=bool(a.videos)) for i in idx for m in a.modes.split(",") for e in range(a.ep_start, a.ep_start + a.episodes)]
if a.pass_major: jobs.sort(key=lambda j: (j["ep"], j["task"]))
if a.pass_block > 0:                         # units = (block of K states, task); units ordered by block, dealt round-robin to workers via job["unit"]
    jobs.sort(key=lambda j: ((j["ep"] - a.ep_start) // a.pass_block, j["task"], j["mode"], j["ep"])); units = {}
    for j in jobs: j["unit"] = units.setdefault(((j["ep"] - a.ep_start) // a.pass_block, j["task"], j["mode"]), len(units))
jobs = [dict(j, job_id=n) for n, j in enumerate(jobs)]; total = len(jobs); (out / "STOP").unlink(missing_ok=True); RES = out / "results.jsonl"
if a.resume and RES.exists():                # same arguments -> same job list and ids; checked against the stored one
    old = json.loads((out / "jobs_all.json").read_text()) if (out / "jobs_all.json").exists() else json.loads((out / "jobs.json").read_text())
    assert [{k: j[k] for k in ("task", "mode", "ep")} for j in old] == [{k: j[k] for k in ("task", "mode", "ep")} for j in jobs], "--resume needs the same arguments (task list, modes, episodes, order) as the stopped run"
    rows = [json.loads(l) for l in open(RES) if l.strip()]; good = [r for r in rows if not r.get("error")]; done = {r["job_id"] for r in good}
    RES.write_text("".join(json.dumps(r) + "\n" for r in good))          # drop errored rows (re-run) and any duplicate
    print(f"resume: {len(done)} of {total} jobs already done, {total - len(done)} to run", flush=True)
else: done = set(); RES.write_text("")
(out / "jobs_all.json").write_text(json.dumps(jobs)); jobs = [j for j in jobs if j["job_id"] not in done]
if not jobs: summarize(); sys.exit(0)
if a.pass_block > 0: U = {u: n for n, u in enumerate(sorted({j["unit"] for j in jobs}))}; jobs = [dict(j, unit=U[j["unit"]]) for j in jobs]   # renumber units so they deal evenly to the workers
(out / "jobs.json").write_text(json.dumps(jobs)); nw = min(a.workers, len(jobs))
t0 = int(time.time()); prog = lambda done, stage="eval": (out / "progress.txt").write_text(f"{stage} {done} {total} {t0} {int(time.time())}\n")
prog(0, "server loading"); RD = [out / ("server.ready" if k == 0 else f"server{k}.ready") for k in range(a.servers)]; [r.unlink(missing_ok=True) for r in RD]
srvs = [subprocess.Popen([str(PY_VLA), "-u", str(HERE / a.server_script), "--ckpt", str(Path(a.ckpt)), "--port", str(a.port + k), "--tasks", str(tasks_json), "--ready", str(RD[k])] + a.server_args.split(),
                         stdout=open(out / ("server.log" if k == 0 else f"server{k}.log"), "w"), stderr=subprocess.STDOUT) for k in range(a.servers)]; srv = srvs[0]
while not all(r.exists() for r in RD):
    if any(x.poll() is not None for x in srvs): sys.exit(f"a policy server died, see {out}/server*.log")
    time.sleep(2)
prog(0)
import hashlib; ck_sha = hashlib.sha256(open(a.ckpt, "rb").read()).hexdigest(); first = open(out / "server.log").readline().strip()
meta_old = json.loads((out / "meta.json").read_text()) if a.resume and (out / "meta.json").exists() else None
(out / "meta.json").write_text(json.dumps(dict(meta_old, resumed=meta_old.get("resumed", []) + [time.strftime("%F %T")]) if meta_old else dict(ckpt=str(Path(a.ckpt).resolve()), ckpt_sha256=ck_sha, server_says=first, set=a.set, modes=a.modes, episodes=a.episodes, lift_cm=a.lift_cm, started=time.strftime("%F %T"))))
ws = [subprocess.Popen([str(PY_LIB), "-u", str(HERE / "rollout_worker.py"), "--server", f"127.0.0.1:{a.port + i % a.servers}", "--tasks", str(tasks_json), "--jobs", str(out / "jobs.json"), "--shard", str(i), "--nshards", str(nw),
                        "--out", str(out / "results.jsonl"), "--video-dir", str(out / "videos"), "--lift-cm", str(a.lift_cm)] + (["--max-steps", str(a.max_steps)] if a.max_steps else []) + a.worker_args.split(),
                       env=env_lib, stdout=open(out / f"worker{i}.log", "w"), stderr=subprocess.STDOUT) for i in range(nw)]
while any(w.poll() is None for w in ws):
    prog(sum(1 for _ in open(out / "results.jsonl"))); time.sleep(5)
n_done = sum(1 for _ in open(out / "results.jsonl")); prog(n_done, "done" if n_done >= total else "stopped"); [x.terminate() for x in srvs]; summarize()
rows = [json.loads(l) for l in open(out / "results.jsonl")]; meta = json.load(open(out / "meta.json"))
for m, d in dict(std="standard", pro="pro").items():       # one manifest per video folder: what was perturbed, by how much, and the outcome
    if (out / "videos" / d).exists(): (out / "videos" / d / "manifest.json").write_text(json.dumps(dict(checkpoint=meta, episodes=[{k: r.get(k) for k in ("name", "instruction", "mode", "init_state", "perturbation", "completed", "lifted", "max_lift_cm", "steps", "video")} for r in sorted(rows, key=lambda r: r["name"]) if r["mode"] == m]), indent=1))
