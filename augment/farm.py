"""Bulk generation with bookkeeping.   python -m augment.farm {plan|gen|report} ...

Unit of work: JOB = (task, source demo, aug type, round).  A job simulates layouts until it has `--n` successes or hits `--cap`
simulated attempts; it writes one .npz (states+actions of EVERY simulated attempt, successes and failures) + one .json (per-attempt
scene record, outcome, reason, fixture poses) and appends ONE line to the task's index.jsonl. Finished jobs are skipped (resume).
Seeds depend only on (task, demo, type, round), so any job can be reproduced; `--round 1` asks for NEW layouts of the same type.
No images are stored: states + actions + scene record are enough to re-render at any resolution (augment.bench_render).

  gen    --out DIR --tasks libero_90#6,libero_10#1 | all  --types pick,swap,props  --demos 0-49  --n 10  --cap 25  --round 0  --workers 44
  report --out DIR                       # task x type table: successes / simulated / rejected / sec
"""
import argparse, collections, hashlib, json, os, sys, time, glob
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np

TYPES = ["pick", "dest", "swap", "props", "runtime"]      # opt-in: "fixture" (shift a cabinet/stove/caddy), "swap_fixture" (swap a fixture with a fixture/object)
HERE = os.path.dirname(os.path.abspath(__file__))


def seed_for(uid, demo, typ, rnd):
    h = hashlib.sha256(f"{uid}|{demo}|{typ}|{rnd}".encode()).digest()
    return int.from_bytes(h[:8], "little")


def parse_demos(s):
    out = []
    for part in s.split(","):
        if "-" in part: a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out


def scaled(cfg, f):
    """Shrink the move ranges by factor f (<1) when layouts keep getting rejected (tight scenes, near-limit reach)."""
    from dataclasses import replace
    sh = lambda r: (min(r[0], 0.02), max(0.04, r[1] * f))
    return replace(cfg, pick_r=sh(cfg.pick_r), dest_r=sh(cfg.dest_r), prop_r=sh(cfg.prop_r), runtime_r=(min(cfg.runtime_r[0], 0.06), max(0.1, cfg.runtime_r[1] * f)))


def applicable(typ, ad, ana, avail, rng, R):
    if typ == "runtime": return "runtime" in avail
    return R.pick_ops(typ, ad, ana, rng, avail) is not None


def run_batch(spec):
    from .env_adapter import LiberoAdapter
    from . import scene as SC, generate as G, source as SRC, run as R
    import h5py
    suite, tid, uid, h5p, typ, demos, n_target, cap, rnd, out, profile = (spec[k] for k in
        ("suite", "tid", "uid", "h5", "type", "demos", "n", "cap", "round", "out", "profile"))
    index = spec.get("index", "index.jsonl")          # b4: index.<machine>.jsonl so folders from several machines merge without clashes
    tdir = f"{out}/{suite}_{tid}"; os.makedirs(tdir, exist_ok=True)
    todo = [d for d in demos if not os.path.exists(f"{tdir}/demo_{d}__{typ}__r{rnd}.json")]
    if not todo: return dict(uid=uid, type=typ, skipped_done=len(demos))
    G.SETTLE.update(pos=0.004, rot=0.03, max=25)
    ad = LiberoAdapter(suite, tid, offscreen=False); h5 = h5py.File(h5p, "r")
    try: SRC.check_task_match(ad, h5)
    except ValueError as e: ad.close(); return dict(uid=uid, type=typ, error=str(e))
    cfg = SC.Cfg.pro() if profile == "pro" else SC.Cfg(prop_p=1.0) if profile == "all" else SC.Cfg(prop_p=1.0, fixture_far_r=(0.02, 0.50)) if profile == "allwide" else SC.Cfg(**spec.get("cfg", {})); res = collections.Counter()   # allwide: fixtures 2-50 cm;   # "all": every distractor moves
    for dn in todo:
        t0 = time.time(); name = f"demo_{dn}"; line = dict(task=uid, demo=name, type=typ, round=rnd)
        try:
            P_ = SRC.prepare(ad, h5[f"data/{name}"])
            if "skip" in P_:
                line.update(status="skipped", reason=P_["skip"], n_success=0, n_sim=0)
            else:
                rng = np.random.default_rng(seed_for(uid, name, typ, rnd))
                if not applicable(typ, ad, P_["ana"], P_["avail"], np.random.default_rng(0), R):
                    line.update(status="n/a", reason=f"type '{typ}' not applicable (available: {P_['avail']})", n_success=0, n_sim=0)
                else:
                    arrs, metas, rej = {}, [], collections.Counter(); ns = nsim = tries = 0
                    while ns < n_target and nsim < cap and tries < cap * 8:
                        tries += 1; cf = scaled(cfg, max(0.35, 0.85 ** (sum(rej.values()) // 6)))
                        try:
                            if P_["phases"] is not None:
                                flat, steps, tags, hooks, record, fixtures = R.sample_chain(ad, P_["ana"], rng, typ, cf, P_["avail"], P_["fix0"], P_["tr"], P_["acts"], P_["phases"])
                            else:
                                flat, steps, tags, hooks, record, fixtures = R.sample_one(ad, P_["ana"], rng, typ, cf, P_["avail"], P_["fix0"], P_["rec"], P_["acts"], P_["seg"], 0.01)
                        except SC.Reject as r:
                            rej[r.code] += 1; ad.set_fixture_poses(P_["fix0"]); continue
                        o = G.execute(ad, flat, steps, tags, hooks=hooks, record_obs=False)
                        ok = bool(o["success"]); outcome, why = R.classify(o, ad, ok, chain=P_["phases"] is not None)
                        ad.set_fixture_poses(P_["fix0"])
                        k = nsim; nsim += 1; ns += ok
                        arrs[f"s{k}"] = np.array(o["states"]); arrs[f"a{k}"] = np.array(o["actions"], np.float32)
                        rle = []; [rle.append([t, 1]) if not rle or rle[-1][0] != t else rle[-1].__setitem__(1, rle[-1][1] + 1) for t in o["tags"]]
                        metas.append(dict(k=k, success=ok, outcome=outcome, why=why, n_steps=len(o["actions"]), ops=record["ops"], scene=record,
                                          fixture_poses=fixtures, tags_rle=rle))
                    tmp = f"{tdir}/.tmp_{os.getpid()}"
                    np.savez_compressed(tmp + ".npz", **arrs); os.replace(tmp + ".npz", f"{tdir}/demo_{dn}__{typ}__r{rnd}.npz")
                    oc = collections.Counter(m["outcome"] for m in metas)
                    combo = collections.Counter("+".join(sorted(m["ops"])) for m in metas)                       # which augmentation combination each attempt used
                    combo_ok = collections.Counter("+".join(sorted(m["ops"])) for m in metas if m["success"])
                    line.update(status="ok", n_success=ns, n_sim=nsim, rejects=dict(rej), outcomes=dict(oc), ops=dict(combo), ops_success=dict(combo_ok),
                                baseline_dev=P_.get("baseline_dev"))
                    with open(tmp + ".json", "w") as f: json.dump(dict(index=line, attempts=metas), f, default=float)
                    os.replace(tmp + ".json", f"{tdir}/demo_{dn}__{typ}__r{rnd}.json")
        except Exception as e:
            line.update(status="error", reason=f"{type(e).__name__}: {str(e)[:150]}", n_success=0, n_sim=0)
        line["secs"] = round(time.time() - t0, 1)
        if line["status"] != "ok":   # marker so a rerun skips (delete the marker to retry)
            with open(f"{tdir}/demo_{dn}__{typ}__r{rnd}.json", "w") as f: json.dump(dict(index=line, attempts=[]), f)
        with open(f"{tdir}/{index}", "a") as f: f.write(json.dumps(line) + "\n")
        res[line["status"]] += 1; res["success"] += line.get("n_success", 0); res["sim"] += line.get("n_sim", 0)
    ad.close()
    return dict(uid=uid, type=typ, **res)


def task_list(sel, data_dir):
    d = json.load(open(f"{HERE}/task_buckets.json"))["tasks"]; out = []
    for t in d:
        uid = f"{t['suite']}#{t['task_id']}"
        if sel != "all" and uid not in sel.split(","): continue
        p = f"{data_dir}/{t['name']}_demo.hdf5"
        if os.path.exists(p): out.append(dict(suite=t["suite"], tid=t["task_id"], uid=uid, h5=p, name=t["name"]))
        else: print("MISSING demo file for", uid, file=sys.stderr)
    return out


def gen(a):
    import multiprocessing as mp
    tasks = task_list(a.tasks, a.data); types = a.types.split(","); demos = parse_demos(a.demos)
    specs = [dict(t, type=ty, demos=demos[i:i + a.chunk], n=a.n, cap=a.cap, round=a.round, out=a.out, profile=a.profile)
             for t in tasks for ty in types for i in range(0, len(demos), a.chunk)]
    print(f"{len(tasks)} tasks x {len(types)} types x {len(demos)} demos -> {len(specs)} batches on {a.workers} workers", flush=True)
    t0 = time.time(); ctx = mp.get_context("spawn"); tot = collections.Counter()
    with ctx.Pool(a.workers, maxtasksperchild=4) as p:
        for i, r in enumerate(p.imap_unordered(run_batch, specs, chunksize=1)):
            if "error" in r and isinstance(r["error"], str): print("BATCH ERROR", r["uid"], r["type"], r["error"], flush=True); tot["batch_errors"] += 1
            for k in ("success", "sim", "ok", "skipped", "n/a"): tot[k] += r.get(k, 0)
            tot["error"] += r["error"] if isinstance(r.get("error"), int) else 0
            print(f"[{i+1}/{len(specs)}] {r.get('uid')} {r.get('type')}: success {r.get('success', 0)}/{r.get('sim', 0)}  | total success {tot['success']}/{tot['sim']}  {time.time()-t0:.0f}s", flush=True)
    print("DONE", dict(tot), f"{time.time()-t0:.0f}s")


def report(a):
    rows = collections.defaultdict(lambda: collections.Counter())
    for f in glob.glob(f"{a.out}/*/index*.jsonl"):
        for l in open(f):
            r = json.loads(l); k = (r["task"], r["type"]); c = rows[k]
            c["jobs"] += 1; c[r["status"]] += 1; c["success"] += r.get("n_success", 0); c["sim"] += r.get("n_sim", 0); c["secs"] += r.get("secs", 0)
            for code, n in r.get("rejects", {}).items(): c["rej_" + code] += n
            if r["status"] in ("skipped", "error", "n/a"): c["why:" + r.get("reason", "")[:50]] += 1
            for o, n in r.get("outcomes", {}).items():
                if o != "ok": c["fail:" + o] += n
            for o, n in r.get("ops", {}).items(): c["ops:" + o] += n
            for o, n in r.get("ops_success", {}).items(): c["ops_ok:" + o] += n
    print(f"{'task':16} {'type':8} {'jobs':>5} {'ok':>4} {'skip':>4} {'n/a':>4} {'succ/sim':>10} {'rate':>6} {'rej':>6} {'sec':>7}")
    for (task, typ), c in sorted(rows.items()):
        rej = sum(v for k, v in c.items() if k.startswith("rej_"))
        print(f"{task:16} {typ:8} {c['jobs']:5d} {c['ok']:4d} {c['skipped']+c['error']:4d} {c['n/a']:4d} {c['success']:4d}/{c['sim']:<5d} {c['success']/max(c['sim'],1):6.2f} {rej:6d} {c['secs']:7.0f}")
    if a.json: json.dump({f"{k[0]}|{k[1]}": dict(v) for k, v in rows.items()}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["gen", "report"])
    ap.add_argument("--out", default=os.path.expanduser("./outputs/farm")); ap.add_argument("--data", default=os.path.expanduser("./data/libero_demos_all"))
    ap.add_argument("--tasks", default="all"); ap.add_argument("--types", default=",".join(TYPES)); ap.add_argument("--demos", default="0-49")
    ap.add_argument("--n", type=int, default=10, help="successes wanted per (demo,type)"); ap.add_argument("--cap", type=int, default=25, help="max simulated attempts per (demo,type)")
    ap.add_argument("--round", type=int, default=0); ap.add_argument("--chunk", type=int, default=50, help="demos per batch"); ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--profile", default="default"); ap.add_argument("--json", default="")
    a = ap.parse_args(); {"gen": gen, "report": report}[a.cmd](a)
