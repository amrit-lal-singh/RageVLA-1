"""b4 generation: ~50k expert trajectories, no swaps, everything moves.  python -m augment.b4 {plan|gen|status|merge} --out DIR

Per source task (130) a quota of successes (defaults ~400/task):
  orig   the task in its own scene, re-laid out per attempt: "uniform" (70%: every fixture anywhere on the table, yaw +-180,
         contents carried; every free object anywhere within reach, yaw by symmetry) or a b0-style nudge (30%: pick / dest / props);
         relational (positional) tasks always nudge.                                                     quota 200 + 40 (retarget dropped)
  tp     transplant into another ENVIRONMENT (augment.transplant --b4 rules) + the same re-layout on top   quota 100 (-> orig if no pair)
  surf   same task on another surface (kind E)          + the same re-layout on top                       quota  60
Goal regions named after an entity (stove front, plate right, caddy right...) move with that entity (scene._anchor_regions).

Several machines:  every machine runs the SAME plan (copy DIR/plan.json + DIR/tp/ after `plan`, or run `plan` again: it is
deterministic) and `gen --shard i/n`: a job belongs to shard i iff md5(job key) % n == i, seeds depend only on (task, demo, type, round),
so shards never overlap and any shard can be re-run (finished jobs are skipped). Index lines go to index.<machine>.jsonl.
Bring the folders together (rsync -a host:DIR/ DIR/) and run `merge`: checks every planned job is present and writes manifest.jsonl
(one line per successful trajectory: npz file + attempt key + task / bddl / language) for the renderers.

  plan   --out DIR [--data H5DIR] [--bddl-root ROOT]
  gen    --out DIR --shard 0/1 --workers 24 [--machine NAME] [--kinds orig,tp,surf] [--tasks libero_10#0,...] [--limit-jobs N]
  gen    ... --count 10000 --nice 0    # SEGMENT: stop after 10k new trajectories; run again for the next 10k (done jobs are skipped)
  gen    ... --round 1 --segment-size 10000   # another 53k with new seeds; a checkpoint every 10k (stop any time: the order is mixed)
  slim   --data H5DIR --slim-out DIR    # demos without images, to copy to other machines (then --data DIR there)
  status --out DIR                 # done jobs / planned, successes, rate, ETA (all machines whose index files are present)
  merge  --out DIR
"""
import argparse, collections, glob, hashlib, json, math, os, socket, sys, time
os.environ.setdefault("MUJOCO_GL", "egl"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
Q = dict(orig=240, tp=100, surf=60)
CHUNK = 10                       # demos per job (one simulator build per job)


def ceil(a, b): return -(-a // b)


def plan(a):
    from . import transplant as T, farm as F
    os.makedirs(a.out, exist_ok=True)
    ta = argparse.Namespace(out=f"{a.out}/tp", bddl_root=a.bddl_root, data=a.data, kinds="A,B,R,E", cross_surface=False, b4=True)
    pairs = T.plan(ta)
    for p in pairs: p["bddl"] = os.path.relpath(p["bddl"], a.out); p["src_h5"] = os.path.basename(p["src_h5"])
    json.dump(pairs, open(f"{a.out}/tp/pairs.json", "w"), indent=1)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in pairs: by[f"{p['src_suite']}#{p['src_tid']}"]["surf" if p["kind"] == "E" else "tp"].append(p)
    jobs = []
    for t in F.task_list("all", a.data):
        uid = t["uid"]; tp, sf = by[uid]["tp"], by[uid]["surf"]; extra = 0
        for kind, ps in (("tp", tp), ("surf", sf)):
            if not ps: extra += Q[kind]; continue
            need = ceil(Q[kind], len(ps)); nd = min(50, need); n = ceil(need, nd)
            for p in ps:
                for i in range(0, nd, CHUNK):
                    jobs.append(dict(kind=kind, key=f"{kind}|{p['uid']}|{i}", pair=p["uid"], demos=list(range(i, min(nd, i + CHUNK))), n=n, cap=3 * n))
        n = ceil(Q["orig"] + extra, 50)
        for i in range(0, 50, CHUNK):
            jobs.append(dict(kind="orig", key=f"orig|{uid}|{i}", task=dict(t, h5=os.path.basename(t["h5"])), demos=list(range(i, i + CHUNK)), n=n, cap=3 * n))
    P = dict(created=time.strftime("%Y-%m-%d %H:%M"), quota=Q, chunk=CHUNK, jobs=jobs)
    json.dump(P, open(f"{a.out}/plan.json", "w"))
    c = collections.Counter(j["kind"] for j in jobs); w = collections.Counter()
    for j in jobs: w[j["kind"]] += j["n"] * len(j["demos"])
    print(f"plan: {len(jobs)} jobs {dict(c)}; success targets {dict(w)} = {sum(w.values())}")


def shard_of(key, n): return int(hashlib.md5(key.encode()).hexdigest(), 16) % n


def job_files(a, j, pairs):
    """the .json marker paths a job writes (one per demo)"""
    if j["kind"] == "orig": d = f"{a.out}/orig/{j['task']['suite']}_{j['task']['tid']}"; typ = "b4"
    else: p = pairs[j["pair"]]; d = f"{a.out}/{j['kind']}/{p['src_suite']}_{p['src_tid']}__{p['tgt_scene']}"; typ = "transplant"
    return [f"{d}/demo_{dn}__{typ}__r{a.round}.json" for dn in j["demos"]]


def run_job(spec):
    from . import farm as F, transplant as T
    j, a = spec["job"], spec["a"]
    common = dict(demos=j["demos"], n=j["n"], cap=j["cap"], round=a["round"], index=f"index.{a['machine']}.jsonl", cfg={})
    if j["kind"] == "orig":
        t = j["task"]
        r = F.run_batch(dict(t, h5=f"{a['data']}/{t['h5']}", type="b4", out=f"{a['out']}/orig", profile="b4", **common))
    else:
        p = dict(spec["pair"]); p["bddl"] = f"{a['out']}/{p['bddl']}"; p["src_h5"] = f"{a['data']}/{p['src_h5']}"
        r = T.run_pair(dict(pair=p, out=f"{a['out']}/{j['kind']}", layout="b4", **common))
    r["key"] = j["key"]; return r


def load(a):
    P = json.load(open(f"{a.out}/plan.json")); pairs = {p["uid"]: p for p in json.load(open(f"{a.out}/tp/pairs.json"))}
    return P, pairs


def gen(a):
    import multiprocessing as mp
    P, pairs = load(a); i, n = map(int, a.shard.split("/"))
    kinds = set(a.kinds.split(",")); tasks = set(a.tasks.split(",")) if a.tasks != "all" else None
    jobs = [j for j in P["jobs"] if shard_of(j["key"], n) == i and j["kind"] in kinds]
    if tasks: jobs = [j for j in jobs if (j.get("task", {}).get("uid") or pairs[j.get("pair", "")]["uid"].split("@")[0]) in tasks]
    todo = [j for j in jobs if not all(os.path.exists(f) for f in job_files(a, j, pairs))]
    if a.smoke:                                                  # quick test: one demo, one success, 3 attempts per job
        todo = [dict(j, demos=j["demos"][:1], n=1, cap=3) for j in todo]
    if a.limit_jobs: todo = todo[:a.limit_jobs]
    todo = balanced_order(todo, jobs, a, pairs)
    A = dict(out=os.path.abspath(a.out), data=a.data, round=a.round, machine=a.machine)
    specs = [dict(job=j, a=A, pair=pairs.get(j.get("pair"))) for j in todo]
    open(f"{a.out}/_started.{a.machine}", "a").write(f"{time.time()} {len(todo)}\n")
    print(f"shard {i}/{n} on {a.machine}: {len(jobs)} jobs in shard, {len(todo)} to do, {a.workers} workers, nice {a.nice}"
          + (f", stop after {a.count} new trajectories" if a.count else ""), flush=True)
    t0 = time.time(); tot = collections.Counter(); k = 0
    with mp.get_context("spawn").Pool(a.workers, initializer=_nice, initargs=(a.nice,), maxtasksperchild=2) as pool:
        it = iter(specs); live = set(); res = __import__("queue").Queue()
        def submit():
            sp = next(it, None)
            if sp is None: return False
            live.add(sp["job"]["key"]); pool.apply_async(run_job, (sp,), callback=res.put, error_callback=lambda e, key=sp["job"]["key"]: res.put(dict(key=key, error=f"{type(e).__name__}: {e}")))
            return True
        for _ in range(a.workers * 2):
            if not submit(): break
        while live:
            r = res.get(); live.discard(r["key"]); k += 1
            tot["success"] += r.get("success", 0); tot["sim"] += r.get("sim", 0); tot["error"] += r.get("error", 0) if isinstance(r.get("error"), int) else 1 if r.get("error") else 0
            el = time.time() - t0
            print(f"[{k}/{len(specs)}] {r['key']}: {r.get('success', 0)}/{r.get('sim', 0)} | total {tot['success']}/{tot['sim']} err {tot['error']} "
                  f"{el:.0f}s {tot['success'] / max(el, 1):.2f} traj/s", flush=True)
            if a.segment_size and tot["success"] // a.segment_size > tot["seg"]:      # checkpoint: another segment_size trajectories done
                tot["seg"] = tot["success"] // a.segment_size
                line = dict(segment=tot["seg"], new_success=tot["success"], time=time.strftime("%Y-%m-%d %H:%M"), round=a.round, machine=a.machine)
                open(f"{a.out}/segments.{a.machine}.jsonl", "a").write(json.dumps(line) + "\n")
                print(f"=== SEGMENT {tot['seg']} reached: {tot['success']} new trajectories (safe to stop; mix stays balanced) ===", flush=True)
            if not a.count or tot["success"] < a.count: submit()      # segment reached: stop handing out jobs, let running ones finish
    print("DONE", dict(tot), f"{time.time()-t0:.0f}s")


def balanced_order(todo, jobs, a, pairs):
    """Order so that stopping at ANY point leaves the kinds (orig / tp / surf) at the planned mix: jobs are shuffled (fixed md5 order)
    within each kind, then interleaved greedily, always taking the kind whose done fraction (finished + already scheduled, weighted by
    planned successes) is lowest. A fresh run interleaves evenly; a resumed run that already did many orig jobs first catches up on
    tp / surf and then continues evenly."""
    W = collections.Counter(); D = collections.Counter(); q = collections.defaultdict(list); left = {j["key"] for j in todo}
    for j in jobs:
        w = j["n"] * len(j["demos"]); W[j["kind"]] += w
        if j["key"] not in left: D[j["kind"]] += w
    for j in sorted(todo, key=lambda j: hashlib.md5(f"{j['key']}|{a.round}".encode()).hexdigest()): q[j["kind"]].append(j)
    out = []
    while any(q.values()):
        k = min((k for k in q if q[k]), key=lambda k: D[k] / W[k]); j = q[k].pop(0); out.append(j); D[k] += j["n"] * len(j["demos"])
    return out


def _nice(n):
    if n: os.nice(n)


def slim(a):
    """Copy the LIBERO demo files WITHOUT images (states, actions, model_file, problem_info): what generation needs, ~100x smaller,
    so another machine only needs this folder.   slim --data FULL_DIR --slim-out SLIM_DIR"""
    import h5py
    os.makedirs(a.slim_out, exist_ok=True)
    for f in sorted(glob.glob(f"{a.data}/*_demo.hdf5")):
        dst = f"{a.slim_out}/{os.path.basename(f)}"
        if os.path.exists(dst): continue
        with h5py.File(f, "r") as S, h5py.File(dst + ".tmp", "w") as D:
            g = D.create_group("data"); g.attrs.update(dict(S["data"].attrs))
            for dn in S["data"]:
                s, d = S[f"data/{dn}"], g.create_group(dn); d.attrs.update(dict(s.attrs))
                for k in ("states", "actions"): d.create_dataset(k, data=s[k][()], compression="gzip")
        os.replace(dst + ".tmp", dst); print(os.path.basename(f), flush=True)


def scan(a):
    P, pairs = load(a); done = 0; per = collections.Counter(); want = collections.Counter(); missing = []
    for j in P["jobs"]:
        fs = job_files(a, j, pairs); want[j["kind"]] += j["n"] * len(j["demos"])
        if all(os.path.exists(f) for f in fs): done += 1
        else: missing.append(j["key"])
    lines = []
    for f in glob.glob(f"{a.out}/*/*/index*.jsonl"):
        kind = f.split("/")[-3]
        for l in open(f):
            r = json.loads(l); lines.append((kind, r)); per[kind] += r.get("n_success", 0)
    return P, done, per, want, missing, lines


def status(a):
    P, done, per, want, missing, lines = scan(a); n = len(P["jobs"])
    st = collections.Counter(r["status"] for _, r in lines); sim = sum(r.get("n_sim", 0) for _, r in lines)
    print(f"jobs {done}/{n} complete | successes {sum(per.values())}/{sum(want.values())} {dict(per)} | simulated {sim} | demo status {dict(st)}")
    for f in glob.glob(f"{a.out}/_started.*"):
        m = f.split("_started.")[1]; t0 = float(open(f).read().split()[0])
        el = time.time() - t0
        print(f"  {m}: started {time.strftime('%m-%d %H:%M', time.localtime(t0))}, {el/3600:.1f} h ago")
    if done:
        t0 = min(float(open(f).read().split()[0]) for f in glob.glob(f"{a.out}/_started.*")); el = time.time() - t0
        print(f"rate {done / el * 3600:.0f} jobs/h -> ETA {(n - done) / max(done / el, 1e-9) / 3600:.1f} h (all machines together)")


def merge(a):
    P, done, per, want, missing, lines = scan(a); pairs = load(a)[1]
    print(f"{done}/{len(P['jobs'])} jobs complete; missing {len(missing)}" + (f" e.g. {missing[:5]}" if missing else ""))
    out = open(f"{a.out}/manifest.jsonl", "w"); n = 0; seen = set()
    rs = "*" if a.all_rounds else str(a.round)                 # --all-rounds: one manifest over every round in DIR (machines' folders merged)
    for jf in sorted(glob.glob(f"{a.out}/*/*/demo_*__r{rs}.json")):
        kind = jf.split("/")[-3]; J = json.load(open(jf)); rel = os.path.relpath(jf[:-5] + ".npz", a.out)
        for m in J.get("attempts", []):
            if not m.get("success"): continue
            uid = f"{rel}|{m['k']}"
            if uid in seen: continue
            seen.add(uid); sc = m.get("scene", {})
            if kind == "orig":
                suite, tid = J["index"]["task"].split("#"); bddl = None; lang = None
            else:
                p = pairs[J["index"]["task"]]; suite, tid = p["src_suite"], p["src_tid"]; bddl = p["bddl"]; lang = p["language"]
            out.write(json.dumps(dict(file=rel, key=m["k"], kind=kind, round=int(jf.rsplit("__r", 1)[1][:-5]), suite=suite, task_id=int(tid), bddl=bddl, language=lang,
                                      tgt_suite=None if kind == "orig" else pairs[J["index"]["task"]]["tgt_suite"],
                                      tgt_tid=None if kind == "orig" else pairs[J["index"]["task"]]["tgt_tid"],
                                      n_steps=m["n_steps"], ops=m["ops"])) + "\n"); n += 1
    print(f"manifest.jsonl: {n} successful trajectories {dict(per)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["plan", "gen", "status", "merge", "slim"]); ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=os.path.expanduser("./data/libero_demos_all"))
    ap.add_argument("--bddl-root", default=os.path.expanduser("~/rvla_ws/third_party/LIBERO/libero/libero/bddl_files"))
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--machine", default=socket.gethostname().split(".")[0])
    ap.add_argument("--workers", type=int, default=24); ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--kinds", default="orig,tp,surf"); ap.add_argument("--tasks", default="all"); ap.add_argument("--limit-jobs", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--count", type=int, default=0, help="segment: stop after this many NEW successful trajectories (0 = whole shard)")
    ap.add_argument("--segment-size", type=int, default=10000, help="write a checkpoint line to segments.<machine>.jsonl every N new trajectories")
    ap.add_argument("--nice", type=int, default=0, help="CPU niceness of the workers (0 = normal priority, 10-19 = yield to others)")
    ap.add_argument("--slim-out", default=""); ap.add_argument("--all-rounds", action="store_true")
    a = ap.parse_args(); a.out = os.path.abspath(a.out)
    dict(plan=plan, gen=gen, status=status, merge=merge, slim=slim)[a.cmd](a)
