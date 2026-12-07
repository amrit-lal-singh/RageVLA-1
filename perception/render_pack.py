#!/usr/bin/env python3
"""Perception training pack straight from saved augmentation trajectories (no frames_both intermediate, no RAM staging):
plan = for every successful trajectory of the selected (complete) tasks, --frames random steps (seeded by the trajectory id) -> fixed row offsets;
CPU workers (libero env) render each task with prep_views.BothLab (the label code of pack_both / pack_both_v3) and write their rows DIRECTLY into the
pre-allocated memmaps of the pack (each row is written by exactly one worker); per-task label json + done marker; `--finish` writes keys.json + agent_labels.pkl.
Pack layout = pack_both.py (img, agent_img, cls, pur, dep, dmask, dmask_all, is_gripper, is_near, dep64, mask64, mask64_all, grip64, near64, keys.json, agent_labels.pkl),
keys = [stem, 'job|attempt', suite, task] with stem = 'allmove__<suite>_<tid>' (validation split = md5('stem|job|attempt') % 20 == 0, as everywhere).
usage: render_pack.py --farm DIR --out PACK [--frames 6] [--workers 8] [--complete-only] [--exclude-pack PACK ...]   then   render_pack.py --out PACK --finish
status: render_pack.py --out PACK --status"""
import argparse, glob, json, os, pickle, random, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts/wrist", ROOT / "scripts/vision", ROOT / "scripts/prep", ROOT / "scripts/dit"): sys.path.insert(0, str(p))
os.environ.setdefault("MUJOCO_GL", "egl")
SPEC = dict(img=(np.uint8, (224, 224, 3)), agent_img=(np.uint8, (256, 256, 3)), cls=(np.uint8, (16, 16)), pur=(np.uint8, (16, 16)), dep=(np.float16, (16, 16)), dmask=(np.bool_, (16, 16)),
            dmask_all=(np.bool_, (16, 16)), is_gripper=(np.bool_, (16, 16)), is_near=(np.bool_, (16, 16)), dep64=(np.float16, (64, 64)), mask64=(np.bool_, (64, 64)),
            mask64_all=(np.bool_, (64, 64)), grip64=(np.bool_, (64, 64)), near64=(np.bool_, (64, 64)))
WR = ("img", "cls", "pur", "dep", "dmask", "dmask_all", "is_gripper", "is_near", "dep64", "mask64", "mask64_all", "grip64", "near64")   # order of BothLab.frame()[0]


def task_job(arg):
    out, tkey, items = arg
    out = Path(out); done = out / "_done" / f"{tkey}.ok"
    if done.exists(): return tkey, 0, 0.0, 0
    import prep_dit_render as R, prep_views as PV
    classes = json.load(open(ROOT / "outputs/vision_data/classes_train.json")); mm = {k: np.load(out / f"{k}.npy", mmap_mode="r+") for k in SPEC}
    t0 = time.time(); lab = None; rec = []; n = 0; bad = 0
    for it in items:
        ad, _, S = R.load_traj(it, classes, False, None, None)
        if R._W.get("lab") is not None: R._W["lab"].close(); R._W["lab"] = None      # one GL renderer per process (two contexts corrupt the segmentation render)
        if lab is None: lab = PV.BothLab(ad, classes)
        for row, t in zip(range(it["row"], it["row"] + len(it["ts"])), it["ts"]):
            wr = None
            for tr in range(5):                     # segmentation render occasionally returns raw colours under concurrent EGL load: re-render
                try: ad.set_state(S[t]); wr, ai, objs, ee = lab.frame(); break
                except IndexError:
                    if tr == 2: lab.rend.close(); lab = PV.BothLab(ad, classes)
            if wr is None:                          # give up on this row: no supervision (masks False, no labels), counted in the done marker
                bad += 1; rec.append(dict(row=row, objs=[], ee=dict(in_frame=False, grip_px=0, u=0, v=0, pos=[0, 0, 0], quat=[1, 0, 0, 0]), bad=True)); continue
            for k, v in zip(WR, wr): mm[k][row] = v
            mm["agent_img"][row] = ai; rec.append(dict(row=row, objs=objs, ee=ee)); n += 1
    for m in mm.values(): m.flush()
    json.dump(dict(cam=lab.cam, rows=rec), open(out / "_lab" / f"{tkey}.json", "w")); done.write_text(f"{n} {bad}"); R._W.clear()
    return tkey, n, time.time() - t0, bad


def phased(uid, nst, k):
    """k evenly spaced steps (spacing nst/k) from an offset in [0, nst/k) fixed by the trajectory id: same phase differences in every
    trajectory, different absolute steps across trajectories."""
    if nst <= k: return list(range(nst))
    sp = nst / k; off = random.Random(uid).random() * sp
    return sorted({min(nst - 1, int(off + i * sp)) for i in range(k)})


def wrist256_job(arg):
    """re-render ONLY the wrist camera at the native 256 (no resize) for the pack's existing rows -> img256.npy (same renderer / scene options
    as BothLab, so img256 resized INTER_AREA to 224 reproduces the stored img)."""
    out, tkey, items = arg
    out = Path(out); done = out / "_done_w256" / f"{tkey}.ok"
    if done.exists(): return tkey, 0, 0.0, 0
    import prep_dit_render as R, prep_views as PV
    classes = json.load(open(ROOT / "outputs/vision_data/classes_train.json")); mm = np.load(out / "img256.npy", mmap_mode="r+")
    t0 = time.time(); lab = None; n = 0
    for it in items:
        ad, _, S = R.load_traj(it, classes, False, None, None)
        if R._W.get("lab") is not None: R._W["lab"].close(); R._W["lab"] = None
        if lab is None: lab = PV.BothLab(ad, classes)
        for row, t in zip(range(it["row"], it["row"] + len(it["ts"])), it["ts"]):
            ad.set_state(S[t]); r = lab.rend; r.update_scene(lab.d, camera="robot0_eye_in_hand", scene_option=lab.opt); mm[row] = r.render(); n += 1
    mm.flush(); done.write_text(str(n)); R._W.clear()
    return tkey, n, time.time() - t0, 0


def plan_manifest(a, out):
    """rows from an augment.b4 manifest.jsonl (orig / tp / surf of all rounds); tp / surf rows render with their generated BDDL.
    Group = one scene (task or BDDL file) so a worker builds each env once."""
    M = Path(a.manifest).resolve(); base = M.parent; tasks = {}
    for l in open(M):
        r = json.loads(l); uid = f"{r['file']}|{r['key']}"; ts = phased(uid, int(r["n_steps"]), a.frames)
        if r["kind"] == "orig": suite, tid, bddl, tk = r["suite"], r["task_id"], None, f"{r['suite']}_{r['task_id']}"
        else: suite, tid, bddl = r["tgt_suite"], r["tgt_tid"], str(base / r["bddl"]); tk = Path(r["bddl"]).stem
        tasks.setdefault(tk, []).append(dict(source="aug", root=str(base), file=r["file"], key=str(r["key"]), suite=suite, tid=int(tid), bddl=bddl,
                                             src_suite=r["suite"], src_tid=int(r["task_id"]), ts=ts, job=Path(r["file"]).name, task=tk, kind=r["kind"], round=r["round"]))
    return tasks


def plan(a, out):
    pf = out / "plan.json"
    if pf.exists(): return json.load(open(pf))
    if a.manifest:
        tasks = plan_manifest(a, out)
        row = 0
        for tk in sorted(tasks):
            for it in tasks[tk]: it["row"] = row; row += len(it["ts"])
        P = dict(N=row, tasks=sorted(tasks), items=tasks, farm=str(Path(a.manifest).parent), frames=a.frames, manifest=a.manifest); out.mkdir(parents=True, exist_ok=True)
        for d in ("_done", "_lab"): (out / d).mkdir(exist_ok=True)
        for k, (dt, sh) in SPEC.items(): np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=dt, shape=(row,) + sh).flush()
        tmp = str(pf) + ".tmp"; Path(tmp).write_text(json.dumps(P)); os.replace(tmp, pf); return P
    excl = set()
    for p in a.exclude_pack: excl |= set(json.load(open(Path(p) / "plan.json"))["tasks"])
    tasks = {}
    for d in sorted(glob.glob(f"{a.farm}/*_*/")):
        tk = Path(d).name; js = sorted(glob.glob(f"{d}demo_*__*__r*.json"))
        if tk in excl: continue
        if a.complete_only and len(js) < a.demos_per_task: continue
        items = []
        for jf in js:
            J = json.load(open(jf))
            for m in J.get("attempts", []):
                if not m.get("success"): continue
                uid = f"{tk}/{Path(jf).stem}|{m['k']}"; nst = int(m["n_steps"]); ts = sorted(random.Random(uid).sample(range(nst), min(a.frames, nst)))
                suite, tid = J["index"]["task"].split("#")
                items.append(dict(source="aug", root=str(Path(a.farm).resolve()), file=f"{tk}/{Path(jf).stem}.npz", key=str(m["k"]), suite=suite, tid=int(tid), ts=ts, job=f"{Path(jf).stem}.npz", task=tk))
        if items: tasks[tk] = items
    row = 0
    for tk in sorted(tasks):
        for it in tasks[tk]: it["row"] = row; row += len(it["ts"])
    P = dict(N=row, tasks=sorted(tasks), items=tasks, farm=a.farm, frames=a.frames); out.mkdir(parents=True, exist_ok=True)
    for d in ("_done", "_lab"): (out / d).mkdir(exist_ok=True)
    for k, (dt, sh) in SPEC.items(): np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=dt, shape=(row,) + sh).flush()
    tmp = str(pf) + ".tmp"; Path(tmp).write_text(json.dumps(P)); os.replace(tmp, pf); return P


def finish(out):
    P = json.load(open(out / "plan.json")); keys = [None] * P["N"]; labels = [None] * P["N"]; eef = [None] * P["N"]; meta = [None] * P["N"]; dropped = 0
    classes = json.load(open(ROOT / "outputs/vision_data/classes_train.json"))
    for tk in P["tasks"]:
        assert (out / "_done" / f"{tk}.ok").exists(), f"task {tk} not rendered"
        L = json.load(open(out / "_lab" / f"{tk}.json")); cam = L["cam"]; byrow = {r["row"]: r for r in L["rows"]}
        for it in P["items"][tk]:
            for row in range(it["row"], it["row"] + len(it["ts"])):
                r = byrow[row]; good = [x for x in r["objs"] if x["c"] >= 0]; dropped += len(r["objs"]) - len(good)
                su, ti = it.get("src_suite", it["suite"]), it.get("src_tid", it["tid"])      # instruction's task (tp / surf render in another scene)
                keys[row] = [f"{'b4' if P.get('manifest') else 'allmove'}__{tk}", f"{it['job']}|{it['key']}", su, ti]; labels[row] = good; eef[row] = r["ee"]
                meta[row] = dict(K=cam["K"], c2w=cam["c2w"], w2c=cam["w2c"], suite=su, task=ti, mode="traj", kind=it.get("kind", "orig"), round=it.get("round", 0))
    (out / "keys.json").write_text(json.dumps(keys)); pickle.dump(dict(labels=labels, eef=eef, meta=meta, classes=classes), open(out / "agent_labels.pkl", "wb"))
    print(f"finished {out}: {P['N']} rows, {len(P['tasks'])} tasks; objects of non-listed classes dropped: {dropped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--farm", default=""); ap.add_argument("--out", required=True); ap.add_argument("--frames", type=int, default=6); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--complete-only", action="store_true"); ap.add_argument("--demos-per-task", type=int, default=50); ap.add_argument("--exclude-pack", nargs="*", default=[])
    ap.add_argument("--manifest", default="", help="augment.b4 manifest.jsonl (all kinds / rounds); frames are evenly phased (--frames per trajectory)")
    ap.add_argument("--nice", type=int, default=0); ap.add_argument("--finish", action="store_true")
    ap.add_argument("--wrist256", action="store_true", help="re-render only the wrist camera at native 256 into img256.npy for an existing pack"); ap.add_argument("--status", action="store_true"); a = ap.parse_args(); out = Path(a.out).resolve()
    if a.status:
        P = json.load(open(out / "plan.json")); d = [int(f.read_text().split()[0]) for f in (out / "_done").glob("*.ok")]; bd = sum(int((f.read_text().split() + ["0", "0"])[1]) for f in (out / "_done").glob("*.ok"))
        print(f"tasks {len(d)}/{len(P['tasks'])}, rows {sum(d)}/{P['N']} (bad {bd}), finished: {(out / 'keys.json').exists()}"); sys.exit()
    if a.finish: finish(out); sys.exit()
    if a.wrist256:
        P = json.load(open(out / "plan.json")); (out / "_done_w256").mkdir(exist_ok=True)
        if not (out / "img256.npy").exists(): np.lib.format.open_memmap(out / "img256.npy", mode="w+", dtype=np.uint8, shape=(P["N"], 256, 256, 3)).flush()
        jobs = [(str(out), tk, P["items"][tk]) for tk in P["tasks"] if not (out / "_done_w256" / f"{tk}.ok").exists()]
        jobs.sort(key=lambda j: -sum(len(i["ts"]) for i in j[2])); print(f"wrist256: {P['N']} rows, todo {len(jobs)} tasks", flush=True)
        import multiprocessing as mp
        if a.nice: os.nice(a.nice)
        t0 = time.time(); tot = 0
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=2) as p:
            for i, (tk, n, s_, b) in enumerate(p.imap_unordered(wrist256_job, jobs)):
                tot += n; print(f"  [{i + 1}/{len(jobs)}] {tk}: {n} rows in {s_:.0f}s | {tot} rows, {tot / max(time.time() - t0, 1):.1f} rows/s", flush=True)
        import cv2
        a2 = np.load(out / "img256.npy", mmap_mode="r"); a1 = np.load(out / "img.npy", mmap_mode="r") if (out / "img.npy").exists() else None
        if a1 is not None:
            idx = np.random.default_rng(0).choice(P["N"], min(2000, P["N"]), replace=False); d = [np.abs(cv2.resize(np.asarray(a2[i]), (224, 224), interpolation=cv2.INTER_AREA).astype(int) - a1[i]).max() for i in idx]
            print(f"check: img256 -> INTER_AREA 224 vs stored img on {len(idx)} rows: max abs diff {max(d)}, rows identical {np.mean(np.array(d) == 0):.4f}", flush=True)
        sys.exit()
    P = plan(a, out); jobs = [(str(out), tk, P["items"][tk]) for tk in P["tasks"] if not (out / "_done" / f"{tk}.ok").exists()]
    jobs.sort(key=lambda j: -sum(len(i["ts"]) for i in j[2]))      # biggest tasks first (tail balance)
    print(f"plan: {P['N']} rows over {len(P['tasks'])} tasks; todo {len(jobs)} tasks, {a.workers} workers", flush=True); t0 = time.time(); tot = 0
    import multiprocessing as mp
    if a.nice: os.nice(a.nice)                       # workers inherit it
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=2) as p:
        for i, (tk, n, s, b) in enumerate(p.imap_unordered(task_job, jobs)):
            tot += n; print(f"  [{i + 1}/{len(jobs)}] {tk}: {n} rows ({b} bad) in {s:.0f}s | {tot} rows, {tot / max(time.time() - t0, 1):.1f} rows/s", flush=True)
    finish(out)
