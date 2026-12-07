"""Generate augmented demos from source LIBERO demos by changing the scene and re-simulating.

  python -m augment.run --mode pick     --per-demo 5          # displace the picked object
  python -m augment.run --mode dest     ...                   # displace a movable destination (plate, basket...)
  python -m augment.run --mode swap     ...                   # swap two objects' positions
  python -m augment.run --mode props    ...                   # random deviations of the other (background) objects
  python -m augment.run --mode fixture  ...                   # (experimental) shift a destination fixture
  python -m augment.run --mode runtime  ...                   # LIBERO-PRO style: pick teleports when the gripper nears it
  python -m augment.run --mode mixed    ...                   # random combination of the operators the task supports
  --profile pro  uses LIBERO-PRO magnitudes (|shift| ~ 18 cm, yaw 45 deg)
"""
import argparse, json, os, sys, time, collections
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, h5py
from PIL import Image
from .env_adapter import LiberoAdapter
from . import poses as P, segment as S, build_traj as B, generate as G, scene as SC, paths as PA, chain as C, source as SRC

ROOT = "."
B4_NUDGE_P = 0.3


def classify(out, ad, ok, chain=False):
    if ok: return "ok", ""
    if chain:
        un = ad.failed_clauses()
        return "chain_failed", "unmet goal clause(s): " + "; ".join(un) if un else "goal not satisfied at the end"
    pk, tg = np.array(out["pick_pos"]), np.array(out["tgt_pos"])
    lift = pk[:, 2].max() - pk[0, 2]
    tmove = np.linalg.norm(tg[:, :2] - tg[0, :2], axis=1).max() if ad.target else 0.
    if lift < 0.03: return "grasp_failed", f"object never lifted (max rise {lift*100:.1f} cm): gripper missed or could not hold it"
    if tmove > 0.02: return "target_disturbed", f"destination moved {tmove*100:.0f} cm during the rollout"
    return "place_failed", f"lifted ({lift*100:.0f} cm) but the goal was not reached (dropped / released off target)"


def pick_ops(mode, ad, ana, rng, avail):
    if mode == "mixed":
        base = [o for o in avail if o in ("pick", "dest", "props")]            # fixtures stay put unless --mode fixture is asked for
        sw = [o for o in avail if o.startswith("swap") and o != "swap_fixture"]
        ops = [o for o in base if rng.random() < 0.5]
        if sw and rng.random() < 0.3: ops = [sw[rng.integers(len(sw))]] + [o for o in ops if o in ("props",)]
        return ops or ([base[rng.integers(len(base))]] if base else [])
    if mode == "allmove":                                            # everything moves: all fixtures far, pick, destination, every distractor (props with prop_p=1)
        ops = [o for o in ("fixture_far", "pick", "dest", "props") if o in avail]
        return ops or None
    if mode == "b4":                                                 # uniform re-layout (70%) or b0-style nudge (30%); never swaps
        nudge = [o for o in ("pick", "dest", "props") if o in avail]
        if "uniform" in avail and not ana.relational and rng.random() >= B4_NUDGE_P: return ["uniform"]
        ops = [o for o in nudge if rng.random() < 0.5]
        return ops or ([nudge[rng.integers(len(nudge))]] if nudge else None)
    if mode == "fxtest":                                           # test set: all fixtures move far; the pick object also moves (70%)
        if "fixture_far" not in avail: return None
        return ["fixture_far"] + (["pick"] if "pick" in avail and rng.random() < 0.7 else [])
    if "+" in mode:                                                 # explicit combination, e.g. pick+dest
        ops = mode.split("+"); return ops if all(o in avail for o in ops) else None
    if mode == "swap":                                               # object-object swaps; fixture swaps are their own type
        sw = [o for o in avail if o.startswith("swap") and o != "swap_fixture"]
        return [sw[rng.integers(len(sw))]] if sw else None
    if mode in avail: return [mode]
    return None


def sample_chain(ad, ana, rng, mode, cfg, avail, fix0, tr, acts, phases):
    """Multi-phase tasks (chains, drawers/doors/knobs, pushes): per-phase reference frames. See chain.py."""
    ad.set_fixture_poses(fix0)
    if mode == "runtime": raise SC.Reject("config", "runtime move is not defined for multi-phase tasks")
    ops = pick_ops(mode, ad, ana, rng, avail)
    if not ops: raise SC.Reject("unavailable", f"mode '{mode}' does not apply to this task")
    res = SC.plan(ad, ana, rng, ops, cfg); flat = res["flat"]; ad.set_state(flat); start = ad.eef_pose()
    steps, tags = C.build_chain(tr, acts, phases, ad.obj_pose, start)
    ok, why = PA.reach_ok(ad, [T for T, _ in steps])
    if not ok: raise SC.Reject("reach", why)
    skip = set(ad.picks) | set(ad.dests) | {n for p in ad.picks for n in ana.group_of.get(p, [])}
    ok, why = PA.path_ok(ad, ana, flat, [T[:3, 3] for T, _ in steps], tr["eef"][:, :3, 3], skip)
    if not ok: raise SC.Reject("path", why)
    return flat, steps, tags, {}, res["record"], res["fixtures"]


def sample_one(ad, ana, rng, mode, cfg, avail, fix0, rec, acts, seg, path_slack):
    """Returns (flat, steps, tags, hooks, record) or raises SC.Reject."""
    ad.set_fixture_poses(fix0)
    if mode == "runtime":
        g = ana.group_of[ad.pick]
        if len(g) > 1: raise SC.Reject("config", "pick is stacked/touching; runtime move not supported")
        cfgB = SC.Cfg(**{**cfg.__dict__, "pick_r": cfg.runtime_r})
        res = SC.plan(ad, ana, rng, ["pick"], cfgB)
        ad.set_state(res["flat"]); pick_new = ad.obj_pose(ad.pick)
        # trigger: first source step with the gripper within 9 cm of the pick (LIBERO-PRO's near-grasp trigger)
        d = np.linalg.norm(rec["eef"][1:, :3, 3] - rec["pick_ref"][:3, 3], axis=1)
        near = np.where(d[:seg["grasp_step"]] <= 0.09)[0]
        k = int(near[0]) if len(near) else max(1, seg["grasp_step"] - 10)
        k = int(np.clip(k, 1, seg["grasp_step"]))
        eef_k = rec["eef"][k][:2, 3]
        if np.linalg.norm(pick_new[:2, 3] - eef_k) < 0.08: raise SC.Reject("runtime_overlap", "teleported object would land inside the gripper")
        flatB = res["flat"]; i = ad._qpos_index(ad.pick)
        def teleport(a, i=i, qB=flatB[i:i + 7].copy()):
            f = a.flat_state(); f[i:i + 7] = qB; f[1 + a.sim.model.nq:] = 0.
            return a.set_state(f)
        hooks = {"bridge_runtime": teleport}
        flat = ana.flat0; record = dict(res["record"], ops=["runtime"], runtime=dict(trigger_source_step=k)); record["moves"] = res["record"]["moves"]
        steps, tags = B.build(rec, acts, seg, pick_new, rec["target_ref"], rec["eef"][0], switch_t=k)
        pts = np.array([T[:3, 3] for T, _ in steps]); ok, why = PA.reach_ok(ad, [T for T, _ in steps])
        if not ok: raise SC.Reject("reach", why)
        return flat, steps, tags, hooks, record, res["fixtures"]
    ops = pick_ops(mode, ad, ana, rng, avail)
    if not ops: raise SC.Reject("unavailable", f"mode '{mode}' does not apply to this task")
    res = SC.plan(ad, ana, rng, ops, cfg)
    flat = res["flat"]; ad.set_state(flat)
    start = ad.eef_pose()
    if ad.pick:
        pick_new = ad.obj_pose(ad.pick); tn = ad.target or ad.dest_frame(ad.pick); tgt_new = ad.obj_pose(tn) if tn else np.eye(4)
        steps, tags = B.build(rec, acts, seg, pick_new, tgt_new, start)
        try: SRC.check_bridges(steps, tags)
        except ValueError as e: raise SC.Reject("frame_mismatch", str(e))
        ok, why = PA.reach_ok(ad, [T for T, _ in steps])
        if not ok: raise SC.Reject("reach", why)
        skip = set(ana.group_of[ad.pick]) | ({ad.dest_owner} if ad.dest_owner in ad.all_objects else set())
        ok, why = PA.path_ok(ad, ana, flat, [T[:3, 3] for T, _ in steps], rec["eef"][:, :3, 3], skip)
        if not ok: raise SC.Reject("path", why)
    else:                                                     # manipulation-only task: follow the source path unchanged
        W = rec["eef"][1:]; G_ = acts[:, 6]; steps = [(W[t], G_[t]) for t in range(len(G_))]; tags = ["S_source_path"] * len(steps)
    return flat, steps, tags, {}, res["record"], res["fixtures"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=f"{ROOT}/data/episodes/single_episode_demo_0.hdf5")
    ap.add_argument("--demo", default="demo_0"); ap.add_argument("--demos", type=int, default=0, help="first N demos of --h5")
    ap.add_argument("--suite", default="libero_spatial"); ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--mode", default="pick", help="pick|dest|swap|props|fixture|runtime|mixed or a combination such as pick+dest")
    ap.add_argument("--profile", default="default", choices=["default", "pro"])
    ap.add_argument("--per-demo", "--random", dest="per_demo", type=int, default=3, help="accepted samples per demo")
    ap.add_argument("--max-tries", type=int, default=40, help="candidate layouts per accepted sample (rejects are logged)")
    ap.add_argument("--max-xy", type=float, default=None, help="override the max displacement (m) of pick/props")
    ap.add_argument("--force-yaw", action="store_true"); ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--settle-pos", type=float, default=0.004); ap.add_argument("--settle-rot", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--out", default=f"{ROOT}/outputs/aug"); ap.add_argument("--view", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    G.SETTLE.update(pos=a.settle_pos, rot=a.settle_rot, max=60 if a.settle_pos < 0.004 else 25)
    ad = LiberoAdapter(a.suite, a.task_id)
    cfg = SC.Cfg.pro() if a.profile == "pro" else SC.Cfg()
    cfg.force_yaw, cfg.margin = a.force_yaw, a.margin
    if a.max_xy: cfg.pick_r, cfg.prop_r = (0.03, a.max_xy), (0.03, a.max_xy)
    h5 = h5py.File(a.h5); SRC.check_task_match(ad, h5); demos = [f"demo_{i}" for i in range(a.demos)] if a.demos else [a.demo]
    rng = np.random.default_rng(a.seed)
    print(f"task: {ad.language}\npick={ad.pick} dest={ad.dest_owner} ({ad.dest_kind}) mode={a.mode} profile={a.profile}")
    rows, rej, skipped = [], [], []
    n_ok = n_run = 0
    for demo in demos:
        P_ = SRC.prepare(ad, h5[f"data/{demo}"])
        if "skip" in P_: skipped.append((demo, P_["skip"])); print(f"[{demo}] skipped: {P_['skip']}"); continue
        acts, flat0, seg, phases, tr, rec, ana, fix0, avail = (P_[k] for k in ("acts", "flat0", "seg", "phases", "tr", "rec", "ana", "fix0", "avail"))
        if a.mode != "runtime" and not pick_ops(a.mode, ad, ana, rng, avail):
            print(f"mode '{a.mode}' not applicable (available: {avail})"); break
        acc = tries = 0
        while acc < a.per_demo and tries < a.per_demo * a.max_tries:
            tries += 1
            try:
                if phases is not None: flat, steps, tags, hooks, record, fixtures = sample_chain(ad, ana, rng, a.mode, cfg, avail, fix0, tr, acts, phases)
                else: flat, steps, tags, hooks, record, fixtures = sample_one(ad, ana, rng, a.mode, cfg, avail, fix0, rec, acts, seg, 0.01)
            except SC.Reject as r:
                rej.append(dict(demo=demo, code=r.code, why=r.why)); ad.set_fixture_poses(fix0); continue
            t = time.time()
            out = G.execute(ad, flat, steps, tags, hooks=hooks)
            ok = out["success"]; outcome, why = classify(out, ad, ok, chain=phases is not None)
            qa = {}
            if ad.pick and seg is not None and phases is None:
                ga = np.array(out["actions"]); gi = int(np.argmax(ga[:, 6] > 0)) if (ga[:, 6] > 0).any() else None
                if gi is not None and a.mode != "runtime":
                    ad.set_state(flat); pn = ad.obj_pose(ad.pick)
                    rs = P.inv(rec["pick_ref"]) @ rec["eef"][seg["grasp_step"]]; rg = P.inv(pn) @ out["eef"][gi]
                    qa = dict(grasp_rel_pos_err_mm=float(1000 * np.linalg.norm(rs[:3, 3] - rg[:3, 3])),
                              grasp_rel_rot_err_deg=float(np.degrees(P.rot_angle(rs[:3, :3], rg[:3, :3]))))
            meta = dict(source=dict(h5=os.path.abspath(a.h5), demo=demo, suite=a.suite, task_id=a.task_id, task=ad.language),
                        roles=dict(pick=ad.pick, dest_owner=ad.dest_owner, dest_kind=ad.dest_kind), mode=a.mode, profile=a.profile,
                        scene=record, segmentation=seg, relational=ana.relational,
                        generated=dict(success=bool(ok), outcome=outcome, why=why, n_steps=len(out["actions"]),
                                       tag_counts={x: out["tags"].count(x) for x in dict.fromkeys(out["tags"])}),
                        displacement=dict(summary=", ".join(f"{k}:{v['why']} ({v['dx']*100:+.0f},{v['dy']*100:+.0f})cm {v['dyaw']:+.0f}deg" for k, v in record["moves"].items())[:400]),
                        qa=qa, fixture_poses=fixtures)
            path = f"{a.out}/{a.suite}_t{a.task_id}_{demo}_{a.mode}{acc:03d}.hdf5"
            G.save(path, out, flat, meta); json.dump(meta, open(path.replace(".hdf5", ".json"), "w"), indent=1, default=float)
            if not a.no_gif and out["rgb"]:
                fr = [Image.fromarray(np.flipud(x)) for x in out["rgb"]]
                fr[0].save(path.replace(".hdf5", ".gif"), save_all=True, append_images=fr[1:], duration=50, loop=0)
            acc += 1; n_run += 1; n_ok += ok; rows.append((demo, acc - 1, record, meta))
            ad.set_fixture_poses(fix0)
            print(f"[{demo}:{acc-1}] ops={record['ops']} success={ok} ({outcome}) steps={len(out['actions'])} ({time.time()-t:.1f}s)")
        if acc < a.per_demo: print(f"[{demo}] only {acc}/{a.per_demo} layouts accepted in {tries} tries")
    rc = collections.Counter(r["code"] for r in rej)
    print(f"\ngenerated {n_run}: success {n_ok}, failed {n_run - n_ok}; rejected before simulation: {len(rej)} {dict(rc)}")
    with open(f"{a.out}/summary.md", "w") as f:
        f.write(f"# {ad.language}\n\nmode `{a.mode}` profile `{a.profile}`; pick `{ad.pick}`, destination `{ad.dest_owner}` ({ad.dest_kind})\n\n"
                f"- simulated: {n_run} (success {n_ok}, failed {n_run - n_ok})\n- rejected before simulation: {len(rej)} {dict(rc)}\n"
                f"- source demos skipped: {skipped or 'none'}\n\n## Simulated\n\n| demo | # | ops | what moved | result | grasp err (mm) | note |\n|--|--|--|--|--|--|--|\n")
        for demo, i, record, m in rows:
            g = m["generated"]
            f.write(f"| {demo} | {i} | {','.join(record['ops'])} | {m['displacement']['summary']} | {'OK' if g['success'] else 'FAIL: ' + g['outcome']} | "
                    f"{m['qa'].get('grasp_rel_pos_err_mm', float('nan')):.1f} | {g['why']} |\n")
        f.write("\n## Rejected before simulation (never run)\n\n| demo | code | reason |\n|--|--|--|\n")
        for r in rej[:300]: f.write(f"| {r['demo']} | {r['code']} | {r['why']} |\n")
    json.dump(rej, open(f"{a.out}/rejected.json", "w"), indent=1)
    ad.close()
    if a.view and rows:
        import subprocess
        env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
        subprocess.run([sys.executable, "-m", "augment.viewer", a.out], env=dict(env, PYTHONPATH=ROOT))


if __name__ == "__main__":
    main()
