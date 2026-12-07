"""Multi-phase ("chain") tasks: open/close drawers and doors, stove knobs, push, two-object chains, stacking.

A demo is cut into PHASES. Each phase has a REFERENCE frame (a picked object, a destination, or a fixture such as a cabinet) and
its end-effector waypoints are carried rigidly with that frame (MimicGen-style, generalised from 2 phases to N).
Part 1 (this block): analyse what a source demo does - gripper intervals, which objects move, which articulated joints move."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from . import poses as P
from .env_adapter import POS_SCALE, ROT_SCALE

JOINT_MOVED = 0.03        # m for slide joints / rad for hinges: counts as "this articulated part moved"
OBJ_MOVED = 0.03          # m: an object counts as displaced


def merge_intervals(close_mask, gap=5):
    idx = np.where(close_mask)[0]
    if len(idx) == 0: return []
    out = []; s = p = idx[0]
    for i in idx[1:]:
        if i - p > gap: out.append((int(s), int(p) + 1)); s = i
        p = i
    out.append((int(s), int(p) + 1)); return out


def joint_owner(ad, j):
    m = ad.sim.model._model; b = int(m.jnt_bodyid[j]); names = set(ad.all_objects + ad.fixtures)
    while b > 0:
        nm = m.body(b).name
        if nm.endswith("_main") and nm[:-5] in names: return nm[:-5]
        b = int(m.body_parentid[b])
    return None


def art_joints(ad):
    """[(joint_id, owner, name)] of non-free joints that belong to objects/fixtures (drawers, doors, knobs...)."""
    m = ad.sim.model._model; out = []
    for j in range(m.njnt):
        if m.jnt_type[j] == 0: continue
        o = joint_owner(ad, j)
        if o is not None: out.append((j, o, m.joint(j).name))
    return out


def trace(ad, flat0, acts):
    """Replay the demo and record eef, every object's pose, and every articulated joint's position."""
    m = ad.sim.model._model; d = ad.sim.data._data
    aj = art_joints(ad); jadr = [int(m.jnt_qposadr[j]) for j, _, _ in aj]
    ad.set_state(flat0)
    eef = [ad.eef_pose()]; obj = {n: [ad.obj_pose(n)] for n in ad.all_objects}; jq = [d.qpos[jadr].copy()]; ok = False
    fx0 = {f: ad.obj_pose(f) for f in ad.real_fixtures if ad._has_body(f)}
    fx0.update({"site:" + sn: ad.obj_pose("site:" + sn) for sn in ad.goal_table_sites()})      # goal regions on the table (static)
    for a in acts:
        ad.step(a); eef.append(ad.eef_pose()); jq.append(d.qpos[jadr].copy())
        for n in ad.all_objects: obj[n].append(ad.obj_pose(n))
        ok = ok or ad.check_success()
    from .segment import rest_index
    obj = {n: np.array(v) for n, v in obj.items()}
    return dict(eef=np.array(eef), obj=obj, jq=np.array(jq), joints=aj, success=ok, fx0=fx0, ref={n: v[rest_index(v)] for n, v in obj.items()})


def describe(ad, tr, acts, tail=10):
    """Human-readable summary of gripper intervals and what moved during each."""
    iv = merge_intervals(acts[:, 6] > 0); T = len(acts); out = dict(n_steps=T, intervals=[], success=tr["success"])
    def moved(a, b):
        o = {n: float(np.linalg.norm(tr["obj"][n][b, :3, 3] - tr["obj"][n][a, :3, 3])) for n in ad.all_objects}
        o = {n: round(v, 3) for n, v in o.items() if v > OBJ_MOVED}
        dq = np.abs(tr["jq"][b] - tr["jq"][a]); j = {f"{o_}.{nm}": round(float(dq[i]), 3) for i, (_, o_, nm) in enumerate(tr["joints"]) if dq[i] > JOINT_MOVED}
        return o, j
    for (c, o) in iv:
        e = min(o + tail, T); mo, mj = moved(c, e)
        nearest = sorted((float(np.linalg.norm(tr["eef"][c, :3, 3] - tr["obj"][n][c, :3, 3])), n) for n in ad.all_objects)[:2]
        out["intervals"].append(dict(close=c, open=o, len=o - c, objects_moved=mo, joints_moved=mj, eef_nearest=[(n, round(dd, 3)) for dd, n in nearest]))
    mo, mj = moved(0, T); out["whole"] = dict(objects_moved=mo, joints_moved=mj)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: phases and the N-phase builder
LIFT_M = 0.03
TAIL = 10            # steps after a release / joint motion that stay in that phase's frame (retreat)
MAX_STEP_M, MAX_STEP_RAD = 0.02, 0.12


def derive_phases(ad, tr, acts, tail=TAIL):
    """Cut the demo into phases [(start,end) contiguous] with a reference frame each.
       carry_pick  : approach+grasp+lift, frame = the carried object
       carry_place : transport+release+retreat, frame = its destination (movable/fixture) or the WORLD (ref=None)
       art         : approach+push/pull/press, frame = the articulated fixture (cabinet / stove / microwave)
       push_pick / push_move : an object shoved (never lifted) to a world target: contact in the object frame, then a warped path
       Closed-gripper intervals that move nothing (re-grasp attempts) belong to whatever phase follows them."""
    T = len(acts); ev = []; O = tr["obj"]
    for (c, o) in merge_intervals(acts[:, 6] > 0):
        e = min(o + tail, T)
        disp = {n: float(np.linalg.norm(O[n][e, :3, 3] - O[n][c, :3, 3])) for n in ad.all_objects}
        n, dv = max(disp.items(), key=lambda kv: kv[1])
        if dv < OBJ_MOVED: continue
        rise = float((O[n][c:o + 1, 2, 3] - O[n][c, 2, 3]).max())
        dest = ad.pick_dest.get(n); ref2 = dest[0] if dest and dest[1] in ("movable", "fixture") else ad.dest_frame(n)
        if rise >= LIFT_M:
            lift = c + int(np.where(O[n][c:o + 1, 2, 3] > O[n][c, 2, 3] + LIFT_M)[0][0])
            ev += [dict(kind="carry_pick", ref=n, end=lift, obj=n), dict(kind="carry_place", ref=ref2, end=e, obj=n)]
        else:                                            # shoved, not lifted
            contact = c + int(np.where(np.linalg.norm(O[n][c:e + 1, :3, 3] - O[n][c, :3, 3], axis=1) > 0.01)[0][0])
            ev += [dict(kind="push_pick", ref=n, end=contact, obj=n), dict(kind="push_move", ref=n, end=e, obj=n, goal=ad.dest_frame(n))]
    handled = {x["obj"] for x in ev if "obj" in x}
    for n in ad.picks:                                   # shoved with an open gripper / no close interval
        if n in handled: continue
        dd = np.linalg.norm(O[n][:, :3, 3] - O[n][0, :3, 3], axis=1)
        if dd.max() >= 0.05 and (O[n][:, 2, 3] - O[n][0, 2, 3]).max() < LIFT_M:
            contact = int(np.where(dd > 0.01)[0][0]); fin = int(np.where(dd > dd.max() - 0.005)[0][0])
            ev += [dict(kind="push_pick", ref=n, end=contact, obj=n), dict(kind="push_move", ref=n, end=min(fin + tail, T), obj=n, goal=ad.dest_frame(n))]
    for _, fx in {(p, o) for p, o in ad.art}:
        js = [i for i, (_, o, _) in enumerate(tr["joints"]) if o == fx]
        if not js: continue
        q = tr["jq"][:, js]; dq = np.abs(q - q[0]).max(1)
        if dq.max() < JOINT_MOVED: continue
        fin = np.abs(q - q[-1]).max(1); last = int(np.where(fin > 0.005)[0].max()) if (fin > 0.005).any() else 0
        ev.append(dict(kind="art", ref=fx, end=min(last + tail, T)))
    ev.sort(key=lambda x: x["end"]); out = []; s = 0
    for x in ev:
        if x["end"] <= s: continue                       # overlapped event: its span is already covered
        out.append(dict(x, start=s)); s = x["end"]
    if out: out[-1]["end"] = T
    return out


def commanded(eef_before, acts):
    """The pose the teleoperator COMMANDED at each step (current pose + scaled delta). Contact-rich phases (drawer, door, button, push)
    must track this, not the achieved pose: the gap between the two is the force that moves the part."""
    out = []
    for T, a in zip(eef_before, acts):
        C = T.copy(); C[:3, 3] += POS_SCALE * np.clip(a[:3], -1, 1)
        C[:3, :3] = Rot.from_rotvec(ROT_SCALE * np.clip(a[3:6], -1, 1)).as_matrix() @ T[:3, :3]; out.append(C)
    return np.array(out)


def _bridge(T0, T1, grip):
    dist = np.linalg.norm(T1[:3, 3] - T0[:3, 3]); ang = P.rot_angle(T1[:3, :3], T0[:3, :3])
    if dist < 0.002 and ang < 0.02: return []
    n = int(max(3, np.ceil(dist / MAX_STEP_M), np.ceil(ang / MAX_STEP_RAD)))
    return [(T, grip) for T in P.interp(T0, T1, n)]


def build_chain(tr, acts, phases, new_pose, start_pose):
    """new_pose(name) -> 4x4 world pose of an object/fixture in the NEW layout. Source poses are the t=0 poses (references are
    static until their phase: grasped objects, destinations, fixtures)."""
    W = tr["eef"][1:]; Wc = commanded(tr["eef"][:-1], acts); G = acts[:, 6]; I4 = np.eye(4); steps, tags = [], []
    def src(n): return tr["ref"][n] if n in tr["ref"] else tr["fx0"][n]      # RESTING pose (objects may spawn in mid-air)
    prev = start_pose; prev_g = G[0]
    for i, ph in enumerate(phases):
        s, e, ref = ph["start"], ph["end"], ph["ref"]
        if ph["kind"] == "push_move":                      # contact point rides the object, the path ends at the world target
            M1 = new_pose(ref) @ P.inv(src(ref)); off = (M1 @ W[s - 1])[:3, 3] - W[s - 1][:3, 3] if s > 0 else np.zeros(3)
            off2 = np.zeros(3)                             # the world target moves with its goal region (anchored to an entity)
            if ph.get("goal"): off2 = (new_pose(ph["goal"]) @ P.inv(src(ph["goal"])) @ Wc[e - 1])[:3, 3] - Wc[e - 1][:3, 3]
            pts = []
            for t in range(s, e):
                f = (t - s) / max(1, e - s - 1); T = Wc[t].copy(); T[:3, 3] += (1 - f) * off + f * off2; pts.append((T, G[t]))
        else:
            M = new_pose(ref) @ P.inv(src(ref)) if ref else I4
            WW = Wc if ph["kind"] == "art" else W
            pts = [(M @ WW[t], G[t]) for t in range(s, e)]
        if not pts: continue
        br = _bridge(prev, pts[0][0], prev_g if i else G[0]); steps += br; tags += [f"bridge{i}"] * len(br)
        steps += pts; tags += [f"P{i}_{ph['kind']}"] * len(pts); prev = pts[-1][0]; prev_g = pts[-1][1]
    return steps, tags
