"""Scene-level augmentation: analyse a source layout, propose object / destination / swap / props / fixture moves,
validate them (bounds, relation, clearance, stability) BEFORE any rollout. See DESIGN.md for the edge-case contract."""
import re
from dataclasses import dataclass, field
import numpy as np
from . import symmetry

STOP = set("the and put pick place up it in on of to at into both turn open close push from with all a an".split())
SPATIAL = {"left", "right", "front", "back", "middle", "between", "behind", "center", "next", "near", "top", "bottom"}


class Reject(Exception):
    def __init__(self, code, why):
        super().__init__(f"{code}: {why}"); self.code, self.why = code, why


def obj_type(n):
    return re.sub(r"_\d+$", "", n)


@dataclass
class Cfg:
    pick_r: tuple = (0.03, 0.12); pick_yaw: float = 45.
    dest_r: tuple = (0.03, 0.10); dest_yaw: float = 45.
    prop_r: tuple = (0.03, 0.12); prop_yaw: float = 180.; prop_p: float = 0.6
    fixture_r: tuple = (0.02, 0.06)
    fixture_yaw: dict = field(default_factory=dict)   # max |yaw| in deg by fixture type; empty = fixtures never rotate (fixtures stay put by default)
    runtime_r: tuple = (0.12, 0.22)
    fixture_far_r: tuple = (0.12, 0.30)               # "fixture_far": EVERY fixture moves this far (test set), no rotation
    uni_fx_yaw: float = 180.                          # "uniform": fixture yaw range (deg); objects use symmetry.yaw_range_deg(uni_obj_yaw)
    uni_obj_yaw: float = 180.
    uni_gap: float = 0.02                             # free space between placed footprints (circles)
    uni_keepout: float = 0.20                         # nothing within this radius (+ footprint) of the robot base
    uni_reach: float = 0.85                           # movable objects: centre within this distance of the robot base
    uni_tries: int = 40
    margin: float = 0.01
    swap_jitter: float = 0.03; swap_yaw: float = 20.
    force_yaw: bool = False

    @staticmethod
    def pro():
        """Match LIBERO-PRO's released initial-pose / runtime-move cases: |shift| = 18 cm, yaw 45 deg."""
        return Cfg(pick_r=(0.15, 0.22), pick_yaw=45., dest_r=(0.10, 0.20), runtime_r=(0.15, 0.22))


@dataclass
class Analysis:
    flat0: np.ndarray
    groups: list; group_of: dict; frozen: set
    fp: dict; referenced: set; relational: bool; relational_why: str
    src_pairs: dict; bounds: tuple
    xy0: dict; distractors: list = field(default_factory=list); unsettled: set = field(default_factory=set)


def analyze(ad, flat0):
    flat0 = ad.settled_baseline(flat0)          # step 0 of a demo has objects in mid-air: analyse and augment the RESTING layout
    ad.set_state(flat0)
    groups, frozen = ad.contact_groups(flat0)
    group_of = {n: g for g in groups for n in g}
    fp = ad.footprints(); pairs = ad.pair_clearance(flat0)
    words = set(re.findall(r"[a-z]+", ad.language.lower()))
    toks = words - STOP
    ref = {n for n in ad.all_objects if any(t in n.split("_") for t in toks)}
    ref |= {x for x in (ad.pick, ad.dest_owner, *ad.picks, *ad.dests) if x in ad.all_objects}
    ref |= {n for n in ad.e.obj_of_interest if n in ad.all_objects}
    for g in ad.e.parsed_problem["goal_state"]:
        ref |= {a for a in g[1:] if a in ad.all_objects}
    types = {}
    for n in ad.all_objects: types.setdefault(obj_type(n), []).append(n)
    peers = {t for t, v in types.items() if len(v) >= 2}
    pick_peer = ad.pick is not None and obj_type(ad.pick) in peers
    rel, why = False, ""
    if pick_peer: rel, why = True, f"pick has same-type peers ({obj_type(ad.pick)}); instruction must disambiguate by position"
    elif "between" in words: rel, why = True, "instruction says 'between'"
    elif peers and (words & {"left", "right", "front", "back", "middle", "behind"}): rel, why = True, "same-type objects + spatial word"
    xy0 = {n: ad.obj_xy_yaw(flat0, n)[0] for n in ad.all_objects}
    dis = [n for n in ad.all_objects if n not in ref and n not in frozen]
    return Analysis(flat0, groups, group_of, frozen, fp, ref, rel, why, pairs, ad.table_bounds(), xy0, dis, ad.unsettled(flat0))


def available_ops(ad, ana):
    """Which operators make sense for this task (used by mixed mode and the bucket json)."""
    ops = []
    pg = ana.group_of.get(ad.pick) if ad.pick else None
    if ad.pick and ad.pick not in ana.frozen: ops += ["pick"] + ([] if ad.is_chain else ["runtime"])
    elif any(p not in ana.frozen for p in ad.picks): ops.append("pick")
    if any(d not in ana.frozen for d in ad.dests): ops.append("dest")
    if ad.fx_targets: ops.append("fixture")
    free_single = [n for n in ad.all_objects if len(ana.group_of[n]) == 1 and n not in ana.frozen]
    if not ana.relational:
        if ad.pick in free_single and any(n != ad.pick and obj_type(n) != obj_type(ad.pick) and n in ana.distractors for n in free_single):
            ops.append("swap_pick_distractor")
        if ad.pick in free_single and ad.dest_kind == "movable" and ad.dest_owner in free_single and obj_type(ad.dest_owner) != obj_type(ad.pick):
            ops.append("swap_pick_dest")
    # objects the instruction does not mention: allowed for relational tasks too (plan() still checks the relation holds)
    d = [n for n in free_single if n in ana.distractors]
    if len({obj_type(n) for n in d}) >= 2: ops.append("swap_distractors")
    if fixture_swap_pairs(ad, ana): ops.append("swap_fixture")
    if any(ad._has_body(f) for f in ad.real_fixtures): ops.append("fixture_far")
    if ana.distractors: ops.append("props")
    if ana.bounds is not None: ops.append("uniform")
    return ops


def fixture_mentioned(ad, fx):
    """A fixture is mentioned if the instruction names it or the goal / objects of interest refer to it or its regions."""
    toks = set(re.findall(r"[a-z]+", ad.language.lower())) - STOP
    if any(t in obj_type(fx).split("_") for t in toks): return True
    args = [a for g in ad.e.parsed_problem["goal_state"] for a in g[1:]] + list(ad.e.obj_of_interest)
    return any(a == fx or a.startswith(fx + "_") for a in args)


def fixture_swap_pairs(ad, ana):
    """[(fixture, partner)]: partner is another fixture of a different type, or a free single object.
    Relational instructions: neither side may be mentioned (the relation is checked again in plan())."""
    fxs = [f for f in ad.real_fixtures if ad._has_body(f)]
    if ana.relational: fxs = [f for f in fxs if not fixture_mentioned(ad, f)]
    objs = [n for n in ad.all_objects if len(ana.group_of[n]) == 1 and n not in ana.frozen
            and (not ana.relational or n in ana.distractors)]
    pairs = [(a, b) for i, a in enumerate(fxs) for b in fxs[i + 1:] if obj_type(a) != obj_type(b)]
    return pairs + [(f, o) for f in fxs for o in objs]


def _delta(rng, r, yaw_max):
    rad = rng.uniform(*r); th = rng.uniform(0, 2 * np.pi)
    return rad * np.cos(th), rad * np.sin(th), (rng.uniform(-yaw_max, yaw_max) if yaw_max > 0 else 0.)


def _yaw_for(group, yaw_max, cfg):
    return symmetry.yaw_range_deg(group[0], yaw_max, cfg.force_yaw) if len(group) == 1 else 0.


def plan(ad, ana, rng, ops, cfg):
    """Apply `ops` to the source layout and validate. Returns dict(flat, fixtures, record) or raises Reject.
    NOTE: may leave a shifted fixture applied to the model; the caller restores with ad.set_fixture_poses(...)."""
    flat = ana.flat0.copy(); moved = set(); fx_moved = set(); rec = dict(ops=list(ops), moves={}, swaps=[], fixture=None)
    fx_pose0 = {f: ad.obj_pose(f) for f in ad.real_fixtures if ad._has_body(f)}      # callers restore fix0 before plan(): original poses

    def note(names, dx, dy, dyaw, why):
        for n in names: rec["moves"][n] = dict(dx=float(dx), dy=float(dy), dyaw=float(dyaw), why=why)
        moved.update(names)

    for op in ops:
        if op == "pick":
            for pk in (ad.picks or [ad.pick]):
                if pk in moved or pk in ana.frozen: continue
                g = ana.group_of[pk]; dx, dy, yaw = _delta(rng, cfg.pick_r, _yaw_for(g, cfg.pick_yaw, cfg))
                flat = ad.rigid_move(flat, g, dx, dy, yaw, center=ana.xy0[pk] if len(g) == 1 else None); note(g, dx, dy, yaw, "pick")
        elif op == "dest":
            for dn in ad.dests or [ad.dest_owner]:
                if dn in moved or dn in ana.frozen: continue
                g = ana.group_of[dn]
                if not ad.is_chain and ad.pick in g: raise Reject("config", "pick and destination are in the same contact group")
                dx, dy, yaw = _delta(rng, cfg.dest_r, _yaw_for(g, cfg.dest_yaw, cfg))
                flat = ad.rigid_move(flat, g, dx, dy, yaw, center=ana.xy0[dn] if len(g) == 1 else None); note(g, dx, dy, yaw, "dest")
        elif op.startswith("swap") and op != "swap_fixture":
            free = [n for n in ad.all_objects if len(ana.group_of[n]) == 1 and n not in ana.frozen and n not in moved]
            if op == "swap_pick_dest": a, b = ad.pick, ad.dest_owner
            elif op == "swap_pick_distractor":
                c = [n for n in free if n in ana.distractors and obj_type(n) != obj_type(ad.pick)]; a, b = ad.pick, c[rng.integers(len(c))]
            else:
                c = [n for n in free if n in ana.distractors]; a = c[rng.integers(len(c))]
                c2 = [n for n in c if obj_type(n) != obj_type(a)]; b = c2[rng.integers(len(c2))]
            xa, xb = flat[ad._qpos_index(a):ad._qpos_index(a) + 2].copy(), flat[ad._qpos_index(b):ad._qpos_index(b) + 2].copy()
            flat = ad.set_xy(ad.set_xy(flat, a, xb), b, xa)
            rec["swaps"].append([a, b]); moved.update([a, b])
            for n, o in ((a, xb - xa), (b, xa - xb)):
                # a pure swap is deterministic: add a small random offset (and yaw, per symmetry) so repeated samples differ
                jx, jy, jyaw = _delta(rng, (0., cfg.swap_jitter), symmetry.yaw_range_deg(n, cfg.swap_yaw, cfg.force_yaw))
                flat = ad.rigid_move(flat, [n], jx, jy, jyaw, center=flat[ad._qpos_index(n):ad._qpos_index(n) + 2].copy())
                rec["moves"][n] = dict(dx=float(o[0] + jx), dy=float(o[1] + jy), dyaw=float(jyaw), why=op)
        elif op == "props":
            for g in ana.groups:
                if any(n in moved or n in ana.referenced or n in ana.frozen for n in g) or not all(n in ana.distractors for n in g): continue
                if rng.random() > cfg.prop_p: continue
                dx, dy, yaw = _delta(rng, cfg.prop_r, _yaw_for(g, cfg.prop_yaw, cfg))
                flat = ad.rigid_move(flat, g, dx, dy, yaw, center=ana.xy0[g[0]] if len(g) == 1 else None); note(g, dx, dy, yaw, "prop")
        elif op == "swap_fixture":
            # exchange the floor positions of a fixture and a fixture/object; each keeps its own yaw so cabinets, microwaves
            # and stoves keep facing the robot. Objects resting on / inside a fixture are carried with it.
            pairs = fixture_swap_pairs(ad, ana)
            if not pairs: raise Reject("unavailable", "no fixture swap pair")
            a, b = pairs[rng.integers(len(pairs))]
            xy = {n: ad.obj_pose(n)[:2, 3].copy() for n in (a, b) if n in ad.real_fixtures}
            for n in (a, b):
                if n not in xy: xy[n] = flat[ad._qpos_index(n):ad._qpos_index(n) + 2].copy()
            for n, o in ((a, b), (b, a)):
                jx, jy, _ = _delta(rng, (0., cfg.swap_jitter), 0.)
                dx, dy = xy[o] + [jx, jy] - xy[n]
                if n in ad.real_fixtures:
                    carry = sorted({m for (p, q), d in ana.src_pairs.items() if d <= 0.004 for m in (p, q)
                                    if m in ad.all_objects and n in (p, q)})
                    ad.shift_fixture(n, dx, dy, 0.)
                    if carry: flat = ad.rigid_move(flat, carry, dx, dy, 0.); note(carry, dx, dy, 0., f"carried_by_{n}")
                    rec.setdefault("fixture_moves", {})[n] = dict(dx=float(dx), dy=float(dy), carried=carry)
                else:
                    flat = ad.rigid_move(flat, [n], dx, dy, 0.); note([n], dx, dy, 0., op)
            rec["swaps"].append([a, b]); fx_moved.update(n for n in (a, b) if n in ad.real_fixtures)
        elif op == "fixture":
            fx = ad.fx_targets[rng.integers(len(ad.fx_targets))] if ad.fx_targets else ad.dest_owner
            ymax = cfg.fixture_yaw.get(obj_type(fx), 0.); dx, dy, dyaw = _delta(rng, cfg.fixture_r, ymax)
            c0 = ad.obj_pose(fx)[:2, 3].copy()                     # rotate about the fixture origin, then translate (as shift_fixture does)
            carry = sorted({n for (a, b), d in ana.src_pairs.items() if d <= 0.004 for n in (a, b) if n in ad.all_objects
                            and (a == fx or b == fx)})
            ad.shift_fixture(fx, dx, dy, dyaw)
            if carry: flat = ad.rigid_move(flat, carry, dx, dy, dyaw, center=c0)
            rec["fixture"] = dict(name=fx, dx=float(dx), dy=float(dy), dyaw=float(dyaw), carried=carry); moved.update(carry)
            note(carry, dx, dy, dyaw, "carried_by_fixture")
        elif op == "fixture_far":
            # every real fixture moves to a new place on the table (12-30 cm), keeping its yaw so it still faces the robot;
            # objects resting on / inside a fixture are carried with it
            fxs = [f for f in ad.real_fixtures if ad._has_body(f)]
            if not fxs: raise Reject("unavailable", "no fixtures to move")
            for fx in fxs:
                dx, dy, _ = _delta(rng, cfg.fixture_far_r, 0.)
                carry = sorted({n for (a, b), d in ana.src_pairs.items() if d <= 0.004 for n in (a, b) if n in ad.all_objects
                                and (a == fx or b == fx)} - moved)
                ad.shift_fixture(fx, dx, dy, 0.)
                if carry: flat = ad.rigid_move(flat, carry, dx, dy, 0.); note(carry, dx, dy, 0., f"carried_by_{fx}")
                rec.setdefault("fixture_moves", {})[fx] = dict(dx=float(dx), dy=float(dy), carried=carry)
                fx_moved.add(fx)
        elif op == "uniform":
            flat = _uniform(ad, ana, rng, cfg, flat, moved, fx_moved, rec, note)
        else:
            raise ValueError(op)
    if not moved and not rec["fixture"] and not fx_moved: raise Reject("config", "no operator changed anything")
    _anchor_regions(ad, ana, flat, fx_pose0, rec)

    # 1) bounds: moved object centres must stay on the table (shrunk by 4 cm)
    if ana.bounds is not None:
        x0, x1, y0, y1 = ana.bounds
        for n in moved:
            xy = flat[ad._qpos_index(n):ad._qpos_index(n) + 2]
            if not (x0 + .04 <= xy[0] <= x1 - .04 and y0 + .04 <= xy[1] <= y1 - .04):
                raise Reject("bounds", f"{n} would be off the table ({xy[0]:.2f},{xy[1]:.2f})")
        for n in fx_moved:
            xy = ad.obj_pose(n)[:2, 3]
            if not (x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1):
                raise Reject("bounds", f"fixture {n} would be off the table ({xy[0]:.2f},{xy[1]:.2f})")
    # 2) relational language must stay true
    if ana.relational:
        _check_relation(ad, ana, flat)
    # 3) clearance for every pair that involves something moved (incl. robot links)
    ad.set_state(flat)
    pc = ad.pair_clearance(flat)
    inv = set(moved) | fx_moved | ({rec["fixture"]["name"]} if rec["fixture"] else set())
    for (a, b), dist in pc.items():
        if a not in inv and b not in inv: continue
        thr = min(cfg.margin, max(ana.src_pairs.get((a, b), 9.), 0.))
        if dist < thr - 1e-4:
            raise Reject("clearance", f"{a} is {dist*100:.1f} cm from {b} ({'penetrating' if dist < 0 else 'too close'}; need >= {thr*100:.1f} cm)")
    # 4) physical stability; the settled state becomes the demo's initial state
    flat2, ok, why = ad.settle(flat, exempt=ana.unsettled)
    if not ok: raise Reject("unstable", why)
    for n in list(rec["moves"]) :
        xy, yaw = ad.obj_xy_yaw(flat2, n); xy0 = ana.xy0[n]; _, yaw0 = ad.obj_xy_yaw(ana.flat0, n)
        rec["moves"][n].update(new_xy=xy.tolist(), old_xy=xy0.tolist(), new_yaw=float(yaw), old_yaw=float(yaw0), dist=float(np.linalg.norm(xy - xy0)))
    return dict(flat=flat2, fixtures=ad.fixture_poses(), record=rec)


def _check_relation(ad, ana, flat):
    """Same-type order along x and y must be preserved; the pick's two nearest non-peer neighbours must not change."""
    xy = {n: flat[ad._qpos_index(n):ad._qpos_index(n) + 2] for n in ad.all_objects}
    names = ad.all_objects
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if obj_type(a) != obj_type(b): continue
            for ax in (0, 1):
                d0 = ana.xy0[a][ax] - ana.xy0[b][ax]
                if abs(d0) >= 0.03 and np.sign(d0) != np.sign(xy[a][ax] - xy[b][ax]):
                    raise Reject("relation", f"order of {a}/{b} along {'xy'[ax]} flipped (instruction is positional)")
    if ad.pick:
        def nn(src):
            o = sorted((np.linalg.norm(src[ad.pick] - src[n]), n) for n in names if n != ad.pick and obj_type(n) != obj_type(ad.pick))
            return {n for _, n in o[:2]}
        if nn(ana.xy0) != nn(xy): raise Reject("relation", f"nearest neighbours of {ad.pick} changed ({sorted(nn(ana.xy0))} -> {sorted(nn(xy))})")


def _uniform(ad, ana, rng, cfg, flat, moved, fx_moved, rec, note):
    """b4 "uniform": every fixture, then every free contact group, gets a NEW pose drawn uniformly over the table (no holes):
    fixtures anywhere on the table with yaw in +-uni_fx_yaw (objects resting on / inside a fixture are carried rigidly, rotated about
    the fixture origin); free groups anywhere within uni_reach of the robot base, yaw by symmetry (round objects never rotate, two-fold
    <= 90 deg). Placement is incremental: each new footprint circle must clear everything placed so far by uni_gap and the robot
    keep-out disc; the full clearance / stability checks of plan() still run afterwards."""
    if ana.bounds is None: raise Reject("unavailable", "no table bounds for uniform placement")
    x0, x1, y0, y1 = ana.bounds; base = ad.robot_base_xy(); placed = []

    def sample(r, reach=None):
        lo_x, hi_x, lo_y, hi_y = x0 + r + .02, x1 - r - .02, y0 + r + .02, y1 - r - .02
        if lo_x >= hi_x or lo_y >= hi_y: raise Reject("placement", f"footprint r={r:.2f} does not fit on the table")
        for _ in range(cfg.uni_tries):
            xy = np.array([rng.uniform(lo_x, hi_x), rng.uniform(lo_y, hi_y)]); db = np.linalg.norm(xy - base)
            if db < cfg.uni_keepout + r or (reach is not None and db > reach): continue
            if all(np.linalg.norm(xy - p) >= r + q + cfg.uni_gap for p, q in placed): return xy
        raise Reject("placement", f"no free spot for a footprint of r={r:.2f} after {cfg.uni_tries} tries")

    fxs = [f for f in ad.real_fixtures if ad._has_body(f)]
    for i in rng.permutation(len(fxs)):
        fx = fxs[i]; c0 = ad.obj_pose(fx)[:2, 3].copy(); r = ad.body_radius(fx)
        xy = sample(r); yaw = float(rng.uniform(-cfg.uni_fx_yaw, cfg.uni_fx_yaw)) if cfg.uni_fx_yaw > 0 else 0.
        carry = sorted({n for (a, b), d in ana.src_pairs.items() if d <= 0.004 for n in (a, b) if n in ad.all_objects and fx in (a, b)} - moved)
        dx, dy = xy - c0
        ad.shift_fixture(fx, dx, dy, yaw)
        if carry: flat = ad.rigid_move(flat, carry, dx, dy, yaw, center=c0); note(carry, dx, dy, yaw, f"carried_by_{fx}")
        rec.setdefault("fixture_moves", {})[fx] = dict(dx=float(dx), dy=float(dy), dyaw=yaw, carried=carry); fx_moved.add(fx)
        placed.append((xy, r))
    groups = [g for g in ana.groups if not any(n in moved or n in ana.frozen for n in g)]
    for n in ad.all_objects:                 # frozen objects not carried by a fixture (rare) still block their spot
        if n not in moved and n in ana.frozen: placed.append((flat[ad._qpos_index(n):ad._qpos_index(n) + 2].copy(), ana.fp[n][0]))
    for gi in rng.permutation(len(groups)):
        g = groups[gi]; pts = np.array([flat[ad._qpos_index(n):ad._qpos_index(n) + 2] for n in g]); c = pts.mean(0)
        r = max(float(np.linalg.norm(p - c)) + ana.fp[n][0] for p, n in zip(pts, g))
        xy = sample(r, cfg.uni_reach); yaw = _yaw_for(g, cfg.uni_obj_yaw, cfg)
        yaw = float(rng.uniform(-yaw, yaw)) if yaw > 0 else 0.
        dx, dy = xy - c
        flat = ad.rigid_move(flat, g, dx, dy, yaw, center=c); note(g, dx, dy, yaw, "uniform"); placed.append((xy, r))
    return flat


def _anchor_regions(ad, ana, flat, fx_pose0, rec):
    """Goal regions on the table that are named after an entity ("main_table_stove_front_region", "kitchen_table_plate_right_region",
    "study_table_desk_caddy_right_region") are fixed table rectangles in LIBERO: they would stay behind when that entity moves. Move each
    such region rigidly with its anchor (same translation + yaw about the anchor). Regions without a unique anchor are left alone."""
    import mujoco
    from scipy.spatial.transform import Rotation as Rot
    sites = ad.goal_table_sites()
    if not sites: return
    m, d = ad.sim.model._model, ad.sim.data._data
    ents = [n for n in ad.all_objects + ad.real_fixtures if n in ad.all_objects or ad._has_body(n)]
    for s, sid in sites.items():
        tb = next(t for t in ad.table_names if s.startswith(t + "_")); toks = s[len(tb) + 1:].replace("_region", "").split("_"); anchor = None
        for k in range(len(toks), 0, -1):
            key = "_".join(toks[:k]); c = [e for e in ents if obj_type(e) == key or obj_type(e).endswith("_" + key)]
            if len(c) == 1: anchor = c[0]; break
            if len(c) > 1: break
        if anchor is None: continue
        if anchor in ad.all_objects:
            p0, y0 = ad.obj_xy_yaw(ana.flat0, anchor); p1, y1 = ad.obj_xy_yaw(flat, anchor); dyaw = y1 - y0
        elif anchor in fx_pose0:
            T0, T1 = fx_pose0[anchor], ad.obj_pose(anchor); p0, p1 = T0[:2, 3], T1[:2, 3]
            dyaw = float(np.degrees(Rot.from_matrix(T1[:3, :3] @ T0[:3, :3].T).as_euler("zyx")[0]))
        else: continue
        if np.linalg.norm(p1 - p0) < 1e-4 and abs(dyaw) < 1e-3: continue
        mujoco.mj_forward(m, d)
        w = d.site_xpos[sid].copy(); Rz = Rot.from_euler("z", dyaw, degrees=True).as_matrix()
        w[:2] = p1 + Rz[:2, :2] @ (w[:2] - p0)
        b = m.site_bodyid[sid]; Rb = d.xmat[b].reshape(3, 3)
        m.site_pos[sid] = Rb.T @ (w - d.xpos[b])
        from .env_adapter import _yaw_quat_mul
        m.site_quat[sid] = _yaw_quat_mul(dyaw, m.site_quat[sid])        # table bodies are not rotated about z
        mujoco.mj_forward(m, d)
        rec.setdefault("region_moves", {})[s] = dict(anchor=anchor, dx=float(p1[0] - p0[0]), dy=float(p1[1] - p0[1]), dyaw=float(dyaw))
