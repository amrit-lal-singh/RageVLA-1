"""Thin LIBERO wrapper exposing what the augmenter needs: poses, roles, fixtures, clearance, settling, pose->action."""
import os, sys, re
sys.path[:0] = ["third_party/LIBERO"]
import numpy as np, torch
_l = torch.load; torch.load = lambda *a, **k: _l(*a, **{**k, "weights_only": False})
import mujoco
from scipy.spatial.transform import Rotation as R
from libero.libero import benchmark
from libero.libero.envs.env_wrapper import ControlEnv
from . import poses as P

import libero.libero as _lb
LIBERO_PKG = os.path.dirname(_lb.__file__)
POS_SCALE, ROT_SCALE = 0.05, 0.5   # OSC_POSE output_max (checked on the live controller)
TABLE_RE = re.compile(r"(table|floor)$")


def _yaw_quat_mul(yaw_deg, q_wxyz):
    r = R.from_euler("z", yaw_deg, degrees=True) * R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    x = r.as_quat()
    return np.array([x[3], x[0], x[1], x[2]])


class LiberoAdapter:
    def __init__(self, suite, task_id, cam=128, offscreen=True, bddl=None):
        """bddl: path of a generated BDDL file (e.g. a transplanted task) instead of the benchmark task's own."""
        self.suite, self.task_id = suite, task_id
        if bddl is None:
            ts = benchmark.get_benchmark_dict()[suite]()
            self.task = ts.get_task(task_id); bddl = ts.get_task_bddl_file_path(task_id)
        else:
            lang = re.search(r"\(:language\s*(.*?)\)", open(bddl).read(), re.S).group(1).strip()
            self.task = type("Task", (), dict(language=lang, name=os.path.basename(bddl)[:-5]))()
        self._bddl, self._cam, self._off = bddl, cam, offscreen
        self.env = ControlEnv(bddl_file_name=bddl, camera_heights=cam, camera_widths=cam,
                              has_renderer=False, has_offscreen_renderer=offscreen, use_camera_obs=offscreen)
        self.env.seed(0); self.env.reset()
        self._bind()
        self._resolve_roles()

    def _bind(self):
        self.e = self.env.env; self.sim = self.e.sim
        self.site = self.sim.model.site_name2id(self.e.robots[0].controller.eef_name)
        for a in ("_geom_owner", "_orig_fixture_poses", "_gts"):
            if hasattr(self, a): delattr(self, a)

    def _resolve_roles(self):
        e = self.e; pp = e.parsed_problem
        self.all_objects = list(e.objects_dict.keys())
        self.fixtures = list(e.fixtures_dict.keys())
        regs = pp.get("regions", {})
        # the table / floor is part of the arena, not of fixtures_dict: recover it from the region targets
        known = set(self.all_objects) | set(self.fixtures)
        self.table_names = sorted({r["target"] for r in regs.values()} - known
                                  | {f for f in self.fixtures if TABLE_RE.search(f)})
        self.real_fixtures = [f for f in self.fixtures if f not in self.table_names]
        goal = [g for g in pp["goal_state"] if g[0] in ("on", "in")]
        self.pick = self.dest_ref = self.dest_owner = self.target = self.dest_kind = None
        if goal:
            self.pick, b = goal[0][1], goal[0][2]; self.dest_ref = b
            if b in self.all_objects or b in self.fixtures:
                owner = b
            elif b in regs:
                owner = regs[b]["target"]
            else:
                owner = next((n for n in self.all_objects + self.fixtures if b.startswith(n)), None)
            self.dest_owner = owner
            self.dest_kind = ("movable" if owner in self.all_objects else
                              "world_region" if (owner is None or owner in self.table_names or owner not in self.fixtures)
                              else "fixture")
            self.target = owner if self.dest_kind in ("movable", "fixture") else None
        self.language = self.task.language
        self.n_goal_clauses = len(pp["goal_state"])
        self._resolve_chain(regs)

    def _owner_kind(self, b, regs):
        if b in self.all_objects or b in self.fixtures: owner = b
        elif b in regs: owner = regs[b]["target"]
        else: owner = next((n for n in self.all_objects + self.fixtures if b.startswith(n)), None)
        kind = ("movable" if owner in self.all_objects else
                "world_region" if (owner is None or owner in self.table_names or owner not in self.fixtures) else "fixture")
        return owner, kind

    def _resolve_chain(self, regs):
        """Every pick-place clause and every articulation clause of the goal (chains have several)."""
        self.picks, self.pick_dest, self.art, self.pick_site = [], {}, [], {}
        for g in self.e.parsed_problem["goal_state"]:
            if g[0] in ("on", "in") and len(g) >= 3 and g[1] in self.all_objects:
                if g[1] not in self.picks: self.picks.append(g[1]); self.pick_dest[g[1]] = self._owner_kind(g[2], regs)
                if self.pick_dest[g[1]][1] == "world_region": self.pick_site[g[1]] = g[2]
            elif g[0] in ("open", "close", "turnon", "turnoff") and len(g) >= 2:
                o, _ = self._owner_kind(g[1], regs)
                if o in self.fixtures or o in self.all_objects: self.art.append((g[0], o))
        self.dests = sorted({o for o, k in self.pick_dest.values() if k == "movable"})
        self.fx_targets = sorted({o for o, k in self.pick_dest.values() if k == "fixture"} | {o for _, o in self.art if o in self.real_fixtures})
        # a destination fixture with moving parts (drawer, door) has to be opened by the demo even if the goal says only "in": chain flow
        owners = set()
        m = self.sim.model._model
        for j in range(m.njnt):
            if m.jnt_type[j] == 0: continue
            b = int(m.jnt_bodyid[j])
            while b > 0:
                nm = m.body(b).name
                if nm.endswith("_main") and nm[:-5] in self.fixtures: owners.add(nm[:-5]); break
                b = int(m.body_parentid[b])
        for fx in sorted(set(self.fx_targets) & owners):
            if fx not in {o for _, o in self.art}: self.art.append(("open", fx))
        self.is_chain = len(self.picks) > 1 or bool(self.art)

    def failed_clauses(self):
        """Goal clauses not currently satisfied (for failure reports)."""
        return [" ".join(g) for g in self.e.parsed_problem["goal_state"] if not self.e._eval_predicate(g)]

    # ---------------- geometry ----------------
    def _has_body(self, name):
        try:
            self.sim.model._model.body(f"{name}_main"); return True
        except Exception:
            return False

    def _body_id(self, name):
        return self.sim.model._model.body(f"{name}_main").id

    def _geoms_of(self, name):
        """Collision geoms in the body tree rooted at `<name>_main`."""
        m = self.sim.model._model; root = self._body_id(name); out = []
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            b = m.geom_bodyid[g]
            while b > 0 and b != root:
                b = m.body_parentid[b]
            if b == root:
                out.append(g)
        return out

    def _owners(self):
        """geom id -> owner name ('__table__' ignored later, 'robot' for arm/gripper)."""
        if not hasattr(self, "_geom_owner"):
            m = self.sim.model._model; own = {}
            for n in self.all_objects + self.fixtures:
                if self._has_body(n):
                    for g in self._geoms_of(n):
                        own[g] = "__table__" if n in self.table_names else n
            for g in range(m.ngeom):
                if g in own or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                b = m.geom_bodyid[g]; nm = m.body(b).name
                if nm.startswith(("robot0", "gripper0", "mount0")):
                    own[g] = "robot"
            self._geom_owner = own
        return self._geom_owner

    def pair_clearance(self, flat, distmax=0.05):
        """{(a,b): signed distance in m} for every pair of non-table bodies (objects, fixtures, robot) closer than
        distmax in the given state. Negative = interpenetrating. Uses the collision detector with a widened margin
        (mj_geomDistance is not in MuJoCo 2.3.7)."""
        self.set_state(flat)
        m, d = self.sim.model._model, self.sim.data._data
        own = self._owners()
        wide = [g for g, n in own.items() if n not in ("__table__", "robot")]
        old = {g: m.geom_margin[g] for g in wide}
        for g in wide:
            m.geom_margin[g] = distmax
        mujoco.mj_forward(m, d)
        out = {}
        for i in range(d.ncon):
            c = d.contact[i]; a, b = own.get(c.geom1), own.get(c.geom2)
            if a is None or b is None or a == b or "__table__" in (a, b):
                continue
            k = tuple(sorted((a, b)))
            if c.dist < out.get(k, distmax):
                out[k] = float(c.dist)
        for g, v in old.items():
            m.geom_margin[g] = v
        mujoco.mj_forward(m, d)
        return out

    def footprints(self):
        """{object: (radius_xy, top_z)} from the geoms' world-space box corners at the current state
        (circumscribed radius about the body origin; tighter than bounding spheres)."""
        m, d = self.sim.model._model, self.sim.data._data; out = {}
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        for n in self.all_objects:
            b = self._body_id(n); c = d.xpos[b]; r = 0.; top = -9.
            for g in self._geoms_of(n):
                ab = m.geom_aabb[g]; corners = ab[:3] + signs * ab[3:]
                w = d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T
                r = max(r, float(np.linalg.norm(w[:, :2] - c[:2], axis=1).max())); top = max(top, float(w[:, 2].max()))
            out[n] = (r, top)
        return out

    def table_bounds(self, pad=0.25):
        """(xmin, xmax, ymin, ymax) usable area: the `table_collision` box if the arena has one, else the union of the
        task's init regions on the table/floor padded by `pad` metres."""
        m, d = self.sim.model._model, self.sim.data._data
        for g in range(m.ngeom):
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) == "table_collision":
                s, p = m.geom_size[g], d.geom_xpos[g]
                return (p[0] - s[0], p[0] + s[0], p[1] - s[1], p[1] + s[1])
        boxes = [np.array(rng).reshape(-1, 4) for r in self.e.parsed_problem["regions"].values()
                 if r["target"] in self.table_names for rng in [r["ranges"]] if len(rng)]
        if not boxes: return None
        b = np.vstack(boxes)
        return (b[:, 0].min() - pad, b[:, 2].max() + pad, b[:, 1].min() - pad, b[:, 3].max() + pad)

    # ---------------- fixtures (NOT in the flat state) ----------------
    def fixture_poses(self):
        """Fixture body poses, plus 'site:<name>' entries for goal regions on the table/floor (they are re-anchored when the entity
        they are named after moves, see scene._anchor_regions), so restoring / re-rendering a record also restores the goal regions."""
        m = self.sim.model._model
        out = {n: (m.body_pos[self._body_id(n)].tolist(), m.body_quat[self._body_id(n)].tolist())
               for n in self.fixtures if self._has_body(n)}
        for s, sid in self.goal_table_sites().items():
            out["site:" + s] = (m.site_pos[sid].tolist(), m.site_quat[sid].tolist())
        return out

    def set_fixture_poses(self, poses):
        m = self.sim.model._model
        for n, (p, q) in poses.items():
            if n.startswith("site:"):
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n[5:])
                if sid >= 0: m.site_pos[sid] = p; m.site_quat[sid] = q
            elif self._has_body(n):
                m.body_pos[self._body_id(n)] = p; m.body_quat[self._body_id(n)] = q
        mujoco.mj_forward(m, self.sim.data._data)

    def dest_frame(self, pick):
        """'site:<goal region>' when `pick` goes to a world region on the table (the place is then carried with that region, which
        follows its anchor entity), else None."""
        sn = self.pick_site.get(pick)
        return "site:" + sn if sn and sn in self.goal_table_sites() else None

    def goal_table_sites(self):
        """{site name: site id} of goal regions that live on the table / floor (e.g. main_table_stove_front_region)."""
        if getattr(self, "_gts", None) is not None: return self._gts
        m = self.sim.model._model; out = {}
        for g in self.e.parsed_problem["goal_state"]:
            for a in g[1:]:
                if not any(a.startswith(t + "_") for t in self.table_names): continue
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, a)
                if sid >= 0: out[a] = sid
        self._gts = out; return out

    def body_radius(self, name):
        """Circumscribed xy radius of a body tree (fixture or object) about its origin, at the current state."""
        m, d = self.sim.model._model, self.sim.data._data; c = d.xpos[self._body_id(name)]; r = 0.
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
        for g in self._geoms_of(name):
            ab = m.geom_aabb[g]; w = d.geom_xpos[g] + (ab[:3] + signs * ab[3:]) @ d.geom_xmat[g].reshape(3, 3).T
            r = max(r, float(np.linalg.norm(w[:, :2] - c[:2], axis=1).max()))
        return r

    def robot_base_xy(self):
        m, d = self.sim.model._model, self.sim.data._data
        for nm in ("robot0_base", "robot0_link0"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
            if b >= 0: return d.xpos[b][:2].copy()
        return np.array([-0.66, 0.])

    def shift_fixture(self, name, dx, dy, dyaw_deg=0.):
        m = self.sim.model._model; b = self._body_id(name)
        m.body_pos[b][:2] += [dx, dy]
        if dyaw_deg:
            m.body_quat[b] = _yaw_quat_mul(dyaw_deg, m.body_quat[b])
        mujoco.mj_forward(m, self.sim.data._data)

    def load_demo_model(self, xml):
        """Rebuild the sim from a demo's stored `model_file` so fixtures sit exactly where they did when recorded.
        Asset paths in those XMLs point at the authors' machine and are remapped to the local assets. Some stored models use an
        older object name (salad_dressing_1) than the task now does (new_salad_dressing_1): identifiers are renamed up front.
        If the load still fails the environment is rebuilt from scratch (a reset after a failed load hangs) and the error re-raised."""
        from libero.libero.envs.utils import postprocess_model_xml
        xml = xml.decode() if isinstance(xml, bytes) else xml
        xml = re.sub(r'file="[^"]*?/chiliocosm/', f'file="{LIBERO_PKG}/', xml)
        xml = re.sub(r'file="[^"]*?/libero/libero/(assets/)', rf'file="{LIBERO_PKG}/\1', xml)
        for n in self.all_objects + self.fixtures:
            if f'"{n}_main"' in xml: continue
            for old in ((n[4:],) if n.startswith("new_") else ()) + ("new_" + n,):
                if f'"{old}_main"' in xml:
                    xml = re.sub(rf'(?<![A-Za-z0-9_]){re.escape(old)}(?=[_"\s])', n, xml); break
        xml = postprocess_model_xml(xml)
        try:
            self.env.reset_from_xml_string(xml); self._bind()
        except Exception:
            self._rebuild(); raise

    def _rebuild(self):
        try: self.env.close()
        except Exception: pass
        self.env = ControlEnv(bddl_file_name=self._bddl, camera_heights=self._cam, camera_widths=self._cam,
                              has_renderer=False, has_offscreen_renderer=self._off, use_camera_obs=self._off)
        self.env.seed(0); self.env.reset(); self._bind()

    # ---------------- state ----------------
    def set_state(self, flat):
        self.e.timestep = 0; self.e.done = False      # horizon counter must not leak across rollouts
        return self.env.set_init_state(flat)

    def flat_state(self):
        return self.sim.get_state().flatten()

    def eef_pose(self):
        return P.make(self.sim.data.site_xpos[self.site].copy(), self.sim.data.site_xmat[self.site].reshape(3, 3).copy())

    def obj_pose(self, name):
        if name.startswith("site:"):                     # goal region on the table (scene._anchor_regions may have moved it)
            sid = mujoco.mj_name2id(self.sim.model._model, mujoco.mjtObj.mjOBJ_SITE, name[5:])
            return P.make(self.sim.data.site_xpos[sid].copy(), self.sim.data.site_xmat[sid].reshape(3, 3).copy())
        b = self._body_id(name)
        return P.make(self.sim.data.body_xpos[b].copy(), self.sim.data.body_xmat[b].reshape(3, 3).copy())

    def _qpos_index(self, name):
        s, _ = self.sim.model.get_joint_qpos_addr(self.e.objects_dict[name].joints[0])
        return 1 + s                                   # flat = [time, qpos, qvel]

    def obj_xy_yaw(self, flat, name):
        i = self._qpos_index(name); q = flat[i + 3:i + 7]
        yaw = R.from_quat([q[1], q[2], q[3], q[0]]).as_euler("zyx")[0]
        return flat[i:i + 2].copy(), float(np.degrees(yaw))

    def rigid_move(self, flat, names, dx=0., dy=0., dyaw_deg=0., center=None):
        """Rigidly move a group of free objects: rotate about `center` (default group centroid) then translate."""
        flat = flat.copy(); idx = {n: self._qpos_index(n) for n in names}
        pts = np.array([flat[i:i + 2] for i in idx.values()])
        c = np.asarray(center if center is not None else pts.mean(0), dtype=float)
        Rz = R.from_euler("z", dyaw_deg, degrees=True).as_matrix()[:2, :2]
        for n, i in idx.items():
            flat[i:i + 2] = c + Rz @ (flat[i:i + 2] - c) + [dx, dy]
            flat[i + 3:i + 7] = _yaw_quat_mul(dyaw_deg, flat[i + 3:i + 7])
        flat[1 + self.sim.model.nq:] = 0.
        return flat

    def set_xy(self, flat, name, xy):
        flat = flat.copy(); i = self._qpos_index(name); flat[i:i + 2] = xy; return flat

    def displace_state(self, flat, name, dx=0., dy=0., dyaw_deg=0.):
        return self.rigid_move(flat, [name], dx, dy, dyaw_deg)

    # ---------------- groups / stability ----------------
    def contact_groups(self, flat, touch=0.004):
        """Union-find over touching movable objects; objects touching a non-table fixture are `frozen`."""
        pc = self.pair_clearance(flat, distmax=0.02)
        parent = {n: n for n in self.all_objects}
        def find(x):
            while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
            return x
        frozen = set()
        for (a, b), dist in pc.items():
            if dist > touch: continue
            if a in parent and b in parent: parent[find(a)] = find(b)
            elif a in parent and b in self.real_fixtures: frozen.add(a)
            elif b in parent and a in self.real_fixtures: frozen.add(b)
        groups = {}
        for n in self.all_objects: groups.setdefault(find(n), []).append(n)
        groups = [tuple(sorted(g)) for g in groups.values()]
        fz = {n for g in groups if any(x in frozen for x in g) for n in g}
        return groups, fz

    def _settle_run(self, flat, n=25):
        """Raw physics with the ARM PINNED at its source pose. Returns {object: (move_m, tilt_deg)}.
        (Holding the arm with the controller made it drift via the OSC null-space and knock neighbouring objects.)"""
        self.set_state(flat)
        m, d = self.sim.model._model, self.sim.data._data
        before = {o: self.obj_pose(o) for o in self.all_objects}
        q9 = flat[1:10].copy()
        for _ in range(n * int(round(self.e.control_timestep / m.opt.timestep))):
            d.qpos[:9] = q9; d.qvel[:9] = 0.
            mujoco.mj_step(m, d)
        d.qpos[:9] = q9; d.qvel[:9] = 0.; mujoco.mj_forward(m, d)
        out = {}
        for o in self.all_objects:
            after = self.obj_pose(o)
            out[o] = (float(np.linalg.norm(after[:3, 3] - before[o][:3, 3])), float(np.degrees(P.rot_angle(after[:3, :3], before[o][:3, :3]))))
        return out

    def settled_baseline(self, flat, n=25):
        """The source layout after letting every object land/rest with the arm pinned (many demos start with objects in mid-air).
        All analysis (contacts, frozen objects, clearances) and all augmentations start from THIS state. Velocities are zeroed."""
        self._settle_run(flat, n)
        out = self.flat_state(); nq = self.sim.model.nq
        out[1:10] = flat[1:10]; out[1 + nq:] = 0.
        return out

    def unsettled(self, flat, max_move=0.015, max_tilt_deg=8.):
        """Objects that already move while settling in the SOURCE layout (they do the same in the source demo): exempt from the check."""
        return {o for o, (mv, tl) in self._settle_run(flat).items() if mv > max_move or tl > max_tilt_deg}

    def settle(self, flat, n=25, max_move=0.015, max_tilt_deg=8., exempt=()):
        """Let objects come to rest. Returns (settled_flat, ok, why); the arm is restored exactly to its source pose."""
        res = self._settle_run(flat, n)
        for o, (mv, tilt) in res.items():
            if o in exempt: continue
            if mv > max_move or tilt > max_tilt_deg:
                return flat, False, f"{o} not stable (moved {mv*100:.1f} cm, rotated {tilt:.0f} deg while settling)"
        out = self.flat_state(); nq = self.sim.model.nq
        out[1:10] = flat[1:10]; out[1 + nq:] = 0.
        return out, True, ""

    # ---------------- control ----------------
    def target_pose_to_action(self, target, grip):
        cur = self.eef_pose()
        dpos = np.clip((target[:3, 3] - cur[:3, 3]) / POS_SCALE, -1, 1)
        drot = R.from_matrix(target[:3, :3] @ cur[:3, :3].T).as_rotvec()   # world-frame left-multiplied delta, as OSC does
        drot = np.clip(drot / ROT_SCALE, -1, 1)
        return np.concatenate([dpos, drot, [grip]])

    def step(self, a):
        return self.env.step(a)

    def check_success(self):
        return bool(self.env.check_success())

    def close(self):
        self.env.close()
