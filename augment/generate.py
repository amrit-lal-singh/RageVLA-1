"""Execute a built trajectory in sim, record an HDF5 demo (LIBERO schema) + JSON annotation sidecar."""
import json, numpy as np, h5py
from . import poses as P


def _err(ad, T):
    c = ad.eef_pose()
    return np.linalg.norm(T[:3, 3] - c[:3, 3]), P.rot_angle(T[:3, :3], c[:3, :3])


SETTLE = dict(pos=0.004, rot=0.03, max=25)      # convergence required before a gripper open/close command


def execute(ad, flat0, steps, tags, record_obs=True, stop_on_success=True, settle_pos=None, settle_rot=None, settle_max=None, hooks=None):
    """Closed-loop follow of target poses. Before any gripper open/close command the arm is first settled
    on the waypoint (gripper command held), so grasps/releases happen where the geometry says they should."""
    settle_pos = SETTLE['pos'] if settle_pos is None else settle_pos
    settle_rot = SETTLE['rot'] if settle_rot is None else settle_rot
    settle_max = SETTLE['max'] if settle_max is None else settle_max
    obs = ad.set_state(flat0)
    out = dict(actions=[], states=[], rewards=[], dones=[], ee_pos=[], gripper=[], joints=[], rgb=[], wrist=[],
               eef=[ad.eef_pose()], tags=[], pick_pos=[(ad.obj_pose(ad.pick)[:3, 3] if ad.pick else np.zeros(3))], tgt_pos=[ad.obj_pose(ad.target)[:3, 3] if ad.target else np.zeros(3)])
    state = dict(obs=obs, ok=False)

    def do(a, tag):
        o = state["obs"]
        out["states"].append(ad.flat_state()); out["actions"].append(a)
        out["ee_pos"].append(o["robot0_eef_pos"]); out["gripper"].append(o["robot0_gripper_qpos"])
        out["joints"].append(o["robot0_joint_pos"])
        if record_obs:
            out["rgb"].append(o["agentview_image"]); out["wrist"].append(o["robot0_eye_in_hand_image"])
        state["obs"], r, _, _ = ad.step(a)
        out["rewards"].append(r); out["tags"].append(tag); out["eef"].append(ad.eef_pose())
        out["pick_pos"].append((ad.obj_pose(ad.pick)[:3, 3] if ad.pick else np.zeros(3))); out["tgt_pos"].append(ad.obj_pose(ad.target)[:3, 3] if ad.target else np.zeros(3))
        state["ok"] = ad.check_success(); out["dones"].append(int(state["ok"]))

    prev_grip = steps[0][1]; fired = set(); hooks = hooks or {}
    for (T, grip), tag in zip(steps, tags):
        if tag in hooks and tag not in fired:
            fired.add(tag); ob = hooks[tag](ad)      # e.g. teleport the picked object (runtime move)
            if ob is not None: state["obs"] = ob
        if (grip > 0) != (prev_grip > 0):
            for _ in range(settle_max):
                pe, re = _err(ad, T)
                if pe < settle_pos and re < settle_rot:
                    break
                do(ad.target_pose_to_action(T, prev_grip), "settle")
        do(ad.target_pose_to_action(T, grip), tag)
        prev_grip = grip
        if state["ok"] and stop_on_success:
            break
    out["success"] = state["ok"]
    return out


def save(path, out, init_state, meta):
    n = len(out["actions"])
    with h5py.File(path, "w") as f:
        d = f.create_group("data"); g = d.create_group("demo_0")
        g.create_dataset("actions", data=np.array(out["actions"]))
        g.create_dataset("states", data=np.array(out["states"]))
        g.create_dataset("rewards", data=np.array(out["rewards"]))
        g.create_dataset("dones", data=np.array(out["dones"], dtype="uint8"))
        o = g.create_group("obs")
        o.create_dataset("ee_pos", data=np.array(out["ee_pos"]))
        o.create_dataset("gripper_states", data=np.array(out["gripper"]))
        o.create_dataset("joint_states", data=np.array(out["joints"]))
        if out["rgb"]:
            o.create_dataset("agentview_rgb", data=np.array(out["rgb"], dtype=np.uint8))
            o.create_dataset("eye_in_hand_rgb", data=np.array(out["wrist"], dtype=np.uint8))
        g.create_dataset("eef_poses", data=np.array(out["eef"]))
        g.create_dataset("segment_tag", data=np.array(out["tags"], dtype="S32"))
        g.attrs["init_state"] = init_state
        g.attrs["fixture_poses"] = json.dumps(meta.get("fixture_poses", {}))
        g.attrs["meta"] = json.dumps(meta)
