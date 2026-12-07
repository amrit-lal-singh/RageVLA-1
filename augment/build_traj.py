"""Turn a segmented source demo + new object poses into a list of (target_pose, gripper_cmd) steps."""
import numpy as np
from . import poses as P

MAX_STEP_M, MAX_STEP_RAD = 0.02, 0.12


def _bridge(T0, T1, grip):
    dist = np.linalg.norm(T1[:3, 3] - T0[:3, 3]); ang = P.rot_angle(T1[:3, :3], T0[:3, :3])
    n = int(max(3, np.ceil(dist / MAX_STEP_M), np.ceil(ang / MAX_STEP_RAD)))
    return [(T, grip) for T in P.interp(T0, T1, n)]


def build(rec, actions, seg, pick_new, target_new, start_pose, switch_t=None):
    """pick_new/target_new: new 4x4 world poses of the picked / destination frame at t=0 (identity frame if the
    destination is world-fixed). If `switch_t` is set (runtime move), S1 follows the SOURCE path until that step and then
    re-targets the new pick pose through a bridge tagged 'bridge_runtime' (the object teleports right before it)."""
    W = rec["eef"][1:]                          # achieved pose after each source action = waypoint for that action
    G = actions[:, 6]
    b = seg["lift_step"]
    M1 = pick_new @ P.inv(rec.get("pick_ref", rec["pick"][0]))       # rigid world transform carrying the S1 frame
    M2 = target_new @ P.inv(rec.get("target_ref", rec["target"][0]))
    steps, tags = [], []
    k = switch_t if switch_t is not None else 0
    pre = [(W[t], G[t]) for t in range(0, k)]                       # source path, object still at its original pose
    s1 = [(M1 @ W[t], G[t]) for t in range(k, b)]
    s2 = [(M2 @ W[t], G[t]) for t in range(b, len(G))]
    if switch_t is None:
        br = _bridge(start_pose, s1[0][0], G[0]); steps += br; tags += ["bridge_home_to_pick"] * len(br)
    else:
        steps += pre; tags += ["S0_source_path"] * len(pre)
        br = _bridge(pre[-1][0] if pre else start_pose, s1[0][0], G[max(k - 1, 0)]); steps += br; tags += ["bridge_runtime"] * len(br)
    steps += s1; tags += ["S1_pick_frame"] * len(s1)
    br2 = _bridge(s1[-1][0], s2[0][0], G[b - 1]); steps += br2; tags += ["bridge_transport"] * len(br2)
    steps += s2; tags += ["S2_target_frame"] * len(s2)
    return steps, tags
