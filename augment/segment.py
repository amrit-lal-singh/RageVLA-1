"""Replay a source demo, record per-step datagen info, and segment it by object.

Segments (MimicGen-style):  S1 = approach+grasp+lift, expressed in the PICKED object's initial frame
                            S2 = transport+place+release, expressed in the TARGET object's initial frame
"""
import numpy as np
from . import poses as P

LIFT_M = 0.03


def rest_index(A, win=8, tol=0.002, rot_tol=0.03, maxi=150):
    """First step at which an object is at rest: over the next `win` steps its position never leaves a `tol` box and its orientation stays
    within `rot_tol` rad. Whole-window check (not endpoints), so the top of a bounce does not count. Falls back to 0 for objects that never rest.
    Demos often start with objects spawned above the table (a bottle at z=0.63 that drops to 0.51); the path must be referenced to the
    RESTING pose, not to step 0, or the whole path is offset by the drop height."""
    p = A[:, :3, 3]; R_ = A[:, :3, :3]
    for t in range(0, max(1, min(maxi, len(A) - win))):
        if np.ptp(p[t:t + win + 1], axis=0).max() >= tol: continue
        cosang = (np.einsum("tij,ij->t", R_[t:t + win + 1], R_[t]) - 1) / 2
        if np.arccos(np.clip(cosang, -1, 1)).max() < rot_tol: return t
    return 0


def record_source(ad, init_state, actions):
    obs = ad.set_state(init_state)
    eef = [ad.eef_pose()]
    I4 = np.eye(4)
    tn = ad.target or ad.dest_frame(ad.pick)               # world-region goal: the region site is the place frame
    pk = [ad.obj_pose(ad.pick)]; tg = [ad.obj_pose(tn) if tn else I4]
    ok_any = False
    for a in actions:
        ad.step(a)
        eef.append(ad.eef_pose()); pk.append(ad.obj_pose(ad.pick)); tg.append(ad.obj_pose(tn) if tn else I4)
        ok_any = ok_any or ad.check_success()
    pk, tg = np.array(pk), np.array(tg)
    return dict(eef=np.array(eef), pick=pk, target=tg, success=ok_any, pick_ref=pk[rest_index(pk)], target_ref=tg[rest_index(tg)])


def segment(rec, actions):
    grip = actions[:, 6]
    close = np.where(grip > 0)[0]
    if len(close) == 0:
        raise ValueError("no grasp (gripper never closes)")
    g = int(close[0])
    opens = np.where(grip[g:] < 0)[0]
    rel = int(g + opens[0]) if len(opens) else len(actions) - 1
    z0 = rec["pick"][0, 2, 3]
    lifted = np.where(rec["pick"][g:, 2, 3] > z0 + LIFT_M)[0]
    if len(lifted) == 0:
        raise ValueError("picked object never lifted")
    b = int(g + lifted[0])
    return dict(grasp_step=g, lift_step=b, release_step=rel, n_steps=len(actions),
                pick_object=None, target_object=None)
