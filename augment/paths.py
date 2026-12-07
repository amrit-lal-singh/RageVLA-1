"""Checks on a built end-effector path: Franka reach and arm sweeping through objects (relative to the source path)."""
import numpy as np

FINGER_R, Z_SLACK, REACH_MAX, REACH_MIN = 0.05, 0.02, 0.88, 0.15   # 0.88: execution decides; 0.83 rejected edge-of-workspace tasks entirely


def shoulder(ad):
    return np.array(ad.e.robots[0].base_pos) + np.array([0., 0., 0.333])


def reach_ok(ad, poses):
    """poses: iterable of 4x4. Returns (ok, why)."""
    sh = shoulder(ad)
    for T in poses:
        d = np.linalg.norm(T[:3, 3] - sh)
        if d > REACH_MAX or d < REACH_MIN:
            return False, f"waypoint {d:.2f} m from the shoulder (limits {REACH_MIN}-{REACH_MAX} m)"
    return True, ""


def _clr(p, c, r, top):
    """clearance of eef point p to an object (xy circle radius r, top z): >0 means separated."""
    return max(np.linalg.norm(p[:2] - c[:2]) - r - FINGER_R, p[2] - top - Z_SLACK)


def min_clearance(points, objs, fp, xy):
    return {n: min(_clr(p, xy[n], fp[n][0], fp[n][1]) for p in points) for n in objs}


def path_ok(ad, ana, new_flat, new_points, src_points, skip, slack=0.01):
    """Reject if the new path passes an object (not in `skip`) closer than the source path passed it in the source layout."""
    objs = [n for n in ad.all_objects if n not in skip]
    ad.set_state(new_flat); fp_new = ad.footprints()
    xy_new = {n: ad.obj_pose(n)[:2, 3] for n in objs}
    new = min_clearance(new_points, objs, fp_new, xy_new)
    old = min_clearance(src_points, objs, ana.fp, ana.xy0)
    for n in objs:
        if new[n] < min(slack, old[n]) - 0.005:
            return False, f"arm path passes {n} within {new[n]*100:.1f} cm (source path: {old[n]*100:.1f} cm)"
    return True, ""
