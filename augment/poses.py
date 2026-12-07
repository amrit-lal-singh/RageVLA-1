"""SE(3) helpers. Poses are 4x4 world-frame matrices; rotations never composed via Euler addition."""
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


def make(pos, rot):
    T = np.eye(4); T[:3, :3] = rot; T[:3, 3] = pos
    return T


def inv(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def from_quat_wxyz(pos, q):
    return make(pos, R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix())


def yaw_rot(deg):
    return R.from_euler("z", deg, degrees=True).as_matrix()


def interp(T0, T1, n):
    """n poses strictly after T0, ending exactly at T1 (linear pos, slerp rot)."""
    ts = np.arange(1, n + 1) / n
    sl = Slerp([0, 1], R.from_matrix([T0[:3, :3], T1[:3, :3]]))
    rots = sl(ts).as_matrix()
    return [make(T0[:3, 3] + t * (T1[:3, 3] - T0[:3, 3]), rots[i]) for i, t in enumerate(ts)]


def rot_angle(Ra, Rb):
    return float(np.linalg.norm(R.from_matrix(Ra @ Rb.T).as_rotvec()))
