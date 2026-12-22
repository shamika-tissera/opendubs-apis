"""Forward kinematics of one OpenArm, from the arm service's own model file (read-only).

The arm service (gafro) plans in "the arm model's frame": the root of
openarm_bimanual.xml, openarm_body_link0. The robot URDF attaches that root at
`arm_mount` (opendubs zip: description/opendubs/gen_urdf.py, "The arms' own
description attaches its root (openarm_body_link0) here"), so poses computed here
are in `arm_mount`: x forward, y left, z up, metres.

The hand frame is `openarm_<side>_hand_tcp`, the gafro task space's end effector
(<text name="gafro_task_space:right" data="openarm_right_hand_tcp;right_arm"/>).

No ROS imports: this file can be tested on its own.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

DEFAULT_MODEL = "/opt/opendubs/arm/description/openarm/gafro/openarm_bimanual.xml"
MODEL_FRAME = "arm_mount"


def quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat_xyzw(r) -> list[float]:
    """Rotation matrix -> [x, y, z, w] (w >= 0)."""
    r = np.asarray(r, dtype=float)
    t = np.trace(r)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return (q if q[3] >= 0 else -q).tolist()


def axis_angle(axis, angle) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])

    # Rodrigues' rotation formula
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _floats(text, n, default):
    return [float(v) for v in text.split()] if text else list(default)


class ArmModel:
    """The chain root -> openarm_<side>_hand_tcp of the MJCF, with its 7 hinge joints."""

    def __init__(self, side: str = "right", model_path: str = DEFAULT_MODEL):
        self.side = side
        self.tcp = f"openarm_{side}_hand_tcp"
        self.joint_names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        root = ET.parse(model_path).getroot()
        world = root.find("worldbody")
        path = self._path_to(world, self.tcp)
        if path is None:
            raise ValueError(f"{model_path} has no body {self.tcp}")
        # each step: (body origin 4x4 relative to parent, [(joint name, axis, joint pos)])
        self.steps = []
        self.limits: dict[str, tuple[float, float]] = {}
        for body in path:
            for bad in ("euler", "axisangle", "xyaxes", "zaxis"):
                if body.get(bad) is not None:
                    raise ValueError(f"body {body.get('name')}: '{bad}' orientation is not supported")
            m = np.eye(4)
            m[:3, :3] = quat_wxyz_to_mat(_floats(body.get("quat"), 4, (1, 0, 0, 0)))
            m[:3, 3] = _floats(body.get("pos"), 3, (0, 0, 0))
            joints = []
            for j in body.findall("joint"):
                if j.get("type", "hinge") != "hinge":
                    raise ValueError(f"joint {j.get('name')} on the arm chain is not a hinge")
                name = j.get("name")
                joints.append((name, _floats(j.get("axis"), 3, (0, 0, 1)), np.array(_floats(j.get("pos"), 3, (0, 0, 0)))))
                if j.get("range"):
                    lo, hi = _floats(j.get("range"), 2, (0, 0))
                    self.limits[name] = (lo, hi)
            self.steps.append((m, joints))
        chain_joints = [j[0] for _, js in self.steps for j in js]
        if chain_joints != self.joint_names:
            raise ValueError(f"unexpected joints on the chain: {chain_joints}")

    @staticmethod
    def _path_to(element, name):
        for body in element.findall("body"):
            if body.get("name") == name:
                return [body]
            sub = ArmModel._path_to(body, name)
            if sub is not None:
                return [body] + sub
        return None

    def fk(self, q) -> np.ndarray:
        """4x4 pose of the tcp in the model frame (arm_mount) for joint angles q (7, rad, joint1..7)."""
        q = [float(v) for v in q]
        if len(q) != 7:
            raise ValueError("need 7 joint angles")
        values = dict(zip(self.joint_names, q))
        t = np.eye(4)
        for origin, joints in self.steps:
            t = t @ origin
            for name, axis, pos in joints:
                j = np.eye(4)
                j[:3, :3] = axis_angle(axis, values[name]) # R

                # p - Rp --> translate the whole thing back to where the hinge joint is
                j[:3, 3] = pos - j[:3, :3] @ pos      # rotate about the joint's own anchor
                t = t @ j
        return t

    def fk_pose(self, q) -> dict:
        """ARCHITECT pose dict {position: {x,y,z}, orientation: {x,y,z,w}} of the tcp in arm_mount."""
        t = self.fk(q)
        qx, qy, qz, qw = mat_to_quat_xyzw(t[:3, :3])
        return {
            "position": {"x": float(t[0, 3]), "y": float(t[1, 3]), "z": float(t[2, 3])},
            "orientation": {"x": qx, "y": qy, "z": qz, "w": qw},
        }

    def limit_violations(self, q, margin: float = 0.0) -> list[str]:
        """Names of joints (with values) outside the model's ranges shrunk by `margin` rad."""
        out = []
        for name, v in zip(self.joint_names, q):
            lo, hi = self.limits.get(name, (-math.inf, math.inf))
            if not lo + margin <= v <= hi - margin:
                out.append(f"{name.removeprefix(f'openarm_{self.side}_')}={v:.3f} not in [{lo + margin:.3f}, {hi - margin:.3f}]")
        return out


class Reach:
    """Fast "can the arm reach this hand pose?" with an IK answer, for choosing grasps.

    Joint limits only (shrunk by `margin`); the arm service additionally checks self-collision, so a
    pose found here can still be refused there, but a pose NOT found here is out of reach for sure
    (up to sampling). Built from `samples` random joint configurations (cached in ~/.cache), looked up
    by hand position (KD-tree) and orientation, then polished by least squares.
    """

    def __init__(self, arm: ArmModel, samples: int = 200000, margin: float = 0.05, cache_dir: str = "~/.cache"):
        import os
        from scipy.spatial import cKDTree
        from scipy.spatial.transform import Rotation
        self.arm, self.margin, self.Rotation = arm, margin, Rotation
        self.lo = np.array([arm.limits[n][0] for n in arm.joint_names]) + margin
        self.hi = np.array([arm.limits[n][1] for n in arm.joint_names]) - margin
        path = os.path.expanduser(f"{cache_dir}/opendubs_reach_{arm.side}_{samples}_{margin:.3f}.npz")
        if os.path.exists(path):
            d = np.load(path)
            self.q, self.pos, self.rot = d["q"], d["pos"], d["rot"]
        else:
            rng = np.random.default_rng(0)
            self.q = rng.uniform(self.lo, self.hi, (samples, 7))
            fk = [arm.fk(q) for q in self.q]
            self.pos = np.array([f[:3, 3] for f in fk])
            self.rot = np.array([f[:3, :3] for f in fk])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, q=self.q, pos=self.pos, rot=self.rot)
        self.tree = cKDTree(self.pos)

    def ik(self, target: np.ndarray, prefer=None, pos_tol=0.005, rot_tol_deg=3.0, radius=0.05, max_angle_deg=35.0,
           tries=4):
        """Joint angles putting the TCP at the 4x4 `target` (arm_mount), or None if out of reach."""
        from scipy.optimize import least_squares
        p, r = target[:3, 3], target[:3, :3]
        idx = self.tree.query_ball_point(p, radius)
        if not idx:
            return None
        idx = np.array(idx)
        # orientation distance of each candidate: angle of R_c^T R
        tr = np.einsum("nij,ij->n", self.rot[idx], r)                    # trace(R_c^T R)
        ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
        keep = ang < max_angle_deg
        if not keep.any():
            return None
        idx, ang = idx[keep], ang[keep]
        score = ang / max_angle_deg + np.linalg.norm(self.pos[idx] - p, axis=1) / radius
        if prefer is not None:
            score = score + 0.1 * np.linalg.norm(self.q[idx] - np.asarray(prefer), axis=1)
        seeds = [self.q[i] for i in idx[np.argsort(score)[:tries]]]
        if prefer is not None:
            seeds.insert(0, np.clip(prefer, self.lo, self.hi))
        R = self.Rotation.from_matrix(r)

        def f(q):
            t = self.arm.fk(q)
            return np.concatenate([(t[:3, 3] - p) * 10.0, (self.Rotation.from_matrix(t[:3, :3]) * R.inv()).as_rotvec()])

        for q0 in seeds:
            s = least_squares(f, q0, bounds=(self.lo, self.hi), xtol=1e-7, max_nfev=150)
            if np.linalg.norm(s.fun[:3]) / 10.0 < pos_tol and np.degrees(np.linalg.norm(s.fun[3:])) < rot_tol_deg:
                return s.x
        return None
