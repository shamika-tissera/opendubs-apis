"""Fill the robot's moving joints into THIS node's own TF buffer (nothing is published).

robot_state_publisher draws everything below the lift and the neck from /opendubs/joint_states,
and right now nobody publishes there (opendubs zip: notes/workplan-thor-stack.md L.2b; the head
joint relay is not running). So `base_link` is cut off from `lift_platform`, and with it from
`arm_mount` and the camera.

This does what Tobi's own perception/tools/hand_follow.py (class Frames) does: read the joint
origins from the robot description and put the head's live pan/tilt (/head/joint_states) into
the node's tf2 Buffer with set_transform. Both the head and arm_mount hang off lift_platform, so
camera -> arm_mount is complete without the lift.

The lift (zaxis, datum -> lift_platform) has no calibrated source (only /zaxis/encoder counts,
docs/mast-control.md: "CALIBRATE, don't trust the constant"), so it is filled only when the
node is given a `lift_height_m` >= 0. Without it, base_link -> arm_mount stays unknown, on purpose.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np
from geometry_msgs.msg import TransformStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

from .arm_model import axis_angle, mat_to_quat_xyzw

HEAD_JOINTS = ("head_pan", "head_tilt")
AUTHORITY = "opendubs_robot_apis"
URDF_FILE = "/opt/opendubs/description/opendubs.urdf"


def _rpy(r, p, y):
    return axis_angle([0, 0, 1], y) @ axis_angle([0, 1, 0], p) @ axis_angle([1, 0, 0], r)


def urdf_joints(urdf_xml: str, names) -> dict:
    """{name: (parent, child, origin 4x4, axis, type)} of the named joints."""
    out = {}
    for j in ET.fromstring(urdf_xml).findall("joint"):
        if j.get("name") not in names:
            continue
        o = j.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        a = j.find("axis")
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = _rpy(*rpy), xyz
        axis = [float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()]
        out[j.get("name")] = (j.find("parent").get("link"), j.find("child").get("link"), m, axis, j.get("type"))
    return out


def joint_transform(origin, axis, kind, q) -> np.ndarray:
    t = np.eye(4)
    if kind == "prismatic":
        t[:3, 3] = np.asarray(axis, float) / np.linalg.norm(axis) * q
    else:
        t[:3, :3] = axis_angle(axis, q)
    return origin @ t


def _to_msg(m, parent, child, stamp) -> TransformStamped:
    t = TransformStamped()
    t.header.stamp, t.header.frame_id, t.child_frame_id = stamp, parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in m[:3, 3])
    x, y, z, w = mat_to_quat_xyzw(m[:3, :3])
    t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = x, y, z, w
    return t


class LocalJointFrames:
    """Keeps head_pan / head_tilt (and, if given, zaxis) in `buffer`, from the robot's own description."""

    def __init__(self, node, buffer, lift_height_m: float = -1.0, callback_group=None):
        self._node, self._buffer, self._lift = node, buffer, lift_height_m
        self._joints = None
        self.head_seen = False
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(String, "/opendubs/robot_description", self._on_description, latched,
                                 callback_group=callback_group)
        node.create_subscription(JointState, "/head/joint_states", self._on_head, 10, callback_group=callback_group)
        try:  # the same file robot_state_publisher reads, in case the topic is late
            with open(URDF_FILE) as f:
                self._load(f.read())
        except OSError:
            pass

    def _load(self, xml: str) -> None:
        joints = urdf_joints(xml, HEAD_JOINTS + ("zaxis",))
        if not all(n in joints for n in HEAD_JOINTS):
            return
        self._joints = joints
        if self._lift is not None and self._lift >= 0 and "zaxis" in joints:
            parent, child, origin, axis, kind = joints["zaxis"]
            msg = _to_msg(joint_transform(origin, axis, kind, self._lift), parent, child, self._node.get_clock().now().to_msg())
            self._buffer.set_transform_static(msg, AUTHORITY)
            self._node.get_logger().info(f"lift (zaxis) set to {self._lift:.3f} m from the lift_height_m parameter")

    def _on_description(self, msg: String) -> None:
        try:
            self._load(msg.data)
        except ET.ParseError:
            pass

    def _on_head(self, msg: JointState) -> None:
        if self._joints is None:
            return
        stamp = msg.header.stamp if (msg.header.stamp.sec or msg.header.stamp.nanosec) else self._node.get_clock().now().to_msg()
        for name, q in zip(msg.name, msg.position):
            if name in HEAD_JOINTS and not math.isnan(q):
                parent, child, origin, axis, kind = self._joints[name]
                self._buffer.set_transform(_to_msg(joint_transform(origin, axis, kind, q), parent, child, stamp), AUTHORITY)
                self.head_seen = True
