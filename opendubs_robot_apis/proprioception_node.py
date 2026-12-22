"""Proprioception services for opendubs (read robot state).

Services (all robot_api_interfaces/RobotQuery):
    /robot/proprioception/get_arm_pose       -> {"ee_pose": {position, orientation}, "frame": base_frame}
    /robot/proprioception/get_arm_joints     -> {"joints": {"joint1": {position, velocity, effort}, ... "joint7": ...}}
    /robot/proprioception/get_gripper_state  -> {"gripper_state": "open" | "closed"}
    /robot/proprioception/get_robot_status   -> {"estopped", "motion_enabled", "battery_voltage"}

These only READ data. Nothing here moves the robot.

Robot facts (checked 2026-11-11, read-only):
    - right arm joints on /joint_states: openarm_right_joint1..7 (radians), published by
      opendubs-arm@ (gafro) only while the arm stack runs; ARCHITECT sees them as joint1..7
    - right gripper: openarm_right_finger_joint1, metres of finger travel;
      /etc/opendubs/grippers.yaml right: closed -0.0008, open 0.0489 -> threshold 0.024
    - /robot/estopped, /robot/motion_enabled are std_msgs/Bool, /power/bus_voltage std_msgs/Float32
    - get_arm_pose: forward kinematics of the arm service's own model (arm_model.py) at the live
      joints; the hand is openarm_right_hand_tcp (gafro's task-space end effector), the pose is in
      `base_frame`, default arm_mount (the arm model's frame). base_link needs the lift height,
      which nothing publishes yet (robot_frames.py).
"""

from __future__ import annotations

import math
import time

import rclpy
import numpy as np
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32
from tf2_ros import Buffer, TransformListener

from robot_api_interfaces.msg import ResultCode
from robot_api_interfaces.srv import RobotQuery

from .arm_model import DEFAULT_MODEL, MODEL_FRAME, ArmModel, mat_to_quat_xyzw, quat_wxyz_to_mat
from .common import fail, ok
from .robot_frames import LocalJointFrames


# /etc/opendubs/grippers.yaml (opendubs2, measured 2026-10-12): right closed -0.0008 open 0.0489,
# left closed -0.0496 open 0.0008. Open is the larger value on both, so "open above the midpoint".
GRIPPER_OPEN_ABOVE = {"right": 0.024, "left": -0.0244}


class ProprioceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("opendubs_proprioception")

        self.declare_parameter("joint_states_topic", "/joint_states")
        side = self.declare_parameter("side", "right").value          # right or left: the defaults below follow it
        if side not in GRIPPER_OPEN_ABOVE:
            raise ValueError(f"side must be one of {list(GRIPPER_OPEN_ABOVE)}, not {side!r}")
        self.declare_parameter("arm_joint_prefix", f"openarm_{side}_")  # stripped: openarm_right_joint1 -> joint1
        self.declare_parameter("num_arm_joints", 7)
        self.declare_parameter("base_frame", MODEL_FRAME)              # arm_mount = the arm model's frame
        self.declare_parameter("lift_height_m", -1.0)                  # >= 0 only if known: lets base_frame be base_link
        self.declare_parameter("model_path", DEFAULT_MODEL)
        self.declare_parameter("max_joint_state_age_sec", 1.0)         # older joint data counts as "arm stack not running"
        self.declare_parameter("gripper_joint", f"openarm_{side}_finger_joint1")  # metres
        self.declare_parameter("gripper_open_above", GRIPPER_OPEN_ABOVE[side])  # midpoint of grippers.yaml closed/open
        self.declare_parameter("battery_topic", "/power/bus_voltage")

        self._joints: dict[str, dict] = {}
        self._joints_at: dict[str, float] = {}
        self._arm = ArmModel(self.get_parameter("side").value, self.get_parameter("model_path").value)
        self._estopped: bool | None = None
        self._motion_enabled: bool | None = None
        self._battery: float | None = None

        group = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._frames = LocalJointFrames(self, self._tf_buffer, self.get_parameter("lift_height_m").value, group)

        self.create_subscription(
            JointState,
            self.get_parameter("joint_states_topic").value,
            self._on_joint_states,
            10,
            callback_group=group,
        )
        self.create_subscription(
            Bool, "/robot/estopped", self._on_estopped, 10, callback_group=group
        )
        self.create_subscription(
            Bool, "/robot/motion_enabled", self._on_motion_enabled, 10, callback_group=group
        )
        self.create_subscription(
            Float32, self.get_parameter("battery_topic").value, self._on_battery, 10, callback_group=group
        )

        prefix = "/robot/proprioception"
        self.create_service(RobotQuery, f"{prefix}/get_arm_pose", self._get_ee_pose, callback_group=group)
        self.create_service(RobotQuery, f"{prefix}/get_arm_joints", self._get_joints, callback_group=group)
        self.create_service(RobotQuery, f"{prefix}/get_gripper_state", self._get_gripper_state, callback_group=group)
        self.create_service(RobotQuery, f"{prefix}/get_robot_status", self._get_status, callback_group=group)

        self.get_logger().info("Proprioception services ready under /robot/proprioception/")

    # ---------------- subscriptions ----------------

    @staticmethod
    def _value(values, i):
        """Joint value, or None if missing or NaN (the finger joints send NaN velocity/effort; NaN is not valid JSON)."""
        if i >= len(values):
            return None
        v = float(values[i])
        return None if math.isnan(v) or math.isinf(v) else v

    def _on_joint_states(self, msg: JointState) -> None:
        now = time.monotonic()
        for i, name in enumerate(msg.name):
            self._joints_at[name] = now
            self._joints[name] = {
                "position": self._value(msg.position, i),
                "velocity": self._value(msg.velocity, i),
                "effort": self._value(msg.effort, i),
            }

    def _on_estopped(self, msg: Bool) -> None:
        self._estopped = msg.data

    def _on_motion_enabled(self, msg: Bool) -> None:
        self._motion_enabled = msg.data

    def _on_battery(self, msg: Float32) -> None:
        self._battery = round(float(msg.data), 2)

    # ---------------- services ----------------

    def _fresh(self, name: str) -> bool:
        age = self.get_parameter("max_joint_state_age_sec").value
        return name in self._joints and time.monotonic() - self._joints_at.get(name, -1e9) <= age

    def _get_joints(self, _request, response):
        prefix = self.get_parameter("arm_joint_prefix").value
        wanted = [f"joint{i}" for i in range(1, self.get_parameter("num_arm_joints").value + 1)]
        stale = [j for j in wanted if not self._fresh(prefix + j)]
        if stale:
            return fail(response, f"no fresh joint states for {stale} (is the arm service running? `arm start {self._arm.side}`)",
                        ResultCode.SERVICE_NOT_RUNNING)
        return ok(response, {"joints": {j: self._joints[prefix + j] for j in wanted}})

    def _get_ee_pose(self, _request, response):
        names = self._arm.joint_names
        stale = [n.split("_")[-1] for n in names if not self._fresh(n) or self._joints[n]["position"] is None]
        if stale:
            return fail(response, f"no fresh joint states for {stale} (is the arm service running? `arm start {self._arm.side}`)",
                        ResultCode.SERVICE_NOT_RUNNING)
        t = self._arm.fk([self._joints[n]["position"] for n in names])
        base = self.get_parameter("base_frame").value
        if base != MODEL_FRAME:
            try:
                tf = self._tf_buffer.lookup_transform(base, MODEL_FRAME, Time())
            except Exception as exc:  # tf2 raises several exception types
                return fail(response, f"cannot look up {base} -> {MODEL_FRAME}: {exc} "
                                      "(use base_frame:=arm_mount, or set lift_height_m)")
            r, p = tf.transform.rotation, tf.transform.translation
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = quat_wxyz_to_mat([r.w, r.x, r.y, r.z]), [p.x, p.y, p.z]
            t = m @ t
        qx, qy, qz, qw = mat_to_quat_xyzw(t[:3, :3])
        ee_pose = {
            "position": {"x": round(float(t[0, 3]), 5), "y": round(float(t[1, 3]), 5), "z": round(float(t[2, 3]), 5)},
            "orientation": {"x": round(qx, 6), "y": round(qy, 6), "z": round(qz, 6), "w": round(qw, 6)},
        }
        return ok(response, {"ee_pose": ee_pose, "frame": base})

    def _get_gripper_state(self, _request, response):
        joint = self.get_parameter("gripper_joint").value
        if not self._fresh(joint):
            return fail(response, f"no fresh joint state for '{joint}' (is the arm service running?)",
                        ResultCode.SERVICE_NOT_RUNNING)
        pos = self._joints[joint]["position"]
        if pos is None:
            return fail(response, f"joint '{joint}' has no valid position", ResultCode.FAILURE)
        state = "open" if pos > self.get_parameter("gripper_open_above").value else "closed"
        return ok(response, {"gripper_state": state})

    def _get_status(self, _request, response):
        return ok(response, {
            "estopped": self._estopped,
            "motion_enabled": self._motion_enabled,
            "battery_voltage": self._battery,
        })


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ProprioceptionNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
