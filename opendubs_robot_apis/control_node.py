"""Control services for opendubs (one arm + gripper: parameter side, right by default), on the arm service's own interfaces.

Services:
    /robot/control/move_arm_to_pose      RobotCommand {"target_pose": {position{x,y,z}, orientation{x,y,z,w}}}
    /robot/control/move_arm_to_pose_rel  RobotCommand {"delta_position": {x, y, z}}      (orientation is held)
    /robot/control/move_arm_joints       RobotCommand {"joints": {"joint1".."joint7": rad}} (missing joints stay put)
    /robot/control/reset_arm             RobotQuery   -> ready pose, then gripper open
    /robot/control/stop_arm              RobotQuery   -> cancels our running goal; the arm holds where it is
    /robot/control/gripper_open          RobotQuery
    /robot/control/gripper_close         RobotQuery
All reply data {"success": true, ...} and the spec's messages ("Reached target pose", ...).

What each one uses (the arm service, opendubs-arm@right; opendubs zip: software/openarm/gafro):
    poses, ready, gripper  -> action /right_arm/command (opendubs_arm_interfaces/ArmCommand):
                              reach_pose {"position": [x,y,z], "orientation": [w,x,y,z]?}, ready, open_gripper, close_gripper.
                              The service checks reach, plans, checks self-collision and joint limits itself.
    joints                 -> action /right_controller/follow_joint_trajectory (all 7 joints, one slow point)
    stop                   -> cancel of our goal; the service then calls hold()
The arm service also enforces the motion permit (CH5 MANUAL/AUTO, e-stop clear, CH6 held, supervised).

Frames: poses are in `base_frame`, default arm_mount = the arm model's frame (x forward, y left,
z up), the frame the arm service and Tobi's treat scripts use. base_link is cut off from arm_mount
until the lift height is known (see robot_frames.py).

SAFETY: dry_run is TRUE by default: every request is validated and the exact goal is logged,
nothing is sent. Extra limits here (all parameters): pose targets at most max_pose_step_m from
the hand, relative offsets at most max_rel_offset_m, joint moves at most max_joint_step_rad per
joint and slow (joint_speed), every joint inside the model's limits less joint_limit_margin.

Needs opendubs_arm_interfaces on the path: source /opt/opendubs/ws/install/setup.bash first.
"""

from __future__ import annotations

import json
import math
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from robot_api_interfaces.msg import ResultCode
from robot_api_interfaces.srv import RobotCommand, RobotQuery

from .arm_model import DEFAULT_MODEL, MODEL_FRAME, ArmModel, mat_to_quat_xyzw, quat_wxyz_to_mat
from .common import check_pose, fail, ok, parse_req
from .robot_frames import LocalJointFrames

try:
    from opendubs_arm_interfaces.action import ArmCommand
except ImportError:  # reported per call; dry run still works
    ArmCommand = None

GOAL_SUCCEEDED, GOAL_CANCELED, GOAL_ABORTED = 4, 5, 6


class Failed(Exception):
    def __init__(self, message: str, code: int = ResultCode.FAILURE):
        super().__init__(message)
        self.code = code


class ControlNode(Node):
    def __init__(self) -> None:
        super().__init__("opendubs_control")
        d = self.declare_parameter
        d("dry_run", True)
        d("service_prefix", "/robot/control")   # only change for tests
        d("side", "right")
        d("base_frame", MODEL_FRAME)          # frame of ARCHITECT's poses
        d("lift_height_m", -1.0)              # >= 0 only if known: lets base_frame be base_link
        d("model_path", DEFAULT_MODEL)
        d("joint_states_topic", "/joint_states")
        d("max_joint_state_age_sec", 1.0)
        d("motion_timeout_sec", 60.0)
        # rad/s for reach_pose. NOT the arm service's default (0.75 x its cap, ~2.4 rad/s with the right arm's
        # max_velocity 3.5, "NOT yet run on this arm"): at that speed a wrist swing tripped joint 6 (6.85 rad/s).
        d("reach_speed", 0.8)
        d("joint_speed", 0.5)                 # rad/s, fastest joint in move_arm_joints
        d("min_move_sec", 2.0)
        d("max_pose_step_m", 0.45)            # 0 disables
        d("max_rel_offset_m", 0.25)
        d("max_joint_step_rad", 2.0)
        d("joint_limit_margin", 0.01)
        p = lambda n: self.get_parameter(n).value

        side = p("side")
        self._arm = ArmModel(side, p("model_path"))
        self._q: dict[str, tuple[float, float]] = {}
        self._active: dict[int, object] = {}   # id(goal handle) -> handle (handles are not hashable)
        self._lock = threading.Lock()

        group = ReentrantCallbackGroup()
        self._tf = Buffer()
        self._tf_listener = TransformListener(self._tf, self)
        self._frames = LocalJointFrames(self, self._tf, p("lift_height_m"), group)
        self.create_subscription(JointState, p("joint_states_topic"), self._on_joints, 10, callback_group=group)

        self._traj = ActionClient(self, FollowJointTrajectory, f"/{side}_controller/follow_joint_trajectory", callback_group=group)
        self._cmd = ActionClient(self, ArmCommand, f"/{side}_arm/command", callback_group=group) if ArmCommand else None

        pre = p("service_prefix")
        for name, srv, cb in (
            ("move_arm_to_pose", RobotCommand, self._move_arm_to_pose),
            ("move_arm_to_pose_rel", RobotCommand, self._move_arm_to_pose_rel),
            ("move_arm_joints", RobotCommand, self._move_arm_joints),
            ("reset_arm", RobotQuery, self._reset_arm),
            ("stop_arm", RobotQuery, self._stop_arm),
            ("gripper_open", RobotQuery, self._gripper_open),
            ("gripper_close", RobotQuery, self._gripper_close),
        ):
            self.create_service(srv, f"{pre}/{name}", self._guard(cb), callback_group=group)

        if self._cmd is None:
            self.get_logger().warn("opendubs_arm_interfaces not importable: pose/ready/gripper need "
                                   "`source /opt/opendubs/ws/install/setup.bash` before starting this node")
        self._dup_timer = self.create_timer(2.0, self._check_duplicate, callback_group=group)

        mode = "DRY RUN (nothing is sent to the robot)" if p("dry_run") else "LIVE: commands go to the real arm"
        self.get_logger().warn(f"Control services ready under {pre}/ in {mode}; poses in '{p('base_frame')}'")

    # ---------------- helpers ----------------

    def _check_duplicate(self) -> None:
        """Two control nodes would BOTH get every request (and both move / answer). Exit if another one runs."""
        self._dup_timer.cancel()
        same = [n for n, ns in self.get_node_names_and_namespaces() if n == self.get_name() and ns == self.get_namespace()]
        if len(same) > 1:
            self.get_logger().fatal(f"another /{self.get_name()} is already running: every request would reach both. "
                                    "Stop the other one (ros2 node list; ps aux | grep control_node). Exiting.")
            rclpy.try_shutdown()

    @property
    def dry(self) -> bool:
        return bool(self.get_parameter("dry_run").value)

    def _guard(self, fn):
        def cb(request, response):
            try:
                return fn(request, response)
            except Failed as e:
                return fail(response, str(e), e.code)
            except Exception as e:  # noqa: BLE001 -- never kill the service
                self.get_logger().error(f"{fn.__name__}: {type(e).__name__}: {e}")
                return fail(response, f"{type(e).__name__}: {e}")
        return cb

    def _on_joints(self, msg: JointState) -> None:
        now = time.monotonic()
        for name, pos in zip(msg.name, msg.position):
            if name in self._arm.joint_names and not math.isnan(pos):
                self._q[name] = (float(pos), now)

    def _current_q(self) -> list[float]:
        age = self.get_parameter("max_joint_state_age_sec").value
        now = time.monotonic()
        missing = [n for n in self._arm.joint_names if n not in self._q or now - self._q[n][1] > age]
        if missing:
            raise Failed(f"no fresh joint states for {[m.split('_')[-1] for m in missing]} "
                         f"(is the arm service running? `arm start {self._arm.side}`)", ResultCode.SERVICE_NOT_RUNNING)
        return [self._q[n][0] for n in self._arm.joint_names]

    def _to_model(self):
        """(R 3x3, t 3) mapping base_frame coordinates into arm_mount, or identity."""
        base = self.get_parameter("base_frame").value
        if base == MODEL_FRAME:
            return np.eye(3), np.zeros(3)
        try:
            tf = self._tf.lookup_transform(MODEL_FRAME, base, Time())
        except Exception as e:  # noqa: BLE001
            raise Failed(f"cannot transform {base} -> {MODEL_FRAME}: {e}. Use base_frame:=arm_mount, "
                         "or give lift_height_m if base_frame is base_link") from None
        r, t = tf.transform.rotation, tf.transform.translation
        return quat_wxyz_to_mat([r.w, r.x, r.y, r.z]), np.array([t.x, t.y, t.z])

    def _reply(self, response, done: str, extra: dict | None = None):
        data = {"success": True, **(extra or {})}
        if self.dry:
            data["dry_run"] = True
            response = ok(response, data)
            response.result_code.message = f"[dry run] {done} (nothing was sent)"
        else:
            response = ok(response, data)
            response.result_code.message = done
        return response

    def _wait(self, future, timeout):
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            return None
        return future.result()

    def _run_goal(self, client, goal, what: str):
        """Send an action goal and wait for its end. Returns the action's result message."""
        if client is None:
            raise Failed("opendubs_arm_interfaces is not importable: source /opt/opendubs/ws/install/setup.bash "
                         "and restart this node", ResultCode.SERVICE_NOT_RUNNING)
        if not client.wait_for_server(timeout_sec=2.0):
            raise Failed(f"{what}: {client._action_name} is not available (arm service not running?)",
                         ResultCode.SERVICE_NOT_RUNNING)
        handle = self._wait(client.send_goal_async(goal), 10.0)
        if handle is None:
            raise Failed(f"{what}: no answer from the arm service", ResultCode.TIMEOUT)
        if not handle.accepted:
            raise Failed(f"{what}: REJECTED by the arm service (busy, invalid, or no motion permit; "
                         f"see journalctl -u opendubs-arm@{self._arm.side} -n 20 -o cat)")
        with self._lock:
            self._active[id(handle)] = handle
        try:
            res = self._wait(handle.get_result_async(), self.get_parameter("motion_timeout_sec").value)
        finally:
            with self._lock:
                self._active.pop(id(handle), None)
        if res is None:
            self._wait(handle.cancel_goal_async(), 5.0)
            raise Failed(f"{what}: timed out, goal cancelled (the arm holds)", ResultCode.TIMEOUT)
        if res.status == GOAL_CANCELED:
            raise Failed(f"{what}: cancelled (stop_arm); the arm holds where it is")
        return res.status, res.result

    def _arm_command(self, name: str, params: dict, what: str):
        """Run one ArmCommand. Returns (result_code, message, data dict)."""
        self.get_logger().info(f"{'[dry run] would send' if self.dry else 'sending'} "
                               f"/{self._arm.side}_arm/command {name} {json.dumps(params)}")
        if self.dry:
            return 0, "dry run", {}
        goal = ArmCommand.Goal() if ArmCommand else None
        if goal is not None:
            goal.name, goal.params = name, json.dumps(params)
        _status, result = self._run_goal(self._cmd, goal, what)
        try:
            data = json.loads(result.data) if result.data else {}
        except json.JSONDecodeError:
            data = {"raw": result.data}
        code = int(result.result_code)
        if code not in (0, 1, 2, 3, 4):   # ArmCommand NOT_FOUND (5, out of reach) is not an ARCHITECT ResultCode
            code = ResultCode.FAILURE
        return code, result.message, data

    def _pose_goal(self, target_xyz, orientation_wxyz, what: str, done: str, response):
        q = self._current_q()
        hand = self._arm.fk(q)[:3, 3]
        step = float(np.linalg.norm(np.asarray(target_xyz) - hand))
        cap = self.get_parameter("max_pose_step_m").value
        if cap > 0 and step > cap:
            raise Failed(f"{what}: target is {step:.3f} m from the hand, more than max_pose_step_m={cap} "
                         "(move in smaller steps, or raise the parameter)", ResultCode.INVALID_INPUT)
        params = {"position": [round(float(v), 5) for v in target_xyz]}
        if orientation_wxyz is not None:
            params["orientation"] = [round(float(v), 6) for v in orientation_wxyz]
        speed = self.get_parameter("reach_speed").value
        if speed > 0:
            params["speed"] = speed
        code, message, data = self._arm_command("reach_pose", params, what)
        if code != 0:
            raise Failed(f"{what}: {message}", code)
        extra = {k: data[k] for k in ("error_mm", "error_deg") if k in data}
        extra["distance_m"] = round(step, 4)
        return self._reply(response, done, extra)

    # ---------------- services ----------------

    def _move_arm_to_pose(self, request, response):
        payload, err = parse_req(request)
        if err:
            raise Failed(err, ResultCode.INVALID_INPUT)
        pose = payload.get("target_pose")
        err = check_pose(pose)
        if err:
            raise Failed(err, ResultCode.INVALID_INPUT)
        try:
            pos = np.array([float(pose["position"][k]) for k in "xyz"])
            o = pose["orientation"]
            quat = np.array([float(o[k]) for k in ("w", "x", "y", "z")])
        except (TypeError, ValueError):
            raise Failed("pose values must be numbers", ResultCode.INVALID_INPUT) from None
        n = np.linalg.norm(quat)
        if not np.all(np.isfinite(pos)) or not math.isfinite(n) or n < 1e-6:
            raise Failed("pose must be finite and the quaternion non-zero", ResultCode.INVALID_INPUT)
        r_b, t_b = self._to_model()
        pos_m = r_b @ pos + t_b
        rot_m = r_b @ quat_wxyz_to_mat(quat / n)
        x, y, z, w = mat_to_quat_xyzw(rot_m)
        return self._pose_goal(pos_m, [w, x, y, z], "move_arm_to_pose", "Reached target pose", response)

    def _move_arm_to_pose_rel(self, request, response):
        payload, err = parse_req(request)
        if err:
            raise Failed(err, ResultCode.INVALID_INPUT)
        delta = payload.get("delta_position")
        if not isinstance(delta, dict):
            raise Failed("need 'delta_position': {x, y, z} in metres", ResultCode.INVALID_INPUT)
        try:
            dv = np.array([float(delta.get(k, 0.0)) for k in "xyz"])
        except (TypeError, ValueError):
            raise Failed("delta_position needs numeric x, y, z", ResultCode.INVALID_INPUT) from None
        cap = self.get_parameter("max_rel_offset_m").value
        if not np.all(np.isfinite(dv)) or np.linalg.norm(dv) > cap:
            raise Failed(f"offset {np.linalg.norm(dv):.3f} m is more than max_rel_offset_m={cap}", ResultCode.INVALID_INPUT)
        if np.linalg.norm(dv) < 1e-4:
            return self._reply(response, "Moved by offset", {"note": "offset is zero, nothing to do"})
        r_b, _ = self._to_model()
        hand = self._arm.fk(self._current_q())[:3, 3]
        return self._pose_goal(hand + r_b @ dv, None, "move_arm_to_pose_rel", "Moved by offset", response)

    def _move_arm_joints(self, request, response):
        payload, err = parse_req(request)
        if err:
            raise Failed(err, ResultCode.INVALID_INPUT)
        joints = payload.get("joints")
        if not isinstance(joints, dict) or not joints:
            raise Failed("need 'joints' as {\"joint1\": rad, ...}", ResultCode.INVALID_INPUT)
        prefix = f"openarm_{self._arm.side}_"
        want = {}
        for k, v in joints.items():
            short = str(k).removeprefix(prefix)
            if short not in {f"joint{i}" for i in range(1, 8)}:
                raise Failed(f"unknown joint '{k}'; use joint1..joint7", ResultCode.INVALID_INPUT)
            try:
                want[prefix + short] = float(v)
            except (TypeError, ValueError):
                raise Failed("joint angles must be numbers (radians)", ResultCode.INVALID_INPUT) from None
            if not math.isfinite(want[prefix + short]):
                raise Failed("joint angles must be finite", ResultCode.INVALID_INPUT)
        start = self._current_q()
        target = [want.get(n, s) for n, s in zip(self._arm.joint_names, start)]
        bad = self._arm.limit_violations(target, self.get_parameter("joint_limit_margin").value)
        if bad:
            raise Failed(f"outside the joint limits: {bad}", ResultCode.INVALID_INPUT)
        biggest = max(abs(t - s) for t, s in zip(target, start))
        cap = self.get_parameter("max_joint_step_rad").value
        if biggest > cap:
            raise Failed(f"a joint would move {biggest:.3f} rad, more than max_joint_step_rad={cap}", ResultCode.INVALID_INPUT)
        # minimum-jerk profile: smooth start and stop; its peak speed is 1.875 x the mean, kept at joint_speed
        secs = max(self.get_parameter("min_move_sec").value, 1.875 * biggest / self.get_parameter("joint_speed").value)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self._arm.joint_names)
        # the arm service wants >= 2 points in increasing time AND the first point where the arm is now
        # (within 3 deg: "the arm is x deg from where the show's path starts"). It joins the points with straight
        # lines, so a smooth (minimum-jerk) path is sent as 26 points from t=0 (the start) to secs (the target).
        for k in range(26):
            u = k / 25.0
            frac = 10 * u**3 - 15 * u**4 + 6 * u**5
            pt = JointTrajectoryPoint()
            pt.positions = [s + frac * (t - s) for s, t in zip(start, target)]
            t_pt = u * secs
            pt.time_from_start = Duration(sec=int(t_pt), nanosec=int((t_pt % 1) * 1e9))
            goal.trajectory.points.append(pt)
        self.get_logger().info(f"{'[dry run] would send' if self.dry else 'sending'} {self._traj._action_name}: "
                               f"{[round(v, 4) for v in target]} in {secs:.1f} s")
        if not self.dry:
            status, result = self._run_goal(self._traj, goal, "move_arm_joints")
            if status != GOAL_SUCCEEDED or result.error_code != 0:
                raise Failed(f"move_arm_joints: status {status}, error {result.error_code} '{result.error_string}'")
        return self._reply(response, "Reached joint targets", {"seconds": round(secs, 2)})

    def _reset_arm(self, _request, response):
        code, message, _ = self._arm_command("ready", {}, "reset_arm (ready)")
        if code != 0:
            raise Failed(f"reset_arm: ready failed: {message}", code)
        code, message, _ = self._arm_command("open_gripper", {}, "reset_arm (open gripper)")
        if code != 0:
            raise Failed(f"reset_arm: at ready, but opening the gripper failed: {message}", code)
        return self._reply(response, "Arm at ready pose, gripper open")

    def _stop_arm(self, _request, response):
        with self._lock:
            handles = list(self._active.values())
        if self.dry:
            self.get_logger().info(f"[dry run] would cancel {len(handles)} goal(s)")
        else:
            for h in handles:
                self._wait(h.cancel_goal_async(), 5.0)
        return self._reply(response, "Arm stopped", {"cancelled_goals": len(handles)})

    def _gripper_open(self, _request, response):
        code, message, data = self._arm_command("open_gripper", {}, "gripper_open")
        if code != 0:
            raise Failed(f"gripper_open: {message}", code)
        return self._reply(response, "Gripper opened", {k: data[k] for k in ("position",) if k in data})

    def _gripper_close(self, _request, response):
        code, message, data = self._arm_command("close_gripper", {}, "gripper_close")
        # The arm service calls "shut on nothing" a failure; for ARCHITECT the gripper IS closed
        # (verify_grasp says whether something is held), so that is a success with holding=false.
        if code != 0 and not (data.get("holding") is False and "closed on nothing" in message):
            raise Failed(f"gripper_close: {message}", code)
        extra = {"holding": bool(data.get("holding", False))} if not self.dry else {}
        if "position" in data:
            extra["position"] = data["position"]
        return self._reply(response, "Gripper closed", extra)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ControlNode()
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
