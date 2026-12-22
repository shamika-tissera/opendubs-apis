"""Perception services for opendubs (Orbbec camera + Qwen on Ollama + Grounded-SAM2).

Services (formats follow the ARCHITECT opendubs service list):
    /robot/perception/get_vqa_response     RobotCommand {"prompt", "camera"}   -> {"data": {"answer": str}}
    /robot/perception/verify_grasp         RobotCommand {"object_name"}        -> {"data": {"grasped": bool, "reason": str}}
    /robot/perception/get_object_position  RobotCommand {"text_prompt"}        -> {"position_wrt_base_link": {x, y, z}}
    /robot/perception/detect_objects       RobotCommand {"text_prompt", "x_offset", "y_offset", "z_offset"}
                                               -> {"best_grasp": {"translation_wrt_base", "quaternion_wrt_base", "score", "width"}}
                                               Grounded-SAM2 mask -> object point cloud -> GraspGen server
                                               (graspgen_url, ~/graspgen/run_server.sh) -> best grasp as the
                                               OpenArm TCP pose (openarm_<side>_hand_tcp) in base_frame

Markers: ArUco (OpenCV 4.6 API). aruco_dictionary and marker_length_m MUST match the
printed markers; the distance scales directly with marker_length_m.

How get_object_position works:
    1. Keep the latest color image, depth image (aligned to color) and camera_info.
    2. Send color + depth (PNG, base64) and the text prompt to the Grounded-SAM2
       websocket server (sam2_url). It answers with a mask of the object.
    3. Back-project every mask pixel with valid depth to 3D in the camera frame
       (pinhole model) and take the median point (robust to edge pixels).
    4. Transform that point to base_frame with tf.

Nothing in this node moves the robot. It only reads images and asks servers.
"""

from __future__ import annotations

import base64
import os
import io
import json
import select
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import rclpy
import websocket  # websocket-client (python3-websocket)
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PointStamped, TransformStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
import tf2_geometry_msgs  # noqa: F401  (registers PointStamped with tf2)
from tf2_ros import Buffer, TransformListener

from robot_api_interfaces.msg import ResultCode
from robot_api_interfaces.srv import RobotCommand, RobotQuery

from .common import fail, ok, parse_req
from .robot_frames import LocalJointFrames


def _rotmat_to_quat(r: np.ndarray) -> tuple[float, float, float, float]:
    """3x3 rotation matrix -> quaternion (x, y, z, w)."""
    t = np.trace(r)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
        w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
        w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
        w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
    return float(x), float(y), float(z), float(w)


def _quat_to_rotmat(x, y, z, w) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _pose_dict(p: Pose) -> dict:
    return {
        "position": {"x": p.position.x, "y": p.position.y, "z": p.position.z},
        "orientation": {"x": p.orientation.x, "y": p.orientation.y, "z": p.orientation.z, "w": p.orientation.w},
    }


class PerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("opendubs_perception")

        # camera topics (depth must be aligned to color: same size, same frame)
        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/depth/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/color/camera_info")
        self.declare_parameter("scene_image_topic", "/camera/color/image_raw/compressed")
        self.declare_parameter("max_image_age_sec", 2.0)
        # frames
        # arm_mount = the arm model's frame, the one control and proprioception use (x fwd, y left, z up).
        # camera -> arm_mount is complete via the head joints (robot_frames.py); base_link needs lift_height_m.
        self.declare_parameter("base_frame", "arm_mount")
        self.declare_parameter("lift_height_m", -1.0)
        self.declare_parameter("tf_timeout_sec", 1.0)
        # measured camera mount (test/hand_eye_calib.py): head_tilt_link -> camera optical frame. Used instead of
        # the URDF's camera mount when the file exists; "" disables.
        self.declare_parameter("camera_calibration_file", os.path.expanduser("~/opendubs_ws/config/camera_calibration.yaml"))
        # Grounded-SAM2 server (~/grounded-sam-2-stretch-main/rst_ws_grounded_sam2_npz.py)
        self.declare_parameter("sam2_url", "ws://localhost:8766/get_object_mask")
        self.declare_parameter("sam2_timeout_sec", 60.0)
        self.declare_parameter(
            "sam2_overlay_path",
            "~/grounded-sam-2-stretch-main/outputs/grounded_sam2_local_demo/get_object_mask_overlay.jpg",
        )
        # depth filtering (meters)
        self.declare_parameter("min_depth_m", 0.1)
        self.declare_parameter("max_depth_m", 5.0)
        # GraspGen server (~/graspgen/run_server.sh; Robotiq 2F-140 model, NVIDIA research-only license)
        self.declare_parameter("graspgen_url", "ws://127.0.0.1:8768/grasp")
        self.declare_parameter("graspgen_timeout_sec", 60.0)
        self.declare_parameter("graspgen_num_grasps", 200)
        self.declare_parameter("graspgen_topk", 50)
        self.declare_parameter("grasp_max_points", 4096)       # object points sent (random subsample)
        # GraspGen gripper frame: +Z approach, +X closing, origin at the gripper base; TCP = depth along +Z.
        # openarm_<side>_hand_tcp (same frame on both arms): +Z approach, +Y closing (finger joints slide along the hand's y) -> Rz(-90 deg).
        self.declare_parameter("grasp_to_ee_rpy", [0.0, 0.0, -1.5707963267948966])
        self.declare_parameter("grasp_depth_offset_m", 0.0)    # + pushes the TCP further along the approach
        self.declare_parameter("max_grasp_width_m", 0.088)     # OpenArm: two fingers x 44 mm travel
        # reject approaches the arm cannot make (base_frame axes): from below, or from the far side back
        self.declare_parameter("max_approach_up", 0.5)         # approach . +z  (> this: coming from below)
        self.declare_parameter("min_approach_forward", -0.5)   # approach . +x  (< this: pointing back at the robot)
        # keep only grasps the `side` arm can reach (joint limits, arm_model.Reach): the grasp AND a pre-grasp
        # pre_grasp_m back along the approach, trying both 180-degree finger rolls. Needs base_frame arm_mount.
        self.declare_parameter("check_reach", True)
        self.declare_parameter("side", "right")                # the arm grasps are chosen for: right or left
        if self.get_parameter("side").value not in ("right", "left"):
            raise ValueError("side must be right or left")
        self.declare_parameter("pre_grasp_m", 0.10)
        self.declare_parameter("reach_joint_margin", 0.05)     # rad: refuse IK answers this close to a joint limit
        # ...and the arm service's OWN reach check (gafro reach.py: joint limits + SELF-COLLISION, the check
        # reach_pose refuses with), run offline in its python by tools/arm_reach_gate.py. Without it a grasp
        # can pass here and still be refused by move_arm_to_pose ("outside the arm's reach").
        self.declare_parameter("use_arm_service_gate", True)
        self.declare_parameter("gafro_setup", "/opt/gafro/setup.bash")
        self.declare_parameter("gate_script", os.path.expanduser("~/opendubs_ws/tools/arm_reach_gate.py"))
        # m, the arm service's --reach-clearance; NaN = read it from the running arm service (default 0)
        self.declare_parameter("gate_clearance_m", float("nan"))
        # ArUco markers (TODO: confirm dictionary and printed size with the lab)
        self.declare_parameter("aruco_dictionary", "DICT_4X4_50")
        self.declare_parameter("marker_length_m", 0.05)
        # VLM
        self.declare_parameter("ollama_url", "http://localhost:11434/api/generate")
        self.declare_parameter("vlm_model", "qwen2.5vl:7b")
        self.declare_parameter("vlm_timeout_sec", 120.0)

        self._lock = threading.Lock()
        self._latest: dict[str, tuple[bytes, float]] = {}  # camera -> (jpeg/png bytes, time)
        self._color: tuple[Image, float] | None = None
        self._depth: tuple[Image, float] | None = None
        self._info: CameraInfo | None = None
        self._bridge = CvBridge()
        self._calib = self._load_calibration()
        self._arm_q = None
        self.create_subscription(JointState, "/joint_states", self._on_arm_joints, 10)
        self._reach = None
        self._gate = None
        self._gate_lock = threading.Lock()
        threading.Thread(target=self._build_reach, daemon=True).start()
        if self.get_parameter("use_arm_service_gate").value:
            threading.Thread(target=self._start_gate, daemon=True).start()
        # what perception saw at its last call (mask, position, grasps) for Foxglove / rqt: latched, 1 image
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self._debug_pub = self.create_publisher(Image, "/robot/perception/debug_image", latched)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        group = ReentrantCallbackGroup()
        self._frames = LocalJointFrames(self, self._tf_buffer, self.get_parameter("lift_height_m").value, group)
        p = lambda name: self.get_parameter(name).value  # noqa: E731
        self.create_subscription(
            CompressedImage, p("scene_image_topic"),
            lambda msg: self._on_image("scene", msg), qos_profile_sensor_data, callback_group=group,
        )
        self.create_subscription(Image, p("color_topic"), self._on_color, qos_profile_sensor_data, callback_group=group)
        self.create_subscription(Image, p("depth_topic"), self._on_depth, qos_profile_sensor_data, callback_group=group)
        self.create_subscription(CameraInfo, p("camera_info_topic"), self._on_info, qos_profile_sensor_data, callback_group=group)

        prefix = "/robot/perception"
        self.create_service(RobotCommand, f"{prefix}/get_vqa_response", self._get_vqa, callback_group=group)
        self.create_service(RobotCommand, f"{prefix}/verify_grasp", self._verify_grasp, callback_group=group)
        self.create_service(RobotCommand, f"{prefix}/detect_objects", self._detect_objects, callback_group=group)
        self.create_service(RobotCommand, f"{prefix}/get_object_position", self._get_object_position, callback_group=group)

        self.get_logger().info(
            f"Perception services ready under /robot/perception/ "
            f"(color={p('color_topic')}, depth={p('depth_topic')}, base_frame={p('base_frame')}, sam2={p('sam2_url')})"
        )

    # ---------------- camera ----------------

    def _on_image(self, camera: str, msg: CompressedImage) -> None:
        with self._lock:
            self._latest[camera] = (bytes(msg.data), time.monotonic())

    def _on_color(self, msg: Image) -> None:
        with self._lock:
            self._color = (msg, time.monotonic())

    def _on_depth(self, msg: Image) -> None:
        with self._lock:
            self._depth = (msg, time.monotonic())

    def _on_info(self, msg: CameraInfo) -> None:
        with self._lock:
            self._info = msg

    def _get_image(self, camera: str) -> tuple[bytes | None, str]:
        with self._lock:
            item = self._latest.get(camera)
            color = self._color
        max_age = self.get_parameter("max_image_age_sec").value
        fresh = item is not None and time.monotonic() - item[1] <= max_age
        if not fresh and camera == "scene" and color is not None and time.monotonic() - color[1] <= max_age:
            # the driver's /compressed topic can be idle: encode the raw colour image instead
            bgr = self._bridge.imgmsg_to_cv2(color[0], desired_encoding="bgr8")
            return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes(), ""
        if item is None:
            return None, f"no image received yet from camera '{camera}'"
        data, stamp = item
        age = time.monotonic() - stamp
        if age > self.get_parameter("max_image_age_sec").value:
            return None, f"latest '{camera}' image is {age:.1f}s old (camera stopped?)"
        return data, ""

    def _get_rgbd(self, need_depth: bool = True):
        """Return (color_msg, depth_msg, info, error)."""
        with self._lock:
            color, depth, info = self._color, self._depth, self._info
        max_age = self.get_parameter("max_image_age_sec").value
        now = time.monotonic()
        needed = (("color", color), ("depth", depth)) if need_depth else (("color", color),)
        for name, item in needed:
            if item is None:
                return None, None, None, f"no {name} image received yet"
            if now - item[1] > max_age:
                return None, None, None, f"latest {name} image is {now - item[1]:.1f}s old (camera stopped?)"
        if info is None:
            return None, None, None, "no camera_info received yet"
        return color[0], (depth[0] if depth else None), info, ""

    # ---------------- VLM ----------------

    def _ask_vlm(self, prompt: str, image: bytes) -> str:
        body = json.dumps({
            "model": self.get_parameter("vlm_model").value,
            "prompt": prompt,
            "images": [base64.b64encode(image).decode("ascii")],
            "stream": False,
        }).encode("utf-8")
        req = urllib.request.Request(
            self.get_parameter("ollama_url").value,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        timeout = self.get_parameter("vlm_timeout_sec").value
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response", "").strip()

    def _vqa(self, prompt: str, camera: str) -> tuple[str | None, str, int]:
        """Return (answer, error_message, result_code)."""
        image, err = self._get_image(camera)
        if image is None:
            return None, err, ResultCode.SERVICE_NOT_RUNNING
        try:
            return self._ask_vlm(prompt, image), "", ResultCode.SUCCESS
        except urllib.error.URLError as exc:
            return None, f"cannot reach Ollama: {exc}", ResultCode.SERVICE_NOT_RUNNING
        except TimeoutError:
            return None, "Ollama took too long", ResultCode.TIMEOUT
        except Exception as exc:
            return None, f"VLM error: {exc}", ResultCode.FAILURE

    # ---------------- SAM2 + depth ----------------

    def _depth_to_mm_u16(self, depth_msg: Image) -> np.ndarray:
        depth = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        if depth.dtype == np.uint16:  # 16UC1 is millimeters (ROS convention)
            return depth
        # 32FC1 is meters
        d = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(d * 1000.0, 0, 65535).astype(np.uint16)

    def _segment(self, text_prompt: str):
        """Run Grounded-SAM2 on the latest RGB-D frame.

        Returns (result dict, error, result_code). result has mask, depth_mm, info, frame_id, meta.
        """
        color_msg, depth_msg, info, err = self._get_rgbd()
        if err:
            return None, err, ResultCode.SERVICE_NOT_RUNNING
        bgr = self._bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
        depth_mm = self._depth_to_mm_u16(depth_msg)
        if bgr.shape[:2] != depth_mm.shape[:2]:
            return None, (
                f"color {bgr.shape[1]}x{bgr.shape[0]} and depth {depth_mm.shape[1]}x{depth_mm.shape[0]} "
                "differ: depth must be aligned to color"
            ), ResultCode.FAILURE

        k = info.k
        fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
        payload = {
            "text_prompt": text_prompt,
            "rgb": base64.b64encode(cv2.imencode(".png", bgr)[1].tobytes()).decode("ascii"),
            "depth": base64.b64encode(cv2.imencode(".png", depth_mm)[1].tobytes()).decode("ascii"),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "depth_scale": 0.001,
        }
        # camera->base rotation: stored in the SAM2 NPZ (grasp servers can use it to know where "up" is)
        tf, _ = self._lookup_to_base(color_msg.header.frame_id)
        if tf is not None:
            r = tf.transform.rotation
            payload["cam_to_base_quat"] = [r.x, r.y, r.z, r.w]
        url = self.get_parameter("sam2_url").value
        timeout = self.get_parameter("sam2_timeout_sec").value
        try:
            ws = websocket.create_connection(url, timeout=timeout)
            try:
                ws.send(json.dumps(payload))
                reply = json.loads(ws.recv())
            finally:
                ws.close()
        except (ConnectionError, OSError, websocket.WebSocketException) as exc:
            if isinstance(exc, websocket.WebSocketTimeoutException) or isinstance(exc, TimeoutError):
                return None, f"SAM2 server took longer than {timeout:.0f}s", ResultCode.TIMEOUT
            return None, f"cannot reach SAM2 server at {url}: {exc}", ResultCode.SERVICE_NOT_RUNNING
        except json.JSONDecodeError as exc:
            return None, f"SAM2 server sent invalid JSON: {exc}", ResultCode.FAILURE

        if reply.get("status") != "success":
            return None, f"SAM2: {reply.get('message', 'unknown error')}", ResultCode.FAILURE
        try:
            npz = np.load(io.BytesIO(base64.b64decode(reply["npz_base64"])))
            mask = npz["mask"].astype(bool)
        except Exception as exc:
            return None, f"cannot decode SAM2 mask: {exc}", ResultCode.FAILURE

        meta = {
            "label": (reply.get("detected_labels") or [""])[0],
            "confidence": (reply.get("confidences") or [None])[0],
            "num_detections": reply.get("num_detections"),
            "mask_pixels": reply.get("mask_pixels"),
        }
        return {
            "mask": mask, "depth_mm": depth_mm, "fx": fx, "fy": fy, "cx": cx, "cy": cy, "bgr": bgr,
            "frame_id": color_msg.header.frame_id, "meta": meta, "npz_base64": reply["npz_base64"],
        }, "", ResultCode.SUCCESS

    def _mask_center_camera(self, seg: dict):
        """Median 3D point (meters, camera optical frame) of the masked pixels with valid depth."""
        z = seg["depth_mm"].astype(np.float32) / 1000.0
        valid = seg["mask"] & (z > self.get_parameter("min_depth_m").value) & (z < self.get_parameter("max_depth_m").value)
        n = int(valid.sum())
        if n == 0:
            return None, 0
        v, u = np.nonzero(valid)
        zz = z[v, u]
        xs = (u - seg["cx"]) * zz / seg["fx"]
        ys = (v - seg["cy"]) * zz / seg["fy"]
        return (float(np.median(xs)), float(np.median(ys)), float(np.median(zz))), n

    def _publish_debug(self, seg: dict, lines: list[str], centre_cam=None, grasps=(), best=None, width=None):
        """Draw what perception saw on the camera image and publish it on /robot/perception/debug_image.

        green = SAM2 mask, yellow dot = object position, small dots = every GraspGen TCP (grey: rejected or
        not chosen), chosen grasp: blue arrow = approach (last 8 cm), red bar = where the fingers close."""
        try:
            img = seg["bgr"].copy()
            m = seg["mask"]
            img[m] = (0.55 * img[m] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 200, 0), 2)
            fx, fy, cx, cy = seg["fx"], seg["fy"], seg["cx"], seg["cy"]

            def px(p):
                return (int(round(fx * p[0] / p[2] + cx)), int(round(fy * p[1] / p[2] + cy))) if p[2] > 0.05 else None

            for i, t in enumerate(grasps):
                q = px(t[:3, 3])
                if q and i != best:
                    cv2.circle(img, q, 3, (160, 160, 160), -1)
            if best is not None:
                t = grasps[best]
                tcp, z, x = t[:3, 3], t[:3, 2], t[:3, 0]
                a, b = px(tcp - 0.08 * z), px(tcp)
                half = 0.5 * (width if width else 0.04)
                f1, f2 = px(tcp - half * x), px(tcp + half * x)
                if a and b:
                    cv2.arrowedLine(img, a, b, (255, 80, 0), 3, tipLength=0.25)
                if f1 and f2:
                    cv2.line(img, f1, f2, (0, 0, 255), 4)
                if b:
                    cv2.circle(img, b, 6, (255, 80, 0), -1)
            if centre_cam is not None:
                q = px(centre_cam)
                if q:
                    cv2.circle(img, q, 8, (0, 255, 255), -1)
                    cv2.circle(img, q, 8, (0, 0, 0), 2)
            for k, line in enumerate(lines):
                y = 30 + 30 * k
                cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            msg = self._bridge.cv2_to_imgmsg(img, encoding="bgr8")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = seg["frame_id"]
            self._debug_pub.publish(msg)
        except Exception as exc:  # noqa: BLE001 -- a picture must never break a service
            self.get_logger().warn(f"debug image failed: {exc}")

    def _mask_points_camera(self, seg: dict) -> np.ndarray:
        """All masked pixels with valid depth, back-projected: (N, 3) metres, camera optical frame."""
        z = seg["depth_mm"].astype(np.float32) / 1000.0
        valid = seg["mask"] & (z > self.get_parameter("min_depth_m").value) & (z < self.get_parameter("max_depth_m").value)
        v, u = np.nonzero(valid)
        zz = z[v, u]
        return np.stack([(u - seg["cx"]) * zz / seg["fx"], (v - seg["cy"]) * zz / seg["fy"], zz], axis=1)

    @staticmethod
    def _grasp_width(pts: np.ndarray, tcp: np.ndarray):
        """Object extent between the fingers (GraspGen +X), metres; None if no points there.

        Counts points in the space the finger pads sweep: 2 cm either side across the pads (y), and from 5 cm
        behind the TCP (towards the hand) to 2 cm past it (z). A single camera view only sees the object's
        near surface, which sits behind a TCP placed at the object's middle."""
        local = (pts - tcp[:3, 3]) @ tcp[:3, :3]
        near = local[(local[:, 2] > -0.05) & (local[:, 2] < 0.02) & (np.abs(local[:, 1]) < 0.02)]
        if len(near) < 10:
            return None
        return float(np.percentile(near[:, 0], 98) - np.percentile(near[:, 0], 2))

    def _on_arm_joints(self, msg: JointState) -> None:
        d = dict(zip(msg.name, msg.position))
        names = [f"openarm_{self.get_parameter('side').value}_joint{i}" for i in range(1, 8)]
        if all(n in d for n in names):
            self._arm_q = [float(d[n]) for n in names]

    def _build_reach(self) -> None:
        try:
            from .arm_model import ArmModel, Reach
            t0 = time.monotonic()
            self._reach = Reach(ArmModel(self.get_parameter("side").value))
            self.get_logger().info(f"reach check ready for the {self._reach.arm.side} arm ({time.monotonic() - t0:.1f} s)")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"reach check unavailable: {exc}")

    @staticmethod
    def _service_clearance(side: str) -> float:
        """--reach-clearance of the running arm service for `side` (its command line), else reach.py's 0."""
        for pid in os.listdir("/proc"):
            if not pid.isdigit():
                continue
            try:
                args = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0")
            except OSError:
                continue
            if any(a.endswith("arm_service.py") for a in args) and "--side" in args and \
                    args[args.index("--side") + 1:args.index("--side") + 2] == [side]:
                if "--reach-clearance" in args:
                    return float(args[args.index("--reach-clearance") + 1])
                return 0.0
        return 0.0

    def _start_gate(self) -> None:
        side = self.get_parameter("side").value
        clearance = self.get_parameter("gate_clearance_m").value
        if clearance != clearance:                                     # NaN: as the running service
            clearance = self._service_clearance(side)
        cmd = (f"source {self.get_parameter('gafro_setup').value} >/dev/null 2>&1; "
               f"exec python -u {self.get_parameter('gate_script').value} {side} {clearance}")
        try:
            proc = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, text=True, bufsize=1)
            ready = json.loads(proc.stdout.readline() or "{}")
            if not ready.get("ready"):
                raise RuntimeError(f"gate did not start: {ready}")
            self._gate = proc
            self.get_logger().info(f"arm service reach gate ready: {side} arm, clearance {clearance:g} m, "
                                   f"{ready.get('solver')}")
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"arm service reach gate unavailable ({exc}): grasps are checked for joint "
                                    "limits only, and move_arm_to_pose may still refuse them")

    def _gate_check(self, poses):
        """The arm service's reach answer for each 4x4 pose, or None if the gate is not running."""
        if self._gate is None:
            return None
        with self._gate_lock:
            try:
                self._gate.stdin.write(json.dumps({"poses": [np.asarray(p).reshape(-1).tolist() for p in poses]}) + "\n")
                self._gate.stdin.flush()
                if not select.select([self._gate.stdout], [], [], 10.0)[0]:
                    raise RuntimeError("no answer in 10 s")
                reply = json.loads(self._gate.stdout.readline())
                return reply["reachable"]
            except Exception as exc:  # noqa: BLE001
                self.get_logger().error(f"arm service reach gate failed ({exc}); restarting it")
                self._gate = None
                threading.Thread(target=self._start_gate, daemon=True).start()
                return None

    def _reachable_orientation(self, g_base: np.ndarray, r_ee: np.ndarray):
        """OpenArm TCP rotation (r_ee or rolled 180 deg) whose grasp and pre-grasp both have IK (joint
        limits, with margin) AND pass the arm service's own reach check (self-collision), else None."""
        pre = self.get_parameter("pre_grasp_m").value
        flip = np.diag([-1.0, -1.0, 1.0])                              # 180 deg about the approach (z)
        margin = self.get_parameter("reach_joint_margin").value
        for r in (r_ee, r_ee @ flip):
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = r, g_base[:3, 3]
            t_pre = t.copy()
            t_pre[:3, 3] = g_base[:3, 3] - pre * r[:, 2]
            gate = self._gate_check([t, t_pre])
            if gate is not None and not all(gate):
                continue
            q = self._reach.ik(t, prefer=self._arm_q)
            if q is None or self._reach.arm.limit_violations(q, margin):
                continue
            q_pre = self._reach.ik(t_pre, prefer=q)
            if q_pre is not None and not self._reach.arm.limit_violations(q_pre, margin):
                return r
        return None

    def _load_calibration(self):
        path = self.get_parameter("camera_calibration_file").value
        if not path or not os.path.exists(path):
            self.get_logger().warn(f"no camera calibration ({path or 'disabled'}): using the URDF camera mount, "
                                   "which was measured ~12 cm off at the gripper. Run test/hand_eye_calib.py")
            return None
        try:
            import yaml
            c = yaml.safe_load(open(path))
            m = np.eye(4)
            m[:3, :3] = _quat_to_rotmat(*c["quaternion_xyzw"])
            m[:3, 3] = c["translation"]
            self.get_logger().info(f"camera calibration {path}: {c['parent_frame']} -> {c['camera_frame']}, "
                                   f"RMS {c.get('rms_mm', '?'):.1f} mm, {c.get('samples')} samples, {c.get('date')}")
            return {"parent": c["parent_frame"], "camera": c["camera_frame"], "mat": m}
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"cannot read camera calibration {path}: {exc}; using the URDF")
            return None

    def _lookup_to_base(self, frame_id: str):
        """Return (transform camera->base, error). With a calibration: base <- head (live neck) <- measured camera."""
        base = self.get_parameter("base_frame").value
        if self._calib is not None and frame_id == self._calib["camera"]:
            try:
                head = self._tf_buffer.lookup_transform(
                    base, self._calib["parent"], Time(),
                    timeout=Duration(seconds=self.get_parameter("tf_timeout_sec").value))
            except Exception as exc:
                return None, f"no tf from '{self._calib['parent']}' to '{base}': {exc}"
            r, t = head.transform.rotation, head.transform.translation
            hm = np.eye(4)
            hm[:3, :3] = _quat_to_rotmat(r.x, r.y, r.z, r.w)
            hm[:3, 3] = [t.x, t.y, t.z]
            m = hm @ self._calib["mat"]
            out = TransformStamped()
            out.header = head.header
            out.header.frame_id, out.child_frame_id = base, frame_id
            out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = (float(v) for v in m[:3, 3])
            qx, qy, qz, qw = _rotmat_to_quat(m[:3, :3])
            out.transform.rotation.x, out.transform.rotation.y, out.transform.rotation.z, out.transform.rotation.w = qx, qy, qz, qw
            return out, ""
        try:
            tf = self._tf_buffer.lookup_transform(
                base, frame_id, Time(),
                timeout=Duration(seconds=self.get_parameter("tf_timeout_sec").value),
            )
        except Exception as exc:
            return None, f"no tf from '{frame_id}' to '{base}': {exc}"
        return tf, ""

    def _to_base(self, xyz, frame_id: str):
        tf, err = self._lookup_to_base(frame_id)
        if tf is None:
            return None, err
        pt = PointStamped()
        pt.header.frame_id = frame_id
        pt.point.x, pt.point.y, pt.point.z = xyz
        out = tf2_geometry_msgs.do_transform_point(pt, tf)
        return (out.point.x, out.point.y, out.point.z), ""

   

    # ---------------- services ----------------

    def _get_vqa(self, request, response):
        payload, err = parse_req(request)
        if err:
            return fail(response, err, ResultCode.INVALID_INPUT)
        prompt = payload.get("prompt")
        camera = payload.get("camera", "scene")
        if not prompt:
            return fail(response, "need a 'prompt'", ResultCode.INVALID_INPUT)
        answer, err, code = self._vqa(prompt, camera)
        if answer is None:
            return fail(response, err, code)
        return ok(response, {"data": {"answer": answer}})

    def _verify_grasp(self, request, response):
        payload, err = parse_req(request)
        if err:
            return fail(response, err, ResultCode.INVALID_INPUT)
        name = payload.get("object_name")
        if not name:
            return fail(response, "need an 'object_name'", ResultCode.INVALID_INPUT)
        prompt = (
            f"Look at the robot's gripper. Is it currently holding the {name}? "
            "Start your answer with 'yes' or 'no', then give a one-sentence reason."
        )
        answer, err, code = self._vqa(prompt, "scene")
        if answer is None:
            return fail(response, err, code)
        grasped = answer.lower().lstrip(" *\"'").startswith("yes")
        return ok(response, {"data": {"grasped": grasped, "reason": answer}})

    def _text_prompt(self, request):
        payload, err = parse_req(request)
        if err:
            return None, err
        text = payload.get("text_prompt") or payload.get("object_name")
        if not isinstance(text, str) or not text.strip():
            return None, "need a 'text_prompt' (object name, e.g. \"red cup\")"
        return text.strip(), ""

    def _get_object_position(self, request, response):
        text, err = self._text_prompt(request)
        if err:
            return fail(response, err, ResultCode.INVALID_INPUT)
        seg, err, code = self._segment(text)
        if seg is None:
            return fail(response, err, code)
        center, n = self._mask_center_camera(seg)
        if center is None:
            return fail(response, f"'{text}' found but no valid depth inside its mask", ResultCode.FAILURE)
        base_xyz, err = self._to_base(center, seg["frame_id"])
        if base_xyz is None:
            return fail(response, err, ResultCode.FAILURE)
        x, y, z = (round(c, 4) for c in base_xyz)
        meta = seg["meta"]
        self.get_logger().info(
            f"get_object_position '{text}': base=({x}, {y}, {z}) cam={tuple(round(c, 4) for c in center)} "
            f"label={meta['label']} conf={meta['confidence']} detections={meta['num_detections']} depth_px={n}"
        )
        frame = self.get_parameter("base_frame").value
        self._publish_debug(seg, [f"get_object_position '{text}'  (SAM2 conf {meta['confidence']})",
                                  f"{frame}: x={x:.3f} y={y:.3f} z={z:.3f} m"], centre_cam=center)
        response = ok(response, {"position_wrt_base_link": {"x": x, "y": y, "z": z}})
        response.result_code.message = f"Found {text}"
        return response

    def _detect_objects(self, request, response):
        text, err = self._text_prompt(request)
        if err:
            return fail(response, err, ResultCode.INVALID_INPUT)
        payload, _ = parse_req(request)
        try:
            offsets = [float(payload.get(k, 0.0)) for k in ("x_offset", "y_offset", "z_offset")]
        except (TypeError, ValueError):
            return fail(response, "x_offset, y_offset, z_offset must be numbers (metres)", ResultCode.INVALID_INPUT)
        url = self.get_parameter("graspgen_url").value
        if not url:
            return fail(response, "graspgen_url is empty (no grasp server configured)", ResultCode.SERVICE_NOT_RUNNING)

        # 1. object mask from Grounded-SAM2 -> object point cloud (camera optical frame, metres)
        seg, err, code = self._segment(text)
        if seg is None:
            return fail(response, err, code)
        pts = self._mask_points_camera(seg)
        if len(pts) < 50:
            return fail(response, f"only {len(pts)} depth points on '{text}' (too far, too dark, or no depth)")
        max_pts = int(self.get_parameter("grasp_max_points").value)
        if len(pts) > max_pts:
            pts = pts[np.random.default_rng(0).choice(len(pts), max_pts, replace=False)]

        # 2. grasps from GraspGen, in the camera frame
        timeout = self.get_parameter("graspgen_timeout_sec").value
        try:
            ws = websocket.create_connection(url, timeout=timeout)
            try:
                ws.send(json.dumps({
                    "points_b64": base64.b64encode(pts.astype("<f4").tobytes()).decode("ascii"),
                    "num_grasps": int(self.get_parameter("graspgen_num_grasps").value),
                    "topk": int(self.get_parameter("graspgen_topk").value),
                    "threshold": -1.0,
                }))
                reply = json.loads(ws.recv())
            finally:
                ws.close()
        except (websocket.WebSocketTimeoutException, TimeoutError):
            return fail(response, f"GraspGen server took longer than {timeout:.0f}s", ResultCode.TIMEOUT)
        except (ConnectionError, OSError, websocket.WebSocketException) as exc:
            return fail(response, f"cannot reach GraspGen server at {url} (bash ~/graspgen/run_server.sh): {exc}",
                        ResultCode.SERVICE_NOT_RUNNING)
        except json.JSONDecodeError as exc:
            return fail(response, f"GraspGen server sent invalid JSON: {exc}", ResultCode.FAILURE)
        if reply.get("status") != "success":
            return fail(response, f"GraspGen: {reply.get('message', 'unknown error')}", ResultCode.FAILURE)
        try:
            grasps = np.array(reply["grasps"], dtype=np.float64).reshape(-1, 4, 4)
            conf = np.array(reply["confidences"], dtype=np.float64).reshape(-1)
            depth = float(reply["gripper"]["depth"]) + float(self.get_parameter("grasp_depth_offset_m").value)
        except (KeyError, TypeError, ValueError) as exc:
            return fail(response, f"unexpected GraspGen reply: {exc}", ResultCode.FAILURE)
        if len(grasps) == 0:
            return fail(response, f"GraspGen found no grasp on '{text}'")

        # 3. camera -> base_frame; GraspGen gripper frame -> OpenArm TCP
        tf, err = self._lookup_to_base(seg["frame_id"])
        if tf is None:
            return fail(response, err, ResultCode.FAILURE)
        r, t = tf.transform.rotation, tf.transform.translation
        cam_to_base = np.eye(4)
        cam_to_base[:3, :3] = _quat_to_rotmat(r.x, r.y, r.z, r.w)
        cam_to_base[:3, 3] = [t.x, t.y, t.z]
        roll, pitch, yaw = (float(a) for a in self.get_parameter("grasp_to_ee_rpy").value)
        r_fix = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0] @ cv2.Rodrigues(np.array([0.0, pitch, 0.0]))[0] \
            @ cv2.Rodrigues(np.array([roll, 0.0, 0.0]))[0]
        tcp_off = np.eye(4)
        tcp_off[2, 3] = depth

        max_w = self.get_parameter("max_grasp_width_m").value
        up_max = self.get_parameter("max_approach_up").value
        fwd_min = self.get_parameter("min_approach_forward").value
        best, why = None, {"too_wide": 0, "from_below": 0, "from_behind": 0, "unreachable": 0}
        check = bool(self.get_parameter("check_reach").value)
        if check and self.get_parameter("base_frame").value != "arm_mount":
            self.get_logger().warn("check_reach needs base_frame arm_mount: skipping the reach check")
            check = False
        if check and self._reach is None:
            return fail(response, "the reach check is still loading (about 30 s after start): try again",
                        ResultCode.SERVICE_NOT_RUNNING)
        tcps_cam = [g @ tcp_off for g in grasps]
        best_i = None
        for i, (g_cam, c) in enumerate(zip(grasps, conf)):          # best confidence first
            tcp_cam = tcps_cam[i]
            width = self._grasp_width(pts, tcp_cam)
            g_base = cam_to_base @ tcp_cam
            approach = g_base[:3, 2]
            if width is not None and width > max_w:
                why["too_wide"] += 1
                continue
            if approach[2] > up_max:
                why["from_below"] += 1
                continue
            if approach[0] < fwd_min:
                why["from_behind"] += 1
                continue
            r_ee = g_base[:3, :3] @ r_fix
            if check:
                r_ee = self._reachable_orientation(g_base, r_ee)
                if r_ee is None:
                    why["unreachable"] += 1
                    continue
            best, best_i = (g_base, float(c), width, r_ee), i
            break
        frame = self.get_parameter("base_frame").value
        if best is None:
            self._publish_debug(seg, [f"detect_objects '{text}': {len(grasps)} grasps, NONE usable",
                                      f"rejected {why}"], grasps=tcps_cam)
            return fail(response, f"none of the {len(grasps)} GraspGen grasps on '{text}' suits the OpenArm "
                                  f"(rejected: {why})")
        g_base, score, width, r_ee = best
        xyz = (g_base[:3, 3] + np.array(offsets)).tolist()
        qx, qy, qz, qw = _rotmat_to_quat(r_ee)
        self.get_logger().info(
            f"detect_objects '{text}': {len(pts)} points, {len(grasps)} grasps in {reply.get('seconds')} s; "
            f"best conf={score:.3f} tcp={np.round(xyz, 4).tolist()} approach={np.round(g_base[:3, 2], 2).tolist()} "
            f"width={width} rejected={why}"
        )
        self._publish_debug(seg, [
            f"detect_objects '{text}': {len(grasps)} grasps, best conf {score:.2f}, rejected {sum(why.values())}",
            f"TCP {frame}: x={xyz[0]:.3f} y={xyz[1]:.3f} z={xyz[2]:.3f} m  width "
            + (f"{width * 100:.1f} cm" if width is not None else "?"),
            "blue = approach, red = fingers, grey = other grasps"], grasps=tcps_cam, best=best_i, width=width)
        response = ok(response, {"best_grasp": {
            "translation_wrt_base": [round(v, 4) for v in xyz],
            "quaternion_wrt_base": {"x": round(qx, 6), "y": round(qy, 6), "z": round(qz, 6), "w": round(qw, 6)},
            "score": round(score, 4),
            "width": round(width, 4) if width is not None else None,
        }, "frame": self.get_parameter("base_frame").value})
        response.result_code.message = f"Detected {text}"
        return response


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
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
