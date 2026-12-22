"""Small helpers shared by all opendubs ARCHITECT service nodes.

Every ARCHITECT service uses one of two types from robot_api_interfaces:

    RobotQuery    no input            -> result_code + data (JSON string)
    RobotCommand  req (JSON string)   -> result_code + data (JSON string)

These helpers keep the JSON and result-code handling in one place.
"""

from __future__ import annotations

import json
import threading

from robot_api_interfaces.msg import ResultCode


def ok(response, data: dict):
    """Fill a successful response."""
    response.result_code.result_code = ResultCode.SUCCESS
    response.result_code.message = "ok"
    response.data = json.dumps(data)
    return response


def fail(response, message: str, code: int = ResultCode.FAILURE):
    """Fill a failed response with a readable message."""
    response.result_code.result_code = code
    response.result_code.message = message
    response.data = json.dumps({})
    return response


def parse_req(request) -> tuple[dict | None, str | None]:
    """Parse the JSON payload of a RobotCommand request.

    Returns (payload, None) on success or (None, error_message) on failure.
    """
    try:
        payload = json.loads(request.req) if request.req else {}
    except json.JSONDecodeError as exc:
        return None, f"request is not valid JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "request JSON must be an object"
    return payload, None


def call_service(client, request, timeout_sec: float = 30.0):
    """Call another ROS 2 service from inside a service callback.

    Works because every node here runs on a MultiThreadedExecutor with a
    ReentrantCallbackGroup, so the response can arrive while we wait.
    Returns the response, or None if the service is missing or too slow.
    """
    if not client.wait_for_service(timeout_sec=2.0):
        return None
    future = client.call_async(request)
    done = threading.Event()
    future.add_done_callback(lambda _f: done.set())
    if not done.wait(timeout_sec):
        return None
    return future.result()


def check_pose(pose) -> str | None:
    """Return an error message if ``pose`` is not a valid ARCHITECT pose dict.

    Expected shape:
        {"position": {"x", "y", "z"}, "orientation": {"x", "y", "z", "w"}}
    """
    if not isinstance(pose, dict):
        return "pose must be a dict"
    pos = pose.get("position")
    ori = pose.get("orientation")
    if not isinstance(pos, dict) or not all(k in pos for k in ("x", "y", "z")):
        return "pose.position needs x, y, z"
    if not isinstance(ori, dict) or not all(k in ori for k in ("x", "y", "z", "w")):
        return "pose.orientation needs x, y, z, w"
    return None
