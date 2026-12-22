"""Start all three ARCHITECT service nodes for opendubs.

    ros2 launch opendubs_robot_apis robot_apis.launch.py              # safe: dry run
    ros2 launch opendubs_robot_apis robot_apis.launch.py dry_run:=false   # LIVE, only with permission
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    dry_run = LaunchConfiguration("dry_run")
    return LaunchDescription([
        DeclareLaunchArgument("dry_run", default_value="true"),
        Node(package="opendubs_robot_apis", executable="proprioception_node", output="screen"),
        Node(
            package="opendubs_robot_apis",
            executable="control_node",
            output="screen",
            parameters=[{"dry_run": ParameterValue(dry_run, value_type=bool)}],
        ),
        Node(package="opendubs_robot_apis", executable="perception_node", output="screen"),
    ])
