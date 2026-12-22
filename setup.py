from glob import glob

from setuptools import find_packages, setup

package_name = "opendubs_robot_apis"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Shamika Tissera",
    maintainer_email="shamikat@uw.edu",
    description="ARCHITECT robot API as ROS 2 services for opendubs.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "proprioception_node = opendubs_robot_apis.proprioception_node:main",
            "control_node = opendubs_robot_apis.control_node:main",
            "perception_node = opendubs_robot_apis.perception_node:main",
        ],
    },
)
