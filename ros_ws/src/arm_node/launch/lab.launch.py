import os
import subprocess

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, RegisterEventHandler
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

PORT = "/dev/ttyUSB0"


def real_arm(context):
    # ROBOTIS' hardware.launch.py (base.launch.py), but with the lab gripper's own motor range in the robot
    # description (arm_node/gripper.py): ROBOTIS' launch has no way to pass it in
    from arm_node.gripper import patch
    xacro = os.path.join(get_package_share_directory("open_manipulator_x_description"), "urdf",
                         "open_manipulator_x_robot.urdf.xacro")
    urdf = patch(subprocess.run(["xacro", xacro, "prefix:=", "use_sim:=false", "use_fake_hardware:=false",
                                 "fake_sensor_commands:=false", f"port_name:={PORT}"],
                                check=True, capture_output=True, text=True).stdout)
    controllers = os.path.join(get_package_share_directory("open_manipulator_x_bringup"), "config",
                               "hardware_controller_manager.yaml")

    def spawner(*args):
        return Node(package="controller_manager", executable="spawner", arguments=list(args), output="screen")
    broadcaster = spawner("joint_state_broadcaster", "--controller-manager", "/controller_manager")
    return [
        Node(package="controller_manager", executable="ros2_control_node",
             parameters=[{"robot_description": urdf}, controllers], output="both"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": urdf, "use_sim_time": False}], output="screen"),
        broadcaster,
        RegisterEventHandler(OnProcessExit(target_action=broadcaster,
                                           on_exit=[spawner("arm_controller"), spawner("gripper_controller")])),
    ]


def generate_launch_description():
    fake = LaunchConfiguration("fake")
    bringup = FindPackageShare("open_manipulator_x_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("fake", default_value="false", description="simulated joints instead of the arm"),
        OpaqueFunction(function=real_arm, condition=UnlessCondition(fake)),
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(PathJoinSubstitution([bringup, "launch", "fake.launch.py"])),
            # without use_sim:=false the fake bringup waits for Gazebo and starts no controller manager
            launch_arguments={"start_rviz": "false", "use_sim": "false"}.items(),
            condition=IfCondition(fake)),
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare("rosbridge_server"), "launch", "rosbridge_websocket_launch.xml"])),
            # this machine only: rosbridge has no authentication, anyone who reaches it drives the arm
            launch_arguments={"address": "127.0.0.1"}.items()),
        Node(package="arm_node", executable="arm_node", output="screen"),
    ])
