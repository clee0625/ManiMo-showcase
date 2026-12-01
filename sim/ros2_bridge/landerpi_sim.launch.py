"""
landerpi_sim.launch.py - SIMULATION ONLY (ManiMo SPRINT5 copy of EC545 simulation/ros2_bridge, CJ 2026-12-01: the
bridge scripts are SPRINT3/code/ros2_bridge/ (same files), the URDF is SPRINT5/sim/urdf/; adds the /tf that SPRINT3's launch lacks): everything WSL needs next to Isaac Sim, in one terminal.

Starts:
  1. landerpi_sim_bridge.py   wheels + arm + gripper  (controller/cmd_vel, joint_controller, servo_controller
                              -> /joint_command; publishes controller_manager/joint_states)
  2. ms200_range filter       /isaac/scan_full -> /scan_raw   (imitates the MS200's 13.4 m hardware limit;
                              sim only, see sim_lidar_range.yaml)
  3. Hiwonder's lidar filter  /scan_raw -> /scan  (their peripherals/config/lidar_filters_config_ms200.yaml,
                              same as on the real robot)
  4. sim_kinematics_node.py   /kinematics/set_pose_target etc. (same service as Hiwonder's kinematics node, whose
                              IK is compiled for ARM and can't run in WSL)
  5. robot_state_publisher    /tf from Isaac Sim's /joint_states + the LanderPi URDF (SPRINT5/sim/urdf/
                              landerpi_mecanum_mass.urdf, the model the sim robot was imported from): base_footprint ...
                              depth_cam_link, as on the real robot (camera scripts need it)
  6. static TF                depth_cam_link -> depth_camera_link (camera optical frame, the frame_id the sim images
                              carry): rotation only, rpy (-90, 0, -90) deg = the same axes the sim camera is built with
                              in create_landerpi_sensor_graph.py (x = -Y, y = -Z, z = +X of the link)

Run (WSL terminal 2; Zenoh router running in terminal 1, Isaac Sim playing):
  source ~/hiwonder_msgs_ws/install/setup.bash
  cd <path to ManiMo-showcase>/sim/ros2_bridge
  ros2 launch ./landerpi_sim.launch.py
Ctrl+C stops all of them. Needs ros-jazzy-laser-filters (sudo apt install ros-jazzy-laser-filters).
"""
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, SetEnvironmentVariable
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))   # bridge scripts are in this folder
HIWONDER_LIDAR_FILTER = os.path.expanduser("~/LanderPi/src/peripherals/config/lidar_filters_config_ms200.yaml")
URDF = os.environ.get("LANDERPI_URDF", "")   # LanderPi URDF (Hiwonder's robot model, not in this repo)


def generate_launch_description():
    for f in (os.path.join(HERE, "landerpi_sim_bridge.py"), os.path.join(HERE, "sim_lidar_range.yaml"),
              os.path.join(HERE, "sim_kinematics_node.py"),
              HIWONDER_LIDAR_FILTER, URDF):
        if not os.path.exists(f):
            raise FileNotFoundError(f)
    return LaunchDescription([
        SetEnvironmentVariable("RUST_LOG", "off"),               # hides Zenoh clock-skew messages
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "landerpi_sim_bridge.py")],
                       name="landerpi_sim_bridge", output="screen"),
        Node(package="laser_filters", executable="scan_to_scan_filter_chain", name="ms200_range_sim",
             output="screen", parameters=[os.path.join(HERE, "sim_lidar_range.yaml")],
             remappings=[("scan", "/isaac/scan_full"), ("scan_filtered", "/scan_raw")]),
        Node(package="laser_filters", executable="scan_to_scan_filter_chain", name="lidar_filter",
             output="screen", parameters=[HIWONDER_LIDAR_FILTER],
             remappings=[("scan", "/scan_raw"), ("scan_filtered", "/scan")]),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "sim_kinematics_node.py")],
                       name="sim_kinematics", output="screen"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", name="robot_state_publisher",
             output="screen", parameters=[{"robot_description": open(URDF).read(), "use_sim_time": True}]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="depth_camera_optical_tf",
             output="screen", parameters=[{"use_sim_time": True}],
             arguments=["--x", "0", "--y", "0", "--z", "0", "--roll", "-1.5707963", "--pitch", "0",
                        "--yaw", "-1.5707963", "--frame-id", "depth_cam_link", "--child-frame-id", "depth_camera_link"]),
    ])
