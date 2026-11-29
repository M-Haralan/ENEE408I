"""Laptop side: Cartographer (SLAM + RViz) and the D* navigator.

dstar_nav runs mission-gated: it only drives while mission_manager (on the Jetson)
is in NAVIGATE mode, so it never fights fire_seek for /cmd_vel.

  ros2 launch final laptop.launch.py
  ros2 launch final laptop.launch.py use_rviz:=false monitor:=true

The laptop needs the same ROS_DOMAIN_ID (30) and RMW (rmw_cyclonedds_cpp) as the Jetson.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    arg = LaunchConfiguration
    cartographer = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('turtlebot3_cartographer'), 'launch', 'cartographer.launch.py')),
        launch_arguments={'use_sim_time': 'false', 'use_rviz': arg('use_rviz')}.items())
    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('monitor', default_value='false', description='also run dstar_monitor'),
        DeclareLaunchArgument('max_linear', default_value='0.08'),
        cartographer,
        Node(package='final', executable='dstar_nav', name='dstar_navigation', output='screen',
             parameters=[{'mission_gated': True, 'max_linear': arg('max_linear'),
                          'use_sim_time': False}]),
        Node(package='final', executable='dstar_monitor', name='dstar_cartographer', output='screen',
             condition=IfCondition(arg('monitor'))),
    ])
