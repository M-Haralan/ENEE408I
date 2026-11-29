"""Robot side, run INSIDE the ros_bridge container on the Jetson.

Starts: TurtleBot3 bringup (optional), alarm_node, water_pump_node, fire_seek,
mission_manager. fire_detector.py is NOT started here: it runs on the Jetson host OS
(see scripts/start_jetson.sh, which starts both).

  ros2 launch final jetson.launch.py
  ros2 launch final jetson.launch.py bringup:=false     # bringup already running

Mission: idle until the alarm, then for each of `fires` fire reports (on /fire_reports,
from the watchtowers or published by hand) D* drives there and fire_seek handles it;
finally D* drives back to the start pose. See mission_manager_node.py.

Requires both workspaces sourced: /ros_ws/turtlebot3_ws then /ros_ws/ENEE408I.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = get_package_share_directory('final')
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument('bringup', default_value='true', description='start turtlebot3_bringup robot.launch.py'),
        DeclareLaunchArgument('fires', default_value='2', description='fires to visit before returning'),
        DeclareLaunchArgument('return_home', default_value='true'),
        DeclareLaunchArgument('report_topic', default_value='/fire_reports'),
        DeclareLaunchArgument('alarm_template', default_value=os.path.join(share, 'alarm_template.npz')),
        DeclareLaunchArgument('mic_name', default_value='C270', description='part of the microphone name'),
        DeclareLaunchArgument('pump_pin', default_value='12', description='BOARD pin of the pump MOSFET'),
        DeclareLaunchArgument('forward_speed', default_value='0.06'),
        DeclareLaunchArgument('navigate_timeout', default_value='180.0',
                              description='s; give up reaching a fire and move on (0 = never)'),
        DeclareLaunchArgument('search_timeout', default_value='60.0',
                              description='s of spinning without seeing fire before moving on (0 = never)'),
    ]

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('turtlebot3_bringup'), 'launch', 'robot.launch.py'])),
        condition=IfCondition(arg('bringup')))

    nodes = [
        Node(package='final', executable='mission_manager', name='mission_manager', output='screen',
             parameters=[{'fires_to_visit': arg('fires'), 'return_home': arg('return_home'),
                          'report_topic': arg('report_topic'),
                          'navigate_timeout_s': arg('navigate_timeout')}]),
        Node(package='final', executable='alarm_node', name='alarm_detector', output='screen',
             parameters=[{'template': arg('alarm_template'), 'device_name': arg('mic_name')}]),
        Node(package='final', executable='water_pump_node', name='water_pump', output='screen',
             parameters=[{'pin': arg('pump_pin')}]),
        Node(package='final', executable='fire_seek', name='fire_seek', output='screen',
             # One fire per SEEK phase; mission_manager counts the fires.
             parameters=[{'mission_gated': True, 'max_fires': 1,
                          'forward_speed': arg('forward_speed'),
                          'search_timeout_s': arg('search_timeout')}]),
    ]
    return LaunchDescription(args + [bringup] + nodes)
