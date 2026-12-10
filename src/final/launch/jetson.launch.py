"""Robot side, run INSIDE the ros_bridge container on the Jetson.

Starts: TurtleBot3 bringup (optional), alarm_node, water_pump_node, fire_seek,
mission_manager. fire_detector.py is NOT started here: it runs on the Jetson host OS
(see scripts/start_jetson.sh, which starts both).

  ros2 launch final jetson.launch.py
  ros2 launch final jetson.launch.py bringup:=false     # bringup already running

Mission: idle until the alarm, then for each tower in `towers` order, D* drives to that
tower's latest fire report (/<tower>/fire_reports, from fire_tower_node or published by
hand) and fire_seek handles it; finally D* drives back to the start pose. See mission_manager_node.py.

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
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# fire_seek tunables, exposed as launch arguments of the same name:
#   (name, default, type, description). See fire_seek_node.py for the behaviour.
FIRE_SEEK_PARAMS = [
    ('lock_conf', '0.60', float, 'confidence needed to lock onto a fire'),
    ('track_conf', '0.40', float, 'confidence that keeps a lock / pauses the search'),
    ('lost_frames', '60', int, 'frames without the fire before giving up the approach'),
    ('close_width_frac', '0.30', float, 'box width / image width that counts as close enough'),
    ('close_frames', '3', int, 'consecutive close frames needed before spraying'),
    ('in_view_width_frac', '0.15', float,
     'while navigating: min box width / image width that counts as fire in view (ends NAVIGATE near the goal)'),
    ('lock_frames', '10', int, 'consecutive confident frames needed to lock on while spinning'),
    ('verify_frames', '30', int, 'frames to watch after backing up'),
    ('verify_hits', '5', int, 'of those, frames showing fire that mean it is still burning'),
    ('max_sprays', '3', int, 'sprays on one fire before counting it anyway'),
    ('search_speed', '0.2', float, 'rad/s while spinning to search'),
    ('search_direction', '1.0', float, '+1 counter-clockwise, -1 clockwise'),
    ('forward_speed', '0.06', float, 'm/s while approaching'),
    ('max_angular', '0.6', float, 'rad/s steering limit while approaching'),
    ('kp_angular', '1.2', float, 'steering gain (rad/s per unit of horizontal error)'),
    ('slow_error', '0.5', float, 'horizontal error at which forward speed drops to 0'),
    ('backup_m', '0.10', float, 'm to reverse after spraying'),
    ('backup_speed', '0.05', float, 'm/s while reversing'),
    ('spray_wait_s', '3.0', float, 's to wait for the pump before backing up'),
    ('stale_s', '1.0', float, 's without detections before stopping'),
    ('search_timeout', '60.0', float, 's of searching without a fire before moving on (0 = never)'),
    ('listen_port', '8000', int, 'HTTP port fire_detector.py posts to'),
]
# launch argument name -> node parameter name, where they differ
FIRE_SEEK_RENAMED = {'search_timeout': 'search_timeout_s'}


def generate_launch_description():
    share = get_package_share_directory('final')
    arg = LaunchConfiguration
    args = [
        DeclareLaunchArgument('bringup', default_value='true', description='start turtlebot3_bringup robot.launch.py'),
        DeclareLaunchArgument('towers', default_value='tower1,tower2',
                              description='tower ids in visiting order (comma-separated)'),
        DeclareLaunchArgument('fires_per_tower', default_value='1',
                              description="fires at each tower: one number, or one per tower such as '2,1'"),
        DeclareLaunchArgument('return_home', default_value='true'),
        DeclareLaunchArgument('alarm_template', default_value=os.path.join(share, 'alarm_template.npz')),
        DeclareLaunchArgument('mic_name', default_value='USB Composite,C270',
                              description='microphone names in priority order (comma-separated, partial match)'),
        DeclareLaunchArgument('pump_pin', default_value='7', description='BOARD pin of the pump MOSFET'),
        DeclareLaunchArgument('navigate_timeout', default_value='180.0',
                              description='s; give up reaching a fire and move on (0 = never)'),
        DeclareLaunchArgument('seek_radius', default_value='0.3',
                              description='m; within this of the goal, fire in view ends NAVIGATE early (0 = off)'),
    ] + [DeclareLaunchArgument(name, default_value=default, description='fire_seek: ' + desc)
         for name, default, _, desc in FIRE_SEEK_PARAMS]
    # Launch arguments are strings; give each parameter its real type so e.g.
    # close_width_frac:=1 doesn't fail Humble's parameter type check.
    typed = lambda name, t: ParameterValue(arg(name), value_type=t)
    fire_seek_params = {FIRE_SEEK_RENAMED.get(name, name): typed(name, t)
                        for name, _, t, _ in FIRE_SEEK_PARAMS}

    bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('turtlebot3_bringup'), 'launch', 'robot.launch.py'])),
        condition=IfCondition(arg('bringup')))

    nodes = [
        Node(package='final', executable='mission_manager', name='mission_manager', output='screen',
             parameters=[{'towers': typed('towers', str),
                          'fires_per_tower': typed('fires_per_tower', str),
                          'return_home': typed('return_home', bool),
                          'navigate_timeout_s': typed('navigate_timeout', float),
                          'seek_radius_m': typed('seek_radius', float)}]),
        Node(package='final', executable='alarm_node', name='alarm_detector', output='screen',
             parameters=[{'template': arg('alarm_template'), 'device_name': arg('mic_name')}]),
        Node(package='final', executable='water_pump_node', name='water_pump', output='screen',
             parameters=[{'pin': typed('pump_pin', int)}]),
        Node(package='final', executable='fire_seek', name='fire_seek', output='screen',
             # One fire per SEEK phase; mission_manager counts the fires.
             parameters=[{'mission_gated': True, 'max_fires': 1, **fire_seek_params}]),
    ]
    return LaunchDescription(args + [bringup] + nodes)
