from glob import glob

from setuptools import find_packages, setup

package_name = 'final'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name, ['alarm_template.npz']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='martin',
    maintainer_email='mharalan@umd.edu',
    description='TODO: Package description',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'alarm_node = final.alarm_node:main',
            'alarm_goal = final.alarm_goal_node:main',
            'dstar_nav = final.dstar_navigation_kindanotatgoal:main',
            'dstar_monitor = final.dstar_cartographer:main',
            'water_pump_node = final.water_pump_node:main',
            'fire_seek = final.fire_seek_node:main',
            'mission_manager = final.mission_manager_node:main'
        ],
    },
)
