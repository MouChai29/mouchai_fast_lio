#!/usr/bin/env python3
"""仅定位：保留原建图入口，关闭持久地图/在线分割并启用内存地图恢复。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('fast_lio')
    use_sim_time = LaunchConfiguration('use_sim_time')
    rviz = LaunchConfiguration('rviz')
    config_file = os.path.join(pkg_share, 'config', 'simulation.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        Node(
            package='fast_lio',
            executable='fastlio_mapping',
            name='laserMapping',
            output='screen',
            parameters=[
                config_file,
                {
                    'use_sim_time': use_sim_time,
                    # FAST-LIO 仍使用内存 ikd-Tree，禁止 PCD 持久化。
                    'pcd_save.pcd_save_en': False,
                    'live_seg.enable': False,
                    'localization_recovery.enable': True,
                    'localization_recovery.prior_topic': '/slam/recovery_odometry',
                    'localization_recovery.max_prior_age': 0.5,
                    'localization_recovery.retry_interval': 1.0,
                    'localization_recovery.rebuild_after_failures': 2,
                },
            ],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', os.path.join(pkg_share, 'rviz', 'fastlio.rviz')],
            parameters=[{'use_sim_time': use_sim_time}],
            output='screen',
            condition=IfCondition(rviz),
        ),
    ])
