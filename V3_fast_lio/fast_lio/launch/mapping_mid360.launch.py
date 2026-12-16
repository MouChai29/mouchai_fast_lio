from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_path = FindPackageShare('fast_lio')
    config_path = PathJoinSubstitution([package_path, 'config'])
    rviz_path = PathJoinSubstitution([package_path, 'rviz', 'fastlio.rviz'])
    fusion_launch_path = PathJoinSubstitution([
        FindPackageShare('gps_slam_fusion'),
        'launch', 'gps_slam_fusion.launch.py',
    ])

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='mid360.yaml'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('rviz_cfg', default_value=rviz_path),
        DeclareLaunchArgument('enable_fusion', default_value='true',
                              description='Start GPS+SLAM fusion automatically with FAST-LIO'),

        Node(
            package='fast_lio',
            executable='fastlio_mapping',
            name='fastlio_mapping',
            output='screen',
            parameters=[
                PathJoinSubstitution([config_path, LaunchConfiguration('config_file')])
            ],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(fusion_launch_path),
            condition=IfCondition(LaunchConfiguration('enable_fusion')),
        ),
    ])
