from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_path = FindPackageShare('fast_lio')
    rviz_path = PathJoinSubstitution([package_path, 'rviz', 'fastlio.rviz'])
    fusion_launch_path = PathJoinSubstitution([
        FindPackageShare('gps_slam_fusion'),
        'launch', 'gps_slam_fusion.launch.py',
    ])

    use_sim_time = LaunchConfiguration('use_sim_time')

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='mid360.yaml'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('rviz_cfg', default_value=rviz_path),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Use simulation /clock for mapping and fusion'),
        DeclareLaunchArgument('enable_fusion', default_value='true',
                              description='Start GPS+SLAM fusion automatically with FAST-LIO'),

        Node(
            package='fast_lio',
            executable='fastlio_mapping',
            name='fastlio_mapping',
            output='screen',
            parameters=[
                PathJoinSubstitution([
                    package_path, 'config', LaunchConfiguration('config_file')]),
                {'use_sim_time': use_sim_time},
            ],
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(fusion_launch_path),
            launch_arguments={
                'use_sim_time': use_sim_time,
                # 本文件的 config_file 是 FAST-LIO 配置，显式传入融合配置避免同名参数串用
                'config_file': PathJoinSubstitution([
                    FindPackageShare('gps_slam_fusion'), 'config', 'fusion.yaml']),
            }.items(),
            condition=IfCondition(LaunchConfiguration('enable_fusion')),
        ),
    ])
