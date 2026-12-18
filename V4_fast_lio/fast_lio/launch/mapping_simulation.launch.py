from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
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
    mapping_mode = LaunchConfiguration('mapping_mode')

    fast_lio_node = Node(
        package='fast_lio',
        executable='fastlio_mapping',
        name='fastlio_mapping',
        output='screen',
        parameters=[
            PathJoinSubstitution([
                package_path, 'config', LaunchConfiguration('config_file')]),
            {'use_sim_time': use_sim_time},
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='simulation.yaml'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('rviz_cfg', default_value=rviz_path),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Unified /clock simulation time for mapping and fusion'),
        DeclareLaunchArgument('mapping_mode', default_value='false',
                              description='Mapping gate mode (false = normal flight switching, true = mapping mode)'),

        fast_lio_node,
        # 默认正常飞行模式（GPS/SLAM 自动切换）；需要建图门控时传 mapping_mode:=true
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(fusion_launch_path),
            launch_arguments={
                'mapping_mode': mapping_mode,
                'use_sim_time': use_sim_time,
                # 本文件的 config_file 是 FAST-LIO 配置，显式传入融合配置避免同名参数串用
                'config_file': PathJoinSubstitution([
                    FindPackageShare('gps_slam_fusion'), 'config', 'fusion.yaml']),
            }.items(),
        ),
        RegisterEventHandler(
            OnProcessExit(
                target_action=fast_lio_node,
                on_exit=[EmitEvent(event=Shutdown(
                    reason='fastlio_mapping exited (Ctrl+C or error)'))],
            )
        ),
        # 发布端 /cloud_registered 为 Best Effort（Reliable 会反压单线程建图），
        # 必须用本仓库的 fastlio.rviz（其中点云显示已设为 Best Effort）启动，
        # RViz 默认配置用 Reliable 订阅，QoS 不兼容时看不到任何点云
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', LaunchConfiguration('rviz_cfg')],
            condition=IfCondition(LaunchConfiguration('rviz')),
        ),
    ])
