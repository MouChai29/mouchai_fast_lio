import os.path

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.conditions import IfCondition

from launch_ros.actions import Node


def generate_launch_description():
    package_path = get_package_share_directory('fast_lio')
    default_config_path = os.path.join(package_path, 'config')
    default_rviz_config_path = os.path.join(
        package_path, 'rviz', 'fastlio.rviz')

    use_sim_time = LaunchConfiguration('use_sim_time')
    config_path = LaunchConfiguration('config_path')
    config_file = LaunchConfiguration('config_file')
    rviz_use = LaunchConfiguration('rviz')
    rviz_cfg = LaunchConfiguration('rviz_cfg')
    enable_fusion = LaunchConfiguration('enable_fusion')
    mapping_mode = LaunchConfiguration('mapping_mode')

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time', default_value='false',
        description='Use simulation (Gazebo) clock if true'
    )
    declare_config_path_cmd = DeclareLaunchArgument(
        'config_path', default_value=default_config_path,
        description='Yaml config file path'
    )
    declare_config_file_cmd = DeclareLaunchArgument(
        'config_file', default_value='mid360.yaml',
        description='Config file'
    )
    declare_rviz_cmd = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='Use RViz to monitor results'
    )
    declare_rviz_config_path_cmd = DeclareLaunchArgument(
        'rviz_cfg', default_value=default_rviz_config_path,
        description='RViz config file path'
    )
    declare_enable_fusion_cmd = DeclareLaunchArgument(
        'enable_fusion', default_value='true',
        description='Start GPS+SLAM fusion automatically with FAST-LIO'
    )
    declare_mapping_mode_cmd = DeclareLaunchArgument(
        'mapping_mode', default_value='false',
        description='Mapping gate mode (default false = normal flight GPS/SLAM switching; true = mapping mode)'
    )

    fast_lio_node = Node(
        package='fast_lio',
        executable='fastlio_mapping',
        parameters=[PathJoinSubstitution([config_path, config_file]),
                    {'use_sim_time': use_sim_time}],
        output='screen'
    )
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_cfg],
        condition=IfCondition(rviz_use)
    )

    fusion_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('gps_slam_fusion'),
                'launch', 'gps_slam_fusion.launch.py')),
        launch_arguments={
            'mapping_mode': mapping_mode,
            'use_sim_time': use_sim_time,
            # 本文件的 config_file 是 FAST-LIO 配置，显式传入融合配置避免同名参数串用
            'config_file': os.path.join(
                get_package_share_directory('gps_slam_fusion'),
                'config', 'fusion.yaml'),
        }.items(),
        condition=IfCondition(enable_fusion),
    )

    # 切换 GPS 时 fusion 只关闭写图门控（挂起），fastlio_mapping 保持运行；
    # 仅在 fastlio_mapping 真正退出（Ctrl+C / 异常）时联动关闭整个 launch
    shutdown_on_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=fast_lio_node,
            on_exit=[EmitEvent(event=Shutdown(
                reason='fastlio_mapping exited (Ctrl+C or error)'))],
        )
    )

    ld = LaunchDescription()
    ld.add_action(declare_use_sim_time_cmd)
    ld.add_action(declare_config_path_cmd)
    ld.add_action(declare_config_file_cmd)
    ld.add_action(declare_rviz_cmd)
    ld.add_action(declare_rviz_config_path_cmd)
    ld.add_action(declare_enable_fusion_cmd)
    ld.add_action(declare_mapping_mode_cmd)

    ld.add_action(fast_lio_node)
    ld.add_action(rviz_node)
    ld.add_action(fusion_launch)
    ld.add_action(shutdown_on_exit)

    return ld
