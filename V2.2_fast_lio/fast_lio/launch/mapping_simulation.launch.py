from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    package_path = FindPackageShare('fast_lio')
    config_path = PathJoinSubstitution([package_path, 'config'])
    rviz_path = PathJoinSubstitution([package_path, 'rviz', 'fastlio.rviz'])

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value='simulation.yaml'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('rviz_cfg', default_value=rviz_path),

        Node(
            package='fast_lio',
            executable='fastlio_mapping',
            name='fastlio_mapping',
            output='screen',
            parameters=[
                PathJoinSubstitution([config_path, LaunchConfiguration('config_file')])
            ],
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
