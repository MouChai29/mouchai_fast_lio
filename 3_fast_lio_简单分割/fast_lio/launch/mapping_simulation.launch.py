from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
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
    ])
