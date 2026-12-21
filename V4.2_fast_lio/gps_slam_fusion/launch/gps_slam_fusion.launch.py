from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare('gps_slam_fusion')
    default_cfg = PathJoinSubstitution([pkg_share, 'config', 'fusion.yaml'])

    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=default_cfg),
        DeclareLaunchArgument('sim', default_value='false',
                              description='Start synthetic GPS/SLAM source for verification'),
        DeclareLaunchArgument('sim_scenario', default_value='sequence',
                              description='gps_good | gps_lost | slam_fail | both_fail | sequence'),
        DeclareLaunchArgument('mapping_mode', default_value='false',
                              description='Enable conservative SLAM-first mapping mode'),
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description='Use simulation /clock for fusion and sim source'),
        Node(
            package='gps_slam_fusion',
            executable='localization_fusion_node',
            name='localization_fusion',
            output='screen',
            parameters=[
                LaunchConfiguration('config_file'),
                {'mapping_mode': ParameterValue(
                    LaunchConfiguration('mapping_mode'), value_type=bool)},
                {'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool)},
            ],
        ),
        Node(
            package='gps_slam_fusion',
            executable='gps_slam_sim_source',
            name='gps_slam_sim_source',
            output='screen',
            parameters=[
                LaunchConfiguration('config_file'),
                {'scenario': LaunchConfiguration('sim_scenario')},
                {'use_sim_time': ParameterValue(
                    LaunchConfiguration('use_sim_time'), value_type=bool)},
            ],
            condition=IfCondition(LaunchConfiguration('sim')),
        ),
    ])
