from setuptools import setup

package_name = 'gps_slam_fusion'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/fusion.yaml']),
        ('share/' + package_name + '/launch', ['launch/gps_slam_fusion.launch.py']),
        ('share/' + package_name + '/systemd', ['systemd/gps_slam_fusion.service']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='dev',
    maintainer_email='dev@example.com',
    description='GPS + SLAM adaptive localization fusion for UAV',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'localization_fusion_node = gps_slam_fusion.node:main',
            'gps_slam_sim_source = gps_slam_fusion.sim_source:main',
            'px4_gps_bridge = gps_slam_fusion.px4_gps_bridge:main',
        ],
    },
)
