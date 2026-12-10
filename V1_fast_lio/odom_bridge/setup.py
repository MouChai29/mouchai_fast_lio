from setuptools import setup

package_name = 'odom_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # ROS 2 Humble workaround: 安装 wrapper 到 lib/ 以便 ros2 run 发现
        ('lib/' + package_name, ['scripts/odom_to_visual_odom']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'odom_to_visual_odom = odom_bridge.odom_to_visual_odom:main',
        ],
    },
)