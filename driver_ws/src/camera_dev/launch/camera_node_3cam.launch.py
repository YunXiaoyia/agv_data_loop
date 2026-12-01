from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_dir = get_package_share_directory('camera_dev')

    camera_node = Node(
        package='camera_dev',
        executable='camera_dev_node',
        parameters=[{
            'config_file': os.path.join(
                pkg_dir,
                'config',
                'camera_dev_params_3cam.yaml'
            )
        }],
        output='screen'
    )

    return LaunchDescription([
        camera_node
    ])
