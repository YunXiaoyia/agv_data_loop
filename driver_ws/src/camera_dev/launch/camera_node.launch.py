from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    pkg_dir = get_package_share_directory('camera_dev')
    default_cfg = os.path.join(pkg_dir, 'config', 'camera_dev_params_3cam.yaml')

    config_file_arg = DeclareLaunchArgument(
        'config_file',
        default_value=default_cfg,
        description='Path to camera_dev YAML parameter file',
    )

    main_node = Node(
        package='camera_dev',
        executable='camera_dev_node',
        parameters=[{
            'config_file': LaunchConfiguration('config_file'),
        }],
        output='screen',
    )
    return LaunchDescription([
        config_file_arg,
        main_node,
    ])
