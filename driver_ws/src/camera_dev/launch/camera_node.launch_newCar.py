from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument 
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    # 获取功能包共享目录路径
    pkg_dir = get_package_share_directory('camera_dev')
    
    # 主节点配置
    main_node = Node(
        package='camera_dev',
        executable='camera_dev_node',
        parameters=[{
            'config_file': os.path.join(
                pkg_dir, 
                'config', 
                'camera_dev_params_newCar.yaml'
            )
        }],
        output='screen'
    )
    return LaunchDescription([
        main_node
    ])
