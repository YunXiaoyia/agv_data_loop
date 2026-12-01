#include <rclcpp/rclcpp.hpp>
#include "camera_dev/camera_node.h"
int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::NodeOptions options;
    options.allow_undeclared_parameters(false);
    options.automatically_declare_parameters_from_overrides(false);
    auto node = std::make_shared<rclcpp::Node>("camera_dev_node", options);
    
    // 创建节点实例
    auto camera_dev = std::make_shared<camera_dev::CameraNode>(node);

    rclcpp::spin(node);
    rclcpp::shutdown();

    return 0;
}
