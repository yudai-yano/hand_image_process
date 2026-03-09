#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <open3d/Open3D.h>

class CADPublisherNode : public rclcpp::Node
{
public:
    CADPublisherNode() : Node("cad_publisher_node")
    {
        declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/foundation.STL");
        get_parameter("cad_path", cad_path_);

        // STLファイルを読み込んでメッシュ化
        auto mesh_ptr = open3d::io::CreateMeshFromFile(cad_path_);
        if (!mesh_ptr) {
            RCLCPP_ERROR(this->get_logger(), "Failed to load CAD model from: %s", cad_path_.c_str());
            return;
        }
        RCLCPP_INFO(this->get_logger(), "CAD model loaded successfully: %s", cad_path_.c_str());

        // メッシュから点群に変換（サンプリング）
        cad_cloud_ = mesh_ptr->SamplePointsUniformly(5000);
        for (auto& pt : cad_cloud_->points_) 
        {
            pt /= 200.0;  // 1/1000スケールダウン
        }        

        // ROS2のPublisher作成
        pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("cad_pointcloud", 10);

        // タイマー設定（定期的にパブリッシュ）
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(500),
            std::bind(&CADPublisherNode::timer_callback, this));
    }

private:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    std::string cad_path_;
    std::shared_ptr<open3d::geometry::PointCloud> cad_cloud_;

    void timer_callback()
    {
        if (!cad_cloud_) {
            RCLCPP_WARN(this->get_logger(), "CAD point cloud is not available.");
            return;
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud;
        for (const auto& p : cad_cloud_->points_) {
            pcl_cloud.emplace_back(p(0) , p(1) - 1.0 , p(2));
        }

        sensor_msgs::msg::PointCloud2 msg;
        pcl::toROSMsg(pcl_cloud, msg);
        msg.header.frame_id = "camera_color_optical_frame";  // or "base_link" など
        msg.header.stamp = this->now();
        pub_->publish(msg);

        RCLCPP_INFO(this->get_logger(), "Published CAD point cloud with %zu points", pcl_cloud.size());
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CADPublisherNode>());
    rclcpp::shutdown();
    return 0;
}
