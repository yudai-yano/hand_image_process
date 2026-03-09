#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker.hpp>  // ★★
#include <geometry_msgs/msg/point.hpp>         // ★★

#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>

#include <open3d/Open3D.h>
#include <Eigen/Dense>
#include <memory>

class MeshPublisherNode : public rclcpp::Node {
public:
    MeshPublisherNode() : Node("mesh_publisher_node") 
    {
        pub_0_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_0", 10);
        pub_15_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_1", 10);
        pub_30_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_2", 10);
        pub_45_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_3", 10);
        pub_60_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_4", 10);
        pub_75_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_5", 10);
        pub_90_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("mesh_pointcloud_6", 10);
        marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>("visualization_marker", 10);  // ★★
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(500),
            std::bind(&MeshPublisherNode::timer_callback, this));
    }

private:
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_0_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_15_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_30_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_45_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_60_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_75_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_90_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_;  // ★★
    rclcpp::TimerBase::SharedPtr timer_;

    void timer_callback() 
    {
        using namespace open3d;

        std::string file1 = "/home/umelab2720/CAD_data/finger_pp_t_A.STL";
        std::string file2 = "/home/umelab2720/CAD_data/finger_pp_t_B.STL";

        auto mesh1 = std::make_shared<geometry::TriangleMesh>();
        auto mesh2 = std::make_shared<geometry::TriangleMesh>();
        if (!io::ReadTriangleMesh(file1, *mesh1) || !io::ReadTriangleMesh(file2, *mesh2)) 
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to load mesh");
            return;
        }

        mesh1->PaintUniformColor(Eigen::Vector3d(1, 0, 0));
        mesh2->PaintUniformColor(Eigen::Vector3d(0, 1, 0));

        // 平行移動：3, 4, 5 メートル（単位調整してないならそのまま）
        mesh2->Translate(Eigen::Vector3d(0.0, -3.0, -39.0));

        auto mesh2_0 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_15 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_30 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_45 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_60 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_75 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);
        auto mesh2_90 = std::make_shared<open3d::geometry::TriangleMesh>(*mesh2);

        // 回転と移動
        double rx_rad_0 = 0;
        Eigen::Matrix3d R_0 = Eigen::AngleAxisd(rx_rad_0, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_0 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_0->Rotate(R_0, center_0);

        // 回転と移動
        double rx_rad_15 = M_PI / 12.0;
        Eigen::Matrix3d R_15 = Eigen::AngleAxisd(rx_rad_15, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_15 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_15->Rotate(R_15, center_15);

        // 回転と移動
        double rx_rad_30 = M_PI / 6.0;
        Eigen::Matrix3d R_30 = Eigen::AngleAxisd(rx_rad_30, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_30 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_30->Rotate(R_30, center_30);

        // 回転と移動
        double rx_rad_45 = M_PI / 4.0;
        Eigen::Matrix3d R_45 = Eigen::AngleAxisd(rx_rad_45, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_45 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_45->Rotate(R_45, center_45);

        // 回転と移動
        double rx_rad_60 = M_PI / 3.0;
        Eigen::Matrix3d R_60 = Eigen::AngleAxisd(rx_rad_60, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_60 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_60->Rotate(R_60, center_60);

        // 回転と移動
        double rx_rad_75 = 5 * M_PI / 12.0;
        Eigen::Matrix3d R_75 = Eigen::AngleAxisd(rx_rad_75, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_75 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_75->Rotate(R_75, center_75);

        // 回転と移動
        double rx_rad_90 = M_PI / 2.0;
        Eigen::Matrix3d R_90 = Eigen::AngleAxisd(rx_rad_90, Eigen::Vector3d::UnitX()).toRotationMatrix();
        Eigen::Vector3d center_90 = mesh1->GetCenter() + Eigen::Vector3d(0.0, -3.0, -39.0);  // 単位調整済み
        mesh2_90->Rotate(R_90, center_90);

        /*
        auto pcd_1 = mesh1->SamplePointsUniformly(10000);
        auto pcd_2_0 = mesh2_0->SamplePointsUniformly(10000);
        auto pcd_2_15 = mesh2_15->SamplePointsUniformly(10000);
        auto pcd_2_30 = mesh2_30->SamplePointsUniformly(10000);
        auto pcd_2_45 = mesh2_45->SamplePointsUniformly(10000);
        auto pcd_2_60 = mesh2_60->SamplePointsUniformly(10000);
        auto pcd_2_75 = mesh2_75->SamplePointsUniformly(10000);
        auto pcd_2_90 = mesh2_90->SamplePointsUniformly(10000);

        pcd_1->colors_.resize(pcd_1->points_.size(), Eigen::Vector3d(1.0, 0.0, 1.0));  // 赤
        pcd_2->colors_.resize(pcd_2->points_.size(), Eigen::Vector3d(0.0, 0.0, 1.0));  // 緑
        

        pcl::PointCloud<pcl::PointXYZRGB> pcl_cloud_1;
        for (size_t i = 0; i < pcd_1->points_.size(); ++i) 
        {
            const auto& pt = pcd_1->points_[i];
            const auto& col = pcd_1->colors_[i];
        
            pcl::PointXYZRGB point;
            point.x = pt(0);
            point.y = pt(1);
            point.z = pt(2);
            point.r = static_cast<uint8_t>(col(0) * 255);
            point.g = static_cast<uint8_t>(col(1) * 255);
            point.b = static_cast<uint8_t>(col(2) * 255);
        
            pcl_cloud_1.push_back(point);
        }

        sensor_msgs::msg::PointCloud2 msg_1;
        pcl::toROSMsg(pcl_cloud_1, msg_1);
        msg_1.header.frame_id = "camera_color_optical_frame";
        msg_1.header.stamp = this->now();
        pub_1_->publish(msg_1);

        pcl::PointCloud<pcl::PointXYZRGB> pcl_cloud_2;
        for (size_t i = 0; i < pcd_2->points_.size(); ++i) 
        {
            const auto& pt = pcd_2->points_[i];
            const auto& col = pcd_2->colors_[i];
        
            pcl::PointXYZRGB point;
            point.x = pt(0);
            point.y = pt(1);
            point.z = pt(2);
            point.r = static_cast<uint8_t>(col(0) * 255);
            point.g = static_cast<uint8_t>(col(1) * 255);
            point.b = static_cast<uint8_t>(col(2) * 255);
        
            pcl_cloud_2.push_back(point);
        }

        sensor_msgs::msg::PointCloud2 msg_2;
        pcl::toROSMsg(pcl_cloud_2, msg_2);
        msg_2.header.frame_id = "camera_color_optical_frame";
        msg_2.header.stamp = this->now();
        pub_2_->publish(msg_2);
        */

        
        // 結合
        double scale_factor = 0.01;
        auto combined_mesh_0 = *mesh1 + *mesh2_0;
        auto combined_mesh_15 = *mesh1 + *mesh2_15;
        auto combined_mesh_30 = *mesh1 + *mesh2_30;
        auto combined_mesh_45 = *mesh1 + *mesh2_45;
        auto combined_mesh_60 = *mesh1 + *mesh2_60;
        auto combined_mesh_75 = *mesh1 + *mesh2_75;
        auto combined_mesh_90 = *mesh1 + *mesh2_90;
        combined_mesh_0.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_15.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_30.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_45.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_60.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_75.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));
        combined_mesh_90.Scale(scale_factor, Eigen::Vector3d(0, 0, 0));

        // メッシュを点群に変換（表面点のみ）
        auto pcd_0 = combined_mesh_0.SamplePointsUniformly(10000);
        auto pcd_15 = combined_mesh_15.SamplePointsUniformly(10000);
        auto pcd_30 = combined_mesh_30.SamplePointsUniformly(10000);
        auto pcd_45 = combined_mesh_45.SamplePointsUniformly(10000);
        auto pcd_60 = combined_mesh_60.SamplePointsUniformly(10000);
        auto pcd_75 = combined_mesh_75.SamplePointsUniformly(10000);
        auto pcd_90 = combined_mesh_90.SamplePointsUniformly(10000);
        

        // Open3D → PCL変換
        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_0;
        for (const auto& point : pcd_0->points_) 
        {
            pcl_cloud_0.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_15;
        for (const auto& point : pcd_15->points_) 
        {
            pcl_cloud_15.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_30;
        for (const auto& point : pcd_30->points_) 
        {
            pcl_cloud_30.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_45;
        for (const auto& point : pcd_45->points_) 
        {
            pcl_cloud_45.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_60;
        for (const auto& point : pcd_60->points_) 
        {
            pcl_cloud_60.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_75;
        for (const auto& point : pcd_75->points_) 
        {
            pcl_cloud_75.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_90;
        for (const auto& point : pcd_90->points_) 
        {
            pcl_cloud_90.push_back(pcl::PointXYZ(point(0), point(1), point(2)));
        }

        // PCL → PointCloud2
        sensor_msgs::msg::PointCloud2 msg_0;
        pcl::toROSMsg(pcl_cloud_0, msg_0);
        msg_0.header.frame_id = "camera_color_optical_frame";
        msg_0.header.stamp = this->now();
        pub_0_->publish(msg_0);

        sensor_msgs::msg::PointCloud2 msg_15;
        pcl::toROSMsg(pcl_cloud_15, msg_15);
        msg_15.header.frame_id = "camera_color_optical_frame";
        msg_15.header.stamp = this->now();
        pub_15_->publish(msg_15);

        sensor_msgs::msg::PointCloud2 msg_30;
        pcl::toROSMsg(pcl_cloud_30, msg_30);
        msg_30.header.frame_id = "camera_color_optical_frame";
        msg_30.header.stamp = this->now();
        pub_30_->publish(msg_30);
        
        sensor_msgs::msg::PointCloud2 msg_45;
        pcl::toROSMsg(pcl_cloud_45, msg_45);
        msg_45.header.frame_id = "camera_color_optical_frame";
        msg_45.header.stamp = this->now();
        pub_45_->publish(msg_45);
        
        sensor_msgs::msg::PointCloud2 msg_60;
        pcl::toROSMsg(pcl_cloud_60, msg_60);
        msg_60.header.frame_id = "camera_color_optical_frame";
        msg_60.header.stamp = this->now();
        pub_60_->publish(msg_60);

        sensor_msgs::msg::PointCloud2 msg_75;
        pcl::toROSMsg(pcl_cloud_75, msg_75);
        msg_75.header.frame_id = "camera_color_optical_frame";
        msg_75.header.stamp = this->now();
        pub_75_->publish(msg_75);
        
        sensor_msgs::msg::PointCloud2 msg_90;
        pcl::toROSMsg(pcl_cloud_90, msg_90);
        msg_90.header.frame_id = "camera_color_optical_frame";
        msg_90.header.stamp = this->now();
        pub_90_->publish(msg_90);

        /*
        // ★★ RViz用直線マーカーの作成・送信 ★★
        visualization_msgs::msg::Marker sphere_marker;
        sphere_marker.header.frame_id = "camera_color_optical_frame";
        sphere_marker.header.stamp = this->now();
        sphere_marker.ns = "custom_sphere";
        sphere_marker.id = 0;
        sphere_marker.type = visualization_msgs::msg::Marker::SPHERE;
        sphere_marker.action = visualization_msgs::msg::Marker::ADD;

        // 中心座標
        sphere_marker.pose.position.x = 8;
        sphere_marker.pose.position.y = 9;
        sphere_marker.pose.position.z = 9;

        // 大きさ
        sphere_marker.scale.x = 3;
        sphere_marker.scale.y = 3;
        sphere_marker.scale.z = 3;

        // 色
        sphere_marker.color.r = 1.0;
        sphere_marker.color.g = 0.0;
        sphere_marker.color.b = 0.0;
        sphere_marker.color.a = 1.0;

        marker_pub_->publish(sphere_marker);
        */
    }
};

int main(int argc, char *argv[]) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MeshPublisherNode>());
    rclcpp::shutdown();
    return 0;
}
