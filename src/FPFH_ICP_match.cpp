#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <open3d/Open3D.h>
#include <open3d/pipelines/registration/Registration.h>
#include <open3d/pipelines/registration/Feature.h>
#include <Eigen/Dense>
#include <random>

using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;
using namespace std::chrono_literals;
using namespace open3d::geometry;
using namespace open3d::pipelines::registration;
using namespace open3d::utility;
using namespace open3d::pipelines;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Eigen::Matrix4d;

// --- FPFH特徴量の計算 ---
std::shared_ptr<registration::Feature> ComputeFPFHFeature(const PointCloud& pcd, double radius) 
{
    auto pcd_ptr = std::make_shared<PointCloud>(pcd);
    pcd_ptr->EstimateNormals(geometry::KDTreeSearchParamHybrid(radius * 2, 30));
    return registration::ComputeFPFHFeature
    (
        *pcd_ptr, geometry::KDTreeSearchParamHybrid(radius, 100)
    );
}

// --- ICPによる精密位置合わせ ---
Eigen::Matrix4d RefineWithICP(const PointCloud& source,
                              const PointCloud& target,
                              const Eigen::Matrix4d& init_transform,
                              double threshold = 0.02)
{
    auto result = registration::RegistrationICP
    (
        source, target, threshold, init_transform,
        TransformationEstimationPointToPoint(),
        ICPConvergenceCriteria(1e-6, 1e-6, 50)
    );
    return result.transformation_;
}

// --- FPFH + RANSAC + ICP によるマッチング ---
Eigen::Matrix4d MatchPointCloudWithFPFHICP(const PointCloud& source,
    const PointCloud& target,
    double voxel_size = 0.005,
    double ransac_distance = 0.01,
    double icp_distance = 0.005)
{
    // 1. ダウンサンプリング
    auto source_down = source.VoxelDownSample(voxel_size);
    auto target_down = target.VoxelDownSample(voxel_size);

    // 2. 法線推定
    source_down->EstimateNormals(geometry::KDTreeSearchParamHybrid(voxel_size * 2.0, 30));
    target_down->EstimateNormals(geometry::KDTreeSearchParamHybrid(voxel_size * 2.0, 30));

    // 3. FPFH特徴量計算
    auto source_fpfh = registration::ComputeFPFHFeature(
    *source_down,
    geometry::KDTreeSearchParamHybrid(voxel_size * 5.0, 100));
    auto target_fpfh = registration::ComputeFPFHFeature(
    *target_down,
    geometry::KDTreeSearchParamHybrid(voxel_size * 5.0, 100));

    // 4. RANSACによる初期位置合わせ
    std::vector<std::shared_ptr<registration::CorrespondenceChecker>> checkers = {
    std::make_shared<registration::CorrespondenceCheckerBasedOnEdgeLength>(0.9),
    std::make_shared<registration::CorrespondenceCheckerBasedOnDistance>(ransac_distance)
    };

    std::vector<std::reference_wrapper<const registration::CorrespondenceChecker>> checker_refs;
    for (const auto& checker : checkers)
    checker_refs.push_back(std::cref(*checker));

    auto result_ransac = registration::RegistrationRANSACBasedOnFeatureMatching(
    *source_down, *target_down,
    *source_fpfh, *target_fpfh,
    true,                                // mutual_filter
    ransac_distance,                     // max correspondence distance
    registration::TransformationEstimationPointToPoint(false),
    4,                                   // RANSAC random samples
    checker_refs,                        // ← checker_refs の定義はこの前にある！
    registration::RANSACConvergenceCriteria(100000, 1000)
    );

    // 5. ICPで精密位置合わせ
    auto result_icp = registration::RegistrationICP(
    source, target, icp_distance, result_ransac.transformation_,
    registration::TransformationEstimationPointToPoint());

    return result_icp.transformation_;
}


class MatcherNode : public rclcpp::Node 
{
    public:
        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_1;
        pcl::PointCloud<pcl::PointXYZ> pcl_cloud_2;
        open3d::geometry::PointCloud cad_cloud_;
        sensor_msgs::msg::PointCloud2 out_msg;
        sensor_msgs::msg::PointCloud2::SharedPtr msg_1;

        MatcherNode() : Node("pso_lcp_matcher_node") 
        {
            declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/finger_pp_t_A.STL");
            get_parameter("cad_path", cad_path_);
            
            // STL → 点群に変換
            auto mesh = *open3d::io::CreateMeshFromFile(cad_path_);
            cad_cloud_ = *(mesh.SamplePointsUniformly(5000));
            for (auto& pt : cad_cloud_.points_) 
            {
                pt /= 100.0;  // 1/1000スケールダウン
            }   

            sub_1_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                "/image_processing/point_cloud_1", 10, std::bind(&MatcherNode::pointcloud_callback_1, this, _1));
            sub_2_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                "/image_processing/point_cloud_2", 10, std::bind(&MatcherNode::pointcloud_callback_2, this, _1));
            pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
                "/image_processing/fix_point_cloud", 10);
            timer_ = this->create_wall_timer(
                500ms, std::bind(&MatcherNode::timer_callback, this));

            RCLCPP_INFO(this->get_logger(), "CAD model loaded from: %s", cad_path_.c_str());
        }

    private:
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_1_;
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_2_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
        std::string cad_path_;
        rclcpp::TimerBase::SharedPtr timer_;
        sensor_msgs::msg::Image::SharedPtr msg;

        void pointcloud_callback_1(const sensor_msgs::msg::PointCloud2::SharedPtr msg) 
        {
            msg_1 = msg;
            // pcl::PointCloud<pcl::PointXYZ> pcl_cloud;
            pcl::fromROSMsg(*msg, pcl_cloud_1);
        }

        void pointcloud_callback_2(const sensor_msgs::msg::PointCloud2::SharedPtr msg) 
        {
            // pcl::PointCloud<pcl::PointXYZ> pcl_cloud;
            pcl::fromROSMsg(*msg, pcl_cloud_2);
        }

        void timer_callback()
        {
            pcl_cloud_1 += pcl_cloud_2;

            // RCLCPP_INFO(this->get_logger(), "ここまでイケてる");

            // ここから先をpublishのコールバックで
            open3d::geometry::PointCloud scan_cloud;
            for (auto& p : pcl_cloud_1.points)
            {
                scan_cloud.points_.emplace_back(p.x, p.y, p.z);
            }
            std::vector<Vector3d> cad_pts = cad_cloud_.points_;
            Matrix4d T_icp = MatchPointCloudWithFPFHICP(cad_pts, scan_cloud);

            // ===== 変換を適用して点群を整列 =====
            geometry::PointCloud aligned = cad_cloud_;
            aligned.Transform(T_icp);

            // ===== ROSでPublish用にPCLへ変換 =====
            pcl::PointCloud<pcl::PointXYZ> aligned_pcl;
            for (const auto& p : aligned.points_)
            {
                aligned_pcl.emplace_back(p(0), p(1), p(2));
            }
            // RCLCPP_INFO(this->get_logger(), "ここまでイケてる");
            pcl::toROSMsg(aligned_pcl, out_msg);
            // out_msg.header = msg->header;
            out_msg.header = msg_1->header;
            // RCLCPP_INFO(this->get_logger(), "ここまでイケてる");
            pub_->publish(out_msg);

            RCLCPP_INFO(this->get_logger(), "Published aligned CAD point cloud");
        }
};


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MatcherNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
