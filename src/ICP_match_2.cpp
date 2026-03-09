#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/registration/icp.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "pcl_conversions/pcl_conversions.h"

#include <Eigen/Dense>
#include <iostream>
#include <memory>
#include <vector>
#include <thread>

#include <open3d/Open3D.h>

using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;
using namespace std::chrono_literals;
using namespace open3d::geometry;
using PointT = pcl::PointXYZ;
using PointCloudT = pcl::PointCloud<PointT>;
using Vector3d = Eigen::Vector3d;
using Matrix4d = Eigen::Matrix4d;
using namespace open3d::pipelines::registration;

// パラメータ付きICP関数
Eigen::Matrix4d performICP(
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& source,
    const pcl::PointCloud<pcl::PointXYZ>::Ptr& target,
    float max_correspondence_distance = 0.05f,
    int maximum_iterations = 5000,
    float transformation_epsilon = 1e-8f,
    float euclidean_fitness_epsilon = 1e-8f
)
{
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(source);
    icp.setInputTarget(target);

    icp.setMaxCorrespondenceDistance(max_correspondence_distance);
    icp.setMaximumIterations(maximum_iterations);
    icp.setTransformationEpsilon(transformation_epsilon);
    icp.setEuclideanFitnessEpsilon(euclidean_fitness_epsilon);

    pcl::PointCloud<pcl::PointXYZ> aligned;
    icp.align(aligned);

    if (icp.hasConverged()) 
    {
        std::cout << "[ICP] Converged. Score = " << icp.getFitnessScore() << std::endl;
        return icp.getFinalTransformation().cast<double>();  // ★ cast追加
    } 
    else 
    {
        std::cerr << "[ICP] Did not converge." << std::endl;
        return Eigen::Matrix4d::Identity();
    }
}

std::shared_ptr<open3d::geometry::PointCloud> ConvertPCLToOpen3D(const pcl::PointCloud<pcl::PointXYZ> &pcl_cloud) 
{
    auto open3d_cloud = std::make_shared<open3d::geometry::PointCloud>();

    for (const auto& pt : pcl_cloud.points) 
    {
        open3d_cloud->points_.emplace_back(pt.x, pt.y, pt.z);
    }

    return open3d_cloud;
}

// --- ICPで精密位置合わせ ---
Matrix4d RefineWithICP(const std::vector<Vector3d>& source_pts,
                       const PointCloud& target,
                       const Matrix4d& init_transform,
                       double threshold = 0.05)
{
    // std::vector<Vector3d> → PointCloud に変換
    auto source_ptr = std::make_shared<PointCloud>();
    source_ptr->points_ = source_pts;

    // お試し
    // pcl::VoxelGrid<pcl::PointXYZ> sor;
    // sor.setLeafSize(0.01f, 0.01f, 0.01f);
    // sor.setInputCloud(target);
    // sor.filter(*filtered_cloud);

    // target: open3d::geometry::PointCloud&
    // auto filtered_cloud = target.VoxelDownSample(0.001);  // 1cm ボクセル



    auto result = RegistrationICP(
        *source_ptr, target, threshold, init_transform,
        TransformationEstimationPointToPoint(),
        ICPConvergenceCriteria(1e-9, 1e-9, 5000)
    );

    std::cout << "Fitness: " << result.fitness_ << std::endl;
    std::cout << "Inlier RMSE: " << result.inlier_rmse_ << std::endl;

    return result.transformation_;
}

void movePointCloud(
    const PointCloudT::Ptr& input_cloud,
    const Eigen::Matrix4d& transform_matrix,
    PointCloudT::Ptr& output_cloud)
{
    Eigen::Matrix4f transform_matrix_f = transform_matrix.cast<float>();
    if (!output_cloud) 
    {
        std::cerr << "PointCloud pointer is null!" << std::endl;
        return;
    }
    if (!transform_matrix_f.allFinite()) 
    {
        std::cerr << "Transform matrix contains invalid (NaN/Inf) values!" << std::endl;
        return;
    }
    pcl::transformPointCloud(*input_cloud, *output_cloud, transform_matrix_f);
}

pcl::PointCloud<PointT>::Ptr convertEigenToPCL(const std::vector<Eigen::Vector3d>& eigen_points) 
{
    auto pcl_cloud = std::make_shared<PointCloudT>();  // または std::make_shared でもOK（PCLがC++11対応なら）

    for (const auto& pt : eigen_points) 
    {
        pcl_cloud->points.emplace_back(PointT(pt.x(), pt.y(), pt.z()));
    }

    pcl_cloud->width = static_cast<uint32_t>(pcl_cloud->points.size());
    pcl_cloud->height = 1;
    pcl_cloud->is_dense = true;

    return pcl_cloud;
}

class MatcherNode : public rclcpp::Node
{
public:
    MatcherNode() : Node("matcher_node")
    {
        // ▼▼▼ 変更点: penalty_weight パラメータを削除 ▼▼▼
        this->declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/siricoon_object_5_2.STL");
        this->declare_parameter<double>("leaf_size", 0.01);
        this->declare_parameter<int>("max_iterations", 100);

                // ▼▼▼ 初回初期値用のパラメータを追加 ▼▼▼
        this->declare_parameter<double>("initial_pose.x", 0.2);
        this->declare_parameter<double>("initial_pose.y", 0.0);
        this->declare_parameter<double>("initial_pose.z", 2.65);
        this->declare_parameter<double>("initial_pose.roll", -90.0);
        this->declare_parameter<double>("initial_pose.pitch", 45.0);
        this->declare_parameter<double>("initial_pose.yaw", 0.0);

        // -0.1 0.4 2.55
        // 180 90 90
        // ▲▲▲ 変更点 ▲▲▲

        // CADモデルをファイルから読み込み
        load_cad_model();
        load_cad_model_2();

        // Publisher
        aligned_cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/aligned_cloud", 10);

        initial_pose_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/initial_pose_cloud", 10);

        // Subscriber
        sub_1_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud_1", 10, std::bind(&MatcherNode::pointcloud_callback_1, this, std::placeholders::_1));
        sub_2_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud_2", 10, std::bind(&MatcherNode::pointcloud_callback_2, this, std::placeholders::_1));
    }

private:
    void load_cad_model() 
    {
        std::string cad_path = this->get_parameter("cad_path").as_string();
        if (cad_path.empty()) 
        {
            RCLCPP_ERROR(this->get_logger(), "CAD file path is not set! Please set 'cad_path' parameter.");
            return;
        }

        RCLCPP_INFO(this->get_logger(), "Loading CAD model from: %s", cad_path.c_str());
        
        // Open3Dを使ってメッシュファイルを読み込み、点群にサンプリング
        open3d::geometry::TriangleMesh mesh;
        open3d::io::ReadTriangleMesh(cad_path, mesh);

        // CADデータの大きさ変更
        const double scale_factor = 0.01;
        mesh.Scale(scale_factor, Eigen::Vector3d(0, 0, 0)); // モデルを原点中心にスケーリング
        RCLCPP_INFO(this->get_logger(), "CAD model scaled by a factor of %f", scale_factor);
        // ▲▲▲ ここまで追加 ▲▲▲
        
        auto cad_o3d_cloud = mesh.SamplePointsUniformly(10000);

        // std::vector<Vector3d> 形式に変換して保持
        cad_data_.clear();
        cad_data_.reserve(cad_o3d_cloud->points_.size());
        for (const auto& p : cad_o3d_cloud->points_) 
        {
            cad_data_.push_back(p);
        }
        RCLCPP_INFO(this->get_logger(), "CAD model loaded and sampled into %zu points.", cad_data_.size());
    }

    void load_cad_model_2()
    {
        std::string cad_path_1 = this->get_parameter("cad_path").as_string();
        if (cad_path_1.empty()) 
        {
            RCLCPP_ERROR(this->get_logger(), "CAD file path is not set!");
            return;
        }

        RCLCPP_INFO(this->get_logger(), "Loading CAD model from: %s", cad_path_1.c_str());
        
        // メンバ変数としてメッシュを確保
        auto cad_mesh_ = std::make_shared<open3d::geometry::TriangleMesh>();
        if (!open3d::io::ReadTriangleMesh(cad_path_1, *cad_mesh_))
        {
            RCLCPP_ERROR(this->get_logger(), "Failed to read mesh file.");
            return;
        }

        // --- ここから変更: 中身を埋める処理 ---

        // 1. まず基準となるサイズへスケーリング (例: 1/100)
        const double base_scale_factor = 0.01;
        cad_mesh_->Scale(base_scale_factor, Eigen::Vector3d(0, 0, 0)); 
        
        // 結果を格納する一時リスト
        std::vector<Eigen::Vector3d> merged_points;
        
        // 2. 「層（Layer）」を作って中身を埋める
        // 1.0(表面) から 0.1(中心付近) まで、0.05刻みで縮小しながらサンプリング
        // ※ステップ数や密度は用途に合わせて調整してください
        int total_points_target = 50000; // 合計で欲しい点数
        int layers = 10;                 // 層の数
        int points_per = total_points_target / (layers * (layers + layers -2)/2);

        for (int i = 0; i < layers; ++i)
        {
            // 1.0, 0.9, 0.8 ... と係数を変える
            double layer_scale = 1.0 - (static_cast<double>(i) / layers)/5;
            
            if (layer_scale <= 0.05) break; // 中心すぎて小さすぎる場合は無視

            // 元のメッシュをコピーして縮小
            auto temp_mesh = *cad_mesh_; 
            // 既にbase_scaleされているので、さらにその中心に向かって縮小
            temp_mesh.Scale(layer_scale, temp_mesh.GetCenter()); 

            int points_per_layer = points_per * layer_scale * 10;
            // サンプリング (表面積に応じて点数を変えるのが理想だが、簡易的に等配分)
            auto cloud = temp_mesh.SamplePointsUniformly(points_per_layer);
            
            // 結果に追加
            merged_points.insert(merged_points.end(), cloud->points_.begin(), cloud->points_.end());
        }

        // 3. データをメンバ変数に保存
        cad_data_1_ = merged_points;

        RCLCPP_INFO(this->get_logger(), "CAD model volume filled. Total points: %zu", cad_data_1_.size());
    }

    void pointcloud_callback_1(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::fromROSMsg(*msg, *cloud1_);
        has_cloud1_ = true;
        last_sensor_header_ = msg->header; // ヘッダーを保存
        runMatching();
    }

    void pointcloud_callback_2(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::fromROSMsg(*msg, *cloud2_);
        has_cloud2_ = true;
        runMatching();
    }

    void runMatching()
    {
        // 両方の点群が届いていなければ処理しない
        if (!(has_cloud1_ && has_cloud2_)) 
        {
            return;
        }
        RCLCPP_INFO(this->get_logger(), "Both sensor clouds received. Running matching...");

        // 2つの点群を1つに結合
        PointCloudT::Ptr merged_cloud(new PointCloudT);
        *merged_cloud = *cloud1_ + *cloud2_;

        // ダウンサンプリング
        PointCloudT::Ptr downsampled_cloud(new PointCloudT);
        pcl::VoxelGrid<PointT> sor;
        sor.setInputCloud(merged_cloud);
        sor.setLeafSize(this->get_parameter("leaf_size").as_double(), this->get_parameter("leaf_size").as_double(), this->get_parameter("leaf_size").as_double());
        sor.filter(*downsampled_cloud);
        RCLCPP_INFO(this->get_logger(), "Merged points: %zu -> Downsampled: %zu", merged_cloud->size(), downsampled_cloud->size());

        // 初期値の決定
        Matrix4d initial_pose;
        Matrix4d initial_pose_return;
        Matrix4d start_pose_vector;
        Matrix4d result_pose;
        RCLCPP_INFO(this->get_logger(), "First run. Using initial parameters for pose.");
        // パラメータから初期値を取得
        double x = this->get_parameter("initial_pose.x").as_double();
        double y = this->get_parameter("initial_pose.y").as_double();
        double z = this->get_parameter("initial_pose.z").as_double();
        double roll_deg = this->get_parameter("initial_pose.roll").as_double();
        double pitch_deg = this->get_parameter("initial_pose.pitch").as_double();
        double yaw_deg = this->get_parameter("initial_pose.yaw").as_double();

        double roll = roll_deg * (M_PI / 180.0);
        double pitch = pitch_deg * (M_PI / 180.0);
        double yaw = yaw_deg * (M_PI / 180.0);
        
        // 回転を4x4行列に変換
        Eigen::AngleAxisd rollAngle(roll, Eigen::Vector3d::UnitX());
        Eigen::AngleAxisd pitchAngle(pitch, Eigen::Vector3d::UnitY());
        Eigen::AngleAxisd yawAngle(yaw, Eigen::Vector3d::UnitZ());
        Eigen::Quaterniond q = yawAngle * pitchAngle * rollAngle;
        
        // 初期姿勢の4x4行列を作成
        initial_pose = Matrix4d::Identity();
        initial_pose.block<3,3>(0,0) = q.toRotationMatrix();
        initial_pose.block<3,1>(0,3) = Eigen::Vector3d(x, y, z);
        
        // ▼▼▼ ここが初期姿勢のCADをPublishする部分です ▼▼▼
        // 元のCADデータをPCL形式に変換
        
        start_pose_vector = initial_pose;
        
        /*
        PointCloudT::Ptr initial_cad_cloud(new PointCloudT);
        for (const auto& p : cad_data_) 
        {
            initial_cad_cloud->points.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
        }
        // 計算した初期姿勢を適用
        pcl::transformPointCloud(*initial_cad_cloud, *initial_cad_cloud, initial_pose.cast<float>());
        
        // ROSメッセージに変換してPublish
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*initial_cad_cloud, output_msg);
        output_msg.header = last_sensor_header_; // センサーデータと同じフレームに設定
        output_msg.header.stamp = this->get_clock()->now();
        initial_pose_pub_->publish(output_msg); // メンバー変数のPublisherで配信
        RCLCPP_INFO(this->get_logger(), "Published initial CAD pose on /initial_pose_cloud for debugging.");
        // ▲▲▲ ここまで ▲▲▲
        */

        /*
        pcl::PointCloud<PointT>::Ptr CAD_cloud = convertEigenToPCL(cad_data_);
        // cloudがないわけではない
        pcl::PointCloud<PointT>::Ptr CAD_data_cloud(new pcl::PointCloud<PointT>());
        movePointCloud(CAD_cloud, initial_pose, CAD_data_cloud);
        result_pose = performICP(CAD_data_cloud, merged_cloud);
        */

        auto merged_o3d = ConvertPCLToOpen3D(*merged_cloud);
        result_pose = RefineWithICP(cad_data_, *merged_o3d, initial_pose);

        pcl::PointCloud<PointT>::Ptr CAD_cloud = convertEigenToPCL(cad_data_);
        // cloudがないわけではない
        pcl::PointCloud<PointT>::Ptr CAD_data_cloud(new pcl::PointCloud<PointT>());
        movePointCloud(CAD_cloud, initial_pose, CAD_data_cloud);
        
        /*
        // ICP実行
        Matrix4d result_pose = MatchPointCloudWithICP(
            cad_data_,
            *downsampled_cloud,
            initial_pose_return,
            this->get_parameter("max_iterations").as_int()
        );
        */

        /*
        PointCloudT::Ptr initial_cad_cloud(new PointCloudT);
        for (const auto& p : cad_data_) 
        {
            initial_cad_cloud->points.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
        }
        PointCloudT::Ptr transformed_cloud(new PointCloudT);
        movePointCloud(initial_cad_cloud, start_pose_vector, transformed_cloud);
        */
        sensor_msgs::msg::PointCloud2 start_output_msg;
        pcl::toROSMsg(*CAD_data_cloud, start_output_msg);
        start_output_msg.header = last_sensor_header_; // センサーデータと同じフレームに設定
        start_output_msg.header.stamp = this->get_clock()->now();
        initial_pose_pub_->publish(start_output_msg); // メンバー変数のPublisherで配信
        RCLCPP_INFO(this->get_logger(), "Published initial CAD pose on /initial_pose_cloud for debugging.");

        // ... (結果のコンソール表示) ...

        // 実行後処理
        last_pose_ = result_pose;
        std::cout << result_pose << std::endl;
        publishAlignedCloud(result_pose);
        has_cloud1_ = false;
        has_cloud2_ = false;
    }
    
    void publishAlignedCloud(const Matrix4d& pose)
    {
        // 元のCADデータをPCL形式に変換
        PointCloudT::Ptr cad_cloud(new PointCloudT);
        cad_cloud->points.reserve(cad_data_1_.size());
        for (const auto& p : cad_data_1_)
        {
            cad_cloud->points.emplace_back(static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()));
        }
        cad_cloud->width = static_cast<uint32_t>(cad_cloud->points.size()); cad_cloud->height = 1;

        // 計算された姿勢を適用
        PointCloudT::Ptr aligned_cloud(new PointCloudT);
        pcl::transformPointCloud(*cad_cloud, *aligned_cloud, pose.cast<float>());

        // ROSメッセージに変換
        sensor_msgs::msg::PointCloud2 output_msg;
        pcl::toROSMsg(*aligned_cloud, output_msg);
        
        // ヘッダー情報を設定 (センサーデータのフレームに合わせる)
        RCLCPP_INFO(this->get_logger(), "--- Header Info ---");
        RCLCPP_INFO(this->get_logger(), "Timestamp: %d seconds, %u nanoseconds", 
            last_sensor_header_.stamp.sec, 
            last_sensor_header_.stamp.nanosec);
        RCLCPP_INFO(this->get_logger(), "Frame ID: '%s'", last_sensor_header_.frame_id.c_str());
        output_msg.header = last_sensor_header_;
        output_msg.header.stamp = this->get_clock()->now();

        // Publish
        aligned_cloud_pub_->publish(output_msg);
        RCLCPP_INFO(this->get_logger(), "Published aligned cloud on topic '/aligned_cloud'.");
    }

    // --- メンバー変数 ---
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr aligned_cloud_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr initial_pose_pub_; 
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_1_, sub_2_;
    std::vector<Vector3d> cad_data_;
    std::vector<Vector3d> cad_data_1_;
    PointCloudT::Ptr cloud1_{new PointCloudT}, cloud2_{new PointCloudT};
    bool has_cloud1_ = false, has_cloud2_ = false;
    Matrix4d last_pose_ = Matrix4d::Identity();
    bool is_first_run_ = true;
    std_msgs::msg::Header last_sensor_header_;
};


// --- プログラムの実行部分 ---
int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MatcherNode>());
    rclcpp::shutdown();
    return 0;
}