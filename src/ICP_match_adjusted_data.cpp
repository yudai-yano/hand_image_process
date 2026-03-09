#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/registration/icp.h>
#include <pcl/point_types.h>
#include <memory>               // std::make_shared
#include <pcl/memory.h>         // pcl::make_shared

#include <mutex>
#include <vector>

#include <open3d/Open3D.h>
#include <Eigen/Dense>
#include <random>

using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;
using namespace std::chrono_literals;
using namespace open3d::geometry;
using namespace open3d::pipelines::registration;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Eigen::Matrix4d;

// --- 評価関数、PSO、LCP 以下同じ（省略） ---
int CountMatchingPoints(const std::vector<Vector3d>& src, const geometry::PointCloud& target, double threshold = 0.01) 
{
    geometry::KDTreeFlann target_kd(target);
    int count = 0;
    for (const auto& pt : src) 
    {
        std::vector<int> idx(1);
        std::vector<double> dist(1);
        if (target_kd.SearchKNN(pt, 1, idx, dist) > 0 && sqrt(dist[0]) < threshold)
        {
            count++;
        }
    }
    return count;
}

double Evaluate(const std::vector<Vector3d>& source, const geometry::PointCloud& target, const VectorXd& particle) 
{
    AngleAxisd rx(particle(0), Vector3d::UnitX());
    AngleAxisd ry(particle(1), Vector3d::UnitY());
    AngleAxisd rz(particle(2), Vector3d::UnitZ());
    Matrix3d R = (rz * ry * rx).toRotationMatrix();
    Vector3d t = particle.segment<3>(3);

    std::vector<Vector3d> transformed;
    for (const auto& p : source) transformed.push_back(R * p + t);
    return -CountMatchingPoints(transformed, target);
}

VectorXd PSO(const std::vector<Vector3d>& source, const geometry::PointCloud& target, int particles = 30, int iter = 50) 
{
    const int dim = 6;
    const double tx_min = -1.0, tx_max = 2.0;
    const double ty_min = -1.0, ty_max = 1.0;
    const double tz_min = 3.5, tz_max = 1.5;

    std::vector<VectorXd> pos(particles);
    std::vector<VectorXd> vel(particles, VectorXd::Zero(dim));
    std::vector<VectorXd> best(particles);
    std::vector<double> best_scores(particles);

    std::random_device rd; std::mt19937 gen(rd());
    std::uniform_real_distribution<> rot(-M_PI, M_PI);
    std::uniform_real_distribution<> trans(-1.0, 1.0);
    std::uniform_real_distribution<> tx( tx_min, tx_max );
    std::uniform_real_distribution<> ty( ty_min, ty_max );
    std::uniform_real_distribution<> tz( tz_min, tz_max );
    std::uniform_real_distribution<> uni(0, 1);

    for (auto& p : pos) 
    {
        p = VectorXd(dim);
        for (int i = 0; i < 3; ++i) p(i) = rot(gen);
        // for (int i = 3; i < 6; ++i) p(i) = trans(gen);
        p(3) = tx(gen);  // x
        p(4) = ty(gen);  // y
        p(5) = tz(gen);  // z
    }

    // std::cout << "ゴミ" << std::endl;

    for (int i = 0; i < particles; ++i) 
    {
        best_scores[i] = Evaluate(source, target, pos[i]);
        /*
        if (pos[i](3) < tx_min || pos[i](3) > tx_max || pos[i](4) < ty_min || pos[i](4) > ty_max || pos[i](5) < tz_min || pos[i](5) > tz_max)
        {
            std::cout << "ゴミ" << std::endl;
        }
        */
        best[i] = pos[i];
    }

    VectorXd gbest = best[0];
    double gscore = best_scores[0];
    for (int i = 1; i < particles; ++i) 
    {
        if (best_scores[i] < gscore) 
        {
            gscore = best_scores[i];
            gbest = best[i];
        }
    }

    for (int it = 0; it < iter; ++it) 
    {
        for (int i = 0; i < particles; ++i) 
        {
            VectorXd r1 = VectorXd::NullaryExpr(dim, [&]() { return uni(gen); });
            VectorXd r2 = VectorXd::NullaryExpr(dim, [&]() { return uni(gen); });
            vel[i] = 0.5 * vel[i] + 1.5 * r1.cwiseProduct(best[i] - pos[i]) + 1.5 * r2.cwiseProduct(gbest - pos[i]);
            pos[i] += vel[i];

            /*
            bool out_of_range = false;
            
            if (pos[i](3) < tx_min || pos[i](3) > tx_max ||
                pos[i](4) < ty_min || pos[i](4) > ty_max ||
                pos[i](5) < tz_min || pos[i](5) > tz_max)
            {
                out_of_range = true;
            }
            
            if (out_of_range) 
            {
                for (int d = 0; d < 3; ++d) pos[i](d) = -M_PI + uni(gen) * (M_PI + M_PI);
                pos[i](3)  = tx_min + uni(gen) * (tx_max - tx_min);
                pos[i](4)  = ty_min + uni(gen) * (ty_max - ty_min);
                pos[i](5)  = tz_min + uni(gen) * (tz_max - tz_min);
                
                // 再初期化したら速度もリセット
                vel[i].setZero();
            }
            */

            if (pos[i](3) < tx_min || pos[i](3) > tx_max || pos[i](4) < ty_min || pos[i](4) > ty_max || pos[i](5) < tz_min || pos[i](5) > tz_max)
            {
                // std::cout << "ゴミ" << std::endl;
            }

            double score = Evaluate(source, target, pos[i]);
            if (score < best_scores[i]) 
            {
                best_scores[i] = score;
                best[i] = pos[i];
            }
            if (score < gscore) 
            {
                gscore = score;
                gbest = pos[i];
            }
        }
    }
    return gbest;
}

// --- ICPで精密位置合わせ ---
Matrix4d RefineWithICP(const std::vector<Vector3d>& source_pts,
                       const PointCloud& target,
                       const Matrix4d& init_transform,
                       double threshold = 0.02)
{
    auto source_ptr = std::make_shared<PointCloud>();
    source_ptr->points_ = source_pts;

    auto target_ptr = std::make_shared<PointCloud>(target);

    // 法線を推定
    source_ptr->EstimateNormals(open3d::geometry::KDTreeSearchParamHybrid(0.05, 30));
    target_ptr->EstimateNormals(open3d::geometry::KDTreeSearchParamHybrid(0.05, 30));

    // Point-to-Plane でより精細に補正
    auto result = RegistrationICP(
        *source_ptr, *target_ptr, threshold, init_transform,
        TransformationEstimationPointToPlane(),
        ICPConvergenceCriteria(1e-9, 1e-9, 200)
    );

    return result.transformation_;
}

// --- 粒子ベクトル → 変換行列 ---
Matrix4d ParticleToTransform(const VectorXd& particle) 
{
    Eigen::AngleAxisd rx(particle(0), Vector3d::UnitX());
    Eigen::AngleAxisd ry(particle(1), Vector3d::UnitY());
    Eigen::AngleAxisd rz(particle(2), Vector3d::UnitZ());
    Eigen::Matrix3d R = (rz * ry * rx).toRotationMatrix();
    Vector3d t = particle.segment<3>(3);

    Matrix4d T = Matrix4d::Identity();
    T.block<3,3>(0,0) = R;
    T.block<3,1>(0,3) = t;
    return T;
}

// --- PSO + ICP による点群マッチング関数 ---
Matrix4d MatchPointCloudWithPSOandICP(const PointCloud& source_cloud,
    const PointCloud& target_cloud,
    int pso_particles = 10,
    int pso_iter = 20,
    double icp_threshold = 0.02)
{
    // 点群から Vector3d 配列を取り出す
    std::vector<Vector3d> source_points = source_cloud.points_;

    // 1. PSO で初期位置合わせ
    VectorXd pso_result = PSO(source_points, target_cloud, pso_particles, pso_iter);
    Matrix4d T_pso = ParticleToTransform(pso_result);

    // 2. ICP で精密位置合わせ
    Matrix4d T_icp = RefineWithICP(source_points, target_cloud, T_pso, icp_threshold);

    return T_icp;
}

std::shared_ptr<open3d::geometry::PointCloud> ConvertPCLtoOpen3D(pcl::PointCloud<pcl::PointXYZ>::Ptr pcl_cloud)
{
    auto o3d_cloud = std::make_shared<open3d::geometry::PointCloud>();
    for (const auto& pt : pcl_cloud->points) {
        o3d_cloud->points_.emplace_back(pt.x, pt.y, pt.z);
    }
    return o3d_cloud;
}

pcl::PointCloud<pcl::PointXYZ>::Ptr ConvertOpen3DToPCL(const std::shared_ptr<open3d::geometry::PointCloud>& o3d_cloud)
{
    auto pcl_cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>();
    for (const auto& pt : o3d_cloud->points_)
    {
        pcl_cloud->points.emplace_back(pt(0), pt(1), pt(2));
    }
    pcl_cloud->width = static_cast<uint32_t>(pcl_cloud->points.size());
    pcl_cloud->height = 1;
    pcl_cloud->is_dense = true;
    return pcl_cloud;
}

class ICPMatcherNode : public rclcpp::Node
{
public:
pcl::PointCloud<pcl::PointXYZ> pcl_cloud_1;
pcl::PointCloud<pcl::PointXYZ> pcl_cloud_2;
sensor_msgs::msg::PointCloud2::SharedPtr msg_1;

    ICPMatcherNode() : Node("icp_matcher_node")
    {
        // テンプレート7つsubscribe
        for (int i = 0; i < 7; ++i) {
            std::string topic = "mesh_pointcloud_" + std::to_string(i);
            auto sub = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                topic, 10, [this, i]
                (const sensor_msgs::msg::PointCloud2::SharedPtr msg) 
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
                    pcl::fromROSMsg(*msg, *cloud);
                    templates_[i] = cloud;
                    received_[i] = true;
                }
                );
            template_subs_.push_back(sub);
        }

        sub_1_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud_1", 10, std::bind(&ICPMatcherNode::pointcloud_callback_1, this, _1));
        sub_2_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud_2", 10, std::bind(&ICPMatcherNode::pointcloud_callback_2, this, _1));

        corrected_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("corrected_cloud", 10);
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(1000),
            std::bind(&ICPMatcherNode::timer_callback, this));
    }

private:
    std::vector<rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr> template_subs_;
    std::array<pcl::PointCloud<pcl::PointXYZ>::Ptr, 7> templates_{
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::array<bool, 7> received_{false, false, false, false, false, false, false};
    std::mutex mutex_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_1_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_2_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr corrected_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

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

        std::lock_guard<std::mutex> lock(mutex_);

        if (std::any_of(received_.begin(), received_.end(), [](bool v){ return !v; })) 
        {
            RCLCPP_INFO(this->get_logger(), "Waiting for all template and camera clouds...");
            return;
        }
        /*
        double best_score = std::numeric_limits<double>::max();
        int best_idx = -1;
        pcl::PointCloud<pcl::PointXYZ> aligned_best;

        auto pcl_cloud_1_ptr = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>(pcl_cloud_1);

        for (int i = 0; i < 7; ++i) 
        {
            pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
            icp.setInputSource(pcl_cloud_1_ptr);
            icp.setInputTarget(templates_[i]);
            pcl::PointCloud<pcl::PointXYZ> aligned;
            icp.align(aligned);

            if (icp.hasConverged() && icp.getFitnessScore() < best_score) 
            {
                best_score = icp.getFitnessScore();
                best_idx = i;
                aligned_best = aligned;
            }
        }

        if (best_idx == -1) 
        {
            RCLCPP_WARN(this->get_logger(), "ICP failed to converge for all templates.");
            return;
        }

        RCLCPP_INFO(this->get_logger(), "Best match: template %d, fitness score: %f", best_idx, best_score);
        */
       auto pcl_cloud_1_ptr = pcl::make_shared<pcl::PointCloud<pcl::PointXYZ>>(pcl_cloud_1);
        pcl::PointCloud<pcl::PointXYZ>::Ptr matched_template(new pcl::PointCloud<pcl::PointXYZ>);

        int best_idx = -1;
        double best_score = std::numeric_limits<double>::max();

        for (int i = 0; i < 7; ++i) {
            pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
            icp.setInputSource(pcl_cloud_1_ptr);
            icp.setInputTarget(templates_[i]);

            pcl::PointCloud<pcl::PointXYZ> dummy_result;
            icp.align(dummy_result);

            if (icp.hasConverged()) {
                double score = icp.getFitnessScore();
                if (score < best_score) {
                    best_score = score;
                    best_idx = i;
                }
            }
        }

        if (best_idx >= 0) {
            // マッチしたテンプレートをコピー
            *matched_template = *(templates_[best_idx]);

            RCLCPP_INFO(this->get_logger(), "Matched template index: %d, score: %.5f", best_idx, best_score);
        } else {
            RCLCPP_WARN(this->get_logger(), "No matching template found.");
        }

        // PCL → Open3D に変換
        // pcl::PointCloud<pcl::PointXYZ> aligned_best; があるとき

        auto aligned_best_ptr = std::make_shared<pcl::PointCloud<pcl::PointXYZ>>(*matched_template);

        auto o3d_cloud = ConvertPCLtoOpen3D(aligned_best_ptr);


        auto target_cloud_o3d = ConvertPCLtoOpen3D(pcl_cloud_1_ptr); // こちらも必要に応じて変換

        // PSO+ICP
        Matrix4d T_icp = MatchPointCloudWithPSOandICP(*o3d_cloud, *target_cloud_o3d);

        // 補正後に transform
        o3d_cloud->Transform(T_icp);

        auto pcl_aligned = ConvertOpen3DToPCL(o3d_cloud);

        // publish
        sensor_msgs::msg::PointCloud2 msg_out;
        pcl::toROSMsg(*pcl_aligned, msg_out);
        // pcl::toROSMsg(*matched_template, msg_out);
        msg_out.header = msg_1->header;
        corrected_pub_->publish(msg_out);
    }
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ICPMatcherNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
