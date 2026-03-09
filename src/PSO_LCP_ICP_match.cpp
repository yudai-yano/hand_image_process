#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl/io/ply_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/msg/transform_stamped.h>

// openGR
#include <gr/algorithms/matchBase.h>

#include <open3d/Open3D.h>
#include <Eigen/Dense>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <random>
#include <gr/algorithms/FunctorSuper4pcs.h>
#include <gr/accelerators/utils.h>

using namespace gr;
using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;
using namespace std::chrono_literals;
using namespace open3d::geometry;
using namespace open3d::pipelines::registration;
using Eigen::Vector3d;
using Eigen::VectorXd;
using Eigen::Matrix4d;

// =================================================================================
// == 中核となる関数群 (ROSに非依存)
// =================================================================================

// openGRはgithubあるけど、見てもよくわからない（誰か教えて）
/*
Matrix4d openGR_ICP(const std::vector<Vector3d>& CAD_pts,
                    const PointCloud& camera_cloud)
{
    Matrix4d T_icp;
    float lcp = gr::MatchBase<PointT>::ComputeTransformation(camera_cloud, CAD_pts, T_icp);

    return T_icp;
}
*/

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
    // std::vector<Vector3d> → PointCloud に変換
    auto source_ptr = std::make_shared<PointCloud>();
    source_ptr->points_ = source_pts;

    auto result = RegistrationICP(
        *source_ptr, target, threshold, init_transform,
        TransformationEstimationPointToPoint(),
        ICPConvergenceCriteria(1e-8, 1e-8, 250)
    );
    return result.transformation_;
}


/// LCP+ICPマッチング（Open3D + OpenGRベース）
/// param templates 複数のCAD点群（Vector3d配列）
/// param input_cloud 入力点群（Open3D PointCloud）
/// param best_template_idx 最も一致したテンプレートのインデックス
/// return 最終変換行列（Matrix4d）
/*
Matrix4d RunLCPICP(const std::vector<std::vector<Vector3d>> templates,
                   const PointCloud& input_cloud,
                   const Matrix4d& init_transform,
                   double threshold = 0.02)
{

    float best_score = -1.0f;
    int best_template_idx = -1;
    Matrix4d best_lcp_transform = Matrix4d::Identity();

    // 入力点群をOpenGR形式に変換
    std::vector<Point3D<float>> set_input;
    for (const auto& pt : input_cloud.points_) {
        set_input.emplace_back(static_cast<float>(pt(0)),
                               static_cast<float>(pt(1)),
                               static_cast<float>(pt(2)), 0);
    }

    // ====== LCP (Super4PCS) ======
    for (size_t i = 0; i < templates.size(); ++i) {
        const auto& template_pts = templates[i];
        std::vector<Point3D<float>> set_template;
        for (const auto& pt : template_pts) {
            set_template.emplace_back(static_cast<float>(pt(0)),
                                      static_cast<float>(pt(1)),
                                      static_cast<float>(pt(2)), 0);
        }

        Match4PCSOptions options;
        options.overlap_estimation = 0.6;
        options.delta = 0.01;
        options.max_normal_difference = 90.0;
        options.nb_sample_points = 1000;

        gr::FunctorSuper4PCS<Point3D<float>, Point3D<float>> matcher(options);
        gr::MatchSuper4PCS::TransformVisitor visitor;

        Eigen::Matrix4f transform_f;
        float score = matcher.ComputeTransformation(set_template, set_input, transform_f, visitor);

        if (score > best_score) {
            best_score = score;
            best_template_idx = static_cast<int>(i);
            best_lcp_transform = transform_f.cast<double>();
        }
    }

    if (best_template_idx < 0) {
        std::cerr << "[LCP] No match found.\n";
        return Matrix4d::Identity();
    }

    // ====== ICP 精緻化（Open3D） ======
    auto source_ptr = std::make_shared<PointCloud>();
    for (const auto& pt : templates[best_template_idx]) {
        source_ptr->points_.emplace_back(pt);
    }

    auto transformed_ptr = std::make_shared<PointCloud>(source);
    transformed_ptr->Transform(best_lcp_transform);


    auto result = RegistrationICP(
        *source_ptr, input_cloud, threshold, init_transform,
        TransformationEstimationPointToPoint(),
        ICPConvergenceCriteria(1e-8, 1e-8, 250)
    );

    return result.transformation_ * best_lcp_transform;
}
*/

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
Matrix4d MatchPointCloudWithPSO(const std::vector<Vector3d>& source,
                                      const PointCloud& target,
                                      int pso_particles = 30,
                                      int pso_iter = 50)
{
    // 1. PSO で初期位置合わせ
    VectorXd pso_result = PSO(source, target, pso_particles, pso_iter);
    Matrix4d T_pso = ParticleToTransform(pso_result);

    return T_pso;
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

            // Matrix4d T_icp = perform_matching_with_custom_types(cad_pts, scan_cloud);
            Matrix4d T_PSO = MatchPointCloudWithPSO(cad_pts, scan_cloud, 10, 20);

            /*
            // ===== 変換を適用して点群を整列 =====
            geometry::PointCloud aligned = cad_cloud_;
            aligned.Transform(T_PSO);

            std::vector<Vector3d> correct_cad_pts = aligned.points_;
            */
           
            Matrix4d T_ICP = openGR_ICP(cad_pts, scan_cloud);

            geometry::PointCloud correct_aligned = aligned;
            correct_aligned.Transform(T_ICP);

            // ===== ROSでPublish用にPCLへ変換 =====
            pcl::PointCloud<pcl::PointXYZ> aligned_pcl;
            for (const auto& p : correct_aligned.points_)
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
