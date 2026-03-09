#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <open3d/Open3D.h>
#include <Eigen/Dense>
#include <random>

using std::placeholders::_1;
using namespace open3d;
using namespace Eigen;

class MatcherNode : public rclcpp::Node 
{
    public:
        MatcherNode() : Node("pso_lcp_matcher_node") 
        {
            declare_parameter<std::string>("cad_path", "/home/umelab2720/CAD_data/kamera_servo.STL");
            get_parameter("cad_path", cad_path_);
            
            // STL → 点群に変換
            auto mesh = *open3d::io::CreateMeshFromFile(cad_path_);
            cad_cloud_ = *(mesh.SamplePointsUniformly(5000));
            for (auto& pt : cad_cloud_.points_) 
            {
                pt /= 100.0;  // 1/1000スケールダウン
            }   

            sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
                "/image_processing/point_cloud", 10, std::bind(&MatcherNode::pointcloud_callback, this, _1));
            pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/fix_point_cloud", 10);

            RCLCPP_INFO(this->get_logger(), "CAD model loaded from: %s", cad_path_.c_str());
        }

    private:
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_;
        std::string cad_path_;
        open3d::geometry::PointCloud cad_cloud_;

        void pointcloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg) 
        {
            pcl::PointCloud<pcl::PointXYZ> pcl_cloud;
            pcl::fromROSMsg(*msg, pcl_cloud);

            open3d::geometry::PointCloud scan_cloud;
            for (auto& p : pcl_cloud.points)
            {
                scan_cloud.points_.emplace_back(p.x, p.y, p.z);
            }
            std::vector<Vector3d> cad_pts = cad_cloud_.points_;
            VectorXd pose = PSO(cad_pts, scan_cloud, 10, 10);
            // VectorXd pose = PSO(cad_pts, scan_cloud);

            // Apply transformation
            AngleAxisd rx(pose(0), Vector3d::UnitX());
            AngleAxisd ry(pose(1), Vector3d::UnitY());
            AngleAxisd rz(pose(2), Vector3d::UnitZ());
            Matrix3d R = (rz * ry * rx).toRotationMatrix();
            Vector3d t = pose.segment<3>(3);

            geometry::PointCloud aligned;
            for (const auto& pt : cad_cloud_.points_) 
            {
                aligned.points_.push_back(R * pt + t);
            }

            // Publish result
            sensor_msgs::msg::PointCloud2 out_msg;
            pcl::PointCloud<pcl::PointXYZ> aligned_pcl;
            for (const auto& p : aligned.points_)
            {
                aligned_pcl.emplace_back(p(0), p(1), p(2));
            }
            pcl::toROSMsg(aligned_pcl, out_msg);
            out_msg.header = msg->header;
            pub_->publish(out_msg);

            RCLCPP_INFO(this->get_logger(), "Published aligned CAD point cloud");
        }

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
            std::vector<VectorXd> pos(particles);
            std::vector<VectorXd> vel(particles, VectorXd::Zero(dim));
            std::vector<VectorXd> best(particles);
            std::vector<double> best_scores(particles);

            std::random_device rd; std::mt19937 gen(rd());
            std::uniform_real_distribution<> rot(-M_PI, M_PI);
            std::uniform_real_distribution<> trans(-1.0, 1.0);
            std::uniform_real_distribution<> uni(0, 1);

            for (auto& p : pos) 
            {
                p = VectorXd(dim);
                for (int i = 0; i < 3; ++i) p(i) = rot(gen);
                for (int i = 3; i < 6; ++i) p(i) = trans(gen);
            }

            for (int i = 0; i < particles; ++i) 
            {
                best_scores[i] = Evaluate(source, target, pos[i]);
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
};


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MatcherNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
