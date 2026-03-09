#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <Eigen/Dense>

class MahalanobisDistanceNode : public rclcpp::Node
{
public:
    MahalanobisDistanceNode()
        : Node("mahalanobis_distance_node")
    {
        subscription_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud", 10, std::bind(&MahalanobisDistanceNode::pointCloudCallback, this, std::placeholders::_1));
    }

private:
    void calculateMahalanobisDistance(const Eigen::MatrixXd &data, std::vector<double> &distances)
    {
        Eigen::VectorXd mean_vector = data.colwise().mean();
        if (mean_vector.size() == 0) 
        {
            RCLCPP_INFO(this->get_logger(), "各列の平均がない");
        }
        else
        {
            // Eigen::MatrixXd cov_matrix = (data.rowwise() - mean_vector.transpose()).transpose().covariance();
            Eigen::MatrixXd cov_matrix = (data.rowwise() - mean_vector.transpose()).transpose();
            cov_matrix = (cov_matrix * cov_matrix.transpose()) / (data.rows() - 1);

            Eigen::MatrixXd inv_cov_matrix = cov_matrix.inverse();

            // for文でエラーが起きてる
            for (int i = 0; i < data.rows(); ++i)
            {
                // std::cout << "Row " << i << ": " << data.row(i) << "\n";
                // std::cout << "平均" << mean_vector << "\n";
                // ここでエラーが発生してる
                Eigen::VectorXd diff = data.row(i).transpose() - mean_vector;
                // RCLCPP_INFO(this->get_logger(), "多分ここでエラー？");
                double distance = diff.transpose() * inv_cov_matrix * diff;
                distances.push_back(distance);
            }
        }
    }

    void pointCloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr point_cloud_msg)
    {
        sensor_msgs::PointCloud2Iterator<float> iter_x(*point_cloud_msg, "x");
        sensor_msgs::PointCloud2Iterator<float> iter_y(*point_cloud_msg, "y");
        sensor_msgs::PointCloud2Iterator<float> iter_z(*point_cloud_msg, "z");

        Eigen::MatrixXd data(point_cloud_msg->height * point_cloud_msg->width, 3);
        int index = 0;

        // ここまでは行ける
        // RCLCPP_INFO(this->get_logger(), "最初の計算まで行けてるよ");

        while (iter_x != iter_x.end())
        {
            data(index, 0) = *iter_x;
            data(index, 1) = *iter_y;
            data(index, 2) = *iter_z;
            ++iter_x;
            ++iter_y;
            ++iter_z;
            ++index;
        }
        // ここまでも行ける
        // RCLCPP_INFO(this->get_logger(), "行列にできてるよ");

        std::cout << data << std::endl;
        std::vector<double> mahalanobis_distances;
        calculateMahalanobisDistance(data, mahalanobis_distances);
        // ここでエラー
        // RCLCPP_INFO(this->get_logger(), "多分ここでエラー？");

        double average_distance = std::accumulate(mahalanobis_distances.begin(), mahalanobis_distances.end(), 0.0) / mahalanobis_distances.size();
        RCLCPP_INFO(this->get_logger(), "平均マハラノビス距離: %f", average_distance);
    }

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subscription_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MahalanobisDistanceNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}