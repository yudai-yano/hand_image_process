#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <rclcpp/rclcpp.hpp>
#include <pcl/point_cloud.h>
#include <pcl/io/pcd_io.h>
#include <pcl/common/common.h>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <pcl_conversions/pcl_conversions.h>

class standard_deviation : public rclcpp::Node
{
public:
    standard_deviation()
        : Node("standard_deviation")
    {
        subscription_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
            "/image_processing/point_cloud", 10, std::bind(&standard_deviation::pointCloudCallback, this, std::placeholders::_1));
    }

private:
    void pointCloudCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
    {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(*msg, *cloud);

        // 標準偏差の計算
        // double std_dev_x, std_dev_y, std_dev_z;
        // pcl::computeMeanAndStddev(*cloud, std_dev_x, std_dev_y, std_dev_z);

        // RCLCPP_INFO(this->get_logger(), "Standard Deviation - X: %f, Y: %f, Z: %f", std_dev_x, std_dev_y, std_dev_z);

        double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
        size_t count = cloud->size();

        for (auto& point : cloud->points)
        {
            sum_x += point.x;
            sum_y += point.y;
            sum_z += point.z;
        }

        // 平均値の計算
        double mean_x = sum_x / count;
        double mean_y = sum_y / count;
        double mean_z = sum_z / count;

        // 標準偏差の計算
        double variance_x = 0.0, variance_y = 0.0, variance_z = 0.0;
        for (auto& point : cloud->points)
        {
            variance_x += (point.x - mean_x) * (point.x - mean_x);
            variance_y += (point.y - mean_y) * (point.y - mean_y);
            variance_z += (point.z - mean_z) * (point.z - mean_z);
        }

        variance_x /= count;
        variance_y /= count;
        variance_z /= count;

        double std_dev_x = sqrt(variance_x);
        double std_dev_y = sqrt(variance_y);
        double std_dev_z = sqrt(variance_z);

        RCLCPP_INFO(this->get_logger(), "Standard Deviation - X: %f, Y: %f, Z: %f", std_dev_x, std_dev_y, std_dev_z);

        // 標準偏差データを別のトピックにパブリッシュする
        // std_msgs::msg::Float64MultiArray std_dev_msg;
        // std_dev_msg.data = {std_dev_x, std_dev_y, std_dev_z};
        // std_dev_pub_->publish(std_dev_msg);
    }

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr subscription_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<standard_deviation>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}