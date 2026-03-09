#include <chrono>
#include <iostream>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/header.hpp"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <image_transport/image_transport.hpp>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/kdtree/kdtree_flann.h>

using namespace std::chrono_literals;

std::pair<pcl::PointCloud<pcl::PointXYZRGB>::Ptr, pcl::PointCloud<pcl::PointXYZRGB>::Ptr> generatePointCloud(cv::Mat color_image, cv::Mat depth_image, cv::Mat real_image, Eigen::Matrix3d rotation, Eigen::Vector3d parallel, int type = 0)
{
  auto cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
  auto cloud_supple = pcl::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();
  cloud->clear();
  cloud_supple->clear();
  const float depth_scale = 0.01f; // 深度スケール
  const float fx = 430.066f; // カメラの焦点距離
  const float fy = 430.066f;
  const float cx = 424.0f; // 画像中心のx座標
  const float cy = 240.0f; // 画像中心のy座標
  std::vector<std::vector<float>> coordinate;
  std::vector<float> coordinate_a;
  std::vector<std::vector<float>> coordinate_supple;
  std::vector<float> coordinate_supple_a;        

  coordinate = {};

  for (int v = 0; v < color_image.rows; v++)
  {
    for (int u = 0; u < color_image.cols; u++)//float distance=0; distance<depth_image_.cols; distance+,
    {
      //座標ごとのdepthの算出
      // uint16_t depth_value = cv_depth_image.at<uint16_t>(v, u);
      // if (depth_value == 0) continue;

      //img_HSVの明度が0でなければ，処理を行う
      int bright = color_image.at<cv::Vec3b>(v, u)[2];
      if (bright == 0)
      {}
      else
      {
        //std::cout << "Point [ " << v << " ," << u << " ]" << std::endl;
        //座標ごとのdepthの算出
        uint16_t depth_value = depth_image.at<uint16_t>(v, u);
        if (depth_value == 0) continue;
        pcl::PointXYZRGB point;
        point.z = depth_value * depth_scale;
        point.x = (u - cx) * point.z / fx;
        point.y = (v - cy) * point.z / fy;

        // float l = point.x * point.x + point.y * point.y;
        // point.z = std::sqrt(point.z * point.z - l);
        // std::cout << "{x, y, z} = {" << point.x << " ," << point.y << " ," << point.z << "}" << std::endl;

        if (type == 1)
        {
          point.z = point.z * (-1);
          point.x = point.x * (-1);
        }

        Eigen::Vector3d point_in(point.x, point.y, point.z);
        Eigen::Vector3d point_out = rotation * point_in + parallel;

        point.x = point_out.x();
        point.y = point_out.y();
        point.z = point_out.z();

        coordinate_a = {point.x, point.y, point.z};
        coordinate.push_back(coordinate_a);
        
        point.b = real_image.at<cv::Vec3b>(v, u)[0];
        point.g = real_image.at<cv::Vec3b>(v, u)[1];
        point.r = real_image.at<cv::Vec3b>(v, u)[2];
        
        cloud->points.push_back(point);
      }

      uint16_t depth_value = depth_image.at<uint16_t>(v, u);

      pcl::PointXYZRGB point_supple;
      if (!depth_value == 0 && depth_value < 250.0)
      {
        int num_steps = static_cast<int>(std::round((2.5 - depth_value * depth_scale) / 0.05));
        for (int j = 0; j <= num_steps; ++j)
        {
          point_supple.z = depth_value * depth_scale + j * 0.05;
          point_supple.x = (u - cx) * point_supple.z / fx;
          point_supple.y = (v - cy) * point_supple.z / fy;

          // どっちのカメラか
          if (type == 1)
          {
            point_supple.z = point_supple.z * (-1);
            point_supple.x = point_supple.x * (-1);
          }

          Eigen::Vector3d point_supple_in(point_supple.x, point_supple.y, point_supple.z);
          Eigen::Vector3d point_supple_out = rotation * point_supple_in + parallel;

          point_supple.x = point_supple_out.x();
          point_supple.y = point_supple_out.y();
          point_supple.z = point_supple_out.z();

          /*
          coordinate_supple_a = {point_supple.x, point_supple.y, point_supple.z};
          coordinate_supple.push_back(coordinate_supple_a);
          */

          cloud_supple->points.push_back(point_supple);
        }
      }
    }
  }
  return std::make_pair(cloud, cloud_supple);
}

pcl::PointCloud<pcl::PointXYZRGB>::Ptr filterCloudByProximityRGB(
    const pcl::PointCloud<pcl::PointXYZRGB>& cloud_to_filter,   // オブジェクトの参照に変更
    const pcl::PointCloud<pcl::PointXYZRGB>& reference_cloud, // オブジェクトの参照に変更
    float radius) 
{
    auto filtered_cloud = pcl::make_shared<pcl::PointCloud<pcl::PointXYZRGB>>();

    // メンバーアクセスを -> から . に変更
    if (cloud_to_filter.empty() || reference_cloud.empty()) 
    {
      std::cout << "もともとの点群なし" << std::endl;
      return filtered_cloud;
    }

    auto kdtree = pcl::make_shared<pcl::KdTreeFLANN<pcl::PointXYZRGB>>();
    
    // setInputCloudはポインタを要求するため、オブジェクトからポインタを作成して渡す
    kdtree->setInputCloud(reference_cloud.makeShared());

    // メンバーアクセスを * (デリファレンス) 不要に変更
    for (const auto& search_point : cloud_to_filter) 
    {
        std::vector<int> point_indices;
        std::vector<float> point_squared_distances;

        int neighbors_found = kdtree->radiusSearch(
            search_point, radius, point_indices, point_squared_distances);

        if (neighbors_found > 0) 
        {
          std::cout << neighbors_found << std::endl;
          filtered_cloud->push_back(search_point);
        }
        else
        {
          std::cout << "0" << std::endl;
        }
    }

    return filtered_cloud;
}

class MinimalImageSubscriber : public rclcpp::Node
{
public:
  cv::Mat cv_color_image_1;
  cv::Mat cv_depth_image_1;
  cv::Mat cv_real_image_1;
  cv::Mat cv_color_image_2;
  cv::Mat cv_depth_image_2;
  cv::Mat cv_real_image_2;

  pcl::PointCloud<pcl::PointXYZRGB> point_cloud;
  pcl::PointCloud<pcl::PointXYZRGB> point_cloud_supple_1;
  pcl::PointCloud<pcl::PointXYZRGB> point_cloud_supple_2;

  pcl::PointCloud<pcl::PointXYZRGB>::Ptr destination_cloud;

  MinimalImageSubscriber() : Node("opencv_image_subscriber")
  {
    // Initialize subscriber
    
    // 2台用
    Real_image_1_ = this->create_subscription<sensor_msgs::msg::Image>(
     "/camera1/camera/color/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Real_image_callback_1, this, std::placeholders::_1));
    Depth_image_1_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/camera1/camera/depth/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Depth_image_callback_1, this, std::placeholders::_1));
    Color_image_1_ = this->create_subscription<sensor_msgs::msg::Image>(
     "/image_processing/process_image1", 10, std::bind(&MinimalImageSubscriber::Color_image_callback_1, this, std::placeholders::_1));
    Real_image_2_ = this->create_subscription<sensor_msgs::msg::Image>(
     "/camera2/camera/color/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Real_image_callback_2, this, std::placeholders::_1));
    Depth_image_2_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/camera2/camera/depth/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Depth_image_callback_2, this, std::placeholders::_1));
    Color_image_2_ = this->create_subscription<sensor_msgs::msg::Image>(
     "/image_processing/process_image2", 10, std::bind(&MinimalImageSubscriber::Color_image_callback_2, this, std::placeholders::_1));
    point_publisher_1_ =
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud_1", 10);
    timer_1_ = this->create_wall_timer(
        500ms, std::bind(&MinimalImageSubscriber::timer_callback_1, this));
    point_publisher_2_ =
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud_2", 10);
    timer_2_ = this->create_wall_timer(
        500ms, std::bind(&MinimalImageSubscriber::timer_callback_2, this));
    point_publisher_supple_1_ = 
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud_supple_1", 10);
    point_publisher_supple_2_ = 
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud_supple_2", 10);
    point_publisher_3_ =
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud_supple", 10);

    /*
    // 1台用
    Real_image_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/camera/camera/color/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Real_image_callback, this, std::placeholders::_1));
    Depth_image_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/camera/camera/depth/image_rect_raw", 10, std::bind(&MinimalImageSubscriber::Depth_image_callback, this, std::placeholders::_1));
    Color_image_ = this->create_subscription<sensor_msgs::msg::Image>(
      "/image_processing/process_image1", 10, std::bind(&MinimalImageSubscriber::Color_image_callback, this, std::placeholders::_1));
    point_publisher_ =
        this->create_publisher<sensor_msgs::msg::PointCloud2>("/image_processing/point_cloud", 10);
    timer_ = this->create_wall_timer(
        500ms, std::bind(&MinimalImageSubscriber::timer_callback, this));
    */
  }

private:
  void Real_image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    // RCLCPP_INFO(this->get_logger(), "success");
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_real_image_1 = cv_bridge::toCvCopy(msg, "bgr8")->image;
        //RCLCPP_INFO(this->get_logger(), "ここまでいった");

        // Display image
        cv::imshow("Subscribed real Image", cv_real_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Color_image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv::Mat sub_image = cv_bridge::toCvCopy(msg)->image;
        cv::imshow("Subscribed Color Image", sub_image);
        cv::cvtColor(sub_image, cv_color_image_1, cv::COLOR_BGR2HSV);

        // Display image
        cv::imshow("Subscribed Color Image", cv_color_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Depth_image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_depth_image_1 = cv_bridge::toCvCopy(msg)->image;

        // Display image
        cv::imshow("Subscribed Depth Image", cv_depth_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in depth.", msg->encoding.c_str());
      }
    }
  }

  void Real_image_callback_1(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    // RCLCPP_INFO(this->get_logger(), "success");
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_real_image_1 = cv_bridge::toCvCopy(msg, "bgr8")->image;
        //RCLCPP_INFO(this->get_logger(), "ここまでいった");

        // Display image
        cv::imshow("Subscribed real Image_1", cv_real_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Color_image_callback_1(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv::Mat sub_image_1 = cv_bridge::toCvCopy(msg)->image;
        cv::imshow("Subscribed Color Image_1", sub_image_1);
        cv::cvtColor(sub_image_1, cv_color_image_1, cv::COLOR_BGR2HSV);

        // Display image
        cv::imshow("Subscribed Color Image_1", cv_color_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Depth_image_callback_1(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_depth_image_1 = cv_bridge::toCvCopy(msg)->image;

        // Display image
        cv::imshow("Subscribed Depth Image_1", cv_depth_image_1);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in depth.", msg->encoding.c_str());
      }
    }
  }

  void Real_image_callback_2(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    // RCLCPP_INFO(this->get_logger(), "success");
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_real_image_2 = cv_bridge::toCvCopy(msg, "bgr8")->image;
        //RCLCPP_INFO(this->get_logger(), "ここまでいった");

        // Display image
        cv::imshow("Subscribed real Image_2", cv_real_image_2);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Color_image_callback_2(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty()) 
    {
      RCLCPP_ERROR(this->get_logger(), "Received empty image data.");
      return;
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv::Mat sub_image_2 = cv_bridge::toCvCopy(msg)->image;
        cv::imshow("Subscribed Color Image_2", sub_image_2);
        cv::cvtColor(sub_image_2, cv_color_image_2, cv::COLOR_BGR2HSV);

        // Display image
        cv::imshow("Subscribed Color Image_2", cv_color_image_2);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in color.", msg->encoding.c_str());
      }
    }
  }

  void Depth_image_callback_2(const sensor_msgs::msg::Image::SharedPtr msg)
  {
    if (msg->data.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }

    else
    {
      try 
      {
        // Convert ROS image message to OpenCV image
        cv_depth_image_2 = cv_bridge::toCvCopy(msg)->image;

        // Display image
        cv::imshow("Subscribed Depth Image_2", cv_depth_image_2);
        cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
      } 
      catch (cv_bridge::Exception& e) 
      {
        RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' in depth.", msg->encoding.c_str());
      }
    }
  }

  void timer_callback_1()
  {
    if (cv_color_image_1.empty() || cv_depth_image_1.empty() || cv_real_image_1.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }
    else
    {
      Eigen::Matrix3d R_standard;
      R_standard << 1.0, 0.0, 0.0,
              0.0, 1.0, 0.0,
              0.0, 0.0, 1.0;

      Eigen::Vector3d T_standard;
      T_standard << 0.0,
              0.0,
              0.0;

      // point_cloud = generatePointCloud(cv_color_image_1, cv_depth_image_1, cv_real_image_1, 0.4607, 0.6597);
      auto point_cloud_pair = generatePointCloud(cv_color_image_1, cv_depth_image_1, cv_real_image_1, R_standard, T_standard);
      point_cloud = *point_cloud_pair.first;
      point_cloud_supple_1 = *point_cloud_pair.second;
      //RCLCPP_INFO(this->get_logger(), "success point cloud");
      point_cloud.header.frame_id = "camera_link";
      point_cloud_supple_1.header.frame_id = "camera_link";
      point_cloud.header.stamp = pcl_conversions::toPCL(rclcpp::Clock(RCL_STEADY_TIME).now());

      sensor_msgs::msg::PointCloud2 point_msg_1;
      if (point_cloud.empty())
      {
        std::cout << "PointCloud is empty!" << std::endl;
      }
      else
      {
        // std::cout << "PointCloud is not empty!" << std::endl;
        pcl::toROSMsg(point_cloud, point_msg_1);
        point_publisher_1_->publish(point_msg_1);
      }

      sensor_msgs::msg::PointCloud2 point_msg_supple_1;
      if (point_cloud_supple_1.empty())
      {
        std::cout << "point_cloud_supple_1 is empty!" << std::endl;
      }
      else
      {
        std::cout << "PointCloud is not empty!" << std::endl;
        pcl::toROSMsg(point_cloud_supple_1, point_msg_supple_1);
        point_publisher_supple_1_->publish(point_msg_supple_1);
      }
    }
  }

  void timer_callback_2()
  {
    if (cv_color_image_2.empty() || cv_depth_image_2.empty() || cv_real_image_2.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }
    else
    {
      // point_cloud = generatePointCloud(cv_color_image_2, cv_depth_image_2, cv_real_image_2, 0.2925, 0.7021, 4.27, 1);
      /*
      0.99516628, 0.08929928, 0.04086205,
      -0.08550083, 0.9925506, -0.08679233,
      -0.04830814, 0.08287906, -0.99139439;

            R << -0.99522491,  0.09734308,  0.00719032,
            0.09744579,  0.98661991,  0.13071139, 
            0.00562974,  0.1307879,  -0.99139439;

            -0.99409504, 0.0968394, -0.04896097,
            0.09159417, 0.9907704, 0.0999226,
            0.05818553, 0.09484802, -0.99378987

      0.17977373,
      -0.18313155,
      4.18406023

      0.09163259,
           -0.37081208,
           4.17219161;
      */
      Eigen::Matrix3d R;
      R << -0.99409504, 0.0968394, 0.05818553,
            0.0968394, 0.9907704, 0.09484802,
            -0.04896097, 0.0999226, -0.99378987;

      Eigen::Vector3d T;
      T << -0.00100049688,
            -0.156055238,
            4.21741469;

      auto point_cloud_pair = generatePointCloud(cv_color_image_2, cv_depth_image_2, cv_real_image_2, R, T, 0);
      point_cloud = *point_cloud_pair.first;
      point_cloud_supple_2 = *point_cloud_pair.second;
      //RCLCPP_INFO(this->get_logger(), "success point cloud");
      point_cloud.header.frame_id = "camera_link";
      point_cloud_supple_2.header.frame_id = "camera_link";
      point_cloud.header.stamp = pcl_conversions::toPCL(rclcpp::Clock(RCL_STEADY_TIME).now());

      sensor_msgs::msg::PointCloud2 point_msg_2;
      if (point_cloud.empty())
      {
        std::cout << "PointCloud is empty!" << std::endl;
      }
      else
      {
        // std::cout << "PointCloud is not empty!" << std::endl;
        pcl::toROSMsg(point_cloud, point_msg_2);
        point_publisher_2_->publish(point_msg_2);
      }

      sensor_msgs::msg::PointCloud2 point_msg_supple_2;
      if (point_cloud_supple_2.empty())
      {
        std::cout << "point_cloud_supple_2 is empty!" << std::endl;
      }
      else
      {
        // std::cout << "PointCloud is not empty!" << std::endl;
        pcl::toROSMsg(point_cloud_supple_2, point_msg_supple_2);
        point_publisher_supple_2_->publish(point_msg_supple_2);
      }
      
      /*
      // 7/23 5:36 point_cloud_supple_1とpoint_cloud_supple_2はある
      auto supple_point_cloud_1 = filterCloudByProximityRGB(point_cloud_supple_1, point_cloud_supple_2, 0.05);
      auto supple_point_cloud_2 = filterCloudByProximityRGB(point_cloud_supple_2, point_cloud_supple_1, 0.01);

      if (!supple_point_cloud_1 -> empty() && !supple_point_cloud_2 -> empty())
      {
        // 7/23 5:31 両方とも中身が入ってない
        *destination_cloud = *supple_point_cloud_1;
        *destination_cloud = *supple_point_cloud_2;
      }
      if (supple_point_cloud_1 -> empty())
      {
        std::cout << "supple_point_cloud_1 なし" << std::endl;
      }
      if (supple_point_cloud_2 -> empty())
      {
        std::cout << "supple_point_cloud_2 なし" << std::endl;
      }
      // 2. PCLのヘッダー情報を設定
      // TFやRVizで正しく表示するためにframe_idは非常に重要
      destination_cloud->header.frame_id = "camera_link";
      // PCLのタイムスタンプも設定しておくと、変換時に引き継がれる
      pcl_conversions::toPCL(this->get_clock()->now(), destination_cloud->header.stamp);

      // 3. PCL形式からROSメッセージ形式に変換
      // 一時的なROSメッセージオブジェクトを作成
      auto ros_msg = std::make_unique<sensor_msgs::msg::PointCloud2>();
      // 変換関数を実行。*でポインタから実体を取り出す必要がある
      pcl::toROSMsg(*destination_cloud, *ros_msg);

      // 4. メッセージをPublish 📡
      point_publisher_3_->publish(std::move(ros_msg));
      */
    }
  }

  void timer_callback()
  {
    if (cv_color_image_1.empty() || cv_depth_image_1.empty() || cv_real_image_1.empty())
    {
      RCLCPP_INFO(this->get_logger(), "No image to process");
    }
    else
    {
      Eigen::Matrix3d R_standard;
      R_standard << 1.0, 0.0, 0.0,
              0.0, 1.0, 0.0,
              0.0, 0.0, 1.0;

      Eigen::Vector3d T_standard;
      T_standard << 0.0,
              0.0,
              0.0;

      auto point_cloud_pair = generatePointCloud(cv_color_image_1, cv_depth_image_1, cv_real_image_1, R_standard, T_standard);
      point_cloud = *point_cloud_pair.first;
      //RCLCPP_INFO(this->get_logger(), "success point cloud");
      point_cloud.header.frame_id = "camera_link";
      point_cloud.header.stamp = pcl_conversions::toPCL(rclcpp::Clock(RCL_STEADY_TIME).now());

      sensor_msgs::msg::PointCloud2 point_msg;
      if (point_cloud.empty())
      {
        std::cout << "PointCloud is empty!" << std::endl;
      }
      else
      {
        std::cout << "PointCloud is not empty!" << std::endl;
        pcl::toROSMsg(point_cloud, point_msg);
        point_publisher_->publish(point_msg);
      }
    }
  }
  
  // 2台
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Color_image_1_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Depth_image_1_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Real_image_1_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Color_image_2_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Depth_image_2_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Real_image_2_;
  
  /*
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Color_image_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Depth_image_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Real_image_;
  */

  rclcpp::TimerBase::SharedPtr timer_1_;
  sensor_msgs::msg::Image::SharedPtr msg_1_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_1_;
  rclcpp::TimerBase::SharedPtr timer_2_;
  sensor_msgs::msg::Image::SharedPtr msg_2_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_2_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_3_;
  rclcpp::TimerBase::SharedPtr timer_;
  sensor_msgs::msg::Image::SharedPtr msg_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_supple_1_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr point_publisher_supple_2_;
};


int main(int argc, char *argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<MinimalImageSubscriber>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

