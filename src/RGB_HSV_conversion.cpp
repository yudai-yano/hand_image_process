//--------------------------------------------------------------- 
//【関数名　】：cv_ColorExtraction 
//【処理概要】：色抽出 
//【引数　　】：src_img        = 入力画像(8bit3ch) 
//　　　　　　：dst_img        = 出力画像(8bit3ch) 
//　　　　　　：code        = 色空間の指定（CV_BGR2HSV,CV_BGR2Labなど）
//　　　　　　：ch1_lower    = ch1のしきい値(小)
//　　　　　　：ch1_upper    = ch1のしきい値(大)
//　　　　　　：ch2_lower    = ch2のしきい値(小)
//　　　　　　：ch2_upper    = ch2のしきい値(大)
//　　　　　　：ch3_lower    = ch3のしきい値(小)
//　　　　　　：ch3_upper    = ch3のしきい値(大)
//【戻り値　】：なし 
//【備考　　】：lower <= upperの場合、lower以上upper以下の範囲を抽出、
//　　　　　　：lower >  upperの場合、upper以下lower以上の範囲を抽出します。
//---------------------------------------------------------------
#include <stdio.h>    
#include <iostream>

// OpenCV libraries
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"
#include <cv_bridge/cv_bridge.h>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

using namespace std;
using namespace cv;

cv::Mat cv_ColorExtraction(cv::Mat src_img,
    int code,
    int ch1_lower, int ch1_upper,
    int ch2_lower, int ch2_upper,
    int ch3_lower, int ch3_upper)
{

    int i, k;

    cv::Mat Color_img;
    //cv::Mat ch1_img, * ch2_img, * ch3_img;
    cv::Mat Mask_img;
    cv::Mat dst_img;

    int lower[3];
    int upper[3];
    int val[3];

    cv::Mat lut;

    //codeに基づいたカラー変換
    Color_img = cv::Mat(src_img.size(), src_img.type());
    cv::cvtColor(src_img, Color_img, code);

    //3ChのLUT作成
    lut = cv::Mat(256, 1, CV_8UC3);

    lower[0] = ch1_lower;
    lower[1] = ch2_lower;
    lower[2] = ch3_lower;

    upper[0] = ch1_upper;
    upper[1] = ch2_upper;
    upper[2] = ch3_upper;

    for (i = 0; i < 256; i++) {
        for (k = 0; k < 3; k++) {
            if (lower[k] <= upper[k]) {
                if ((lower[k] <= i) && (i <= upper[k])) {
                    val[k] = 255;
                }
                else {
                    val[k] = 0;
                }
            }
            else {
                if ((i <= upper[k]) || (lower[k] <= i)) {
                    val[k] = 255;
                }
                else {
                    val[k] = 0;
                }
            }
        }
        //LUTの設定
        lut.at<cv::Vec3b>(i) = cv::Vec3b(val[0], val[1], val[2]);
    }

    //3ChごとのLUT変換（各チャンネルごとに２値化処理）
    cv::LUT(Color_img, lut, Color_img);
    //cvReleaseMat(&lut);

    cv::Mat ch1_img, ch2_img, ch3_img;

    //各チャンネルごとのIplImageを確保する
    ch1_img = cv::Mat(Color_img.size(), Color_img.depth(), 1);
    ch2_img = cv::Mat(Color_img.size(), Color_img.depth(), 1);
    ch3_img = cv::Mat(Color_img.size(), Color_img.depth(), 1);

    //チャンネルごとに二値化された画像をそれぞれのチャンネルに分解する
    std::vector<cv::Mat> channels;
    cv::split(Color_img, channels);

    // 各チャンネルを個別のMatオブジェクトに格納します
    ch1_img = channels[0];
    ch2_img = channels[1];
    ch3_img = channels[2];

    //3Ch全てのANDを取り、マスク画像を作成する。
    Mask_img = cv::Mat(Color_img.size(), Color_img.depth(), CV_8UC1);
    cv::bitwise_and(ch1_img, ch2_img, Mask_img);
    cv::bitwise_and(Mask_img, ch3_img, Mask_img);

    //入力画像(src_img)のマスク領域を出力画像(dst_img)へコピーする
    // dst_imgをゼロ行列に設定します
    dst_img.setTo(0);

    // Mask_imgのマスク領域を使用して、src_imgをdst_imgにコピーします
    src_img.copyTo(dst_img, Mask_img);

    // cv::Mat out_picture;
    // cv::cvtColor(dst_img, out_picture, cv::COLOR_HSV2BGR);
    // cv::cvtColor(out_picture, out_picture, cv::COLOR_BGR2GRAY);

    return dst_img;
    // return out_picture;
}

// cv::Mat cv_ColorExtraction(cv::Mat src_img,
//     int code,
//     int ch1_lower, int ch1_upper,
//     int ch2_lower, int ch2_upper,
//     int ch3_lower, int ch3_upper)
// {

//     int i, k;

//     cv::Mat Color_img;
//     //cv::Mat ch1_img, * ch2_img, * ch3_img;
//     cv::Mat Mask_img;
//     cv::Mat dst_img;

//     int lower[3];
//     int upper[3];
//     int val[3];

//     cv::Mat lut;

//     //codeに基づいたカラー変換
//     Color_img = cv::Mat(src_img.size(), src_img.type());
//     cv::cvtColor(src_img, Color_img, code);

//     // 3. 色を抽出するためのHSV範囲を設定
//     cv::Scalar lower_color(ch1_lower, ch2_lower, ch3_lower);
//     cv::Scalar upper_color(ch1_upper, ch2_upper, ch3_upper);

//     // 4. 色を抽出するマスクを作成
//     cv::inRange(Color_img, lower_color, upper_color, Mask_img);

//     // 5. マスクを適用して色の領域を取り出す
//     cv::bitwise_and(src_img, src_img, dst_img, Mask_img);

//     return dst_img;

// }

cv::Mat threshold_treatment(cv::Mat out_picture)
{
    // cv::cvtColor(out_picture, out_picture, cv::COLOR_HSV2BGR);
    cv::cvtColor(out_picture, out_picture, cv::COLOR_BGR2GRAY);

    //閾値処理　GRAY
    cv::Mat binary;
    cv::threshold(out_picture, binary, 1, 255, cv::THRESH_BINARY);

    cv::Mat element = cv::Mat::ones(3, 3, CV_8UC1);
    // cv::dilate(binary, binary, element, cv::Point(-1, -1), 1);
    cv::erode(binary, binary, element, cv::Point(-1, -1), 1);
    // cv::dilate(binary, binary, element, cv::Point(-1, -1), 2);

    /*
    // 右側を無視するマスクを作成
    cv::Mat right_mask = cv::Mat::zeros(binary.size(), CV_8UC1); // 全て黒で初期化
    cv::rectangle(right_mask, cv::Point(0, 0), cv::Point(binary.cols * 0.7, binary.rows), cv::Scalar(255), cv::FILLED);

    // 元の画像にマスクを適用して右側を無視
    cv::Mat binary_masked;
    binary.copyTo(binary_masked, right_mask);
    */

    // cv::imshow("binary_masked", binary_masked);

    std::vector<std::vector<cv::Point> > contours;
    std::vector<cv::Vec4i> hierarchy;

    // cv:imshow("テスト", binary);

    cv::findContours(binary, contours, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);

    double max_size = 0;
    int max_id = -1;

    // std::cout << contours.size() << std::endl;

    
    for (size_t i = 0; i < contours.size(); i++)
    {
        double area = cv::contourArea(contours[i]);
        if (area >= max_size)
        {
            max_size = area;
            max_id = i;
        }
    }
    

    // 最大領域以外を黒にするためのマスク画像を初期化
    cv::Mat mask = cv::Mat::zeros(binary.size(), CV_8UC1); // すべて黒（0）で初期化

    // td::cout << max_id << std::endl;

    // 最大領域だけを白で描画
    if (max_id != -1) // 有効な最大領域が見つかった場合
    {
        // 物体を制限
        // cv::drawContours(mask, contours, max_id, cv::Scalar(255), cv::FILLED); // 最大領域を塗りつぶす
        // 制限なし
        cv::drawContours(mask, contours, -1, cv::Scalar(255), cv::FILLED);
    }

    else
    {
        std::cout << "輪郭なし" << std::endl;
    }
    
    /*
    double min_area = 0;

    cv::Mat filtered_mask = cv::Mat::zeros(binary.size(), CV_8UC1);
    for (const auto& contour : contours)
    {
        double area = cv::contourArea(contour);
        if (area >= min_area)
        {
            cv::drawContours(filtered_mask, std::vector<std::vector<cv::Point>>{contour}, -1, 255, cv::FILLED);
        }
    }
    */

    // 元の画像とマスクを組み合わせて、最大領域以外を黒に
    cv::Mat result;
    binary.copyTo(result, mask); // maskが白の部分だけbinaryからコピー
    // binary.copyTo(result, filtered_mask);

    cv::Mat Color_img;
    // cv::cvtColor(result, Color_img, cv::COLOR_GRAY2BGR);
    cv::cvtColor(result, Color_img, cv::COLOR_GRAY2BGR);

    return Color_img;
    //return out_picture;
}

class MinimalImageTransrate : public rclcpp::Node
{
public:
    cv::Mat cv_image1;
    cv::Mat cv_image2;
    cv::Mat threshold_image1;
    cv::Mat threshold_image2;
    MinimalImageTransrate() : Node("opencv_image_subscriber")
    {
        // Initialize subscriber
        subscriber1_ = this->create_subscription<sensor_msgs::msg::Image>(
          "/camera1/camera/color/image_rect_raw", 10, std::bind(&MinimalImageTransrate::image1_callback, this, std::placeholders::_1));
        subscriber2_ = this->create_subscription<sensor_msgs::msg::Image>(
         "/camera2/camera/color/image_rect_raw", 10, std::bind(&MinimalImageTransrate::image2_callback, this, std::placeholders::_1));

        /*
        subscriber1_ = this->create_subscription<sensor_msgs::msg::Image>(
        "/camera/camera/color/image_rect_raw", 10, std::bind(&MinimalImageTransrate::image1_callback, this, std::placeholders::_1));
       */
    
        image1_publisher_ =
            this->create_publisher<sensor_msgs::msg::Image>("/image_processing/process_image1", 10);
        timer1_ = this->create_wall_timer(
            500ms, std::bind(&MinimalImageTransrate::timer1_callback, this));
        image2_publisher_ =
            this->create_publisher<sensor_msgs::msg::Image>("/image_processing/process_image2", 10);
        timer2_ = this->create_wall_timer(
            500ms, std::bind(&MinimalImageTransrate::timer2_callback, this));

    }

private:
    void image1_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (msg->data.empty()) 
        {
            RCLCPP_INFO(this->get_logger(), "No image1 to process");
        }
        else
        {
            try 
            {
                // Convert ROS image message to OpenCV image
                cv_image1 = cv_bridge::toCvCopy(msg, "bgr8")->image;

                // 硬い物体（緑）
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 40, 80, 64, 255, 100, 255);
                // シュークリーム
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 10, 35, 0, 220, 100, 255);
                // 赤い物体
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 170, 40, 0, 255, 160, 255);
                // テスト
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 0, 100, 0, 70, 120, 255);
                // 緑の物体(暗いバージョン)
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 65, 85, 130, 255, 30, 255);
                // 緑の物体
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 45, 90, 0, 255, 100, 255);
                // 赤のハンド(暗いバージョン)
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 175, 7, 130, 255, 70, 255);
                // 赤い物体
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 170, 40, 0, 255, 210, 255); 
                // 赤いハンド
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 170, 40, 0, 255, 100, 255); 
                // シリコンゴム
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 0, 179, 0, 84, 44, 255);
                // 緑の怪物
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 30, 60, 130, 255, 55, 255);
                // 緑の怪物
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 28, 75, 40, 255, 75, 255);
                // 緑の怪物
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 28, 69, 1, 255, 120, 255);
                // 黄色
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 17, 45, 0, 255, 150, 255);
                // 青色
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 52, 110, 0, 255, 100, 255);
                // 青色
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 90, 120, 40, 255, 30, 255);
                //　サンドウィッチ
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 0, 50, 0, 160, 100, 255);
                //　シュークリーム
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 0, 40, 1, 255, 100, 255);
                //　スポンジ
                // // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 35, 110, 0, 130, 120, 255);
                // 青いハンド
                // cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 70, 120, 100, 255, 30, 255);

                cv::Mat HSV_image1 = cv_ColorExtraction(cv_image1, cv::COLOR_BGR2HSV, 17, 45, 0, 255, 150, 255);

                // cv::imshow("お試し1", HSV_image1);
                // cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process

                threshold_image1 = threshold_treatment(HSV_image1);
                cv::imshow("画像1", threshold_image1);
                cv::waitKey(1);
                // cv::imshow("お試し2", threshold_image1);
                // cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process

                // Display image
                //cv::imshow("Subscribed Image1", threshold_image1);
                // cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
            }
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' 1.", msg->encoding.c_str());
            }
        }
    }

    void image2_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (msg->data.empty()) 
        {
            RCLCPP_INFO(this->get_logger(), "No image2 to process");
        }
        else
        {
            try {
                // Convert ROS image message to OpenCV image
                cv_image2 = cv_bridge::toCvCopy(msg, "bgr8")->image;

                cv::Mat HSV_image2 = cv_ColorExtraction(cv_image2, cv::COLOR_BGR2HSV, 17, 45, 0, 255, 150, 255);
                cv::imshow("画像2_MASK", HSV_image2);
                cv::waitKey(1); 

                threshold_image2 = threshold_treatment(HSV_image2);
                cv::imshow("画像2", threshold_image2);
                cv::waitKey(1); 

                // Display image
                //cv::imshow("Subscribed Image2", threshold_image2);
                // cv::waitKey(1); // Wait for a key press for 1 millisecond to allow UI events to process
            }
            catch (cv_bridge::Exception& e) 
            {
                RCLCPP_ERROR(this->get_logger(), "Could not convert from '%s' to 'bgr8' 2.", msg->encoding.c_str());
            }
        }
    }

    void timer1_callback()
    {
        if (cv_image1.empty()) 
        {
            RCLCPP_INFO(this->get_logger(), "No image1 to process");
        }
        else
        {
            //cv::Mat publish_image
            //cv::cvtColor(threshold_image1, publish_image, cv::COLOR_HSV2BGR);
            cv::imshow("publish Image1", cv_image1);
            //RCLCPP_INFO(this->get_logger(), "ここまでいった");
            auto msg1_ = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", threshold_image1).toImageMsg();

            image1_publisher_->publish(*msg1_.get());
        }
    }

    void timer2_callback()
    {
        if (cv_image2.empty()) 
        {
            RCLCPP_INFO(this->get_logger(), "No image2 to process");
        }
        else
        {
            //cv::Mat publish_image
            //cv::cvtColor(threshold_image1, publish_image, cv::COLOR_HSV2BGR);
            cv::imshow("publish Image2", cv_image2);
            //RCLCPP_INFO(this->get_logger(), "ここまでいった");
            auto msg2_ = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", threshold_image2).toImageMsg();

            image2_publisher_->publish(*msg2_.get());
        }
    }

    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscriber1_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr subscriber2_;
    rclcpp::TimerBase::SharedPtr timer1_;
    sensor_msgs::msg::Image::SharedPtr msg1_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image1_publisher_;
    rclcpp::TimerBase::SharedPtr timer2_;
    sensor_msgs::msg::Image::SharedPtr msg2_;
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image2_publisher_;
};

int main(int argc, char *argv[])
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<MinimalImageTransrate>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}

