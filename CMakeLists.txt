cmake_minimum_required(VERSION 3.8)
project(image_processing)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(OpenCV REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)
find_package(Eigen3 REQUIRED)
find_package(open3d_conversions REQUIRED)
find_package(message_filters REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
# CMakeにOpenGRの場所を教える
set(OpenGR_DIR "/usr/local/lib/cmake/OpenGR")
find_package(OpenGR REQUIRED)

add_executable(realsense_test src/realsense_test.cpp)
ament_target_dependencies(realsense_test rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV pcl_conversions)
install(TARGETS realsense_test DESTINATION lib/${PROJECT_NAME})

add_executable(RGB_HSV_conversion src/RGB_HSV_conversion.cpp)
ament_target_dependencies(RGB_HSV_conversion rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV)
install(TARGETS RGB_HSV_conversion DESTINATION lib/${PROJECT_NAME})

add_executable(Mahalanobis_distance src/Mahalanobis_distance.cpp)
ament_target_dependencies(Mahalanobis_distance rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3)
install(TARGETS Mahalanobis_distance DESTINATION lib/${PROJECT_NAME})

add_executable(standard_deviation src/standard_deviation.cpp)
ament_target_dependencies(standard_deviation rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions)
install(TARGETS standard_deviation DESTINATION lib/${PROJECT_NAME})

add_executable(PSO_LCP_match src/PSO_LCP_match.cpp)
ament_target_dependencies(PSO_LCP_match rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS PSO_LCP_match DESTINATION lib/${PROJECT_NAME})

add_executable(PSO_LCP_match_2 src/PSO_LCP_match_2.cpp)
ament_target_dependencies(PSO_LCP_match_2 rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS PSO_LCP_match_2 DESTINATION lib/${PROJECT_NAME})

add_executable(PSO_LCP_match_3 src/PSO_LCP_match_3.cpp)
ament_target_dependencies(PSO_LCP_match_3 rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS PSO_LCP_match_3 DESTINATION lib/${PROJECT_NAME})

add_executable(CAD_test src/CAD_test.cpp)
ament_target_dependencies(CAD_test rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS CAD_test DESTINATION lib/${PROJECT_NAME})

add_executable(FPFH_ICP_match src/FPFH_ICP_match.cpp)
ament_target_dependencies(FPFH_ICP_match rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS FPFH_ICP_match DESTINATION lib/${PROJECT_NAME})

add_executable(PSO_LCP_match_precise_1 src/PSO_LCP_match_precise_1.cpp)
ament_target_dependencies(PSO_LCP_match_precise_1 rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions)
install(TARGETS PSO_LCP_match_precise_1 DESTINATION lib/${PROJECT_NAME})

add_executable(mesh_publisher src/mesh_publisher.cpp)
ament_target_dependencies(mesh_publisher rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions visualization_msgs geometry_msgs)
install(TARGETS mesh_publisher DESTINATION lib/${PROJECT_NAME})

add_executable(ICP_match_adjusted_data src/ICP_match_adjusted_data.cpp)
ament_target_dependencies(ICP_match_adjusted_data rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions visualization_msgs geometry_msgs)
install(TARGETS ICP_match_adjusted_data DESTINATION lib/${PROJECT_NAME})

add_executable(ICP_match src/ICP_match.cpp)
ament_target_dependencies(ICP_match rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions visualization_msgs geometry_msgs)
install(TARGETS ICP_match DESTINATION lib/${PROJECT_NAME})

add_executable(ICP_match_2 src/ICP_match_2.cpp)
ament_target_dependencies(ICP_match_2 rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions visualization_msgs geometry_msgs)
install(TARGETS ICP_match_2 DESTINATION lib/${PROJECT_NAME})

# add_executable(PSO_LCP_ICP_match src/PSO_LCP_ICP_match.cpp)
# ament_target_dependencies(PSO_LCP_ICP_match rclcpp std_msgs sensor_msgs cv_bridge image_transport OpenCV Eigen3 pcl_conversions open3d_conversions visualization_msgs geometry_msgs OpenGR tf2_ros)
# install(TARGETS PSO_LCP_ICP_match DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
