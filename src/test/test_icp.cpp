//
// Created by xiang on 2022/7/7.
//

//引入 Google Flags（命令行参数解析）和 Google Logging（日志输出）库
#include <gflags/gflags.h>
#include <glog/logging.h>
//引入 PCL（Point Cloud Library）相关模块：
#include <pcl/common/transforms.h>
#include <pcl/io/pcd_io.h>
#include <pcl/registration/icp.h>
//引入自己实现的类
#include "icp_3d.h"
#include "pointcloud_registration.h"
//引入项目自定义工具
// #include "common/point_cloud_utils.h"
// #include "common/sys_utils.h"
//定义三个命令行参数
DEFINE_string(source, "../data/ch7/EPFL/kneeling_lady_source.pcd", "第1个点云路径");
DEFINE_string(target, "../data/ch7/EPFL/kneeling_lady_target.pcd", "第2个点云路径");
DEFINE_string(ground_truth_file, "../data/ch7/EPFL/kneeling_lady_pose.txt", "真值Pose");//真实位姿文件路径（7个数：tx, ty, tz, qw, qx, qy, qz）
// DEFINE_string(source, "../data/ch7/EPFL/capture0004.pcd", "第1个点云路径");
// DEFINE_string(target, "../data/ch7/EPFL/capture0003.pcd", "第2个点云路径");
// DEFINE_string(ground_truth_file, "../data/ch7/EPFL/aquarius_pose.txt", "真值Pose");//真实位姿文件路径（7个数：tx, ty, tz, qw, qx, qy, qz）



int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);//初始化 Google Logging： 
    FLAGS_stderrthreshold = google::INFO;// 设置日志输出级别为 INFO 及以上
    FLAGS_colorlogtostderr = true;// 启用彩色日志输出
    google::ParseCommandLineFlags(&argc, &argv, true);// 解析命令行参数（如 --source=xxx）

    // EPFL 雕像数据集：./ch7/EPFL/aquarius_{sourcd.pcd, target.pcd}，真值在对应目录的_pose.txt中
    // EPFL 模型比较精细，配准时应该采用较小的栅格

    std::ifstream fin(FLAGS_ground_truth_file);//打开真值位姿文件，准备读取
    Sophus::SE3d gt_pose; //真实位姿

    if (fin) {    //如果文件打开成功： 
        double tx, ty, tz, qw, qx, qy, qz;// 构造 SE3 对象：旋转部分用四元数构造，平移部分用向量构造
        fin >> tx >> ty >> tz >> qw >> qx >> qy >> qz;// 读取 7 个浮点数：平移 (tx,ty,tz) 和四元数 (qw,qx,qy,qz)
        fin.close();// 关闭文件
        gt_pose = Sophus::SE3d(sad::Quatd(qw, qx, qy, qz), sad::Vec3d(tx, ty, tz));//从文件中读取真实位姿并赋值给 gt_pose
    }

    sad::CloudPtr source(new sad::PointCloudType), target(new sad::PointCloudType);//声明两个点云指针（CloudPtr 是 shared_ptr<PointCloudType> 的别名），分别指向 source 和 target 点云。 
    pcl::io::loadPCDFile(fLS::FLAGS_source, *source);//加载source点云
    pcl::io::loadPCDFile(fLS::FLAGS_target, *target);//加载target点云

    bool success;//声明一个布尔变量，用于记录 ICP 是否成功

        /// 自定义ICP
        sad::evaluate_and_call(
            [&]() {
            bbb::pointcloud_registration icp;                          // 使用自己的 ICP
            icp.SetSource(source);
            icp.SetTarget(target);
            icp.SetGroundTruth(gt_pose);

            icp.BuildTargetKdTree();

            Sophus::SE3d pose;                       // 初值可自定义
            Eigen::Matrix3d final_R;
            Eigen::Vector3d final_t;
            double mse;
            success = icp.AlignP2P(pose, final_R, final_t, mse);
            if (success) {
                LOG(INFO) << "[Custom ICP] pose: "
                        << pose.so3().unit_quaternion().coeffs().transpose()
                        << ", " << pose.translation().transpose()
                        << ", mse: " << mse
                        << ", R: " << final_R
                        << ", t: " << final_t.transpose();

            // 如需导出变换后的点云
            sad::CloudPtr source_trans(new sad::PointCloudType);
            pcl::transformPointCloud(*source, *source_trans, pose.matrix().cast<float>());
            // sad::SaveCloudToFile("../data/ch7/custom_kdtree_icp_trans.pcd", *source_trans);

            // 与 GT 的位姿误差（可选）
            double pose_error = (gt_pose.inverse() * pose).log().norm();
                LOG(INFO) << "[Custom ICP] pose error: " << pose_error;
            } else {
                LOG(ERROR) << "[Custom ICP] align failed.";
            }
        },
         "Custom ICP", 1);

    /// 点到点
    sad::evaluate_and_call(//评估函数执行时间，特别适用于性能调优
        [&]() {
            sad::Icp3d icp; //创建一个 Icp3d 对象 icp
            icp.SetSource(source); // 传入source点云
            icp.SetTarget(target);//传入target点云
            icp.SetGroundTruth(gt_pose);//传入真实位姿
            Sophus::SE3d pose;//声明一个 SE3 对象 pose，用于存储 ICP 对齐后的位姿，初始值为单位矩阵
            success = icp.AlignP2P(pose);//调用点对点ICP，尝试对齐
            if (success) {
                LOG(INFO) << "icp p2p align success, pose: " << pose.so3().unit_quaternion().coeffs().transpose()
                          << ", " << pose.translation().transpose();
                sad::CloudPtr source_trans(new sad::PointCloudType);
                pcl::transformPointCloud(*source, *source_trans, pose.matrix().cast<float>());
                // sad::SaveCloudToFile("../data/ch7/icp_trans.pcd", *source_trans);
                // if (!gt_pose.matrix().isZero(0)) {  // 简单防护：确保 gt_pose 合理
                    double pose_error = (gt_pose.inverse() * pose).log().norm();
                    LOG(INFO) << "ICP P2P (Custom KDTree) pose error: " << pose_error;
            // }
            } else {
                LOG(ERROR) << "align failed.";
            }
        },
        "ICP P2P", 1);

    /// PCL ICP 作为备选
    sad::evaluate_and_call(
        [&]() {
        sad::CloudPtr cleaned_source(new sad::PointCloudType);
        cleaned_source->reserve(source->size());
        for (const auto& pt : source->points) {
            if (!std::isnan(pt.x) && !std::isnan(pt.y) && !std::isnan(pt.z) &&
                !std::isinf(pt.x) && !std::isinf(pt.y) && !std::isinf(pt.z)) {
                cleaned_source->push_back(pt);
            }
        }
        LOG(INFO) << "原点云包含 " << source->size() << " 个点";
        LOG(INFO) << "原点云过滤后有效点数: " << cleaned_source->size();
        sad::CloudPtr cleaned_target(new sad::PointCloudType);
        cleaned_target->reserve(target->size());
        for (const auto& pt : target->points) {
            if (!std::isnan(pt.x) && !std::isnan(pt.y) && !std::isnan(pt.z) &&
                !std::isinf(pt.x) && !std::isinf(pt.y) && !std::isinf(pt.z)) {
                cleaned_target->push_back(pt);
            }
        }
        LOG(INFO) << "目标云原始点数: " << target->size();
        LOG(INFO) << "目标云过滤后有效点数: " << cleaned_target->size();
        pcl::IterativeClosestPoint<sad::PointType, sad::PointType> icp_pcl;

            icp_pcl.setInputSource(cleaned_source);
            icp_pcl.setInputTarget(cleaned_target);
            sad::CloudPtr output_pcl(new sad::PointCloudType);
            icp_pcl.align(*output_pcl);
            Sophus::SE3f T = Sophus::SE3f(icp_pcl.getFinalTransformation());
            LOG(INFO) << "pose from icp pcl: " << T.so3().unit_quaternion().coeffs().transpose() << ", "
                      << T.translation().transpose();
            // sad::SaveCloudToFile("../data/ch7/pcl_icp_trans.pcd", *output_pcl);

            // 计算GT pose差异
            double pose_error = (gt_pose.inverse() * T.cast<double>()).log().norm();
            LOG(INFO) << "ICP PCL pose error: " << pose_error;
        },
        "ICP PCL", 1);

        return 0;
}