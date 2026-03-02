// @file       : pointcloud_registration.cpp
// @brief      : ICP 配准
// @autor      : cky
// @date       : 2025/09/17

#include "pointcloud_registration.h"
#include <execution> //c++17 并行算法

namespace bbb {

bool pointcloud_registration::AlignP2P(
    Sophus::SE3d& init_pose,
    Eigen::Matrix3d& final_R,
    Eigen::Vector3d& final_t,
    double& mse) {
    
    LOG(INFO) << "开始点到点配准";
    assert(target_ != nullptr && source_ != nullptr);

    Sophus::SE3d pose = init_pose;
    if (!options_.use_initial_translation_) {
        pose.translation() = target_center_ - source_center_;  // 设置平移初始值
    }

    // 对点的索引，预先生成
    std::vector<int> index(source_->points.size());
    for (int i = 0; i < index.size(); ++i) {
        index[i] = i;
    }

    // 写一些并发代码
    std::vector<bool> effect_pts(index.size(), false);
    std::vector<Eigen::Matrix<double, 3, 6>> jacobians(index.size());
    std::vector<Eigen::Vector3d> errors(index.size());

    for (int iter = 0; iter < options_.max_iteration_; ++iter) {
        // gauss-newton 迭代
        // 最近邻，可以并发
        std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](int idx) {
            auto q = ToVec3d(source_->points[idx]);
            Eigen::Vector3d qs = pose * q;  // 转换之后的q

                std::vector<int>   nn(1);
                std::vector<float> d2(1);

                if (kdtree_->nearestKSearch(ToPointType(qs), 1, nn, d2) > 0) {
                    Eigen::Vector3d p = ToVec3d(target_->points[nn[0]]);
                    double dis2 = (p - qs).squaredNorm();
                    if (dis2 > options_.max_nn_distance_) {
                        effect_pts[idx] = false;
                        return;
                    }


                effect_pts[idx] = true;

                // 计算残差和雅克比
                Eigen::Vector3d e = p - qs;
                Eigen::Matrix<double, 3, 6> J;
                J.block<3, 3>(0, 0) = pose.so3().matrix() * Sophus::SO3d::hat(q);
                J.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();

                jacobians[idx] = J;
                errors[idx] = e;
            } else {
                effect_pts[idx] = false;
            }
        });

        // 累加Hessian和error,计算dx
        // 原则上可以用reduce并发，写起来比较麻烦，这里写成accumulate
        double total_res = 0;
        int effective_num = 0;
        auto H_and_err = std::accumulate(
            index.begin(), index.end(), std::pair<Eigen::Matrix<double, 6, 6>, Eigen::Matrix<double, 6, 1>>(Eigen::Matrix<double, 6, 6>::Zero(), Eigen::Matrix<double, 6, 1>::Zero()),
            [&jacobians, &errors, &effect_pts, &total_res, &effective_num](const std::pair<Eigen::Matrix<double, 6, 6>, Eigen::Matrix<double, 6, 1>>& pre,
                                                                           int idx) -> std::pair<Eigen::Matrix<double, 6, 6>, Eigen::Matrix<double, 6, 1>> {
                if (!effect_pts[idx]) {
                    return pre;
                } else {
                    total_res += errors[idx].dot(errors[idx]);
                    effective_num++;
                    return std::pair<Eigen::Matrix<double, 6, 6>, Eigen::Matrix<double, 6, 1>>(pre.first + jacobians[idx].transpose() * jacobians[idx],
                                                   pre.second - jacobians[idx].transpose() * errors[idx]);
                }
            });

        if (effective_num < options_.min_effective_pts_) {
            LOG(WARNING) << "有效点数量不足: " << effective_num;
            return false;
        }

        Eigen::Matrix<double, 6, 6> H = H_and_err.first;
        Eigen::Matrix<double, 6, 1> err = H_and_err.second;

        Eigen::Matrix<double, 6, 1> dx = H.inverse() * err;
        pose.so3() = pose.so3() * Sophus::SO3d::exp(dx.head<3>());
        pose.translation() += dx.tail<3>();

        // 更新
        LOG(INFO) << "迭代 " << iter << " 总残差: " << total_res << ", 有效点数量: " << effective_num
                  << ", 平均残差: " << total_res / effective_num << ", dxn: " << dx.norm();

        if (gt_set_) {
            double pose_error = (gt_pose_.inverse() * pose).log().norm();
            LOG(INFO) << "迭代 " << iter << " 位姿误差: " << pose_error;
        }

        if (dx.norm() < options_.eps_) {
            LOG(INFO) << "收敛, dx = " << dx.transpose();
            break;
        }
    }

    double total_mse = 0.0;
    int final_effective_num = 0;

    std::for_each(std::execution::par_unseq, index.begin(), index.end(), [&](int idx) {
        auto q = ToVec3d(source_->points[idx]);
        Eigen::Vector3d qs = pose * q;  // 应用最终位姿

        std::vector<int> nn(1);
        std::vector<float> d2(1);

        if (kdtree_->nearestKSearch(ToPointType(qs), 1, nn, d2) > 0) {
            Eigen::Vector3d p = ToVec3d(target_->points[nn[0]]);
            double dis2 = (p - qs).squaredNorm();
            if (dis2 <= options_.max_nn_distance_) {  // 使用相同阈值过滤离群点
                total_mse += dis2;
                final_effective_num++;
            }
        }
    });

    if (final_effective_num > 0) {
        double mse = total_mse / final_effective_num;
        LOG(INFO) << "配准完成，最终均方差(MSE): " << mse << ", 有效点数: " << final_effective_num;
    } else {
        LOG(WARNING) << "配准后无有效点可用于计算MSE";
    }

    init_pose = pose;
    final_R = pose.so3().matrix();   // 3x3 旋转矩阵
    final_t = pose.translation();    // 3x1 平移向量
    return true;
}


void pointcloud_registration::BuildTargetKdTree() {
    //把内部点云转成 PCL 点云（保持点的顺序以确保索引一致）
    target_pcl_.reset(new pcl::PointCloud<PointType>());
    target_pcl_->reserve(target_->size());
    for (const auto& p : *target_) {               // 假定 target_ 可被 for 遍历，元素可转 Vec3f
        Eigen::Vector3f v = ToVec3f(p);  
        target_pcl_->push_back(ToPointType(v));
    }

    //构建 PCL KD-Tree
    kdtree_ = std::make_shared<pcl::KdTreeFLANN<PointType>>();
    kdtree_->setInputCloud(target_pcl_);

}

} // namespace bbb