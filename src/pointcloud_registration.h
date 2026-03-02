// @file       : pointcloud_registration.h
// @brief      : ICP 配准
// @autor      : cky
// @date       : 2025/09/17

#ifndef BBB_POINTCLOUD_REGISTRATION_H
#define BBB_POINTCLOUD_REGISTRATION_H

#include <chrono>
#include <glog/logging.h>
#include <map>
#include <queue>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/impl/pcl_base.hpp>
#include <sophus/se3.hpp>
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <pcl/kdtree/kdtree_flann.h>

namespace bbb {
    using PointType = pcl::PointXYZI;
    // 点云到Eigen的常用的转换函数
    inline Eigen::Vector3f ToVec3f(const PointType& pt) { return pt.getVector3fMap(); }
    inline Eigen::Vector3d ToVec3d(const PointType& pt) { return pt.getVector3fMap().cast<double>(); }


    
    template <typename S>
    inline PointType ToPointType(const Eigen::Matrix<S, 3, 1>& pt) {
    PointType p;
    p.x = pt.x();
    p.y = pt.y();
    p.z = pt.z();
    return p;
}

    /**
     * 3D 形式的ICP
     * 先SetTarget, 再SetSource, 然后调用Align方法获取位姿
     *
     * ICP 求解R,t 将source点云配准到target点云上
 * 如果 p 是source点云中的点，那么R*p+t就得到target中的配对点
 */
class pointcloud_registration {
   public:
    struct Options {
        int max_iteration_ = 20;                // 最大迭代次数
        double max_nn_distance_ = 1.0;          // 点到点最近邻查找时阈值
        double max_plane_distance_ = 0.05;      // 平面最近邻查找时阈值
        double max_line_distance_ = 0.5;        // 点线最近邻查找时阈值
        int min_effective_pts_ = 10;            // 最近邻点数阈值
        double eps_ = 1e-2;                     // 收敛判定条件
        bool use_initial_translation_ = false;  // 是否使用初始位姿中的平移估计
    };

    inline Eigen::Vector3d ToVec3d(const PointType& pt) { return pt.getVector3fMap().cast<double>(); }
    pointcloud_registration() {}
    pointcloud_registration(Options options) : options_(options) {}


void SetTarget(pcl::PointCloud<PointType>::Ptr target) {
    if (!target || target->empty()) {
        LOG(INFO) << "目标点云为空!";
        target_center_ = Eigen::Vector3d::Zero();
        target_ = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>);
        return;
    }

    LOG(INFO) << "目标点云原始点数: " << target->size();

    // 创建一个全新的、干净的点云
    pcl::PointCloud<PointType>::Ptr cleaned_target(new pcl::PointCloud<PointType>);
    cleaned_target->reserve(target->size()); // 预分配内存

    int valid_count = 0;
    for (const auto& pt : target->points) {
        // 检查是否为有效点
        if (!std::isnan(pt.x) && !std::isnan(pt.y) && !std::isnan(pt.z) &&
            !std::isinf(pt.x) && !std::isinf(pt.y) && !std::isinf(pt.z)) {
            cleaned_target->push_back(pt);
            ++valid_count;
        }
    }

    LOG(INFO) << "目标点云过滤后有效点数: " << valid_count;

    if (valid_count == 0) {
        LOG(WARNING) << "目标点云无有效点！";
        target_center_ = Eigen::Vector3d::Zero();
        target_ = cleaned_target;
        return;
    }

    // 用清洗后的点云替换成员变量！
    target_ = cleaned_target;

    // 用清洗后的点云计算中心点（现在是安全的）
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (const auto& pt : target_->points) {
        sum += Eigen::Vector3d(pt.x, pt.y, pt.z);
    }
    target_center_ = sum / static_cast<double>(target_->size());

    // 输出格式修复
    LOG(INFO) << "目标点云中心点: "
              << target_center_(0) << " "
              << target_center_(1) << " "
              << target_center_(2);

    // 构建 KD 树
    BuildTargetKdTree();
}
    // 设置被配准的Scan
    void SetSource(pcl::PointCloud<PointType>::Ptr source) {
        if (!source || source->empty()) {
            LOG(INFO) << "原点云为空!";
            source_center_ = Eigen::Vector3d::Zero(); // 或者设为默认值
            source_ = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>);
            return;
        }
        LOG(INFO) << "原点云包含 " << source->size() << " 个点";
        // 过滤NaN和Inf点
        pcl::PointCloud<PointType>::Ptr cleaned_source(new pcl::PointCloud<PointType>);
        cleaned_source->reserve(source->size());

    int valid_count = 0;
    for (const auto& pt : source->points) {
        if (!std::isnan(pt.x) && !std::isnan(pt.y) && !std::isnan(pt.z) &&
            !std::isinf(pt.x) && !std::isinf(pt.y) && !std::isinf(pt.z)) {
            cleaned_source->push_back(pt);
            ++valid_count;
        }
    }

    LOG(INFO) << "原点云过滤后有效点数: " << valid_count;

    if (valid_count == 0) {
        LOG(WARNING) << "原点云无有效点！";
        source_center_ = Eigen::Vector3d::Zero();
        source_ = cleaned_source;
        return;
    }

    //用清洗后的点云替换成员变量
    source_ = cleaned_source;

    // 用清洗后的点云计算中心点
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    for (const auto& pt : source_->points) {
        sum += Eigen::Vector3d(pt.x, pt.y, pt.z);
    }
    source_center_ = sum / static_cast<double>(source_->size());

    LOG(INFO) << "原点云中心点: "
              << source_center_(0) << " "
              << source_center_(1) << " "
              << source_center_(2);
}


    void SetGroundTruth(const Sophus::SE3d& gt_pose) {
        gt_pose_ = gt_pose;
        gt_set_ = true;
    }

    /// 使用gauss-newton方法进行配准, 点到点
bool AlignP2P(
    Sophus::SE3d& init_pose,
    Eigen::Matrix3d& final_R,
    Eigen::Vector3d& final_t,
    double& mse
);

    // 建立目标点云的Kdtree
    void BuildTargetKdTree();

   private:

    std::shared_ptr<pcl::KdTreeFLANN<PointType>> kdtree_;
    pcl::PointCloud<PointType>::Ptr target_pcl_;
    pcl::PointCloud<PointType>::Ptr target_ = nullptr;
    pcl::PointCloud<PointType>::Ptr source_ = nullptr;

    Eigen::Vector3d target_center_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d source_center_ = Eigen::Vector3d::Zero();

    bool gt_set_ = false;  // 真值是否设置
    Sophus::SE3d gt_pose_;

    Options options_;


};

}  // namespace bbb

#endif  // BBB_POINTCLOUD_REGISTRATION_H
