add_library(icp
        icp_3d.cpp
        )


add_library(kdtree
        kdtree.cpp
        )


add_library(pointcloud_registration
pointcloud_registration.cpp
)


target_link_libraries(icp
        kdtree
        ${third_party_libs}
        )

add_executable(test_icp
        test/test_icp.cpp
        )

target_link_libraries(test_icp
        kdtree
        icp
        pointcloud_registration
        ${third_party_libs}
        )
