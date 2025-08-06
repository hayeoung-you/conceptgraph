# # rosbag2pcd
# import rosbag
# import sensor_msgs.point_cloud2 as pc2
# import numpy as np
# import open3d as o3d

# # 입력 및 출력 경로 설정
# bag_path = "minsangbeom_1_2025-07-08-22-24-21.bag"
# topic = "/lio_sam/deskew/cloud_deskewed"
# pcd_path = "merged_cloud.pcd"

# # 모든 포인트를 수집
# all_points = []

# with rosbag.Bag(bag_path, "r") as bag:
#     for topic, msg, t in bag.read_messages(topics=[topic]):
#         points = list(pc2.read_points(msg, skip_nans=True))
#         all_points.extend(points)

# print(f"총 포인트 수: {len(all_points)}")

# # XYZ만 추출해서 numpy 배열로 변환
# points_np = np.array(all_points)[:, :3]

# # Open3D로 변환 및 저장
# pcd = o3d.geometry.PointCloud()
# pcd.points = o3d.utility.Vector3dVector(points_np)

# # PCD 포맷으로 저장 (binary 형식)
# o3d.io.write_point_cloud(pcd_path, pcd, write_ascii=False)

# print(f".pcd 파일로 저장 완료: {pcd_path}")


# # pcd 시각화
import rospy
import open3d as o3d
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2
from std_msgs.msg import Header

def publish_pcd(pcd_file, topic_name="/map_pointcloud", frame_id="map", rate_hz=1):
    rospy.init_node("pcd_publisher", anonymous=True)
    pub = rospy.Publisher(topic_name, PointCloud2, queue_size=1)

    print(f"📂 PCD 파일 로드 중: {pcd_file}")
    pcd = o3d.io.read_point_cloud(pcd_file)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # RGB 값을 float32로 변환
    if colors.shape[0] == points.shape[0]:
        rgb_floats = []
        for r, g, b in (colors * 255).astype(np.uint8):
            rgb = (int(r) << 16) | (int(g) << 8) | int(b)
            rgb_floats.append(np.frombuffer(np.uint32(rgb).tobytes(), dtype=np.float32)[0])
        cloud = np.hstack([points, np.array(rgb_floats).reshape(-1, 1)])
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('rgb', 12, PointField.FLOAT32, 1),
        ]
    else:
        cloud = points
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
        ]

    print(f"✅ 포인트 수: {cloud.shape[0]}개")

    rate = rospy.Rate(rate_hz)
    while not rospy.is_shutdown():
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = frame_id

        pc2_msg = point_cloud2.create_cloud(header, fields, cloud.tolist())
        pub.publish(pc2_msg)
        rate.sleep()

if __name__ == "__main__":
    pcd_path = "lidar_map_only.pcd"  # ← 위에서 저장한 파일
    publish_pcd(pcd_path)