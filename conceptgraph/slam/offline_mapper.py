# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# import rosbag
# import open3d as o3d
# import numpy as np
# from tqdm import tqdm
# import sensor_msgs.point_cloud2 as pc2
# import tf.transformations as tft
# import rospy

# CONFIG = {
#     'bag_file': '../concept-graphs/minsangbeom_1_2025-07-08-22-24-21.bag',
#     'output_pcd_file': 'lidar_map_only.pcd',
#     'process_duration_ratio': 0.6,
#     'lidar_topic': '/lio_sam/deskew/cloud_deskewed',
#     'odometry_topic': '/lio_sam/mapping/odometry',
#     'sync_tolerance_sec': 0.05
# }

# def find_closest_message(target_stamp, messages):
#     min_diff = float('inf')
#     closest_msg = None
#     for stamp, msg in messages:
#         diff = abs(target_stamp - stamp)
#         if diff < min_diff:
#             min_diff = diff
#             closest_msg = msg
#     if min_diff > CONFIG['sync_tolerance_sec']:
#         return None
#     return closest_msg

# def main():
#     print("1단계: rosbag 파일에서 데이터 추출 시작...")

#     lidar_scans, odometry_data = [], []
#     topics_to_read = [CONFIG['lidar_topic'], CONFIG['odometry_topic']]

#     with rosbag.Bag(CONFIG['bag_file'], 'r') as bag:
#         start_time = bag.get_start_time()
#         end_time = bag.get_end_time()
#         duration = end_time - start_time
#         cutoff_time = start_time + duration * CONFIG['process_duration_ratio']

#         pbar = tqdm(total=bag.get_message_count(topic_filters=topics_to_read), unit="msg")

#         for topic, msg, t in bag.read_messages(topics=topics_to_read,
#                                                start_time=rospy.Time.from_sec(start_time),
#                                                end_time=rospy.Time.from_sec(cutoff_time)):
#             pbar.update(1)
#             if not hasattr(msg, 'header'):
#                 continue
#             timestamp = msg.header.stamp.to_sec()
#             if topic == CONFIG['lidar_topic']:
#                 lidar_scans.append((timestamp, msg))
#             elif topic == CONFIG['odometry_topic']:
#                 odometry_data.append((timestamp, msg))
#         pbar.close()

#     print(f"\n데이터 추출 완료: LiDAR {len(lidar_scans)}개, Odom {len(odometry_data)}개")
#     print("2단계: 포인트 변환 및 누적 시작...")

#     global_map_points = []

#     for lidar_stamp, lidar_msg in tqdm(lidar_scans, unit="scan"):
#         closest_odom = find_closest_message(lidar_stamp, odometry_data)
#         if closest_odom is None:
#             continue

#         t = closest_odom.pose.pose.position
#         q = closest_odom.pose.pose.orientation
#         map_to_body = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
#         map_to_body[:3, 3] = [t.x, t.y, t.z]

#         gen = pc2.read_points(lidar_msg, field_names=("x", "y", "z"), skip_nans=True)
#         for pt in gen:
#             pt_homog = np.array([pt[0], pt[1], pt[2], 1.0])
#             pt_map = map_to_body @ pt_homog
#             global_map_points.append(pt_map[:3])

#     print(f"3단계: 총 {len(global_map_points)}개 포인트 저장 시작...")
#     if global_map_points:
#         pcd = o3d.geometry.PointCloud()
#         pcd.points = o3d.utility.Vector3dVector(np.array(global_map_points))
#         o3d.io.write_point_cloud(CONFIG['output_pcd_file'], pcd)
#         print(f"✅ PCD 저장 완료: {CONFIG['output_pcd_file']}")

import rosbag
import numpy as np
from tqdm import tqdm
import sensor_msgs.point_cloud2 as pc2
import tf.transformations as tft
import rospy
from sensor_msgs.msg import PointCloud2
import std_msgs.msg

CONFIG = {
    'bag_file': '../concept-graphs/minsangbeom_1_2025-07-08-22-24-21.bag',
    'output_bag_file': 'global_map.bag',
    'process_duration_ratio': 1.0,
    'lidar_topic': '/lio_sam/deskew/cloud_deskewed',
    'odometry_topic': '/lio_sam/mapping/odometry',
    'output_topic': '/transformed_cloud',
    'sync_tolerance_sec': 0.05,
    'repeat_count': 3,
    'repeat_interval_sec': 0.1,
}

def find_closest_message(target_stamp, messages):
    min_diff = float('inf')
    closest_msg = None
    for stamp, msg in messages:
        diff = abs(target_stamp - stamp)
        if diff < min_diff:
            min_diff = diff
            closest_msg = msg
    if min_diff > CONFIG['sync_tolerance_sec']:
        return None
    return closest_msg

def transform_pointcloud(msg, transform_mat):
    points = []
    field_names = [f.name for f in msg.fields]
    gen = pc2.read_points(msg, field_names=None, skip_nans=True)  # 모든 필드 유지

    for pt in gen:
        pt_xyz = np.array([pt[0], pt[1], pt[2], 1.0])  # homogeneous
        pt_xyz_trans = transform_mat @ pt_xyz
        new_pt = (pt_xyz_trans[0], pt_xyz_trans[1], pt_xyz_trans[2]) + pt[3:]
        points.append(new_pt)

    return points, msg.fields

def create_pointcloud2(points, fields, stamp, frame_id="map"):
    header = std_msgs.msg.Header()
    header.stamp = rospy.Time.from_sec(stamp)
    header.frame_id = frame_id
    return pc2.create_cloud(header, fields, points)

def main():
    print("✅ 1단계: rosbag 파일에서 데이터 추출 시작...")

    lidar_scans, odometry_data = [], []
    topics_to_read = [CONFIG['lidar_topic'], CONFIG['odometry_topic']]

    with rosbag.Bag(CONFIG['bag_file'], 'r') as bag:
        start_time = bag.get_start_time()
        end_time = bag.get_end_time()
        duration = end_time - start_time
        cutoff_time = start_time + duration * CONFIG['process_duration_ratio']

        message_count = sum(1 for _ in bag.read_messages(topics=topics_to_read,
                                                         start_time=rospy.Time.from_sec(start_time),
                                                         end_time=rospy.Time.from_sec(cutoff_time)))
        pbar = tqdm(total=message_count, unit="msg")

        for topic, msg, t in bag.read_messages(topics=topics_to_read,
                                               start_time=rospy.Time.from_sec(start_time),
                                               end_time=rospy.Time.from_sec(cutoff_time)):
            pbar.update(1)
            if not hasattr(msg, 'header'):
                continue
            timestamp = msg.header.stamp.to_sec()
            if topic == CONFIG['lidar_topic']:
                lidar_scans.append((timestamp, msg))
            elif topic == CONFIG['odometry_topic']:
                odometry_data.append((timestamp, msg))
        pbar.close()

    print(f"✅ 데이터 추출 완료: LiDAR {len(lidar_scans)}개, Odom {len(odometry_data)}개")
    print("✅ 2단계: 정합 및 포인트 누적 시작...")

    global_points = []
    sample_fields = None

    for stamp, lidar_msg in tqdm(lidar_scans, unit="scan"):
        odom = find_closest_message(stamp, odometry_data)
        if odom is None:
            continue

        t = odom.pose.pose.position
        q = odom.pose.pose.orientation
        mat = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
        mat[:3, 3] = [t.x, t.y, t.z]

        pts, fields = transform_pointcloud(lidar_msg, mat)
        global_points.extend(pts)
        if sample_fields is None:
            sample_fields = fields

    if not global_points:
        print("⚠️ 누적된 포인트가 없습니다. 종료합니다.")
        return

    print(f"✅ 누적 포인트 수: {len(global_points)}")
    print("✅ 3단계: rosbag에 반복 저장 시작...")

    base_stamp = lidar_scans[0][0] if lidar_scans else rospy.Time.now().to_sec()

    with rosbag.Bag(CONFIG['output_bag_file'], 'w') as outbag:
        for i in range(CONFIG['repeat_count']):
            stamp = base_stamp + i * CONFIG['repeat_interval_sec']
            cloud_msg = create_pointcloud2(global_points, sample_fields, stamp, frame_id="map")
            outbag.write(CONFIG['output_topic'], cloud_msg, rospy.Time.from_sec(stamp))

    print(f"🎉 완료! 정합된 map을 담은 rosbag: {CONFIG['output_bag_file']}")

if __name__ == '__main__':
    main()
