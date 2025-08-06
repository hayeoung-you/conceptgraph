#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rosbag
import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cv_bridge import CvBridge
import tf.transformations as tft
import sensor_msgs.point_cloud2 as pc2
# ⭐ rospy를 시간 계산에 사용하기 위해 import
import rospy

# ==============================================================================
# 설정 (Configuration)
# ==============================================================================
CONFIG = {
    'bag_file': '../concept-graphs/minsangbeom_1_2025-07-08-22-24-21.bag',
    'output_pcd_file': 'rgb_map_fisheye_final.pcd',
    'output_traj_file': 'trajectory_2d.png',
    
    # ⭐ 처리할 rosbag의 비율 (1.0 = 100%, 0.7 = 70%)
    'process_duration_ratio': 0.6,

    'lidar_topic': '/lio_sam/deskew/cloud_deskewed',
    'image_topic': '/camera_face/image_color',
    'odometry_topic': '/lio_sam/mapping/odometry',
    
    'sync_tolerance_sec': 0.05,
    'map_frame': 'map',
    
    # 외장 캘리브레이션 (velodyne -> camera_face)
     
    'vel_to_cam_trans': [-0.05602002, -0.12152772, -0.08732802],
    'vel_to_cam_rot_ypr': [1.5879010610657749, -1.492164552026637, 0.021278341717370492],
    # 'vel_to_cam_trans': [0.09652762, -0.06048834, -0.11205798],
    # 'vel_to_cam_rot_ypr': [-1.57214084, -0.03833020, -1.49212448],
    'valid_radius_ratio': 0.9
}

# 어안 카메라 내부 파라미터
FISHEYE_INTRINSICS = {
    'K': np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ]),
    'D': np.array([0.074005, -0.014896, -0.008898, 0.002217]),
    # ⭐ 사용자 요청에 따라 이미지 원본 크기 수정
    'image_dim': (928, 800) # (너비, 높이)
}
# ==============================================================================

def get_static_transform(translation, ypr):
    yaw, pitch, roll = ypr
    matrix = tft.euler_matrix(roll, pitch, yaw, 'sxyz')
    matrix[:3, 3] = translation
    return matrix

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

def main():
    print("1단계: rosbag 파일에서 데이터 추출 시작...")
    
    lidar_scans, images, odometry_data = [], [], []
    bridge = CvBridge()
    
    topics_to_read = [CONFIG['lidar_topic'], CONFIG['image_topic'], CONFIG['odometry_topic']]
    
    with rosbag.Bag(CONFIG['bag_file'], 'r') as bag:
        start_time_ros = bag.get_start_time()
        end_time_ros = bag.get_end_time()
        duration = end_time_ros - start_time_ros
        cutoff_time_ros = start_time_ros + duration * CONFIG['process_duration_ratio']
        
        print(f"Rosbag 전체 시간: {duration:.2f}초")
        print(f"-> 처리할 시간: {duration * CONFIG['process_duration_ratio']:.2f}초 (앞부분 {CONFIG['process_duration_ratio']*100:.0f}%)")

        # ⭐ [수정] 시간 필터링 없이, 지정된 토픽의 전체 메시지 수를 계산합니다.
        message_count_for_pbar = bag.get_message_count(topic_filters=topics_to_read)
        pbar = tqdm(total=message_count_for_pbar, unit="msg")

        # 메시지를 읽을 때는 시간 필터링을 그대로 유지합니다.
        for topic, msg, t in bag.read_messages(topics=topics_to_read, start_time=rospy.Time.from_sec(start_time_ros), end_time=rospy.Time.from_sec(cutoff_time_ros)):
            pbar.update(1)
            if not hasattr(msg, 'header'): continue
            timestamp = msg.header.stamp.to_sec()
            if topic == CONFIG['lidar_topic']:
                lidar_scans.append((timestamp, msg))
            elif topic == CONFIG['image_topic']:
                try:
                    cv_image = bridge.compressed_imgmsg_to_cv2(msg) if 'compressed' in topic else bridge.imgmsg_to_cv2(msg, "bgr8")
                    images.append((timestamp, cv_image))
                except Exception: pass
            elif topic == CONFIG['odometry_topic']:
                odometry_data.append((timestamp, msg))
        pbar.close()

    print(f"\n데이터 추출 완료: LiDAR 스캔 {len(lidar_scans)}개, 이미지 {len(images)}개, Odometry 메시지 {len(odometry_data)}개")
    
    print("\n2단계: RGB 맵 빌드 시작...")
    
    vel_to_cam_matrix = get_static_transform(CONFIG['vel_to_cam_trans'], CONFIG['vel_to_cam_rot_ypr'])
    global_map_points = []
    
    K_fisheye = FISHEYE_INTRINSICS['K']
    D_fisheye = FISHEYE_INTRINSICS['D']
    img_dim = FISHEYE_INTRINSICS['image_dim']
    K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K_fisheye, D_fisheye, img_dim, np.eye(3), balance=1.0)

    for lidar_stamp, lidar_msg in tqdm(lidar_scans, unit="scan"):
        
        closest_image = find_closest_message(lidar_stamp, images)
        if closest_image is None: continue
        
        closest_odom_msg = find_closest_message(lidar_stamp, odometry_data)
        if closest_odom_msg is None: continue
        
        t = closest_odom_msg.pose.pose.position
        q = closest_odom_msg.pose.pose.orientation
        map_to_body_matrix = tft.quaternion_matrix([q.x, q.y, q.z, q.w])
        map_to_body_matrix[:3, 3] = [t.x, t.y, t.z]
        
        undistorted_image = cv2.fisheye.undistortImage(closest_image, K_fisheye, D_fisheye, Knew=K_new)

        height, width, _ = undistorted_image.shape
        cx, cy = width / 2.0, height / 2.0
        radius_squared = (cy * CONFIG['valid_radius_ratio'])**2

        gen = pc2.read_points(lidar_msg, field_names=("x", "y", "z"), skip_nans=True)
        
        for p_lidar in gen:
            # point_color = [1.0, 1.0, 1.0] 
            point_color = [0.1, 0.1, 0.1] 
            p_cam_homogeneous = vel_to_cam_matrix @ np.array([p_lidar[0], p_lidar[1], p_lidar[2], 1.0])
            
            if p_cam_homogeneous[2] > 0.1:
                u = K_new[0, 0] * p_cam_homogeneous[0] / p_cam_homogeneous[2] + K_new[0, 2]
                v = K_new[1, 1] * p_cam_homogeneous[1] / p_cam_homogeneous[2] + K_new[1, 2]
                
                if (u - cx)**2 + (v - cy)**2 < radius_squared:
                    ui, vi = int(u), int(v)
                    if 0 <= ui < width and 0 <= vi < height:
                        b, g, r = undistorted_image[vi, ui]
                        point_color = [r / 255.0, g / 255.0, b / 255.0]

            p_map_homogeneous = map_to_body_matrix @ np.array([p_lidar[0], p_lidar[1], p_lidar[2], 1.0])
            global_map_points.append([p_map_homogeneous[0], p_map_homogeneous[1], p_map_homogeneous[2], point_color[0], point_color[1], point_color[2]])
            
    print(f"\n3단계: {len(global_map_points)}개의 포인트로 PCD 파일 저장 시작...")
    if global_map_points:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array([p[:3] for p in global_map_points]))
        pcd.colors = o3d.utility.Vector3dVector(np.array([p[3:] for p in global_map_points]))
        o3d.io.write_point_cloud(CONFIG['output_pcd_file'], pcd)
        print(f"✅ RGB 맵이 '{CONFIG['output_pcd_file']}' 파일로 저장되었습니다.")

    print(f"\n4단계: 궤적 데이터를 이미지 파일로 저장 시작...")
    if odometry_data:
        trajectory_points = [(msg.pose.pose.position.x, msg.pose.pose.position.y) for stamp, msg in odometry_data]
        traj_x, traj_y = zip(*trajectory_points)
        plt.figure(figsize=(10, 10))
        plt.plot(traj_x, traj_y, color='blue', label='Trajectory')
        plt.scatter(traj_x[0], traj_y[0], color='green', s=100, zorder=5, label='Start')
        plt.scatter(traj_x[-1], traj_y[-1], color='red', s=100, zorder=5, label='End')
        plt.title('2D Trajectory from LIO-SAM Odometry'); plt.xlabel('X (meters)'); plt.ylabel('Y (meters)')
        plt.legend(); plt.grid(True); plt.axis('equal'); plt.savefig(CONFIG['output_traj_file'])
        print(f"✅ 2D 궤적이 '{CONFIG['output_traj_file']}' 파일로 저장되었습니다.")

if __name__ == '__main__':
    main()