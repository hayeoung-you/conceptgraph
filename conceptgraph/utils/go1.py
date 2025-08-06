import numpy as np
import pyrealsense2 as rs
import torch
import cv2
import rosbag
import rospy
from sensor_msgs.msg import Image, PointCloud2
# from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import tf.transformations as tf
import sensor_msgs.point_cloud2 as pc2

def quaternion_to_rotation_matrix(q):
    """Convert a quaternion [x, y, z, w] to 3x3 rotation matrix."""
    w, x, y, z = q[3], q[0], q[1], q[2]
    return np.array([
        [1 - 2*y**2 - 2*z**2,   2*x*y - 2*z*w,     2*x*z + 2*y*w],
        [2*x*y + 2*z*w,         1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w,         2*y*z + 2*x*w,     1 - 2*x**2 - 2*y**2]
    ])

def pointcloud2_to_xyz_array(pc_msg):
    """Convert PointCloud2 to Nx3 numpy array."""
    return np.array([[x, y, z] for x, y, z, *_ in pc2.read_points(pc_msg, field_names=("x", "y", "z"), skip_nans=True)])

def get_intrinsic_mat_from_K(K_list):
    return np.array(K_list).reshape(3, 3)

def project_lidar_to_depth(points_lidar, T_cam_lidar, K, image_shape):
    H, W = image_shape
    depth_map = np.zeros((H, W), dtype=np.float32)

    ones = np.ones((points_lidar.shape[0], 1))
    points_lidar_h = np.hstack((points_lidar, ones))  # (N, 4)

    points_cam = (T_cam_lidar @ points_lidar_h.T).T  # (N, 4)

    mask = points_cam[:, 2] > 0
    points_cam = points_cam[mask]

    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u = (fx * X / Z + cx).astype(int)
    v = (fy * Y / Z + cy).astype(int)

    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u = u[valid]
    v = v[valid]
    z = Z[valid]

    for i in range(len(u)):
        if depth_map[v[i], u[i]] == 0 or z[i] < depth_map[v[i], u[i]]:
            depth_map[v[i], u[i]] = z[i]

    return depth_map

def project_lidar_to_depth_pe(points_lidar, T_cam_lidar, K, image_shape, valid_radius_ratio=0.9):
    H, W = image_shape
    depth_map = np.zeros((H, W), dtype=np.float32)

    # Transform to camera frame
    points_lidar_h = np.hstack((points_lidar, np.ones((len(points_lidar), 1))))
    points_cam = (T_cam_lidar @ points_lidar_h.T).T
    mask = points_cam[:, 2] > 0
    points_cam = points_cam[mask]

    X, Y, Z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = (fx * X / Z + cx).astype(int)
    v = (fy * Y / Z + cy).astype(int)

    valid = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[valid], v[valid], Z[valid]

    # Optional: 중앙 영역만 사용
    if valid_radius_ratio < 1.0:
        cx_, cy_ = W / 2.0, H / 2.0
        radius_sq = (cy_ * valid_radius_ratio) ** 2
        center_mask = ((u - cx_)**2 + (v - cy_)**2) < radius_sq
        u, v, z = u[center_mask], v[center_mask], z[center_mask]

    for i in range(len(u)):
        if depth_map[v[i], u[i]] == 0 or z[i] < depth_map[v[i], u[i]]:
            depth_map[v[i], u[i]] = z[i]

    return depth_map

def undistort_rgb_image(image_rgb, K, dist_coeffs):
    h, w = image_rgb.shape[:2]
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist_coeffs, (w, h), 1)
    undistorted = cv2.undistort(image_rgb, K, dist_coeffs, None, new_K)
    return undistorted, new_K

def odom_to_transform(odom_msg):
    pos = odom_msg.pose.pose.position
    ori = odom_msg.pose.pose.orientation
    trans = np.array([pos.x, pos.y, pos.z])
    quat = np.array([ori.x, ori.y, ori.z, ori.w])
    rot = quaternion_to_rotation_matrix(quat)
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = trans
    return T

class go1_cam:
    def __init__(self):
        self.bridge = CvBridge()
        self.rgb_msg = None
        self.lidar_msg = None
        self.pose = np.eye(4)  # dummy pose

        # Camera intrinsics
        self.K = np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ])
        self.dist_coeffs = np.array([0.074005, -0.014896, -0.008898, 0.002217])

        # Extrinsic: T_cam_lidar (4x4)
        # xyz = [0.09652762, -0.06048834, -0.11205798]
        # rpy = [-1.57214084, -0.03833020, -1.49212448]  # (roll, pitch, yaw)
        xyz = [-0.05602002, -0.12152772, -0.08732802]
        rpy = [1.5879010610657749, -1.492164552026637, 0.021278341717370492]
        T = np.eye(4)
        T[:3, :3] = tf.euler_matrix(*rpy)[:3, :3]
        T[:3, 3] = xyz
        self.T_cam_lidar = T

        # Intrinsics in 4x4
        self.intrinsics = np.eye(4)
        self.intrinsics[:3, :3] = self.K

        # ROS subscribers
        rospy.init_node('go1_cam_node', anonymous=True)
        rospy.Subscriber('/camera_face/image_color', Image, self.rgb_callback)
        rospy.Subscriber('/lio_sam/deskew/cloud_deskewed', PointCloud2, self.lidar_callback)
        rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, self.pose_callback)

    def rgb_callback(self, msg):
        self.rgb_msg = msg

    def lidar_callback(self, msg):
        self.lidar_msg = msg

    def pose_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = np.array([pos.x, pos.y, pos.z])
        quat = np.array([ori.x, ori.y, ori.z, ori.w])
        rot = quaternion_to_rotation_matrix(quat)

        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = trans
        self.pose = T

    def get_frame_data(self):
        if self.rgb_msg is None or self.lidar_msg is None:
            return None, None, None, None

        # RGB
        rgb = self.bridge.imgmsg_to_cv2(self.rgb_msg, desired_encoding='bgr8')
        rgb, new_K = undistort_rgb_image(rgb, self.K, self.dist_coeffs)

        # LiDAR
        points_lidar = pointcloud2_to_xyz_array(self.lidar_msg)
        depth = project_lidar_to_depth(points_lidar, self.T_cam_lidar, new_K, rgb.shape[:2])

        intrinsics_full = np.eye(4)
        intrinsics_full[:3, :3] = new_K

        return rgb, depth, intrinsics_full, self.pose

class go1_bag:
    def __init__(self, bag_path, time_threshold=0.05):
        self.bag = rosbag.Bag(bag_path)
        self.bridge = CvBridge()
        self.time_threshold = time_threshold

        self.K = np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ]),
        self.dist_coeffs = np.array([0.074005, -0.014896, -0.008898, 0.002217])

        xyz = [-0.05602002, -0.12152772, -0.08732802]
        rpy = [1.5879010610657749, -1.492164552026637, 0.021278341717370492]
        T = np.eye(4)
        T[:3, :3] = tf.euler_matrix(*rpy)[:3, :3]
        T[:3, 3] = xyz
        self.T_cam_lidar = T

        self.rgb_topic = "/camera_face/image_color"
        self.lidar_topic = "/lio_sam/deskew/cloud_deskewed"
        self.odom_topic = "/lio_sam/mapping/odometry"

        self.rgb_msgs = []
        self.lidar_msgs = []
        self.odom_msgs = []

        for topic, msg, t in self.bag.read_messages():
            if topic == self.rgb_topic:
                self.rgb_msgs.append(msg)
            elif topic == self.lidar_topic:
                self.lidar_msgs.append(msg)
            elif topic == self.odom_topic:
                self.odom_msgs.append(msg)

        # 정렬
        self.rgb_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.lidar_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.odom_msgs.sort(key=lambda m: m.header.stamp.to_sec())

        self.index = 0

    def find_closest_rgb(self, target_time):
        min_diff = float('inf')
        closest_msg = None
        for msg in self.rgb_msgs:
            diff = abs(target_time - msg.header.stamp.to_sec())
            if diff < min_diff:
                min_diff = diff
                closest_msg = msg
        return closest_msg if min_diff < self.time_threshold else None


    def find_nearest_msg(self, msg_list, target_time):
        return min(msg_list, key=lambda m: abs(m.header.stamp.to_sec() - target_time))
    
    def get_frame_data(self):
        while self.index < len(self.odom_msgs):
            odom_msg = self.odom_msgs[self.index]
            odom_time = odom_msg.header.stamp.to_sec()

            rgb_msg = self.find_nearest_msg(self.rgb_msgs, odom_time)
            lidar_msg = self.find_nearest_msg(self.lidar_msgs, odom_time)

            rgb_time = rgb_msg.header.stamp.to_sec()
            lidar_time = lidar_msg.header.stamp.to_sec()

            # if abs(odom_time - rgb_time) > 0.05:
            #     print(f"[WARNING] RGB too far from Odom ({abs(odom_time - rgb_time):.3f}s). Skipping frame.")
            #     self.index += 1
            #     continue

            print("[DEBUG] Timestamps (Odom 기준):")
            print(f"  Odom   : {odom_time:.6f}")
            print(f"  RGB    : {rgb_time:.6f}")
            print(f"  LiDAR  : {lidar_time:.6f}")

            self.index += 1

            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
            # rgb, new_K = undistort_rgb_image(rgb, self.K, self.dist_coeffs)

            points_lidar = pointcloud2_to_xyz_array(lidar_msg)
            depth = project_lidar_to_depth(points_lidar, self.T_cam_lidar, self.K, rgb.shape[:2])

            intrinsics_full = np.eye(4)
            intrinsics_full[:3, :3] = self.K

            pos = odom_msg.pose.pose.position
            ori = odom_msg.pose.pose.orientation
            trans = np.array([pos.x, pos.y, pos.z])
            quat = np.array([ori.x, ori.y, ori.z, ori.w])
            rot = quaternion_to_rotation_matrix(quat)
            pose = np.eye(4)
            pose[:3, :3] = rot
            pose[:3, 3] = trans

            return rgb, depth, intrinsics_full, pose

        return None, None, None, None


class go1_time_stamp:
    def __init__(self, bag_path, time_threshold=0.5):
        self.bag = rosbag.Bag(bag_path)
        self.bridge = CvBridge()
        self.time_threshold = time_threshold

        self.K = np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ])
        self.dist_coeffs = np.array([0.074005, -0.014896, -0.008898, 0.002217])

        self.R1 = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])

        self.R2 = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])

        xyz = [-0.05602002, -0.12152772, -0.08732802]
        rpy = [1.5879010610657749, -1.492164552026637, 0.021278341717370492]
        T = np.eye(4)
        T[:3, :3] = tf.euler_matrix(*rpy)[:3, :3]
        T[:3, 3] = xyz
        self.T_cam_lidar = T

        self.rgb_topic = "/camera_face/image_color"
        self.lidar_topic = "/lio_sam/deskew/cloud_deskewed"
        self.odom_topic = "/lio_sam/mapping/odometry"

        self.rgb_msgs = []
        self.lidar_msgs = []
        self.odom_msgs = []

        for topic, msg, t in self.bag.read_messages():
            if topic == self.rgb_topic:
                self.rgb_msgs.append(msg)
            elif topic == self.lidar_topic:
                self.lidar_msgs.append(msg)
            elif topic == self.odom_topic:
                self.odom_msgs.append(msg)

        # 💡 정렬
        self.rgb_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.lidar_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.odom_msgs.sort(key=lambda m: m.header.stamp.to_sec())

        self.index = 0

    def rgb_callback(self, msg):
        self.rgb_msg = msg

    def lidar_callback(self, msg):
        self.lidar_msg = msg

    def pose_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = np.array([pos.x, pos.y, pos.z])
        quat = np.array([ori.x, ori.y, ori.z, ori.w])
        rot = quaternion_to_rotation_matrix(quat)

        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = trans
        self.pose = T

    def find_closest_message(self, target_stamp, messages, threshold=0.05):
        min_diff = float('inf')
        closest_msg = None
        for msg in messages:
            stamp = msg.header.stamp.to_sec()
            diff = abs(target_stamp - stamp)
            if diff < min_diff:
                min_diff = diff
                closest_msg = msg
        if min_diff > threshold:
            return None
        return closest_msg

    def get_frame_data(self):
        if self.index >= len(self.rgb_msgs):
            return None, None, None, None

        rgb_msg = self.rgb_msgs[self.index]
        rgb_stamp = rgb_msg.header.stamp.to_sec()

        lidar_msg = self.find_closest_message(rgb_stamp, self.lidar_msgs, self.time_threshold)
        odom_msg = self.find_closest_message(rgb_stamp, self.odom_msgs, self.time_threshold)

        self.index += 1  # 다음 프레임으로 진행

        if lidar_msg is None or odom_msg is None:
            return None, None, None, None

        # Pose 세팅
        self.pose_callback(odom_msg)

        # 원본 RGB
        rgb_raw = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        h, w = rgb_raw.shape[:2]

        # New camera matrix (fisheye 방식으로 보정)
        K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.K, self.dist_coeffs, (w, h), np.eye(3), balance=1.0
        )
        rgb_undistorted = cv2.fisheye.undistortImage(rgb_raw, self.K, self.dist_coeffs, Knew=K_new)

        # LiDAR 처리
        points_lidar = pointcloud2_to_xyz_array(lidar_msg)

        # 보정된 K 사용해 투영
        depth = project_lidar_to_depth_pe(points_lidar, self.T_cam_lidar, K_new, rgb_undistorted.shape[:2])

        # Intrinsic matrix 반환용
        intrinsics_full = np.eye(4)
        intrinsics_full[:3, :3] = K_new
        rot_pose = self.pose.copy()
        rot_pose[:3, :3] = rot_pose[:3, :3] @ self.R1 @ self.R2# 카메라 회전 행렬 적용

        return rgb_raw, rgb_undistorted, depth, intrinsics_full, rot_pose

class go1_bag_all_points:
    def __init__(self, bag_path, time_threshold=0.05):
        self.bag = rosbag.Bag(bag_path)
        self.bridge = CvBridge()
        self.time_threshold = time_threshold

        self.K = np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ])
        self.dist_coeffs = np.array([0.074005, -0.014896, -0.008898, 0.002217])

        # y축 90도 회전
        self.R1 = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])

        # z축 90도 회전
        self.R2 = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])

        # y축 180도 회전
        self.R3 = np.array([
            [-1, 0, 0],
            [0, 1, 0],
            [0, 0, -1]
        ])

        xyz = [-0.05602002, -0.12152772, -0.08732802]
        rpy = [1.5879010610657749, -1.492164552026637, 0.021278341717370492]
        T = np.eye(4)
        T[:3, :3] = tf.euler_matrix(*rpy)[:3, :3]
        T[:3, 3] = xyz
        self.T_cam_lidar = T

        self.rgb_topic = "/camera_face/image_color"
        self.lidar_topic = "/lio_sam/deskew/cloud_deskewed"
        self.odom_topic = "/lio_sam/mapping/odometry"

        self.rgb_msgs = []
        self.lidar_msgs = []
        self.odom_msgs = []

        for topic, msg, t in self.bag.read_messages():
            if topic == self.rgb_topic:
                self.rgb_msgs.append(msg)
            elif topic == self.lidar_topic:
                self.lidar_msgs.append(msg)
            elif topic == self.odom_topic:
                self.odom_msgs.append(msg)

        # 💡 정렬
        self.rgb_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.lidar_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.odom_msgs.sort(key=lambda m: m.header.stamp.to_sec())

        self.index = 0

        print("누적된 LiDAR 월드 포인트 생성 중...")
        all_points_world = []
        for lidar_msg in self.lidar_msgs:
            # 1. 해당 lidar_msg의 timestamp와 가장 가까운 odometry 찾기
            t = lidar_msg.header.stamp.to_sec()
            odom_msg = self.find_closest_message(t, self.odom_msgs, self.time_threshold)
            if odom_msg is None:
                continue
            # 2. lidar_msg를 (Nx3) 포인트로 변환
            points = pointcloud2_to_xyz_array(lidar_msg)
            # 3. odometry로 변환행렬 구해서 월드좌표로 변환
            T_world_lidar = odom_to_transform(odom_msg)
            points_h = np.hstack([points, np.ones((len(points), 1))]) # (N, 4)
            points_world = (T_world_lidar @ points_h.T).T[:, :3]      # (N, 3)
            all_points_world.append(points_world)
        self.all_points_world = np.concatenate(all_points_world, axis=0) # (N, 3)
        print("누적 LiDAR 포인트 shape:", self.all_points_world.shape)


    def rgb_callback(self, msg):
        self.rgb_msg = msg

    def lidar_callback(self, msg):
        self.lidar_msg = msg

    def pose_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = np.array([pos.x, pos.y, pos.z])
        quat = np.array([ori.x, ori.y, ori.z, ori.w])
        rot = quaternion_to_rotation_matrix(quat)

        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = trans
        self.pose = T

    def find_closest_message(self, target_stamp, messages, threshold=0.05):
        min_diff = float('inf')
        closest_msg = None
        for msg in messages:
            stamp = msg.header.stamp.to_sec()
            diff = abs(target_stamp - stamp)
            if diff < min_diff:
                min_diff = diff
                closest_msg = msg
        if min_diff > threshold:
            return None
        return closest_msg

    def get_frame_data(self):
        if self.index >= len(self.rgb_msgs):
            return None, None, None, None

        rgb_msg = self.rgb_msgs[self.index]
        rgb_stamp = rgb_msg.header.stamp.to_sec()

        odom_msg = self.find_closest_message(rgb_stamp, self.odom_msgs, self.time_threshold)
        self.index += 1

        if odom_msg is None:
            return None, None, None, None

        # 현재 카메라 pose
        T_world_cam = odom_to_transform(odom_msg)
        T_cam_world = np.linalg.inv(T_world_cam)

        # RGB 처리
        rgb_raw = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        h, w = rgb_raw.shape[:2]
        K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.K, self.dist_coeffs, (w, h), np.eye(3), balance=1.0
        )
        rgb_undistorted = cv2.fisheye.undistortImage(rgb_raw, self.K, self.dist_coeffs, Knew=K_new)

        # --- 누적된 LiDAR 포인트를 카메라 좌표계로 변환 ---
        all_points_world_h = np.hstack([self.all_points_world, np.ones((len(self.all_points_world), 1))])
        points_cam = (T_cam_world @ all_points_world_h.T).T[:, :3]  # (N, 3)
        points_cam = points_cam @ self.R1 @ self.R2 @ self.R3 # 카메라 회전 행렬 적용

        # --- project ---
        depth = project_lidar_to_depth_pe(points_cam, np.eye(4), K_new, rgb_undistorted.shape[:2])

        # Intrinsic matrix 반환용
        intrinsics_full = np.eye(4)
        intrinsics_full[:3, :3] = K_new
        rot_pose = T_world_cam.copy()
        rot_pose[:3, :3] = rot_pose[:3, :3] @ self.R1 @ self.R2

        return rgb_raw, rgb_undistorted, depth, intrinsics_full, rot_pose


class go1_time_stamp_split:
    def __init__(self, bag_path, bag_path_lidar, time_threshold=0.5):
        self.bag = rosbag.Bag(bag_path)
        self.bag_lidar = rosbag.Bag(bag_path_lidar)
        self.bridge = CvBridge()
        self.time_threshold = time_threshold

        self.K = np.array([
            [244.349197, 1.139485, 522.727291],
            [0.0,        253.481653, 378.678338],
            [0.0,        0.0,        1.0]
        ])
        self.dist_coeffs = np.array([0.074005, -0.014896, -0.008898, 0.002217])

        self.R1 = np.array([
            [0, 0, 1],
            [0, 1, 0],
            [-1, 0, 0]
        ])

        self.R2 = np.array([
            [0, -1, 0],
            [1, 0, 0],
            [0, 0, 1]
        ])

        xyz = [-0.05602002, -0.12152772, -0.08732802]
        rpy = [1.5879010610657749, -1.492164552026637, 0.021278341717370492]
        T = np.eye(4)
        T[:3, :3] = tf.euler_matrix(*rpy)[:3, :3]
        T[:3, 3] = xyz
        self.T_cam_lidar = T

        self.rgb_topic = "/camera_face/image_color"
        self.lidar_topic = "/transformed_cloud"
        # self.lidar_topic = "/map_pointcloud"
        # self.lidar_topic = "/lio_sam/deskew/cloud_deskewed"
        self.odom_topic = "/lio_sam/mapping/odometry"

        self.rgb_msgs = []
        self.lidar_msgs = []
        self.odom_msgs = []

        for topic, msg, t in self.bag.read_messages():
            if topic == self.rgb_topic:
                self.rgb_msgs.append(msg)
            # elif topic == self.lidar_topic:
            #     self.lidar_msgs.append(msg)
            elif topic == self.odom_topic:
                self.odom_msgs.append(msg)

        for topic, msg, t in self.bag_lidar.read_messages():
            if topic == self.lidar_topic:
                self.lidar_msgs.append(msg)

        # 💡 정렬
        self.rgb_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.lidar_msgs.sort(key=lambda m: m.header.stamp.to_sec())
        self.odom_msgs.sort(key=lambda m: m.header.stamp.to_sec())

        self.index = 0

    def rgb_callback(self, msg):
        self.rgb_msg = msg

    def lidar_callback(self, msg):
        self.lidar_msg = msg

    def pose_callback(self, msg):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = np.array([pos.x, pos.y, pos.z])
        quat = np.array([ori.x, ori.y, ori.z, ori.w])
        rot = quaternion_to_rotation_matrix(quat)

        T = np.eye(4)
        T[:3, :3] = rot
        T[:3, 3] = trans
        self.pose = T

    def find_closest_message(self, target_stamp, messages, threshold=0.05):
        min_diff = float('inf')
        closest_msg = None
        for msg in messages:
            stamp = msg.header.stamp.to_sec()
            diff = abs(target_stamp - stamp)
            if diff < min_diff:
                min_diff = diff
                closest_msg = msg
        if min_diff > threshold:
            return None
        return closest_msg

    def get_frame_data(self):
        if self.index >= len(self.rgb_msgs):
            return None, None, None, None

        rgb_msg = self.rgb_msgs[self.index]
        rgb_stamp = rgb_msg.header.stamp.to_sec()

        # lidar_msg = self.find_closest_message(rgb_stamp, self.lidar_msgs, self.time_threshold)
        odom_msg = self.find_closest_message(rgb_stamp, self.odom_msgs, self.time_threshold)

        self.index += 1  # 다음 프레임으로 진행

        if self.lidar_msgs[1] is None or odom_msg is None:
            return None, None, None, None

        # Pose 세팅
        self.pose_callback(odom_msg)

        # 원본 RGB
        rgb_raw = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        h, w = rgb_raw.shape[:2]

        # New camera matrix (fisheye 방식으로 보정)
        K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            self.K, self.dist_coeffs, (w, h), np.eye(3), balance=1.0
        )
        rgb_undistorted = cv2.fisheye.undistortImage(rgb_raw, self.K, self.dist_coeffs, Knew=K_new)

        # LiDAR 처리
        points_lidar = pointcloud2_to_xyz_array(self.lidar_msgs[1])

        # 보정된 K 사용해 투영
        depth = project_lidar_to_depth_pe(points_lidar, self.T_cam_lidar, K_new, rgb_undistorted.shape[:2])

        # Intrinsic matrix 반환용
        intrinsics_full = np.eye(4)
        intrinsics_full[:3, :3] = K_new
        rot_pose = self.pose.copy()
        rot_pose[:3, :3] = rot_pose[:3, :3] @ self.R1 @ self.R2# 카메라 회전 행렬 적용

        return rgb_raw, rgb_undistorted, depth, intrinsics_full, rot_pose

# if __name__ == "_main__":
#     app = RealSenseApp()

#     app.get_depth_scale() 
# app = RealSenseApp()
# # rgb, depth, intrinsics, transformation = app.get_frame_data()

# for _ in range(3):
#     rgb, depth, intrinsics, transformation = app.get_frame_data()
#     if rgb is not None and depth is not None:
#         cv2.imshow("RGB Image", rgb)
#         cv2.imshow("Depth Image", depth)
#         # Debugging: Check if images are displayed
#         print(intrinsics)
#         print("=" * 20) 
#         print(transformation)
#         app.get_depth_scale()
#         # key = cv2.waitKey(1)
#         # if key & 0xFF == ord('q'):  # Press 'q' to exit
#         #     break
#     else:
#         print("No frames to display.")

# cv2.destroyAllWindows()