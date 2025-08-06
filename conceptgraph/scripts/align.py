# import cv2
# import numpy as np
# from conceptgraph.utils.go1 import go1_cam, go1_bag

# # cam = go1_cam()
# cam = go1_bag('minsangbeom_1_2025-07-08-22-24-21.bag')

# # 비디오 저장 설정
# output_path = "output_video.mp4"
# fps = 10
# frame_width = 928  # 영상 해상도에 따라 조절 (혹은 rgb.shape[1])
# frame_height = 800
# fourcc = cv2.VideoWriter_fourcc(*'mp4v')
# out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# print("실시간 스트리밍 시작... (q 키를 눌러 종료)")

# while True:
#     rgb, depth, K, pose = cam.get_frame_data()

#     if rgb is not None and depth is not None:
#         # Depth → 컬러맵으로 시각화
#         depth_colored = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
#         depth_colored = cv2.applyColorMap(depth_colored.astype(np.uint8), cv2.COLORMAP_JET)

#         # RGB + Depth overlay
#         overlay = cv2.addWeighted(rgb, 0.6, depth_colored, 0.4, 0)

#         # pose 위치 텍스트 시각화
#         x, y, z = pose[:3, 3]
#         pose_text = f"Pose (x, y, z): ({x:.2f}, {y:.2f}, {z:.2f})"
#         cv2.putText(overlay, pose_text, (30, 30), cv2.FONT_HERSHEY_SIMPLEX,
#                     0.8, (0, 255, 0), 2, cv2.LINE_AA)

#         # 영상 저장
#         resized = cv2.resize(overlay, (frame_width, frame_height))  # 크기 맞춤
#         out.write(resized)

#         # 시각화
#         cv2.imshow("Overlay RGB + Depth + Pose", overlay)
#         key = cv2.waitKey(1)
#         if key & 0xFF == ord('q'):import rosbag

# # import rosbag

# # bag_path = "minsangbeom_1_2025-07-08-22-24-21.bag"

# # rgb_topic = "/camera_face/image_color"
# # lidar_topic = "/lio_sam/deskew/cloud_deskewed"
# # odom_topic = "/lio_sam/mapping/odometry"

# # rgb_stamps = []
# # lidar_stamps = []
# # odom_stamps = []

# # with rosbag.Bag(bag_path, 'r') as bag:
# #     for topic, msg, t in bag.read_messages():
# #         if topic == rgb_topic:
# #             rgb_stamps.append(t.to_sec())
# #         elif topic == lidar_topic:
# #             lidar_stamps.append(t.to_sec())
# #         elif topic == odom_topic:
# #             odom_stamps.append(t.to_sec())

# # # 예시 출력
# # print("RGB timestamps:", rgb_stamps[:5])
# # print("LiDAR timestamps:", lidar_stamps[:5])
# # print("Odometry timestamps:", odom_stamps[:5])


# # # import rosbag
# # # import numpy as np
# # # import open3d as o3d
# # # import cv2
# # # from sensor_msgs.msg import PointCloud2
# # # import sensor_msgs.point_cloud2 as pc2
# # # from cv_bridge import CvBridge

# # # # rosbag 파일 및 토픽
# # # bag_path = "minsangbeom_1_2025-07-08-22-24-21.bag"
# # # rgb_topic = "/camera_face/image_color"
# # # lidar_topic = "/lio_sam/deskew/cloud_deskewed"

# # # # 데이터 저장
# # # rgb_msgs = []
# # # lidar_msgs = []
# # # bridge = CvBridge()

# # # with rosbag.Bag(bag_path, 'r') as bag:
# # #     for topic, msg, t in bag.read_messages(topics=[rgb_topic, lidar_topic]):
# # #         if topic == rgb_topic:
# # #             rgb_msgs.append((t.to_sec(), msg))
# # #         elif topic == lidar_topic:
# # #             lidar_msgs.append((t.to_sec(), msg))

# # # # RGB 기준 timestamp 선택
# # # selected_rgb_idx = 0  # 원하는 RGB 인덱스 선택
# # # rgb_time, rgb_msg = rgb_msgs[selected_rgb_idx]
# # # rgb_img = bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')

# # # # LiDAR timestamp와 RGB timestamp 비교 후 근접한 인덱스 찾기
# # # lidar_times = [t for t, _ in lidar_msgs]
# # # closest_lidar_idx = np.argmin(np.abs(np.array(lidar_times) - rgb_time))

# # # # ±5 범위의 LiDAR 메시지 선택
# # # start = max(0, closest_lidar_idx - 5)
# # # end = min(len(lidar_msgs), closest_lidar_idx + 6)
# # # selected_lidar_msgs = lidar_msgs[start:end]

# # # # Open3D PointCloud 누적
# # # pcd_combined = o3d.geometry.PointCloud()

# # # for timestamp, lidar_msg in selected_lidar_msgs:
# # #     # PointCloud2 → numpy
# # #     lidar_points = list(pc2.read_points(lidar_msg, field_names=("x", "y", "z"), skip_nans=True))
# # #     np_points = np.array(lidar_points)

# # #     if np_points.shape[0] == 0:
# # #         continue

# # #     # numpy → Open3D PointCloud
# # #     pcd = o3d.geometry.PointCloud()
# # #     pcd.points = o3d.utility.Vector3dVector(np_points)

# # #     # 색상 부여 (시간에 따라 점점 연해지는 색)
# # #     gray_value = 1.0 - abs(timestamp - rgb_time) * 0.1  # 시간 차이 작을수록 밝게
# # #     color = [gray_value, 0.8, 0.0]  # 주황 계열
# # #     pcd.paint_uniform_color(color)

# # #     # 누적
# # #     pcd_combined += pcd

# # # # RGB 이미지 보기
# # # cv2.imshow("RGB Image", rgb_img)
# # # cv2.waitKey(1000)  # 1초 대기

# # # # LiDAR pointcloud 시각화
# # # o3d.visualization.draw_geometries([pcd_combined])

# # # # import cv2
# # # # import numpy as np
# # # # from conceptgraph.utils.go1 import go1_time_stamp, pointcloud2_to_xyz_array, project_lidar_to_depth

# # # # import sys
# # # # import os

# # # # # Qt 메시지 무시용
# # # # sys.stderr = open(os.devnull, 'w')

# # # # # rosbag에서 데이터 불러오기
# # # # stream = go1_time_stamp("minsangbeom_1_2025-07-08-22-24-21.bag")

# # # # # 기준 RGB 인덱스 선택
# # # # rgb_idx = 0
# # # # fixed_rgb_msg = stream.rgb_msgs[rgb_idx]
# # # # fixed_rgb = stream.bridge.imgmsg_to_cv2(fixed_rgb_msg, desired_encoding='bgr8')

# # # # # fixed_rgb = cv2.undistort(fixed_rgb, stream.K, stream.dist_coeffs)

# # # # # 기준 RGB timestamp
# # # # rgb_time = fixed_rgb_msg.header.stamp.to_sec()
# # # # print(f"Showing LiDAR frames near RGB index {rgb_idx} (timestamp: {rgb_time})")

# # # # # 시간 기준으로 가까운 LiDAR frame 찾기
# # # # lidar_times = [msg.header.stamp.to_sec() for msg in stream.lidar_msgs]
# # # # import bisect
# # # # closest_idx = bisect.bisect_left(lidar_times, rgb_time)
# # # # start = max(0, closest_idx - 10)
# # # # end = min(len(stream.lidar_msgs), closest_idx + 20)

# # # # for i in range(start, end):
# # # #     lidar_msg = stream.lidar_msgs[i]
# # # #     points_np = pointcloud2_to_xyz_array(lidar_msg)
# # # #     depth = project_lidar_to_depth(points_np, stream.T_cam_lidar, stream.K, fixed_rgb.shape[:2])

# # # #     # 컬러맵 depth 변환 및 overlay
# # # #     depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
# # # #     depth_norm = depth_norm.astype(np.uint8)
# # # #     depth_norm = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2BGR)
# # # #     overlay = cv2.addWeighted(fixed_rgb, 0.3, depth_norm, 0.7, 0)

# # # #     lidar_time = lidar_msg.header.stamp.to_sec()
# # # #     timestamp_text = f"LiDAR Timestamp: {lidar_time:.3f}"
# # # #     print(timestamp_text)
# # # #     cv2.putText(overlay, timestamp_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
# # # #                 0.8, (255, 255, 0), 2)

# # # #     cv2.imshow("Overlay: Fixed RGB + Moving LiDAR", overlay)
# # # #     cv2.imshow("LiDAR Depth Only", depth_norm)
# # # #     key = cv2.waitKey(0)
# # # #     if key == 13:  # Enter
# # # #         continue
# # # #     elif key == ord('q'):
# # # #         break

# # # # cv2.destroyAllWindows()

# # import cv2
# # import numpy as np
# # from conceptgraph.utils.go1 import go1_time_stamp, pointcloud2_to_xyz_array, project_lidar_to_depth

# # # 1. rosbag 로드
# # stream = go1_time_stamp("minsangbeom_1_2025-07-08-22-24-21.bag")

# # # 2. 반복적으로 프레임 순회
# # for idx in range(0, min(len(stream.rgb_msgs), len(stream.lidar_msgs), len(stream.odom_msgs))):
# #     stream.rgb_msg = stream.rgb_msgs[idx]
# #     stream.lidar_msg = stream.lidar_msgs[idx]
# #     stream.pose_callback(stream.odom_msgs[idx])

# #     # 3. get_frame_data 호출
# #     rgb, depth, K, pose = stream.get_frame_data()

# #     if rgb is not None and depth is not None:
# #         # Depth → 컬러맵 변환
# #         depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
# #         # depth_colored = cv2.applyColorMap(depth_colored.astype(np.uint8), cv2.COLORMAP_JET)

# #         depth_norm = depth_norm.astype(np.uint8)
# #         depth_norm = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2BGR)

# #         # Overlay 생성
# #         overlay = cv2.addWeighted(rgb, 0.2, depth_norm, 0.8, 0)

# #         # Pose 출력
# #         x, y, z = pose[:3, 3]
# #         text = f"Frame {idx}  |  Pose: ({x:.2f}, {y:.2f}, {z:.2f})"
# #         cv2.putText(overlay, text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
# #                     0.7, (0, 255, 255), 2)

# #         # 화면 출력
# #         cv2.imshow("RGB + Depth Overlay", overlay)
# #         key = cv2.waitKey(0)  # 0: 한 프레임마다 멈춤 / 1: 빠르게 넘기기
# #         if key == ord('q'):
# #             break
# #     else:
# #         print(f"[{idx}] 프레임 로딩 실패 - 건너뜀")

# # cv2.destroyAllWindows()

# # # import cv2
# # # import numpy as np
# # # import sys
# # # import os

# # # from conceptgraph.utils.go1 import go1_time_stamp, pointcloud2_to_xyz_array, project_lidar_to_depth

# # # # Qt 메시지 무시
# # # sys.stderr = open(os.devnull, 'w')

# # # # rosbag에서 데이터 불러오기
# # # stream = go1_time_stamp("synced_output.bag")
# # # stream.index = 0  # 초기화

# # # while True:
# # #     # 프레임 가져오기
# # #     rgb, rgb_undist, depth, K, pose = stream.get_frame_data()

# # #     if rgb_undist is None or depth is None:
# # #         print("No more synchronized frames or data missing.")
# # #         break

# # #     # 현재 RGB 및 LiDAR timestamp 추출
# # #     rgb_msg = stream.rgb_msgs[stream.index - 1]  # index는 get_frame_data() 안에서 +1 됨
# # #     lidar_msg = stream.find_closest_message(
# # #         rgb_msg.header.stamp.to_sec(), stream.lidar_msgs, stream.time_threshold
# # #     )

# # #     rgb_time = rgb_msg.header.stamp.to_sec()
# # #     lidar_time = lidar_msg.header.stamp.to_sec() if lidar_msg else -1

# # #     print(f"[Frame {stream.index - 1}] RGB Timestamp: {rgb_time:.6f}, LiDAR Timestamp: {lidar_time:.6f}")

# # #     # 컬러맵 depth 변환 및 overlay
# # #     depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX)
# # #     depth_norm = depth_norm.astype(np.uint8)
# # #     depth_norm = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2BGR)
# # #     # depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

# # #     overlay = cv2.addWeighted(rgb_undist, 0.2, depth_norm, 0.8, 0)

# # #     # 타임스탬프 표시
# # #     timestamp_text = f"RGB: {rgb_time:.3f}  LiDAR: {lidar_time:.3f}"
# # #     cv2.putText(overlay, timestamp_text, (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
# # #                 0.8, (255, 255, 0), 2)

# # #     # 시각화
# # #     cv2.imshow("RGB Only", rgb_undist)
# # #     cv2.imshow("Overlay: RGB + Projected LiDAR", overlay)
# # #     cv2.imshow("Depth Only", depth_norm)

# # #     key = cv2.waitKey(0)
# # #     if key == 13 or key == ord('\r'):  # Enter
# # #         continue
# # #     elif key == ord('q'):
# # #         break

# # # cv2.destroyAllWindows()

import pickle 
import gzip
import open3d as o3d

# 저장된 pkl.gz 파일을 불러오는 코드
with gzip.open("/media/hayeoung/B0880E72880E36FE/cg_data/Go1/room0/exps/go1_mapping_stride16/pcd_go1_mapping_stride16.pkl.gz", "rb") as f:
    data = pickle.load(f)

# camera_trajectory가 있는지 확인
if "camera_trajectory" in data:
    traj_points = data["camera_trajectory"]  # (N, 3)
    print("Loaded trajectory with shape:", traj_points.shape)

    # Open3D로 시각화하려면 아래처럼 처리 필요
    traj_pcd = o3d.geometry.LineSet()
    traj_pcd.points = o3d.utility.Vector3dVector(traj_points)
    traj_pcd.lines = o3d.utility.Vector2iVector([[i, i+1] for i in range(len(traj_points)-1)])
    traj_pcd.paint_uniform_color([1, 0, 0])  # 빨간색 궤적

    # 같이 시각화할 객체도 여기에 추가
    o3d.visualization.draw_geometries([traj_pcd])  # + other geometries
