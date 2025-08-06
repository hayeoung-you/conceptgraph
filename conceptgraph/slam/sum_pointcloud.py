# import rosbag
# import rospy
# import sensor_msgs.point_cloud2 as pc2
# from sensor_msgs.msg import PointCloud2
# import std_msgs.msg

# input_bag = "minsangbeom_1_2025-07-08-22-24-21.bag"
# output_bag = "synced_output_merged_one.bag"
# target_topic = "/lio_sam/deskew/cloud_deskewed"

# all_points = []
# fields = None
# frame_id = None

# # 1. 모든 PointCloud 메시지 읽어서 합치기
# with rosbag.Bag(input_bag, "r") as bag:
#     for topic, msg, t in bag.read_messages(topics=[target_topic]):
#         cloud_points = list(pc2.read_points(msg, skip_nans=True))
#         all_points.extend(cloud_points)
#         fields = msg.fields
#         frame_id = msg.header.frame_id

# print(f"총 {len(all_points)} 개의 포인트를 합쳤습니다.")

# # 2. 합쳐진 포인트로 PointCloud2 메시지 생성
# header = std_msgs.msg.Header()
# header.stamp = rospy.Time(0)  # timestamp는 0으로 설정
# header.frame_id = frame_id

# merged_cloud = pc2.create_cloud(header, fields, all_points)

# # 3. 새로운 bag 파일에 쓰기
# with rosbag.Bag(output_bag, "w") as outbag:
#     with rosbag.Bag(input_bag, "r") as bag:
#         for topic, msg, t in bag.read_messages():
#             if topic == target_topic:
#                 continue  # 기존 cloud 메시지는 건너뜀
#             outbag.write(topic, msg, t)

#     # 합쳐진 cloud를 단 한 번 기록
#     outbag.write(target_topic, merged_cloud, rospy.Time(0))

# print(f"새로운 bag 파일 생성 완료: {output_bag}")

import rosbag

input_bag = "minsangbeom_1_2025-07-08-22-24-21.bag"
output_bag = "synced_output_no_cloud.bag"
exclude_topic = "/lio_sam/deskew/cloud_deskewed"

with rosbag.Bag(output_bag, "w") as outbag:
    with rosbag.Bag(input_bag, "r") as bag:
        for topic, msg, t in bag.read_messages():
            if topic != exclude_topic:  # cloud 토픽 제외
                outbag.write(topic, msg, t)

print(f"새로운 bag 파일 생성 완료: {output_bag}")
