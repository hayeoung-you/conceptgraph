# #!/usr/bin/env python
# # -*- coding: utf-8 -*-

# import rosbag
# import rospy
# import copy
# from collections import defaultdict
# import os
# from tqdm import tqdm

# # -------------------
# # 설정
# # -------------------
# SYNC_TOLERANCE = 0.5  # 초 단위
# BAG_PATH = "/media/hayeoung/Extreme Pro/rosbag_file/hallway_3_2025-07-11-23-23-20.bag"
# OUTPUT_BAG = "synced_output3.bag"
# SYNC_TOPICS = ["/camera_face/image_color", "/lio_sam/deskew/cloud_deskewed", "/lio_sam/mapping/odometry"]
# COPY_TOPICS = ["/tf", "/tf_static", "/imu/data"]
# ALL_TOPICS = SYNC_TOPICS + COPY_TOPICS
# BASE_TOPIC = "/camera_face/image_color"  # 기준이 되는 토픽

# # -------------------
# # 함수 정의
# # -------------------
# def load_messages(bag_path, topics):
#     msg_dict = defaultdict(list)
#     with rosbag.Bag(bag_path, 'r') as bag:
#         pbar = tqdm(total=bag.get_message_count(topic_filters=topics), unit="msg")
#         for topic, msg, t in bag.read_messages(topics=topics):
#             timestamp = msg.header.stamp.to_sec() if hasattr(msg, 'header') else t.to_sec()
#             msg_dict[topic].append((timestamp, msg))
#             pbar.update(1)
#         pbar.close()
#     return msg_dict

# def find_closest_message(target_stamp, messages, threshold=SYNC_TOLERANCE):
#     min_diff = float('inf')
#     closest = None
#     for stamp, msg in messages:
#         diff = abs(target_stamp - stamp)
#         if diff < min_diff:
#             min_diff = diff
#             closest = (stamp, msg)
#     return closest if min_diff <= threshold else None

# def save_synced_bag(save_path, synced_data, topics_order, msg_dict, copy_topics):
#     with rosbag.Bag(save_path, 'w') as outbag:
#         for sync in synced_data:
#             for topic in topics_order:
#                 timestamp, msg = sync[topic]
#                 msg = copy.deepcopy(msg)
#                 if hasattr(msg, 'header'):
#                     msg.header.stamp = rospy.Time.from_sec(timestamp)
#                 outbag.write(topic, msg, rospy.Time.from_sec(timestamp))
#         for topic in copy_topics:
#             for timestamp, msg in msg_dict[topic]:
#                 outbag.write(topic, msg, rospy.Time.from_sec(timestamp))

# # -------------------
# # 실행
# # -------------------
# if __name__ == "__main__":
#     msg_dict = load_messages(BAG_PATH, ALL_TOPICS)
#     synced_data = []

#     for base_ts, base_msg in msg_dict[BASE_TOPIC]:
#         matched = {BASE_TOPIC: (base_ts, base_msg)}
#         success = True
#         for topic in SYNC_TOPICS:
#             if topic == BASE_TOPIC:
#                 continue
#             result = find_closest_message(base_ts, msg_dict[topic])
#             if result is None:
#                 success = False
#                 break
#             matched[topic] = result
#         if success:
#             synced_data.append(matched)

#     save_synced_bag(OUTPUT_BAG, synced_data, topics_order=SYNC_TOPICS, msg_dict=msg_dict, copy_topics=COPY_TOPICS)
#     print(f"✅ 동기화된 rosbag이 '{OUTPUT_BAG}'에 저장되었습니다.")




#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rosbag

topics_to_check = [
    "/camera_face/image_color",
    "/lio_sam/deskew/cloud_deskewed",
    "/lio_sam/mapping/odometry",
]

# bag_path = "/media/hayeoung/Extreme Pro/rosbag_file/hallway_3_2025-07-11-23-23-20.bag"
# bag_path = "/media/hayeoung/Extreme Pro/Workspace/minsangbeom_1_2025-07-08-22-24-21.bag"
bag_path = "synced_output.bag"

# 터미널 컬러 설정
color_map = {
    "/camera_face/image_color": "\033[94m",        # 파란색
    "/lio_sam/deskew/cloud_deskewed": "\033[92m",  # 초록색
    "/lio_sam/mapping/odometry": "\033[91m",       # 빨간색
}
reset = "\033[0m"

with rosbag.Bag(bag_path, 'r') as bag:
    for topic, msg, t in bag.read_messages(topics=topics_to_check):
        color = color_map.get(topic, "")
        if hasattr(msg, 'header'):
            try:
                stamp = msg.header.stamp
                print(f"{color}[{topic}] header.stamp: {stamp.secs}.{stamp.nsecs:09d}{reset}")
            except Exception:
                print(f"{color}[{topic}] header.stamp: <not readable>{reset}")
        else:
            print(f"{color}[{topic}] (no header){reset}")