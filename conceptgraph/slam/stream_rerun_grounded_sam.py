
# ===== Standard Library Imports ===== # 
import os 
from pathlib import Path 
import pickle 
import gzip

# ===== Third-party Imports ===== #
from conceptgraph.utils.realsense import RealSenseApp 
from conceptgraph.utils.go1 import go1_bag_all_points, go1_time_stamp_split
import cv2 
import numpy as np 
import scipy.ndimage as ndi 
import torch 
from PIL import Image 
from tqdm import trange 
import open3d as o3d 
import hydra 
from omegaconf import DictConfig 
import open_clip 
# from ultralytics import YOLO, SAM
from ultralytics import SAM 
import supervision as sv 
from collections import Counter
import copy

# ===== Local application/library scpecific imports ===== #
from conceptgraph.utils.optional_rerun_wrapper import (
    OptionalReRun, 
    orr_log_annotated_image, 
    orr_log_camera, 
    orr_log_depth_image,
    orr_log_edges,  
    orr_log_objs_pcd_and_bbox, 
    orr_log_rgb_image, 
    orr_log_vlm_image
)
from conceptgraph.utils.optional_wandb_wrapper import OptionalWandB 
from conceptgraph.utils.logging_metrics import MappingTracker 
from conceptgraph.utils.vlm import consolidate_captions, get_openai_client 
from conceptgraph.utils.ious import mask_subtract_contained 
from conceptgraph.utils.general_utils import (
    ObjectClasses, 
    get_det_out_path, 
    get_exp_out_path, 
    get_stream_data_out_path, 
    get_vlm_annotated_image_path,
    handle_rerun_saving, 
    load_saved_detections, 
    make_vlm_edges_and_captions,
    measure_time, 
    save_detection_results,
    save_edge_json, 
    save_hydra_config, 
    save_obj_json,
    save_objects_for_frame, 
    save_pointcloud,
    should_exit_early,
    vis_render_image
)
from conceptgraph.utils.vis import (
    OnlineObjectRenderer, 
    vis_result_fast_on_depth, 
    vis_result_fast,
    save_video_detections 
)
from conceptgraph.slam.slam_classes import MapEdgeMapping, MapObjectList 
from conceptgraph.slam.utils import (
    filter_gobs, 
    filter_objects, 
    get_bounding_box, 
    init_process_pcd, 
    make_detection_list_from_pcd_and_gobs, 
    denoise_objects, 
    merge_objects, 
    detections_to_obj_pcd_and_bbox, 
    process_cfg, 
    process_edges, 
    processing_needed, 
    resize_gobs
)
from conceptgraph.slam.mapping import (
    compute_spatial_similarities, 
    compute_visual_similarities, 
    aggregate_similarities, 
    match_detections_to_objects, 
    merge_obj_matches 
)
from conceptgraph.utils.model_utils import compute_clip_features_batched 
from conceptgraph.utils.general_utils import get_vis_out_path, cfg_to_dict,check_run_detections 

import sys
sys.path.append("/home/hayeoung/Workspace/concept-graphs/Grounded-SAM-2")
from grounding_dino.groundingdino.util.inference import load_image, load_model, predict
from torchvision.ops import box_convert
from segment_anything import sam_model_registry, SamPredictor

# Disblae torch gradient computation 
torch.set_grad_enabled(False) 



# --- 새로 추가: xyxy 좌표와 마스크 왜곡 보정된 이미지 기준으로 정렬 ---
def undistort_bbox_xyxy(xyxy, K, D, K_new):
    top_left = xyxy[:, :2]
    bottom_right = xyxy[:, 2:]
    corners = np.concatenate([top_left, bottom_right], axis=1).reshape(-1, 2)

    undistorted = cv2.fisheye.undistortPoints(
        corners.reshape(-1, 1, 2).astype(np.float32),
        K, D, P=K_new
    ).reshape(-1, 2)

    # 다시 xyxy 재정렬
    undistorted_xyxy = np.concatenate([
        np.minimum(undistorted[::2], undistorted[1::2]),
        np.maximum(undistorted[::2], undistorted[1::2])
    ], axis=1)
    return undistorted_xyxy

def undistort_mask(mask, K, D, K_new, image_size):
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K_new, image_size, cv2.CV_32FC1
    )
    undistorted_mask = cv2.remap(mask.astype(np.uint8), map1, map2, interpolation=cv2.INTER_NEAREST)
    return undistorted_mask

# ===== A Logger for this File ===== #
@hydra.main(
    version_base=None, 
    config_path="../hydra_configs/",
    config_name="rs_rerun_realtime_mapping")

def main(cfg: DictConfig):
    camera_poses = []

    # app = go1_cam() 
    # app = go1_bag_all_points('minsangbeom_1_2025-07-08-22-24-21.bag')
    app = go1_time_stamp_split('synced_output_no_cloud.bag', 'global_map.bag')

    tracker = MappingTracker() 

    orr = OptionalReRun() 
    orr.set_use_rerun(cfg.use_rerun) 
    orr.init("realtime_mapping") 
    orr.spawn() 

    owandb = OptionalWandB() 
    owandb.set_use_wandb(cfg.use_wandb) 
    owandb.init(
        project="concept-graphs", 
        config=cfg_to_dict(cfg)) 

    cfg = process_cfg(cfg) 

    objects = MapObjectList(device=cfg.device) 
    map_edges = MapEdgeMapping(objects) 

    # for visualisation 
    if cfg.vis_render:
        view_param = o3d.io.read_pinhole_camera_parameters(
            cfg.render_camera_path) 
        obj_renderer = OnlineObjectRenderer(
            view_param=view_param, 
            base_objects=None, 
            gray_map=False) 
        frames = []

    # Output folder for this mapping experiement 
    exp_out_path = get_exp_out_path(
        dataset_root=cfg.dataset_root, 
        scene_id=cfg.scene_id, 
        exp_suffix=cfg.exp_suffix, 
        make_dir=True)

    # Output folder of the detections experiment to use 
    det_exp_path = get_exp_out_path(
        dataset_root=cfg.dataset_root, 
        scene_id=cfg.scene_id, 
        exp_suffix=cfg.detections_exp_suffix, 
        make_dir=False)

    # We need to make sure to use the same classes as the ones used in the detections 
    detections_exp_cfg = cfg_to_dict(cfg) 
    obj_classes = ObjectClasses(
        classes_file_path=detections_exp_cfg["classes_file"], 
        bg_classes=detections_exp_cfg["bg_classes"], 
        skip_bg=detections_exp_cfg["skip_bg"])

    # If we need to do detections 
    run_detections = check_run_detections(cfg.force_detection, det_exp_path) 
    det_exp_pkl_path = get_det_out_path(det_exp_path) 
    det_exp_vis_path = get_vis_out_path(det_exp_path) 

    stream_rgb_path, stream_depth_path, stream_poses_path = get_stream_data_out_path(
        dataset_root=cfg.dataset_root, 
        scene_id=cfg.scene_id,
        make_dir=True)

    prev_adjusted_pose = None 

    if run_detections:
        print("\n".join(["Running detections..."] * 5)) 
        det_exp_path.mkdir(parents=True, exist_ok=True) 

        ## Initialize the detection models
        groundingdino_model = load_model(cfg.grounding_dino_config, cfg.grounding_dino_ckpt)
        clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-H-14", "laion2b_s32b_b79k")
        clip_model = clip_model.to(cfg.device)
        clip_tokenizer = open_clip.get_tokenizer("ViT-H-14")

    else:
        print("\n".join(["NOT Running detections..."] * 5))

    openai_client = get_openai_client()

    save_hydra_config(cfg, exp_out_path)
    save_hydra_config(
        detections_exp_cfg, 
        exp_out_path, 
        is_detection_config=True)

    if cfg.save_objects_all_frames:
        obj_all_frames_out_path = exp_out_path / "saved_obj_all_frames" / f"det_{cfg.detections_exp_suffix}"
        os.makedirs(obj_all_frames_out_path, exist_ok=True)

    exit_early_flag = False
    counter = 0
    frame_idx = 0
    total_frames = 50 # adjust as you like

    # sam = sam_model_registry["vit_h"](checkpoint=cfg.sam_model_config)
    # sam.to(device=cfg.device)
    # sam_predictor = SamPredictor(sam)

    
    for frame_idx in trange(total_frames):
        tracker.curr_frame_idx = frame_idx
        counter+=1
        orr.set_time_sequence("frame", frame_idx)

        # Check if we should exit early only if the flag hasn't been set yet
        if not exit_early_flag and should_exit_early(cfg.exit_early_file):
            print("Exit early signal detected. Skipping to the final frame...")
            exit_early_flag = True

        # If exit early flag is set and we're not at the last frame, skip this iteration
        if exit_early_flag and frame_idx < total_frames - 1:
            continue

        # Get the frame data
        # s_rgb, s_depth, s_intrinsic_mat, s_camera_pose = app.get_frame_data()

        frame_data = app.get_frame_data()
        if frame_data is None or any(x is None for x in frame_data):
            print(f"유효하지 않은 frame_data. frame_idx {frame_idx} 건너뜀")
            continue

        s_rgb, s_rgb_undistort, s_depth, s_intrinsic_mat, s_camera_pose = frame_data

        # save the rgb to the stream folder with an appropriate name
        curr_stream_rgb_path = stream_rgb_path / f"{frame_idx}.jpg"
        cv2.imwrite(str(curr_stream_rgb_path), s_rgb)
        color_path = curr_stream_rgb_path

        if cfg.save_detections:

            # save depth to the stream folder with an appropriate name
            curr_stream_depth_path = stream_depth_path / f"{frame_idx}.png"
            cv2.imwrite(str(curr_stream_depth_path), s_depth)

            # save the camera pose to the stream folder with an appropriate name 
            curr_stream_pose_path = stream_poses_path / f"{frame_idx}.npz"
            np.savez(str(curr_stream_pose_path), s_camera_pose)

        # Read info about current frame from stream
        # color image
        image_original_pil = Image.open(color_path)

        color_tensor = torch.from_numpy(s_rgb.astype('float32')) 
        depth_tensor = torch.from_numpy(s_depth.astype('float32'))
        intrinsics = s_intrinsic_mat

        # Covert to numpy and do some sanity checks
        depth_array = depth_tensor.cpu().numpy()
        # color_np = color_tensor.cpu().numpy() # (H, W, 3)
        image_rgb = (color_tensor.cpu().numpy()).astype(np.uint8) # (H, W, 3)
        assert image_rgb.max() > 1, "Image is not in range [0, 255]"

        # Load image detections for the current frame
        raw_gobs = None
        gobs = None # stands for grounded observations
        # detections_path = det_exp_pkl_path / (color_path.stem + ".pkl.gz")

        vis_save_path_for_vlm = get_vlm_annotated_image_path(det_exp_vis_path, color_path)
        vis_save_path_for_vlm_edges = get_vlm_annotated_image_path(det_exp_vis_path, color_path, w_edges=True)

        if run_detections:
            sam_predictor = SAM("sam_l.pt")
            results = None
            # opencv can't read Path objects...
            image = cv2.imread(str(color_path)) # This will in BGR color space
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Do initial object detection
            text_prompt = ". ".join(obj_classes.get_classes_arr()) + "."
            image_source, image_tensor = load_image(str(color_path))
            boxes, logits, phrases = predict(
                model=groundingdino_model,
                image=image_tensor,
                caption=text_prompt,
                box_threshold=cfg.box_threshold,
                text_threshold=cfg.text_threshold
            )

            # Normalize boxes to absolute pixel coords
            h, w = image_tensor.shape[-2:]
            boxes_xyxy = box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")
            xyxy_np = boxes_xyxy * torch.Tensor([w, h, w, h]).to(boxes.device)
            xyxy_np = xyxy_np.cpu().numpy()
            confidences = logits.sigmoid().cpu().numpy()

            # phrases에서 label 추출
            class_list = obj_classes.get_classes_arr()
            clean_labels = [label.split("(")[0].strip() for label in phrases]
            detection_class_labels = phrases

            # class_id는 label 기준으로 추출
            detection_class_ids = []
            for label in clean_labels:
                if label in class_list:
                    class_id = class_list.index(label)
                else:
                    class_id = -1  # 또는 default class index
                detection_class_ids.append(class_id)
            detection_class_ids = np.array(detection_class_ids)
        
            # if there are detections,
            # Get Masks Using SAM or MobileSAM
            # UltraLytics SAM
            xyxy_tensor = torch.tensor(xyxy_np, device=cfg.device)
            if xyxy_tensor.numel() != 0:
                # # SAM 마스크 추론
                # image_bgr = cv2.imread(str(color_path))  # SAM은 BGR 입력
                # sam_predictor.set_image(image_bgr)

                # xyxy → xywh로 변환 (SAM 입력용)
                xyxy_tensor = torch.tensor(xyxy_np, device=cfg.device)
                xywh_boxes = box_convert(xyxy_tensor, in_fmt="xyxy", out_fmt="cxcywh")
                # transformed_boxes = sam_predictor.transform.apply_boxes_torch(xywh_boxes, image_bgr.shape[:2])
                # masks, _, _ = sam_predictor.predict_torch(
                #     point_coords=None,
                #     point_labels=None,
                #     boxes=xyxy_tensor,
                #     multimask_output=False
                # )

            # UltraLytics SAM
            if xyxy_tensor.numel() != 0:
                sam_out = sam_predictor.predict(color_path, bboxes=xyxy_tensor, verbose=False)
                masks_tensor = sam_out[0].masks.data

                masks_np = masks_tensor.cpu().numpy()
            else:
                masks_np = np.empty((0, *color_tensor.shape[:2]), dtype=np.float64)

            if masks_np.ndim == 4 and masks_np.shape[1] == 1:
                masks_np = np.squeeze(masks_np, axis=1)  # (N, H, W) 형태로 변환

            # Create a detections object that we will save later
            curr_det = sv.Detections(
                xyxy=xyxy_np,
                confidence=confidences,
                class_id=detection_class_ids,
                mask=masks_np,
            )

            if len(curr_det.xyxy) != 0:
                raw_curr_det = copy.deepcopy(curr_det)
                undistorted_xyxy = undistort_bbox_xyxy(
                    xyxy_np, app.K, app.dist_coeffs, s_intrinsic_mat[:3, :3]
                )
                curr_det.xyxy = undistorted_xyxy

                aligned_masks = []
                for mask in masks_np:
                    aligned = undistort_mask(mask, app.K, app.dist_coeffs, s_intrinsic_mat[:3, :3], s_rgb.shape[:2][::-1])
                    aligned_masks.append(aligned)
                aligned_masks_np = np.stack(aligned_masks)
                curr_det.mask = aligned_masks_np

                image = s_rgb_undistort.copy()  # ← 보정된 이미지 사용
                image_rgb = image[..., ::-1].copy()  # BGR to RGB

                # === 새로 추가: 원본 RGB에 원본 bbox/mask 시각화 및 Rerun 기록 ===
                raw_annotated_image, _ = vis_result_fast(s_rgb, raw_curr_det, obj_classes.get_classes_arr())
                raw_vis_path = det_exp_vis_path / (color_path.stem + "_raw.jpg")
                cv2.imwrite(str(raw_vis_path), raw_annotated_image)

            # No edges during streaming for now
            labels, edges, edge_image, captions = make_vlm_edges_and_captions(image, curr_det, obj_classes, detection_class_labels, det_exp_vis_path, color_path, cfg.make_edges, openai_client=openai_client)

            image_crops, image_feats, text_feats = compute_clip_features_batched(
                image_rgb, curr_det, clip_model, clip_preprocess, clip_tokenizer, obj_classes.get_classes_arr(), cfg.device)

            # increment total object detections
            tracker.increment_total_detections(len(curr_det.xyxy))

            # Save results
            # Convert the detections to a dict. The elements are in np.array
            results = {
                # add new uuid for each detection 
                "xyxy": curr_det.xyxy,
                "confidence": curr_det.confidence,
                "class_id": curr_det.class_id,
                "mask": curr_det.mask,
                "classes": obj_classes.get_classes_arr(),
                "image_crops": image_crops,
                "image_feats": image_feats,
                "text_feats": text_feats,
                "detection_class_labels": detection_class_labels,
                "labels": labels,
                "edges": edges,
                "captions": captions,
            }

            raw_gobs = results

            # save the detections if needed
            if cfg.save_detections:

                vis_save_path = (det_exp_vis_path / color_path.name).with_suffix(".jpg")
                # Visualize and save the annotated image
                annotated_image, labels = vis_result_fast(image, curr_det, obj_classes.get_classes_arr())
                cv2.imwrite(str(vis_save_path), annotated_image)

                depth_image_rgb = cv2.normalize(depth_array, None, 0, 255, cv2.NORM_MINMAX)
                depth_image_rgb = depth_image_rgb.astype(np.uint8)
                depth_image_rgb = cv2.cvtColor(depth_image_rgb, cv2.COLOR_GRAY2BGR)
                annotated_depth_image, labels = vis_result_fast_on_depth(depth_image_rgb, curr_det, obj_classes.get_classes_arr())
                cv2.imwrite(str(vis_save_path).replace(".jpg", "_depth.jpg"), annotated_depth_image)
                cv2.imwrite(str(vis_save_path).replace(".jpg", "_depth_only.jpg"), depth_image_rgb)
                save_detection_results(det_exp_pkl_path / vis_save_path.stem, results)
        else:
            # Support current and old saving formats
            if os.path.exists(det_exp_pkl_path / color_path.stem):
                raw_gobs = load_saved_detections(det_exp_pkl_path / color_path.stem)
            elif os.path.exists(det_exp_pkl_path / f"{int(color_path.stem):06}"):
                raw_gobs = load_saved_detections(det_exp_pkl_path / f"{int(color_path.stem):06}")
            else:
                # if no detections, throw an error
                raise FileNotFoundError(f"No detections found for frame {frame_idx}at paths \n{det_exp_pkl_path / color_path.stem} or \n{det_exp_pkl_path / f'{int(color_path.stem):06}'}.")

        # get pose, this is the untrasformed pose.
        unt_pose = s_camera_pose

        # Don't apply any transformation otherwise
        adjusted_pose = unt_pose
        camera_poses.append(adjusted_pose)

        prev_adjusted_pose = orr_log_camera(intrinsics, adjusted_pose, prev_adjusted_pose, cfg.image_width, cfg.image_height, frame_idx)

        orr_log_rgb_image(color_path)
        orr.log("world/camera/rgb_image_raw_annotated", orr.ImageEncoded(path=raw_vis_path))
        orr_log_annotated_image(color_path, det_exp_vis_path)
        orr_log_depth_image(depth_tensor)
        orr_log_vlm_image(vis_save_path_for_vlm)
        orr_log_vlm_image(vis_save_path_for_vlm_edges, label="w_edges")

        # resize the observation if needed
        resized_gobs = resize_gobs(raw_gobs, image_rgb)
        # filter the observations
        filtered_gobs = filter_gobs(
            resized_gobs, 
            image_rgb, 
            skip_bg=cfg.skip_bg,
            BG_CLASSES=obj_classes.get_bg_classes_arr(),
            mask_area_threshold=cfg.mask_area_threshold,
            max_bbox_area_ratio=cfg.max_bbox_area_ratio,
            mask_conf_threshold=cfg.mask_conf_threshold,
        )

        gobs = filtered_gobs

        if len(gobs['mask']) == 0: # no detections in this frame
            continue

        # this helps make sure things like pillows on couches are separate objects
        gobs['mask'] = mask_subtract_contained(gobs['xyxy'], gobs['mask'])

        obj_pcds_and_bboxes = measure_time(detections_to_obj_pcd_and_bbox)(
            depth_array=depth_array,
            masks=gobs['mask'],
            cam_K=intrinsics[:3, :3],  # Camera intrinsics
            image_rgb=image_rgb,
            trans_pose=adjusted_pose,
            min_points_threshold=cfg.min_points_threshold,
            spatial_sim_type=cfg.spatial_sim_type,
            obj_pcd_max_points=cfg.obj_pcd_max_points,
            device=cfg.device,
        )

        for obj in obj_pcds_and_bboxes:
            if obj:
                obj["pcd"] = init_process_pcd(
                    pcd=obj["pcd"],
                    downsample_voxel_size=cfg["downsample_voxel_size"],
                    dbscan_remove_noise=cfg["dbscan_remove_noise"],
                    dbscan_eps=cfg["dbscan_eps"],
                    dbscan_min_points=cfg["dbscan_min_points"],
                )
                obj["bbox"] = get_bounding_box(
                    spatial_sim_type=cfg['spatial_sim_type'], 
                    pcd=obj["pcd"],
                )

        detection_list = make_detection_list_from_pcd_and_gobs(
            obj_pcds_and_bboxes, gobs, color_path, obj_classes, frame_idx
        )

        if len(detection_list) == 0: # no detections, skip
            continue

        # if no objects yet in the map,
        # just add all the objects from the current frame
        # then continue, no need to match or merge
        if len(objects) == 0:
            objects.extend(detection_list)
            tracker.increment_total_objects(len(detection_list))
            owandb.log({
                    "total_objects_so_far": tracker.get_total_objects(),
                    "objects_this_frame": len(detection_list),
                })
            continue 

        ### compute similarities and then merge
        spatial_sim = compute_spatial_similarities(
            spatial_sim_type=cfg['spatial_sim_type'], 
            detection_list=detection_list, 
            objects=objects,
            downsample_voxel_size=cfg['downsample_voxel_size']
        )

        visual_sim = compute_visual_similarities(detection_list, objects)

        agg_sim = aggregate_similarities(
            match_method=cfg['match_method'], 
            phys_bias=cfg['phys_bias'], 
            spatial_sim=spatial_sim, 
            visual_sim=visual_sim
        )
        print("spatial_sim:", spatial_sim, "| visual_sim:", visual_sim, "| agg_sim:", agg_sim)

        # Perform matching of detections to existing objects
        match_indices = match_detections_to_objects(
            agg_sim=agg_sim, 
            detection_threshold=cfg['sim_threshold']  # Use the sim_threshold from the configuration
        )

        # Now merge the detected objects into the existing objects based on the match indices
        objects = merge_obj_matches(
            detection_list=detection_list, 
            objects=objects, 
            match_indices=match_indices,
            downsample_voxel_size=cfg['downsample_voxel_size'], 
            dbscan_remove_noise=cfg['dbscan_remove_noise'], 
            dbscan_eps=cfg['dbscan_eps'], 
            dbscan_min_points=cfg['dbscan_min_points'], 
            spatial_sim_type=cfg['spatial_sim_type'], 
            device=cfg['device']
            # Note: Removed 'match_method' and 'phys_bias' as they do not appear in the provided merge function
        )

        for idx, obj in enumerate(objects):
            temp_class_name = obj["class_name"]
            curr_obj_class_id_counter = Counter(obj['class_id'])
            most_common_class_id = curr_obj_class_id_counter.most_common(1)[0][0]
            most_common_class_name = obj_classes.get_classes_arr()[most_common_class_id]
            if temp_class_name != most_common_class_name:
                obj["class_name"] = most_common_class_name

        map_edges = process_edges(
            match_indices=match_indices, 
            gobs=gobs, 
            initial_objects_count=len(objects), 
            objects=objects, 
            map_edges=map_edges, 
            frame_idx=frame_idx)

        is_final_frame = frame_idx == total_frames - 1
        if is_final_frame:
            print("Final frame detected. Performing final post-processing...")

        ### Perform post-processing periodically if told so

        # Clean up outlier edges
        edges_to_delete = []
        for curr_map_edge in map_edges.edges_by_index.values():
            curr_obj1_idx = curr_map_edge.obj1_idx
            curr_obj2_idx = curr_map_edge.obj2_idx
            obj1_class_name = objects[curr_obj1_idx]['class_name'] 
            obj2_class_name = objects[curr_obj2_idx]['class_name']
            curr_first_detected = curr_map_edge.first_detected
            curr_num_det = curr_map_edge.num_detections
            if (frame_idx - curr_first_detected > 5) and curr_num_det < 2:
                edges_to_delete.append((curr_obj1_idx, curr_obj2_idx))
        for edge in edges_to_delete:
            map_edges.delete_edge(edge[0], edge[1])
        ### Perform post-processing periodically if told so

        # Denoising
        if processing_needed(
            cfg["denoise_interval"],
            cfg["run_denoise_final_frame"],
            frame_idx,
            is_final_frame,
        ):
            objects = measure_time(denoise_objects)(
                downsample_voxel_size=cfg['downsample_voxel_size'], 
                dbscan_remove_noise=cfg['dbscan_remove_noise'], 
                dbscan_eps=cfg['dbscan_eps'], 
                dbscan_min_points=cfg['dbscan_min_points'], 
                spatial_sim_type=cfg['spatial_sim_type'], 
                device=cfg['device'], 
                objects=objects
            )

        # Filtering
        if processing_needed(
            cfg["filter_interval"],
            cfg["run_filter_final_frame"],
            frame_idx,
            is_final_frame,
        ):
            objects = filter_objects(
                obj_min_points=cfg['obj_min_points'], 
                obj_min_detections=cfg['obj_min_detections'], 
                objects=objects,
                map_edges=map_edges
            )

        # Merging
        if processing_needed(
            cfg["merge_interval"],
            cfg["run_merge_final_frame"],
            frame_idx,
            is_final_frame,
        ):
            objects, map_edges = measure_time(merge_objects)(
                merge_overlap_thresh=cfg["merge_overlap_thresh"],
                merge_visual_sim_thresh=cfg["merge_visual_sim_thresh"],
                merge_text_sim_thresh=cfg["merge_text_sim_thresh"],
                objects=objects,
                downsample_voxel_size=cfg["downsample_voxel_size"],
                dbscan_remove_noise=cfg["dbscan_remove_noise"],
                dbscan_eps=cfg["dbscan_eps"],
                dbscan_min_points=cfg["dbscan_min_points"],
                spatial_sim_type=cfg["spatial_sim_type"],
                device=cfg["device"],
                do_edges=cfg["make_edges"], # false for now, otherwise use cfg["make_edges"],
                map_edges=map_edges
            )

        # print("objects:", objects)
        # print("type(objects):", type(objects))
        # if isinstance(objects, list):
        #     print("type(objects[0]):", type(objects[0]))
        #     print("objects[0]:", objects[0])

        orr_log_objs_pcd_and_bbox(objects, obj_classes)
        orr_log_edges(objects, map_edges, obj_classes)

        if cfg.save_objects_all_frames:
            save_objects_for_frame(
                obj_all_frames_out_path,
                frame_idx,
                objects,
                cfg.obj_min_detections,
                adjusted_pose,
                color_path
            )

        if cfg.vis_render:
            # render a frame, if needed (not really used anymore since rerun)
            vis_render_image(
                objects,
                obj_classes,
                obj_renderer,
                image_original_pil,
                adjusted_pose,
                frames,
                frame_idx,
                color_path,
                cfg.obj_min_detections,
                cfg.class_agnostic,
                cfg.debug_render,
                is_final_frame,
                cfg.exp_out_path,
                cfg.exp_suffix,
            )

        if cfg.periodically_save_pcd and (counter % cfg.periodically_save_pcd_interval == 0):
            # save the pointcloud
            save_pointcloud(
                exp_suffix=cfg.exp_suffix,
                exp_out_path=exp_out_path,
                cfg=cfg,
                objects=objects,
                obj_classes=obj_classes,
                latest_pcd_filepath=cfg.latest_pcd_filepath,
                create_symlink=True,
                camera_poses=camera_poses 
            )

        owandb.log({
            "frame_idx": frame_idx,
            "counter": counter,
            "exit_early_flag": exit_early_flag,
            "is_final_frame": is_final_frame,
        })

        tracker.increment_total_objects(len(objects))
        tracker.increment_total_detections(len(detection_list))
        owandb.log({
                "total_objects": tracker.get_total_objects(),
                "objects_this_frame": len(objects),
                "total_detections": tracker.get_total_detections(),
                "detections_this_frame": len(detection_list),
                "frame_idx": frame_idx,
                "counter": counter,
                "exit_early_flag": exit_early_flag,
                "is_final_frame": is_final_frame,
                })
    # LOOP OVER -----------------------------------------------------

    # Consolidate captions 
    for object in objects:
        obj_captions = object['captions'][:20]
        consolidated_caption = consolidate_captions(openai_client, obj_captions)
        object['consolidated_caption'] = consolidated_caption

    handle_rerun_saving(cfg.use_rerun, cfg.save_rerun, cfg.exp_suffix, exp_out_path)

    # Save the pointcloud
    if cfg.save_pcd:
        save_pointcloud(
            exp_suffix=cfg.exp_suffix,
            exp_out_path=exp_out_path,
            cfg=cfg,
            objects=objects,
            obj_classes=obj_classes,
            latest_pcd_filepath=cfg.latest_pcd_filepath,
            create_symlink=True,
            edges=map_edges,
            camera_poses=camera_poses
        )

    if cfg.save_json:
        save_obj_json(
            exp_suffix=cfg.exp_suffix,
            exp_out_path=exp_out_path,
            objects=objects
        )
        
        save_edge_json(
            exp_suffix=cfg.exp_suffix,
            exp_out_path=exp_out_path,
            objects=objects,
            edges=map_edges
        )


    # Save metadata if all frames are saved
    if cfg.save_objects_all_frames:
        save_meta_path = obj_all_frames_out_path / f"meta.pkl.gz"
        with gzip.open(save_meta_path, "wb") as f:
            pickle.dump({
                'cfg': cfg,
                'class_names': obj_classes.get_classes_arr(),
                'class_colors': obj_classes.get_class_color_dict_by_index(),
            }, f)

    if run_detections:
        if cfg.save_video:
            save_video_detections(det_exp_path)

    owandb.finish()

if __name__ == "__main__":
    main()