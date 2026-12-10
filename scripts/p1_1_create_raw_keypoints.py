
import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")

RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

CLASSES = ["walking", "sitting", "picking_up"]

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")

mp_pose = mp.solutions.pose


# 1. Extract 3D keypoints from a video
def extract_3d_keypoints(video_path, dir_path, name):

    os.makedirs(dir_path, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    pose_rows = []
    frame_idx = 0
    detected_frames = 0

    pbar = tqdm(
        total=total_frames,
        desc=f"Extracting {name}",
        ascii=True
    )

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose_model:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose_model.process(rgb)

                if res.pose_world_landmarks:

                    detected_frames += 1

                    for i, lm in enumerate(
                        res.pose_world_landmarks.landmark
                    ):
                        pose_rows.append({
                            "frame": frame_idx,
                            "landmark": i,
                            "x": lm.x,
                            "y": -lm.y,
                            "z": lm.z,
                            "visibility": lm.visibility
                        })

                frame_idx += 1
                pbar.update(1)

    finally:
        cap.release()
        pbar.close()

    if detected_frames < 2:
        print(f"Skipped: Not enough detected frames in {name}")
        return False

    df = pd.DataFrame(pose_rows)

    out_path = os.path.join(dir_path, f"{name}.npz")

    np.savez(
        out_path,
        data=df.to_numpy(),
        fps=fps,
        total_frames=frame_idx
    )

    print(f"Saved: {out_path}")
    print(f"Total frames: {frame_idx}")
    print(f"Detected frames: {detected_frames}")
    print(f"Missing frames: {frame_idx - detected_frames}")
    print()

    return True


# 2. Process all videos in each action class
def process_videos(video_root, keypoint_root):

    count = 0

    for action in CLASSES:

        input_dir = os.path.join(video_root, action)
        output_dir = os.path.join(keypoint_root, action)

        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        video_files = sorted([
            f for f in os.listdir(input_dir)
            if f.lower().endswith(VIDEO_EXTENSIONS)
        ])

        print(f"\n===== Class: {action} =====")
        print(f"Videos found: {len(video_files)}")

        for filename in video_files:

            video_path = os.path.join(input_dir, filename)
            name = os.path.splitext(filename)[0]

            if extract_3d_keypoints(
                video_path,
                output_dir,
                name
            ):
                count += 1

    return count


# 3. Main
def main():

    print("\n===== Training Video Extraction =====")

    train_count = process_videos(
        RAW_VIDEO_DIR,
        RAW_KEYPOINT_DIR
    )

    print("\n===== Test Video Extraction =====")

    test_count = process_videos(
        TEST_VIDEO_DIR,
        RAW_TEST_DIR
    )

    print("\n===== Extraction Complete =====")
    print(f"Training videos processed: {train_count}")
    print(f"Test videos processed: {test_count}")
    print(f"Total: {train_count + test_count}")


if __name__ == "__main__":
    main()
