
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_KEYPOINTS_DIR = os.path.join(ROOT, "data", "test_keypoints")

OUT_DIR = os.path.join(ROOT, "data", "processed")

CLASSES = ["walking", "sitting", "picking_up"]

SMOOTHING_WINDOW = 5


# 1. Load raw keypoints
def load_raw_keypoints(npz_path):

    with np.load(npz_path, allow_pickle=False) as file:
        data = file["data"]

    df = pd.DataFrame(
        data,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    frames = []
    pts_seq = []

    for f, group in df.groupby("frame"):

        group = group.sort_values("landmark")

        if len(group) != 33:
            continue

        if not np.array_equal(
            group["landmark"].values,
            np.arange(33)
        ):
            continue

        pts = group[["x", "y", "z"]].values

        if not np.isfinite(pts).all():
            continue

        frames.append(int(f))
        pts_seq.append(pts)

    return (
        np.asarray(frames, dtype=int),
        np.asarray(pts_seq, dtype=np.float32)
    )


# 2. Interpolate missing frames
def interpolate_motion(frames, seq):

    if len(frames) < 2:
        raise ValueError("Not enough valid frames.")

    full_frames = np.arange(
        frames[0],
        frames[-1] + 1
    )

    result = np.zeros(
        (len(full_frames), 33, 3),
        dtype=np.float32
    )

    for joint in range(33):
        for axis in range(3):

            result[:, joint, axis] = np.interp(
                full_frames,
                frames,
                seq[:, joint, axis]
            )

    return full_frames, result


# 3. Moving average smoothing
def moving_average_smoothing(seq, window_size=5):

    result = seq.copy()

    half = window_size // 2

    for t in range(len(seq)):

        start = max(0, t - half)
        end = min(len(seq), t + half + 1)

        result[t] = np.mean(
            seq[start:end],
            axis=0
        )

    return result


# 4. Height correction
def create_height_corrected_target(raw_seq):

    seq = raw_seq.copy()

    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )

    seq[:, :, 1] -= foot_y[:, None]

    seq[:, :, 1] = np.maximum(
        seq[:, :, 1],
        0
    )

    return seq


# 5. Process a single keypoint file
def process_file(input_path, output_path):

    frames, raw_seq = load_raw_keypoints(input_path)

    if len(frames) < 2:
        print("Skipped: Not enough valid frames.")
        return False

    full_frames, interpolated = interpolate_motion(
        frames,
        raw_seq
    )

    smoothed = moving_average_smoothing(
        interpolated,
        SMOOTHING_WINDOW
    )

    processed = create_height_corrected_target(
        smoothed
    )

    if len(processed) < 30:
        print("Skipped: Shorter than 30 frames.")
        return False

    if not np.isfinite(processed).all():
        print("Skipped: Invalid coordinates.")
        return False

    np.save(
        output_path,
        processed.astype(np.float32)
    )

    print(f"Saved: {output_path}")
    print(f"Original frames: {len(frames)}")
    print(f"Processed frames: {len(full_frames)}")
    print(f"Interpolated frames: {len(full_frames) - len(frames)}")
    print(f"Output shape: {processed.shape}")
    print()

    return True


# 6. Process all action classes
def process_all(input_root, output_root):

    count = 0

    for action in CLASSES:

        input_dir = os.path.join(
            input_root,
            action
        )

        output_dir = os.path.join(
            output_root,
            action
        )

        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        files = sorted([
            f for f in os.listdir(input_dir)
            if f.lower().endswith(".npz")
        ])

        print(f"\n===== Class: {action} =====")
        print(f"Files found: {len(files)}")

        for filename in files:

            input_path = os.path.join(
                input_dir,
                filename
            )

            name = os.path.splitext(filename)[0]

            output_path = os.path.join(
                output_dir,
                f"{name}_processed.npy"
            )

            if process_file(
                input_path,
                output_path
            ):
                count += 1

    return count


# 7. Main
def main():

    print("\n===== Training Data Processing =====")

    train_count = process_all(
        RAW_KEYPOINTS_DIR,
        os.path.join(OUT_DIR, "train")
    )

    print("\n===== Test Data Processing =====")

    test_count = process_all(
        TEST_KEYPOINTS_DIR,
        os.path.join(OUT_DIR, "test")
    )

    print("\n===== Processing Complete =====")
    print(f"Training files processed: {train_count}")
    print(f"Test files processed: {test_count}")
    print(f"Total: {train_count + test_count}")


if __name__ == "__main__":
    main()
