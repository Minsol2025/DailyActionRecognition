
from pathlib import Path
import numpy as np
import shutil

ROOT = Path(__file__).resolve().parents[1]

SOURCE_DIR = ROOT / "data" / "dataset"
OUTPUT_DIR = ROOT / "data" / "dataset_normalized"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-6


def normalize_sequence(sequence):

    # (30, 99) -> (30, 33, 3)
    pose = sequence.reshape(-1, 33, 3).copy()

    # 1. Centering
    hip_center = (pose[:, 23] + pose[:, 24]) / 2
    pose -= hip_center[:, None, :]

    # 2. Scaling
    shoulder_center = (pose[:, 11] + pose[:, 12]) / 2

    torso_lengths = np.linalg.norm(
        shoulder_center,
        axis=1
    )

    scale = np.median(torso_lengths)

    if scale > EPS:
        pose /= scale

    # 3. Rotation alignment
    hip_direction = pose[:, 24] - pose[:, 23]

    direction = np.median(
        hip_direction[:, [0, 2]],
        axis=0
    )

    if np.linalg.norm(direction) > EPS:

        angle = np.arctan2(
            direction[1],
            direction[0]
        )

        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        x = pose[:, :, 0].copy()
        z = pose[:, :, 2].copy()

        pose[:, :, 0] = cos_a * x + sin_a * z
        pose[:, :, 2] = -sin_a * x + cos_a * z

    return pose.reshape(-1, 99).astype(np.float32)


def main():

    print("===== Dataset Normalization =====")

    for split in ["train", "val", "test"]:

        X = np.load(SOURCE_DIR / f"X_{split}.npy")

        X_normalized = np.stack([
            normalize_sequence(sequence)
            for sequence in X
        ])

        np.save(
            OUTPUT_DIR / f"X_{split}.npy",
            X_normalized
        )

        print(f"\n[{split.upper()}]")
        print("Original shape:", X.shape)
        print("Normalized shape:", X_normalized.shape)
        print("NaN count:", np.isnan(X_normalized).sum())
        print("Inf count:", np.isinf(X_normalized).sum())

    # Copy labels and video IDs without changing splits
    for file in SOURCE_DIR.iterdir():

        if file.is_file() and not file.name.startswith("X_"):

            shutil.copy2(
                file,
                OUTPUT_DIR / file.name
            )

    print("\n===== Normalization Complete =====")
    print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
