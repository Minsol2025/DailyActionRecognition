
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "processed" / "train"
TEST_DIR = ROOT / "data" / "processed" / "test"

OUTPUT_DIR = ROOT / "data" / "dataset"

CLASSES = [
    "walking",
    "sitting",
    "picking_up"
]

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load processed keypoints
def load_keypoints(path):

    motion = np.load(path, allow_pickle=False)

    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(
            f"Invalid motion shape: {path.name}, {motion.shape}"
        )

    if not np.isfinite(motion).all():
        raise ValueError(
            f"Motion contains NaN or Inf: {path.name}"
        )

    return motion.astype(np.float32)


# 2. Create motion sequences
def create_sequences(motion):

    sequences = []

    for start in range(
        0,
        len(motion) - SEQ_LENGTH + 1,
        STRIDE
    ):

        clip = motion[
            start:start + SEQ_LENGTH
        ]

        sequences.append(
            clip.reshape(SEQ_LENGTH, 99)
        )

    return sequences


# 3. Split training and validation by video
def split_video_paths(paths, rng):

    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two valid "
            "videos for train/validation splitting."
        )

    n_val = max(
        1,
        round(len(paths) * VAL_RATIO)
    )

    n_val = min(
        n_val,
        len(paths) - 1
    )

    return paths[n_val:], paths[:n_val]


# 4. Check valid motion files
def get_valid_paths(class_dir):

    if not class_dir.exists():
        raise RuntimeError(
            f"Class folder not found: {class_dir}"
        )

    valid_paths = []

    for path in sorted(
        class_dir.glob("*_processed.npy")
    ):

        motion = load_keypoints(path)

        if len(motion) < SEQ_LENGTH:
            print(f"Skipped (too short): {path.name}")
            continue

        valid_paths.append(path)

    return valid_paths


# 5. Add video sequences to dataset
def add_sequences(
    paths,
    label,
    X,
    y,
    video_ids
):

    for path in paths:

        motion = load_keypoints(path)

        sequences = create_sequences(motion)

        video_id = str(
            path.relative_to(ROOT)
        ).replace("\\", "/")

        X.extend(sequences)

        y.extend(
            [label] * len(sequences)
        )

        video_ids.extend(
            [video_id] * len(sequences)
        )

        print(
            f"  {path.name}: "
            f"{len(sequences)} sequences"
        )


# 6. Build datasets
def build_dataset():

    rng = np.random.default_rng(SEED)

    labels = {
        action: i
        for i, action in enumerate(CLASSES)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []

    train_video_ids = []
    val_video_ids = []
    test_video_ids = []

    for action in CLASSES:

        label = labels[action]

        train_class_dir = TRAIN_DIR / action
        test_class_dir = TEST_DIR / action

        train_paths = get_valid_paths(
            train_class_dir
        )

        test_paths = get_valid_paths(
            test_class_dir
        )

        if not test_paths:
            raise RuntimeError(
                f"No valid test videos: {action}"
            )

        train_paths, val_paths = split_video_paths(
            train_paths,
            rng
        )

        print(f"\n===== Class: {action} =====")
        print(f"Train videos: {len(train_paths)}")
        print(f"Val videos:   {len(val_paths)}")
        print(f"Test videos:  {len(test_paths)}")

        print("\n[Training]")

        add_sequences(
            train_paths,
            label,
            X_train,
            y_train,
            train_video_ids
        )

        print("\n[Validation]")

        add_sequences(
            val_paths,
            label,
            X_val,
            y_val,
            val_video_ids
        )

        print("\n[Test]")

        add_sequences(
            test_paths,
            label,
            X_test,
            y_test,
            test_video_ids
        )

    if not X_train or not X_val or not X_test:
        raise RuntimeError(
            "One or more datasets are empty."
        )

    X_train = np.asarray(
        X_train, dtype=np.float32
    )

    X_val = np.asarray(
        X_val, dtype=np.float32
    )

    X_test = np.asarray(
        X_test, dtype=np.float32
    )

    y_train = np.asarray(
        y_train, dtype=np.int64
    )

    y_val = np.asarray(
        y_val, dtype=np.int64
    )

    y_test = np.asarray(
        y_test, dtype=np.int64
    )

    # Save training data
    np.save(
        OUTPUT_DIR / "X_train.npy",
        X_train
    )

    np.save(
        OUTPUT_DIR / "y_train.npy",
        y_train
    )

    # Save validation data
    np.save(
        OUTPUT_DIR / "X_val.npy",
        X_val
    )

    np.save(
        OUTPUT_DIR / "y_val.npy",
        y_val
    )

    # Save test data
    np.save(
        OUTPUT_DIR / "X_test.npy",
        X_test
    )

    np.save(
        OUTPUT_DIR / "y_test.npy",
        y_test
    )

    # Save source video IDs
    np.save(
        OUTPUT_DIR / "train_video_ids.npy",
        np.asarray(train_video_ids)
    )

    np.save(
        OUTPUT_DIR / "val_video_ids.npy",
        np.asarray(val_video_ids)
    )

    np.save(
        OUTPUT_DIR / "test_video_ids.npy",
        np.asarray(test_video_ids)
    )

    # Save class labels
    with open(
        OUTPUT_DIR / "labels.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            labels,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n===== Dataset Created =====")

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)

    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)

    print("X_test: ", X_test.shape)
    print("y_test: ", y_test.shape)

    print("Labels:", labels)

    print(f"\nSaved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    build_dataset()
