
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from p3_train_mlp import ActionMLP
from p2_create_dataset import (
    load_keypoints,
    create_sequences
)


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "checkpoints" / "best_mlp.pth"
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"

TEST_DIR = ROOT / "data" / "processed" / "test"
RESULT_DIR = ROOT / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load trained model
def load_model(device):

    with open(
        LABEL_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    id_to_label = {
        v: k
        for k, v in labels.items()
    }

    model = ActionMLP(
        input_size=30 * 99,
        num_classes=len(labels)
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model, labels, id_to_label


# 2. Predict action from one video
def predict_video(
    path,
    model,
    device
):

    motion = load_keypoints(path)

    sequences = create_sequences(motion)

    if not sequences:
        raise ValueError(
            f"Video is shorter than 30 frames: "
            f"{path.name}"
        )

    sequences = np.asarray(
        sequences,
        dtype=np.float32
    )

    X = torch.from_numpy(
        sequences
    ).to(device)

    # Predict each sequence
    with torch.no_grad():

        logits = model(X)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

    # Average probabilities
    avg_probabilities = probabilities.mean(
        dim=0
    )

    predicted_id = (
        avg_probabilities.argmax().item()
    )

    confidence = (
        avg_probabilities[predicted_id].item()
    )

    return {
        "predicted_id": predicted_id,
        "confidence": confidence,
        "probabilities": (
            avg_probabilities.cpu().numpy()
        ),
        "frames": len(motion),
        "sequences": len(sequences)
    }


# 3. Main prediction
def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model, labels, id_to_label = load_model(
        device
    )

    results = []

    print("\n===== Action Prediction =====")

    for action in labels:

        class_dir = TEST_DIR / action

        paths = sorted(
            class_dir.glob("*_processed.npy")
        )

        print(f"\n===== Class: {action} =====")
        print(f"Test videos: {len(paths)}")

        for path in paths:

            prediction = predict_video(
                path,
                model,
                device
            )

            predicted_label = id_to_label[
                prediction["predicted_id"]
            ]

            confidence = prediction[
                "confidence"
            ]

            is_correct = (
                predicted_label == action
            )

            print(f"\nInput: {path.name}")

            print(
                f"Frames: "
                f"{prediction['frames']}"
            )

            print(
                f"Sequences: "
                f"{prediction['sequences']}"
            )

            print("\nPrediction probabilities:")

            for i, probability in enumerate(
                prediction["probabilities"]
            ):

                print(
                    f"  {id_to_label[i]}: "
                    f"{probability * 100:.2f}%"
                )

            print(f"True action: {action}")

            print(
                f"Predicted action: "
                f"{predicted_label}"
            )

            print(
                f"Confidence: "
                f"{confidence * 100:.2f}%"
            )

            print(
                "Result:",
                "Correct" if is_correct
                else "Incorrect"
            )

            # Save prediction record
            row = {
                "video": path.name,
                "true_label": action,
                "true_id": labels[action],
                "predicted_label": predicted_label,
                "predicted_id": prediction[
                    "predicted_id"
                ],
                "confidence": confidence,
                "correct": is_correct,
                "frames": prediction["frames"],
                "sequences": prediction[
                    "sequences"
                ]
            }

            for i, probability in enumerate(
                prediction["probabilities"]
            ):

                row[
                    f"prob_{id_to_label[i]}"
                ] = float(probability)

            results.append(row)

    if not results:

        raise RuntimeError(
            "No test videos found."
        )

    # 4. Save prediction results
    df = pd.DataFrame(results)

    output_path = (
        RESULT_DIR / "predictions.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    accuracy = df["correct"].mean()

    print("\n===== Prediction Completed =====")

    print(f"Total test videos: {len(df)}")

    print(
        f"Correct predictions: "
        f"{df['correct'].sum()}"
    )

    print(
        f"Video-level accuracy: "
        f"{accuracy * 100:.2f}%"
    )

    print(f"Results saved: {output_path}")


if __name__ == "__main__":
    main()
