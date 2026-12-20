
from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "dataset_normalized"
MODEL_DIR = ROOT / "experiments" / "exp3_combined" / "checkpoints"
RESULT_DIR = ROOT / "experiments" / "exp3_combined" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


# 1. Baseline MLP model
class ActionMLP(nn.Module):

    def __init__(
        self,
        input_size=30 * 99,
        num_classes=3
    ):

        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


# 2. Save training results
def save_training_results(history):

    df = pd.DataFrame(history)

    df.to_csv(
        RESULT_DIR / "training_history.csv",
        index=False
    )

    # Accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["epoch"],
        df["train_acc"] * 100,
        label="Training Accuracy"
    )

    plt.plot(
        df["epoch"],
        df["val_acc"] * 100,
        label="Validation Accuracy"
    )

    plt.title("Experiment 3 - Combined MLP - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")

    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "accuracy.png",
        dpi=200
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Training Loss"
    )

    plt.plot(
        df["epoch"],
        df["val_loss"],
        label="Validation Loss"
    )

    plt.title("Experiment 3 - Combined MLP - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "loss.png",
        dpi=200
    )

    plt.close()

    print("\nTraining results saved:")
    print(RESULT_DIR / "training_history.csv")
    print(RESULT_DIR / "accuracy.png")
    print(RESULT_DIR / "loss.png")


# 3. Main training
def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Load class labels
    with open(
        DATA_DIR / "labels.json",
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    num_classes = len(labels)

    print("Classes:", labels)
    print("Number of classes:", num_classes)

    # Load datasets
    X_train = np.load(
        DATA_DIR / "X_train.npy"
    )

    y_train = np.load(
        DATA_DIR / "y_train.npy"
    )

    X_val = np.load(
        DATA_DIR / "X_val.npy"
    )

    y_val = np.load(
        DATA_DIR / "y_val.npy"
    )

    print("\n===== Dataset =====")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:", X_val.shape)
    print("y_val:", y_val.shape)

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Dataset is empty.")

    if (
        X_train.shape[1:] != (30, 99)
        or X_val.shape[1:] != (30, 99)
    ):
        raise ValueError("Invalid input shape.")

    # Create TensorDatasets
    train_dataset = TensorDataset(
        torch.tensor(
            X_train,
            dtype=torch.float32
        ),
        torch.tensor(
            y_train,
            dtype=torch.long
        )
    )

    val_dataset = TensorDataset(
        torch.tensor(
            X_val,
            dtype=torch.float32
        ),
        torch.tensor(
            y_val,
            dtype=torch.long
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Create baseline MLP
    model = ActionMLP(
        input_size=30 * 99,
        num_classes=num_classes
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    best_epoch = 0

    history = []

    print("\n===== Training Started =====")

    for epoch in range(EPOCHS):

        # Training
        model.train()

        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)

            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()

        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():

            for X, y in val_loader:

                X = X.to(device)
                y = y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)

                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = (
            train_correct / len(train_dataset)
        )

        val_acc = (
            val_correct / len(val_dataset)
        )

        # Record epoch results
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc
        })

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        # Save best model
        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch + 1

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    # Save graphs and CSV
    save_training_results(history)

    print("\n===== Training Completed =====")
    print(f"Best epoch: {best_epoch}")

    print(
        f"Best validation accuracy: "
        f"{best_val_acc * 100:.2f}%"
    )

    print(
        f"Model saved: "
        f"{MODEL_DIR / 'best_mlp.pth'}"
    )


if __name__ == "__main__":
    main()
