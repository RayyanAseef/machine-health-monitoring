
import json
import random
from pathlib import Path
from datetime import datetime, timezone

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from data import (
    load_data,
    prepare_features,
    split_data,
    preprocess_data,
    RANDOM_STATE
)
from models import MachineFailureMLP


ROOT_DIR = Path(__file__).resolve().parent.parent
EXPERIMENT_DIR = ROOT_DIR / "experiments"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

EPOCHS = 100
LEARNING_RATE = 0.001
BATCH_SIZE = 64
PATIENCE = 15


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate(model, X, y):
    model.eval()

    with torch.no_grad():
        logits = model(X).squeeze(1)
        probabilities = torch.sigmoid(logits).cpu().numpy()

    predictions = (probabilities >= 0.5).astype(int)
    actual = y.cpu().numpy().astype(int)

    return {
        "precision": float(precision_score(
            actual, predictions, zero_division=0
        )),
        "recall": float(recall_score(
            actual, predictions, zero_division=0
        )),
        "f1": float(f1_score(
            actual, predictions, zero_division=0
        )),
        "average_precision": float(
            average_precision_score(actual, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            actual, predictions, labels=[0, 1]
        ).tolist()
    }


def train_variant(
    name, weighted, X_train, y_train, X_val, y_val
):
    set_seed(RANDOM_STATE)

    output_dir = EXPERIMENT_DIR / name
    output_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # CPU works for this small dataset.
    device = torch.device("cpu")

    X_train = torch.tensor(
        X_train, dtype=torch.float32, device=device
    )
    y_train = torch.tensor(
        np.asarray(y_train), dtype=torch.float32, device=device
    )

    X_val = torch.tensor(
        X_val, dtype=torch.float32, device=device
    )
    y_val = torch.tensor(
        np.asarray(y_val), dtype=torch.float32, device=device
    )

    model = MachineFailureMLP(
        input_size=X_train.shape[1]
    ).to(device)

    # The only experimental difference is class weighting.
    positive_weight = None

    if weighted:
        negative_count = (y_train == 0).sum().item()
        positive_count = (y_train == 1).sum().item()

        positive_weight = torch.tensor(
            negative_count / positive_count,
            dtype=torch.float32,
            device=device
        )

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=positive_weight
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    dataset = torch.utils.data.TensorDataset(
        X_train, y_train
    )

    generator = torch.Generator().manual_seed(RANDOM_STATE)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_f1": [],
        "validation_average_precision": []
    }

    best_ap = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_path = CHECKPOINT_DIR / f"{name}.pt"
    log_lines = []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:
            optimizer.zero_grad()

            logits = model(batch_X).squeeze(1)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch_X)

        train_loss = total_loss / len(dataset)

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val).squeeze(1)
            val_loss = criterion(val_logits, y_val).item()

        metrics = evaluate(model, X_val, y_val)

        history["train_loss"].append(train_loss)
        history["validation_loss"].append(val_loss)
        history["validation_f1"].append(metrics["f1"])
        history["validation_average_precision"].append(
            metrics["average_precision"]
        )

        line = (
            f"Epoch {epoch + 1:03d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1: {metrics['f1']:.4f} | "
            f"Val AP: {metrics['average_precision']:.4f}"
        )
        print(line)
        log_lines.append(line)

        # Select the best model by validation average precision.
        if metrics["average_precision"] > best_ap + 1e-6:
            best_ap = metrics["average_precision"]
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping triggered.")
            break

    # Reload the best checkpoint, not the final epoch.
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    )

    final_metrics = evaluate(model, X_val, y_val)

    config = {
        "model": "MachineFailureMLP",
        "architecture": [int(X_train.shape[1]), 64, 32, 1],
        "weighted": weighted,
        "positive_weight": (
            float(positive_weight.item())
            if positive_weight is not None else None
        ),
        "epochs_max": EPOCHS,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "patience": PATIENCE,
        "seed": RANDOM_STATE,
        "optimizer": "Adam",
        "loss": "BCEWithLogitsLoss",
        "selection_metric": "validation_average_precision",
        "classification_threshold": 0.5
    }

    with open(output_dir / "params.json", "w") as f:
        json.dump(config, f, indent=4)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=4)

    with open(output_dir / "history.json", "w") as f:
        json.dump(history, f, indent=4)

    with open(output_dir / "train.log", "w") as f:
        f.write(
            f"Run time (UTC): "
            f"{datetime.now(timezone.utc).isoformat()}\n"
        )
        f.write("\n".join(log_lines) + "\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Final metrics: {final_metrics}\n")

    # Plot training and validation loss.
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Training Loss")
    plt.plot(
        history["validation_loss"], label="Validation Loss"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{name} Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "learning_curve.png", dpi=300)
    plt.close()

    print(f"\n{name} completed.")
    print(f"Best epoch: {best_epoch}")
    print(json.dumps(final_metrics, indent=4))

    return final_metrics


def main():
    set_seed(RANDOM_STATE)

    df = load_data()
    X, y = prepare_features(df)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data(X, y)

    (
        X_train_processed,
        X_val_processed,
        X_test_processed,
        preprocessor
    ) = preprocess_data(X_train, X_val, X_test)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        preprocessor,
        CHECKPOINT_DIR / "preprocessor.joblib"
    )

    results = {}

    for name, weighted in [
        ("mlp_unweighted", False),
        ("mlp_weighted", True)
    ]:
        results[name] = train_variant(
            name,
            weighted,
            X_train_processed,
            y_train,
            X_val_processed,
            y_val
        )

    print("\nMLP comparison:")
    for name, metrics in results.items():
        print(
            f"{name}: "
            f"F1={metrics['f1']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"AP={metrics['average_precision']:.4f}"
        )


if __name__ == "__main__":
    main()
