
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from data import (
    load_data,
    prepare_features,
    split_data
)

from models import MachineFailureMLP


ROOT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
EXPERIMENT_DIR = ROOT_DIR / "experiments"

MODEL_NAMES = [
    "logistic_regression",
    "mlp_unweighted",
    "mlp_weighted"
]


# Load the selected model and saved preprocessor
def load_model(model_name):

    preprocessor = joblib.load(
        CHECKPOINT_DIR / "preprocessor.joblib"
    )

    if model_name == "logistic_regression":
        model = joblib.load(
            CHECKPOINT_DIR / "logistic_regression.joblib"
        )

    else:
        # Read architecture from the experiment configuration
        params_path = (
            EXPERIMENT_DIR / model_name / "params.json"
        )

        with open(params_path, "r") as f:
            params = json.load(f)

        input_size = params["architecture"][0]

        model = MachineFailureMLP(
            input_size=input_size
        )

        checkpoint_path = (
            CHECKPOINT_DIR / f"{model_name}.pt"
        )

        model.load_state_dict(
            torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()

    return model, preprocessor


# Generate predictions and failure probabilities
def predict_model(model, X, model_name):

    if model_name == "logistic_regression":

        predictions = model.predict(X)

        probabilities = model.predict_proba(X)[:, 1]

    else:

        X_tensor = torch.tensor(
            np.asarray(X),
            dtype=torch.float32
        )

        with torch.no_grad():

            logits = model(X_tensor).squeeze(1)

            probabilities = (
                torch.sigmoid(logits).cpu().numpy()
            )

        predictions = (
            probabilities >= 0.5
        ).astype(int)

    return predictions, probabilities


# Calculate model performance
def evaluate(model, X, y, model_name, split_name):

    predictions, probabilities = predict_model(
        model, X, model_name
    )

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(
                y, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y, predictions, zero_division=0
            )
        ),
        "average_precision": float(
            average_precision_score(y, probabilities)
        )
    }

    cm = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    metrics["confusion_matrix"] = cm.tolist()

    print(f"\n{model_name} - {split_name} Results")
    print("----------------------------------")

    for name, value in metrics.items():
        print(f"{name}: {value}")

    report = classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["Normal", "Failure"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Create experiment output directory
    output_dir = EXPERIMENT_DIR / model_name
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metrics
    with open(
        output_dir / f"evaluation_{split_name}.json",
        "w"
    ) as f:
        json.dump(metrics, f, indent=4)

    # Save classification report
    with open(
        output_dir / f"classification_report_{split_name}.txt",
        "w"
    ) as f:
        f.write(report)

    # Generate confusion matrix
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Failure"]
    )

    display.plot(
        cmap="Blues",
        values_format="d"
    )

    plt.title(
        f"{model_name} - {split_name} Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / f"confusion_matrix_{split_name}.png",
        dpi=300
    )

    plt.close()

    print(
        f"\nEvaluation results saved to: {output_dir}"
    )

    return metrics


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate machine failure models"
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=MODEL_NAMES,
        default="logistic_regression",
        help="Model to evaluate"
    )

    parser.add_argument(
        "--split",
        type=str,
        choices=["validation", "test"],
        default="validation",
        help="Dataset split to evaluate"
    )

    args = parser.parse_args()

    # Load model and preprocessor
    model, preprocessor = load_model(
        args.model
    )

    # Load and prepare dataset
    df = load_data()

    X, y = prepare_features(df)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_data(X, y)

    # Select evaluation dataset
    if args.split == "validation":
        X_eval = X_val
        y_eval = y_val

    else:
        X_eval = X_test
        y_eval = y_test

    # Apply training-fitted preprocessing
    X_processed = preprocessor.transform(
        X_eval
    )

    # Evaluate selected model
    evaluate(
        model,
        X_processed,
        y_eval,
        args.model,
        args.split
    )


if __name__ == "__main__":
    main()
