"""Local Flask demonstration for the three saved machine-failure classifiers.

Keeps evaluate.py's command-line evaluation interface unchanged.
"""
from functools import lru_cache
from pathlib import Path
import math

from flask import Flask, render_template, request
import pandas as pd

from evaluate import MODEL_NAMES, load_model, predict_model

app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))

FIELD_NAMES = {
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "speed": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "wear": "Tool wear [min]",
}
DEFAULTS = {
    "type": "M",
    "air_temp": "300",
    "process_temp": "310",
    "speed": "1500",
    "torque": "40",
    "wear": "150",
}
LABELS = {
    "logistic_regression": "Logistic Regression",
    "mlp_unweighted": "Unweighted MLP",
    "mlp_weighted": "Weighted MLP",
}


@lru_cache(maxsize=1)
def get_models():
    """Load all models once, including their saved training-fitted preprocessor."""
    models = {}
    preprocessor = None
    for name in MODEL_NAMES:
        model, candidate_preprocessor = load_model(name)
        models[name] = model
        if preprocessor is None:
            preprocessor = candidate_preprocessor
    return models, preprocessor


def make_input(form):
    machine_type = form.get("type", "")
    if machine_type not in {"L", "M", "H"}:
        raise ValueError("Machine type must be L, M or H.")

    values = {"Type": machine_type}
    for key, column in FIELD_NAMES.items():
        try:
            number = float(form[key])
        except (KeyError, ValueError, TypeError):
            raise ValueError(f"Enter a valid number for {column}.") from None
        if not math.isfinite(number):
            raise ValueError(f"{column} must be finite.")
        if number < 0 or (key in {"air_temp", "process_temp"} and number == 0):
            raise ValueError(f"{column} must be positive (or zero where applicable).")
        values[column] = number

    return pd.DataFrame([values])


@app.route("/", methods=["GET", "POST"])
def index():
    values = DEFAULTS.copy()
    results = None
    error = None

    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            sample = make_input(request.form)
            models, preprocessor = get_models()
            processed = preprocessor.transform(sample)
            results = []
            for name in MODEL_NAMES:
                predictions, scores = predict_model(models[name], processed, name)
                label = "Failure" if int(predictions[0]) == 1 else "Normal"
                results.append({
                    "name": LABELS[name],
                    "score": float(scores[0]),
                    "label": label,
                    "failure": label == "Failure",
                })
        except (ValueError, FileNotFoundError, OSError) as exc:
            error = str(exc)
        except Exception:
            app.logger.exception("Demo prediction failed")
            error = "Prediction failed. Verify all three checkpoints and the saved preprocessor."

    return render_template(
        "visual_demo.html",
        values=values,
        fields=FIELD_NAMES,
        results=results,
        error=error,
    )


if __name__ == "__main__":
    # Local-only app: not a production deployment.
    get_models()  # Fail early if a checkpoint is missing.
    app.run(host="127.0.0.1", port=5000, debug=False)
