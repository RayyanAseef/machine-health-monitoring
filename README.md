# Machine Health Monitoring and Fault Detection Using Deep Learning

**Course:** ARTE 4110U — Deep Learning Architecture and Algorithms  
**University:** Ontario Tech University  
**Team:** Rayyan Aseef, Aditya Ravi, Shayaan Kashif

## Project Overview

This project classifies machine operating measurements as **normal (0)** or **failure (1)** using the synthetic [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset). We compare a logistic-regression baseline with two PyTorch multilayer perceptrons (MLPs): one trained with ordinary binary cross-entropy and one with positive-class weighting. The controlled experiment examines the trade-off between identifying failures and triggering false alarms.

**Final selected model:** Unweighted MLP, chosen using validation F1-score and average precision. A separate, one-time evaluation was then performed on the held-out test split. These models classify failure status from measurements; they have **not** been validated to predict a failure a specified time in advance.

## Dataset and Preprocessing

- **Source:** AI4I 2020, UCI Machine Learning Repository; **license:** CC BY 4.0.
- **Observations:** 10,000; **normal:** 9,661 (96.61%); **failure:** 339 (3.39%).
- **Features:** Type (L/M/H), air temperature (K), process temperature (K), rotational speed (rpm), torque (Nm), tool wear (min).
- **Excluded:** UDI and Product ID (identifiers); TWF, HDF, PWF, OSF and RNF (failure-type indicators that would leak the target).
- **Exploration:** No missing values or duplicate rows. No augmentation.
- **Preprocessing:** StandardScaler for the five numeric features and OneHotEncoder for Type, resulting in eight model inputs. The preprocessor is fitted on training data only.

Stratified splits use `random_state=42`:

| Split | Samples | Normal | Failure |
|---|---:|---:|---:|
| Training | 7,000 | 6,763 | 237 |
| Validation | 1,500 | 1,449 | 51 |
| Test | 1,500 | 1,449 | 51 |

The test split was reserved for final evaluation of the validation-selected unweighted MLP.

## Repository Layout

```text
machine-health-monitoring/
├── src/
│   ├── data.py                     # Data exploration, splitting, preprocessing
│   ├── models.py                   # MLP architecture
│   ├── train_baseline.py           # Logistic regression training
│   ├── train_mlp.py                # Weighted and unweighted MLP training
│   ├── evaluate.py                 # Validation/test evaluation CLI
│   ├── predict.py                  # Reserved; currently empty
│   ├── visual_demo.py              # Local Flask inference demo
│   └── templates/visual_demo.html
├── experiments/
│   ├── logistic_regression/        # Baseline parameters, logs and results
│   ├── mlp_unweighted/             # MLP parameters, history, plots and results
│   └── mlp_weighted/               # Weighted MLP parameters and results
├── data/raw/ai4i2020.csv           # Download locally; not committed
├── checkpoints/                    # Generated weights; not committed
├── requirements.txt
├── CONTRIBUTIONS.md
└── README.md
```

## Installation

Run the commands from the project root on a Python environment with compatible package versions.

```bash
git clone https://github.com/RayyanAseef/machine-health-monitoring.git
cd machine-health-monitoring
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate` instead.

Download the AI4I 2020 dataset from the UCI link above and save its CSV as **`data/raw/ai4i2020.csv`**. Create `data/raw/` first if necessary. The dataset is not stored in Git.

## Reproduce Training and Evaluation

Run these commands in order from the project root:

```bash
# Explore and preprocess the data (prints dataset information and split statistics)
python3 src/data.py

# Train baseline; saves logistic-regression and preprocessing checkpoints
python3 src/train_baseline.py

# Train both MLP variants; saves model weights, parameters, curves and logs
python3 src/train_mlp.py

# Reproduce validation evaluations
python3 src/evaluate.py --model logistic_regression --split validation
python3 src/evaluate.py --model mlp_unweighted --split validation
python3 src/evaluate.py --model mlp_weighted --split validation
```

The training scripts use a fixed random seed of **42**. Each experiment directory records parameters, performance metrics and a training log. The MLP training script selects the best checkpoint by **validation average precision** (patience 15; maximum 100 epochs), rather than using the final epoch.

The final model was selected **before** test evaluation. Its recorded held-out test evaluation can be reproduced with:

```bash
python3 src/evaluate.py --model mlp_unweighted --split test
```

This writes `experiments/mlp_unweighted/evaluation_test.json`, `classification_report_test.txt`, and `confusion_matrix_test.png`. Do not use the test set to tune or choose between models.

## Models and Training

| Configuration | Logistic regression | Unweighted MLP | Weighted MLP |
|---|---|---|---|
| Input features | 8 | 8 | 8 |
| Architecture | Linear classifier | 8 → 64 → 32 → 1 | 8 → 64 → 32 → 1 |
| Activations | Logistic | ReLU hidden layers | ReLU hidden layers |
| Optimizer | scikit-learn solver | Adam, lr 0.001 | Adam, lr 0.001 |
| Loss | Logistic classification loss | BCEWithLogitsLoss | BCEWithLogitsLoss |
| Batch size | — | 64 | 64 |
| Max epochs | max_iter=1000 | 100 | 100 |
| Positive-class weight | None | 1 (unweighted) | 6,763 / 237 ≈ 28.54 |
| Selection threshold | 0.5 | 0.5 | 0.5 |

Both MLPs have **2,689 trainable parameters**. The unweighted model ran 100 epochs (best checkpoint at epoch 89); the weighted model ran 62 epochs (best checkpoint at epoch 47). All other MLP training settings were held constant for the class-weighting comparison.

## Results

### Validation performance

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Logistic regression | 0.636 | 0.137 | 0.226 | 0.384 |
| Unweighted MLP | 0.633 | 0.745 | **0.685** | **0.757** |
| Weighted MLP | 0.386 | **0.863** | 0.533 | 0.705 |

The weighted MLP found six more validation failures than the unweighted MLP (44 vs. 38) but caused 48 additional false alarms (70 vs. 22). The unweighted model was selected for its higher validation F1 and average precision.

### Final held-out test evaluation — unweighted MLP only

| Metric | Value |
|---|---:|
| Accuracy | 0.978 |
| Precision | 0.655 |
| Recall | 0.745 |
| F1 | 0.697 |
| Average precision | 0.767 |

Confusion matrix (actual rows; predicted columns):

| Actual / Predicted | Normal | Failure |
|---|---:|---:|
| Normal | 1,429 | 20 |
| Failure | 13 | 38 |

Source: [Recorded final test metrics](experiments/mlp_unweighted/evaluation_test.json).

### Learning curves and confusion matrices

**Logistic regression** — training and validation F1 versus training-set size:

![Logistic-regression learning curve](experiments/logistic_regression/learning_curve.png)

**Unweighted MLP** — training and validation loss by epoch:

![Unweighted MLP learning curve](experiments/mlp_unweighted/learning_curve.png)

**Weighted MLP** — training and validation loss by epoch:

![Weighted MLP learning curve](experiments/mlp_weighted/learning_curve.png)

**Selected model's test confusion matrix:**

![Unweighted MLP test confusion matrix](experiments/mlp_unweighted/confusion_matrix_test.png)

Note that the logistic-regression curve uses **training-set size** on the horizontal axis, while the MLP curves use **epochs**; their vertical axes also represent different quantities.

## Interactive Flask Demo

The local demo compares all three saved models on the same manually entered machine measurements. It loads the trained preprocessor and checkpoints and performs inference without retraining.

First run the training commands above to create the four required local checkpoint files:

```text
checkpoints/logistic_regression.joblib
checkpoints/preprocessor.joblib
checkpoints/mlp_unweighted.pt
checkpoints/mlp_weighted.pt
```

Then launch:

```bash
python3 src/visual_demo.py
```

Open **http://127.0.0.1:5000**. Enter machine type, air and process temperatures, rotational speed, torque and tool wear, then submit to see the three model outputs. Predictions use a fixed **0.5** threshold. For manually supplied inputs, the true label is not automatically known; displayed failure scores are not calibrated probabilities.

The server is intended for a **local classroom demonstration only**, not production deployment.

## Limitations

The AI4I dataset is synthetic and highly imbalanced. Only 51 failures appear in each evaluation split. Generalization to real machines, real-time inference performance and calibration have not been established. Missed failures and false alarms have different operational consequences, so outputs should not autonomously trigger safety-critical actions.

## Contributions

Responsibilities for both milestones and the final project are documented in [CONTRIBUTIONS.md](CONTRIBUTIONS.md). All three members contributed to the reports.

## References

[1] S. Matzka, "AI4I 2020 Predictive Maintenance Dataset," *UCI Machine Learning Repository*, 2020. doi: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C).

[2] S. Matzka, "Explainable artificial intelligence for predictive maintenance applications," in *2020 Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020, pp. 69–74. doi: [10.1109/AI4I49448.2020.00023](https://doi.org/10.1109/AI4I49448.2020.00023).

[3] J. M. Johnson and T. M. Khoshgoftaar, "Survey on deep learning with class imbalance," *Journal of Big Data*, vol. 6, Art. no. 27, 2019. doi: [10.1186/s40537-019-0192-5](https://doi.org/10.1186/s40537-019-0192-5).
