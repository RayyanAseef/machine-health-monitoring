from sklearn.linear_model import LogisticRegression
import torch.nn as nn

# Baseline Model
def create_logistic_regression():
    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    return model

class MachineFailureMLP(nn.Module):
    def __init__(self, input_size=8):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)