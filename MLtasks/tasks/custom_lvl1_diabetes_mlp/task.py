"""
Custom Task 1 – MLP Regression on Diabetes Dataset (sklearn).

What is NEW compared to existing MLtasks:
- New dataset: uses ``sklearn.datasets.load_diabetes`` (real regression dataset),
  which is not used by any of the built-in tasks in this repo.
- New deep learning model: a small MLP implemented in PyTorch
  (two hidden layers with ReLU activations) instead of linear models.
- New evaluation + thresholds: evaluates MSE and R2 on an 80/20
  train/validation split and asserts ``val R2 > 0.35`` and
  ``val MSE < 3500`` before deciding pass/fail.

How this follows ``pytorch_task_v1`` and the assignment:
- Implements all required functions: ``get_task_metadata``, ``set_seed``,
  ``get_device``, ``make_dataloaders``, ``build_model``, ``train``,
  ``evaluate``, ``predict``, and ``save_artifacts``.
- ``make_dataloaders`` loads and preprocesses the new dataset,
  returning PyTorch ``DataLoader`` objects for train and validation splits.
- ``build_model`` constructs a PyTorch MLP; ``train`` optimizes it with Adam;
  ``evaluate`` returns standard metrics (MSE, R2) on the validation split.
- The ``main()`` function trains the model, evaluates on both train and
  validation sets, prints metrics, checks the quality thresholds, and returns
  an integer exit code.
- The ``if __name__ == '__main__':`` block calls ``sys.exit(exit_code)``,
  so this task is self-verifiable exactly as required by the assignment.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 0.01
HIDDEN = [64, 32]
TRAIN_RATIO = 0.8
RANDOM_STATE = 42


def get_task_metadata():
    """Return task metadata."""
    return {
        "task_name": "custom_lvl1_diabetes_mlp",
        "description": "MLP regression on sklearn diabetes dataset; train/val split, MSE and R2",
        "dataset": "sklearn.datasets.load_diabetes",
        "train_ratio": TRAIN_RATIO,
    }


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    """Get device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size=BATCH_SIZE, train_ratio=TRAIN_RATIO):
    """Load diabetes dataset; 80/20 train/val; StandardScaler; return loaders and arrays."""
    set_seed(RANDOM_STATE)
    data = load_diabetes()
    X, y = data.data, data.target.astype(np.float32)
    y = y.reshape(-1, 1)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=train_ratio, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    train_ds = TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    val_ds = TensorDataset(
        torch.FloatTensor(X_val), torch.FloatTensor(y_val)
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, X_train, y_train, X_val, y_val


class MLP(nn.Module):
    """MLP with two hidden layers for regression."""

    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()
        layers = []
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(input_dim=10, hidden_dims=None, device=None):
    """Build and return the MLP model."""
    if device is None:
        device = get_device()
    if hidden_dims is None:
        hidden_dims = HIDDEN
    model = MLP(input_dim, hidden_dims)
    return model.to(device)


def train(model, train_loader, val_loader, epochs=EPOCHS, lr=LEARNING_RATE, device=None):
    """Train the MLP with Adam."""
    if device is None:
        device = get_device()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                out = model(bx)
                val_loss += criterion(out, by).item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Train Loss: {train_loss:.4f} Val Loss: {val_loss:.4f}")
    return train_losses, val_losses


def evaluate(model, data_loader, device=None):
    """Compute MSE and R2 on the given data loader (validation split)."""
    if device is None:
        device = get_device()
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in data_loader:
            bx = bx.to(device)
            preds.append(model(bx).cpu().numpy())
            targets.append(by.numpy())
    preds = np.vstack(preds)
    targets = np.vstack(targets)
    mse = mean_squared_error(targets, preds)
    r2 = r2_score(targets.ravel(), preds.ravel())
    return {"mse": float(mse), "r2": float(r2), "preds": preds, "targets": targets}


def predict(model, X_data, device=None):
    """Get predictions for input array."""
    if device is None:
        device = get_device()
    model.eval()
    x = torch.FloatTensor(X_data).to(device)
    with torch.no_grad():
        out = model(x)
    return out.cpu().numpy()


def save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics, output_dir="output"):
    """Save model state, training history, and metrics."""
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "mlp_diabetes.pth"))
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump(
            {"train_losses": [float(x) for x in train_losses], "val_losses": [float(x) for x in val_losses]},
            f, indent=2,
        )
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(
            {
                "train": {"mse": train_metrics["mse"], "r2": train_metrics["r2"]},
                "val": {"mse": val_metrics["mse"], "r2": val_metrics["r2"]},
            },
            f, indent=2,
        )
    print(f"Artifacts saved to {output_dir}")


def main():
    set_seed(RANDOM_STATE)
    device = get_device()
    print("Custom Task 1: MLP Regression on Diabetes Dataset")
    print(f"Device: {device}")
    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    input_dim = X_train.shape[1]
    model = build_model(input_dim=input_dim, device=device)
    train_losses, val_losses = train(model, train_loader, val_loader, device=device)
    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics = evaluate(model, val_loader, device=device)
    print("\nTrain MSE: {:.4f}  R2: {:.4f}".format(train_metrics["mse"], train_metrics["r2"]))
    print("Val   MSE: {:.4f}  R2: {:.4f}".format(val_metrics["mse"], val_metrics["r2"]))
    save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics)
    val_r2_ok = val_metrics["r2"] > 0.35
    val_mse_ok = val_metrics["mse"] < 3500
    print("\nVal R2 > 0.35:", val_r2_ok, "| Val MSE < 3500:", val_mse_ok)
    exit_code = 0 if (val_r2_ok and val_mse_ok) else 1
    return exit_code


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
