"""
Custom Task 3 – MLP Regression with Early Stopping.

What is NEW compared to existing MLtasks:
- New training feature: implements patience-based early stopping that monitors
  validation loss, stops when there is no improvement for ``PATIENCE`` epochs,
  and restores the best-performing weights.
- Additional diagnostics: reports how many epochs were run in total and which
  epoch achieved the best validation loss.
- Uses a synthetic non-linear regression problem tailored for this early
  stopping demonstration.

How this follows ``pytorch_task_v1`` and the assignment:
- Implements all required functions: ``get_task_metadata``, ``set_seed``,
  ``get_device``, ``make_dataloaders``, ``build_model``, ``train``,
  ``evaluate``, ``predict``, and ``save_artifacts``.
- ``make_dataloaders`` builds a synthetic regression dataset, applies
  standardization, and returns train/validation ``DataLoader`` objects.
- ``build_model`` defines a PyTorch MLP; ``train`` encapsulates the full
  early-stopping loop and returns loss histories plus the best/last epoch.
- ``evaluate`` computes MSE and R2; ``save_artifacts`` records metrics and
  early-stopping metadata (best epoch, epochs run).
- ``main()`` trains the model with early stopping, evaluates on train/val,
  prints metrics and early-stopping info, enforces a validation R2 threshold,
  and returns an integer exit code; the bottom of the file calls
  ``sys.exit(main())``, satisfying the self-verification requirement.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

BATCH_SIZE = 32
MAX_EPOCHS = 300
LEARNING_RATE = 0.01
HIDDEN = [64, 32]
PATIENCE = 25
TRAIN_RATIO = 0.8
RANDOM_STATE = 42
VAL_R2_MIN = 0.35


def get_task_metadata():
    return {
        "task_name": "custom_lvl3_early_stopping",
        "description": "MLP regression with early stopping on validation loss",
        "early_stopping": "patience={}".format(PATIENCE),
    }


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_dataloaders(batch_size=BATCH_SIZE, train_ratio=TRAIN_RATIO):
    set_seed(RANDOM_STATE)
    n = 800
    X = np.random.randn(n, 10).astype(np.float32)
    y = (X[:, :4].sum(axis=1) + 0.3 * (X[:, 4:8] ** 2).sum(axis=1) + 0.1 * np.random.randn(n)).astype(np.float32).reshape(-1, 1)
    X_train, X_val, y_train, y_val = train_test_split(X, y, train_size=train_ratio, random_state=RANDOM_STATE)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    train_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)),
        batch_size=batch_size, shuffle=False,
    )
    return train_loader, val_loader, X_train, y_train, X_val, y_val


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [output_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(input_dim=10, hidden_dims=None, device=None):
    if device is None:
        device = get_device()
    if hidden_dims is None:
        hidden_dims = HIDDEN
    model = MLP(input_dim, hidden_dims)
    return model.to(device)


def train(model, train_loader, val_loader, max_epochs=MAX_EPOCHS, lr=LEARNING_RATE, patience=PATIENCE, device=None):
    if device is None:
        device = get_device()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0
    train_losses, val_losses = [], []
    for epoch in range(max_epochs):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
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
                val_loss += criterion(model(bx), by).item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if (epoch + 1) % 30 == 0:
            print(f"Epoch [{epoch+1}/{max_epochs}] Train: {train_loss:.4f} Val: {val_loss:.4f} Best epoch: {best_epoch}")
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return train_losses, val_losses, best_epoch, epoch + 1


def evaluate(model, data_loader, device=None):
    if device is None:
        device = get_device()
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in data_loader:
            preds.append(model(bx.to(device)).cpu().numpy())
            targets.append(by.numpy())
    preds = np.vstack(preds)
    targets = np.vstack(targets)
    return {
        "mse": float(mean_squared_error(targets, preds)),
        "r2": float(r2_score(targets.ravel(), preds.ravel())),
        "preds": preds,
        "targets": targets,
    }


def predict(model, X_data, device=None):
    if device is None:
        device = get_device()
    model.eval()
    with torch.no_grad():
        out = model(torch.FloatTensor(X_data).to(device))
    return out.cpu().numpy()


def save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics, best_epoch, epochs_run, output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "mlp_early_stop.pth"))
    with open(os.path.join(output_dir, "history.json"), "w") as f:
        json.dump({
            "train_losses": [float(x) for x in train_losses],
            "val_losses": [float(x) for x in val_losses],
            "best_epoch": best_epoch,
            "epochs_run": epochs_run,
        }, f, indent=2)
    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump({"train": {"mse": train_metrics["mse"], "r2": train_metrics["r2"]}, "val": {"mse": val_metrics["mse"], "r2": val_metrics["r2"]}}, f, indent=2)
    print(f"Artifacts saved to {output_dir}")


def main():
    set_seed(RANDOM_STATE)
    device = get_device()
    print("Custom Task 3: MLP with Early Stopping")
    print(f"Device: {device}  Patience: {PATIENCE}")
    train_loader, val_loader, X_train, y_train, X_val, y_val = make_dataloaders()
    model = build_model(input_dim=X_train.shape[1], device=device)
    train_losses, val_losses, best_epoch, epochs_run = train(model, train_loader, val_loader, device=device)
    print(f"Epochs run: {epochs_run}  Best epoch: {best_epoch}")
    train_metrics = evaluate(model, train_loader, device=device)
    val_metrics = evaluate(model, val_loader, device=device)
    print("\nTrain MSE: {:.4f}  R2: {:.4f}".format(train_metrics["mse"], train_metrics["r2"]))
    print("Val   MSE: {:.4f}  R2: {:.4f}".format(val_metrics["mse"], val_metrics["r2"]))
    save_artifacts(model, train_losses, val_losses, train_metrics, val_metrics, best_epoch, epochs_run)
    ok = val_metrics["r2"] > VAL_R2_MIN
    print("\nVal R2 > {}: {}".format(VAL_R2_MIN, ok))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
