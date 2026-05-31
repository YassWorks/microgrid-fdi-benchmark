from __future__ import annotations

import os
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from .dataset import collect_dataset
from .model import BCPolicy


def train_bc(X: np.ndarray, Y: np.ndarray, epochs=10, batch_size=64, lr=1e-3, device="cpu") -> nn.Module:
    obs_dim = X.shape[1]
    act_dim = Y.shape[1]

    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = BCPolicy(obs_dim, act_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(epochs):
        running = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += float(loss.item()) * xb.size(0)
        print(f"Epoch {ep+1}/{epochs} loss={running/len(ds):.6f}")

    return model


def save_model(model: nn.Module, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def main(num_episodes=10, horizon=50, epochs=5, batch_size=64):
    print("Collecting dataset from Deterministic EMS ...")
    X, Y = collect_dataset(num_episodes=num_episodes, horizon=horizon)
    print(f"Collected {X.shape[0]} samples; obs_dim={X.shape[1]}, act_dim={Y.shape[1]}")

    model = train_bc(X, Y, epochs=epochs, batch_size=batch_size)
    save_path = os.path.join("models", "bc_policy.pth")
    save_model(model, save_path)
    print(f"Saved BC model to {save_path}")


if __name__ == "__main__":
    main()
