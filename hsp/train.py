"""Train the network for one register size (requires PyTorch).

    python -m hsp train --n 8                      # reads data/training/train_n8.npz
    python -m hsp train --n 8 --epochs 300 --holdout 30

Defaults follow the paper where they transfer (Adam, learning rate 3e-3, batch 64, weight decay
1e-5, one hidden layer of 512 tanh units). The paper trained 10 epochs on 1,000 states, about
160 gradient steps; with 150 states that is about 55 epochs, so the default here is 100 epochs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .network import AngleNet, infidelity, model_path, save_model


def train(n_qubits: int, data_dir="data/training", models_dir="models", *, epochs: int = 100,
          lr: float = 3e-3, batch_size: int = 64, weight_decay: float = 1e-5, holdout: int = 0,
          seed: int = 0, device: str = "cpu", verbose: bool = True) -> dict:
    """Train and save models/angle_net_n<n>.pt. `holdout` keeps the last k calibrated states
    (the most recent days) out of training and reports their fidelity."""
    torch.manual_seed(seed)
    blob = np.load(Path(data_dir) / f"train_n{n_qubits}.npz", allow_pickle=False)
    amps, historical = blob["amplitudes"], blob["historical"]
    idx_hist = np.flatnonzero(historical)
    test_idx = idx_hist[len(idx_hist) - holdout:] if holdout else np.array([], dtype=int)
    train_idx = np.setdiff1d(np.arange(len(amps)), test_idx)
    x = torch.as_tensor(amps[train_idx], dtype=torch.float64, device=device)
    model = AngleNet(n_qubits).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=gen)
        total = 0.0
        for start in range(0, len(x), batch_size):
            batch = x[perm[start:start + batch_size].to(device)]
            loss = infidelity(batch, model(batch), n_qubits).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * len(batch)
        history.append(total / len(x))
        if verbose and (epoch % max(1, epochs // 20) == 0 or epoch == epochs - 1):
            print(f"n = {n_qubits}  epoch {epoch + 1:4d}/{epochs}  mean infidelity {history[-1]:.3e}", flush=True)

    def evaluate(indices):
        if len(indices) == 0:
            return None
        model.eval()
        with torch.no_grad():
            t = torch.as_tensor(amps[indices], dtype=torch.float64, device=device)
            f = 1 - infidelity(t, model(t), n_qubits)
        f = f.cpu().numpy()
        return dict(mean=float(f.mean()), min=float(f.min()), share_above_0_99=float((f >= 0.99).mean()),
                    share_above_0_999=float((f >= 0.999).mean()), states=int(len(f)))

    result = dict(n_qubits=n_qubits, epochs=epochs, train=evaluate(train_idx), holdout=evaluate(test_idx),
                  final_loss=history[-1], data_source=str(blob["source"]), target=float(blob["target"]))
    path = model_path(models_dir, n_qubits)
    save_model(model.cpu(), path, **result)
    if verbose:
        print(f"saved {path}\n train   {result['train']}\n holdout {result['holdout']}", flush=True)
    return result
