"""LSTM forecaster (PyTorch) trained on daily log returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .base import Forecast, Forecaster

Z = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.99: 2.5758}


class _Net(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (batch, window, 1)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class LstmForecaster(Forecaster):
    """Sequence-to-one LSTM.

    * Input: the last ``window`` standardized daily log returns.
    * Target: the next day's standardized log return.
    * Multi-step forecasts are produced recursively and converted back to prices.
    * Confidence interval: the std of one-step residuals on a validation tail is
      scaled by sqrt(h) (random-walk error growth) and applied in log space.
    """

    name = "lstm"
    label = "LSTM (PyTorch)"

    def __init__(
        self,
        window: int = 30,
        hidden: int = 32,
        layers: int = 1,
        dropout: float = 0.0,
        epochs: int = 40,
        lr: float = 1e-3,
        batch_size: int = 64,
        val_fraction: float = 0.1,
        confidence: float = 0.95,
        seed: int = 42,
    ):
        self.window, self.hidden, self.layers, self.dropout = window, hidden, layers, dropout
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.val_fraction, self.confidence, self.seed = val_fraction, confidence, seed
        self._net: _Net | None = None
        self._mu = self._sd = 0.0
        self._resid_sd = 0.0
        self._last_returns: np.ndarray | None = None
        self._last_price = 0.0

    # -- helpers -----------------------------------------------------------
    def _windows(self, z: np.ndarray):
        idx = np.arange(self.window, len(z))
        X = np.stack([z[i - self.window : i] for i in idx])
        return torch.tensor(X, dtype=torch.float32).unsqueeze(-1), torch.tensor(z[idx], dtype=torch.float32)

    # -- API ---------------------------------------------------------------
    def fit(self, series: pd.Series) -> "LstmForecaster":
        prices = np.asarray(series, dtype=float)
        if len(prices) < self.window + 20:
            raise ValueError(f"Need at least {self.window + 20} observations to train the LSTM")
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        r = np.diff(np.log(prices))
        self._mu, self._sd = float(r.mean()), float(r.std() or 1.0)
        z = (r - self._mu) / self._sd
        X, y = self._windows(z)

        n_val = max(10, int(len(X) * self.val_fraction))
        X_tr, y_tr, X_val, y_val = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]

        net = _Net(self.hidden, self.layers, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(X_tr), generator=g)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(X_tr[b]), y_tr[b])
                loss.backward()
                opt.step()

        net.eval()
        with torch.no_grad():
            val_pred = net(X_val).numpy()
        self._resid_sd = float(np.std((val_pred - y_val.numpy()) * self._sd))
        self._net = net
        self._last_returns = z[-self.window :].copy()
        self._last_price = float(prices[-1])
        return self

    def predict(self, steps: int) -> Forecast:
        if self._net is None or self._last_returns is None:
            raise RuntimeError("Model is not fitted")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        buf = list(self._last_returns)
        preds = []
        with torch.no_grad():
            for _ in range(steps):
                x = torch.tensor(buf[-self.window :], dtype=torch.float32).view(1, -1, 1)
                nxt = float(self._net(x).item())
                preds.append(nxt)
                buf.append(nxt)
        log_r = np.asarray(preds) * self._sd + self._mu
        log_path = np.log(self._last_price) + np.cumsum(log_r)
        h = np.arange(1, steps + 1)
        z = Z.get(round(self.confidence, 2), 1.96)
        band = z * self._resid_sd * np.sqrt(h)
        return Forecast(
            mean=np.exp(log_path),
            lower=np.exp(log_path - band),
            upper=np.exp(log_path + band),
            confidence=self.confidence,
        )

    def describe(self) -> str:
        return f"LSTM(window={self.window}, hidden={self.hidden}, epochs={self.epochs})"
