"""Multi-factor LSTM: price, volume, market, rates, earnings and fundamentals.

Why a *direct* multi-horizon model?
    Exogenous inputs (S&P 500, VIX, yields, volume...) are unknown in the future,
    so the model can't be rolled forward one day at a time like the price-only
    LSTM. Instead it looks at the last ``window`` days of all factors at the
    forecast origin and outputs the cumulative log return for every horizon
    1..H at once. Only information known at the origin is ever used.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .base import Forecast, Forecaster, interval_score
from .lstm import Z

HORIZON_BUCKETS = (30, 60, 120, 250, 365)

# Expected return of a stock with average market risk, above the risk-free rate
# (long-run US equity risk premium, ~5%/year). Used for the forecast's drift.
EQUITY_PREMIUM = 0.05
DEFAULT_RISK_FREE = 0.04


def horizon_bucket(days: int) -> int:
    """Smallest supported training horizon covering ``days`` (so models can be cached)."""
    for b in HORIZON_BUCKETS:
        if days <= b:
            return b
    raise ValueError(f"Horizon {days} exceeds the maximum of {HORIZON_BUCKETS[-1]} trading days")


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden: int, horizon: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.mean_head = nn.Linear(hidden, horizon)
        self.scale_head = nn.Linear(hidden, horizon)

    def forward(self, x):  # (batch, window, features) -> mean, log_sd: (batch, horizon) each
        out, _ = self.lstm(x)
        h = self.drop(out[:, -1, :])
        return self.mean_head(h), self.scale_head(h).clamp(-4, 3)


class FactorLstmForecaster(Forecaster):
    name = "factor_lstm"
    label = "Multi-factor LSTM (PyTorch)"
    requires_features = True

    def __init__(
        self,
        horizon: int = 30,
        window: int = 30,
        hidden: int = 32,
        dropout: float = 0.2,
        max_epochs: int = 60,
        patience: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        val_fraction: float = 0.15,
        min_samples: int = 120,
        confidence: float = 0.95,
        seed: int = 42,
        signal_z: float = 2.0,
        drift: bool = True,
    ):
        self.horizon, self.window, self.hidden, self.dropout = horizon, window, hidden, dropout
        self.max_epochs, self.patience, self.lr, self.weight_decay = max_epochs, patience, lr, weight_decay
        self.batch_size, self.val_fraction, self.min_samples = batch_size, val_fraction, min_samples
        self.confidence, self.seed = confidence, seed
        self.signal_z = signal_z  # standard errors the directional signal must clear (tuned by the improvement loop)
        self.drift = drift  # add the expected return for the stock's market risk (CAPM) to the forecast path
        self._daily_drift = 0.0
        self.drift_info: dict = {}
        self.columns: list[str] = []
        self.groups: dict[str, list[str]] = {}
        self.importance: dict[str, float] = {}
        self.epochs_trained = 0
        self.shrink = 0.0
        self._net: _Net | None = None

    # ------------------------------------------------------------------ data
    def _arrays(self, frame: pd.DataFrame):
        X = frame[self.columns].to_numpy(float)
        X = np.clip((X - self._x_mu) / self._x_sd, -5, 5)
        lc = np.log(frame["close"].to_numpy(float))
        return X, lc

    def _samples(self, X: np.ndarray, lc: np.ndarray):
        """Origins t with a full input window behind and H known days ahead."""
        H, W = self.horizon, self.window
        origins = np.arange(W - 1, len(lc) - H)
        xs = np.stack([X[t - W + 1 : t + 1] for t in origins])
        steps = np.arange(1, H + 1)
        ys = np.stack([lc[t + steps] - lc[t] for t in origins])
        return xs, ys

    def _train(self, xs, ys, epochs: int | None, val=None):
        """Train; with ``val`` use early stopping and return (net, best_epoch)."""
        torch.manual_seed(self.seed)
        net = _Net(xs.shape[2], self.hidden, self.horizon, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        X = torch.tensor(xs, dtype=torch.float32)
        Y = torch.tensor((ys - self._y_mu) / self._y_sd, dtype=torch.float32)
        if val is not None:
            Xv = torch.tensor(val[0], dtype=torch.float32)
            Yv = torch.tensor((val[1] - self._y_mu) / self._y_sd, dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed)
        best, best_state, best_epoch, bad = np.inf, None, 1, 0
        for epoch in range(1, (epochs or self.max_epochs) + 1):
            net.train()
            perm = torch.randperm(len(X), generator=g)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i : i + self.batch_size]
                opt.zero_grad()
                self._nll(net(X[b]), Y[b]).backward()
                opt.step()
            if val is None:
                continue
            net.eval()
            with torch.no_grad():
                v = float(self._nll(net(Xv), Yv))
            if v < best - 1e-4:
                best, best_state, best_epoch, bad = v, copy.deepcopy(net.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        return net, best_epoch

    @staticmethod
    def _nll(out, y):
        """Gaussian negative log-likelihood: learns the mean *and* how uncertain
        it should be given current conditions (VIX, recent volatility, earnings...)."""
        mu, log_sd = out
        return (log_sd + 0.5 * ((y - mu) / log_sd.exp()) ** 2).mean()

    def _predict_dist(self, net, xs) -> tuple[np.ndarray, np.ndarray]:
        """Predicted cumulative log return and its std, in real units."""
        with torch.no_grad():
            mu, log_sd = net(torch.tensor(xs, dtype=torch.float32))
        return mu.numpy() * self._y_sd + self._y_mu, log_sd.exp().numpy() * self._y_sd

    def _predict_returns(self, net, xs) -> np.ndarray:
        return self._predict_dist(net, xs)[0]

    # ------------------------------------------------------------------- API
    def fit(self, frame: pd.DataFrame, groups: dict[str, list[str]] | None = None) -> "FactorLstmForecaster":
        if not isinstance(frame, pd.DataFrame) or "close" not in frame:
            raise TypeError("FactorLstmForecaster.fit expects a DataFrame with a 'close' column plus features")
        self.columns = [c for c in frame.columns if c != "close"]
        if not self.columns:
            raise ValueError("No feature columns supplied")
        self.groups = groups or {"features": self.columns}

        n_origins = len(frame) - self.window + 1 - self.horizon
        if n_origins < self.min_samples:
            raise ValueError(
                f"Not enough history for a {self.horizon}-day multi-factor forecast "
                f"({max(n_origins, 0)} training samples, need {self.min_samples}). Use more years of history or a shorter horizon."
            )
        np.random.seed(self.seed)

        # Split by time. Validation origins start after a gap of H days so no
        # training target overlaps the validation period (purged split).
        n_val = max(20, int(n_origins * self.val_fraction))
        split_row = len(frame) - self.horizon - n_val  # first validation origin (row index)
        train_rows = frame.iloc[: split_row - self.horizon + 1]

        raw = train_rows[self.columns].to_numpy(float)
        self._x_mu, self._x_sd = raw.mean(0), raw.std(0) + 1e-8
        X, lc = self._arrays(frame)
        xs, ys = self._samples(X, lc)
        origin_rows = np.arange(self.window - 1, len(lc) - self.horizon)
        tr = origin_rows + self.horizon <= split_row - 1
        va = origin_rows >= split_row
        self._y_mu, self._y_sd = ys[tr].mean(0), ys[tr].std(0) + 1e-8

        # 1) model selection + uncertainty + factor importance on the validation tail
        net, best_epoch = self._train(xs[tr], ys[tr], None, val=(xs[va], ys[va]))
        pred_va, sd_va = self._predict_dist(net, xs[va])
        y_va = ys[va]
        # (a) Signal weight: shrink the predicted move toward "no change" (random
        #     walk) unless it is statistically significant on unseen data.
        self.shrink = self._signal_weight(pred_va, y_va)
        # (b) Uncertainty: blend the learned, factor-driven std with plain historical
        #     volatility, calibrate on unseen data, and never go below the random-walk
        #     band -- factors may widen the band (high VIX, earnings due) but not shrink it.
        hist_sd = self._hist_sd(lc[: split_row + 1])
        self._calib = np.clip(((self.shrink * pred_va - y_va) / np.sqrt(sd_va * hist_sd)).std(0), 0.5, 3.0)
        self.importance = self._group_importance(net, xs[va], y_va, hist_sd)

        # 2) refit on all samples for the selected number of epochs, so the
        #    final model also learns from the most recent data
        self._y_mu, self._y_sd = ys.mean(0), ys.std(0) + 1e-8
        self._net, _ = self._train(xs, ys, epochs=best_epoch)
        self.epochs_trained = best_epoch
        self._daily_drift, self.drift_info = self._expected_drift(frame) if self.drift else (0.0, {})
        self._last_window = X[-self.window :]
        self._last_log_close = float(lc[-1])
        self._hist_sd_now = self._hist_sd(lc)
        return self

    @staticmethod
    def _expected_drift(frame: pd.DataFrame) -> tuple[float, dict]:
        """Daily log drift from the CAPM: risk-free rate + beta x equity premium.

        This is the return investors require for holding a stock with this much
        market risk -- a long-run expectation, not a prediction of direction.
        Uses the 3-month T-bill yield and the stock's 60-day beta at the origin
        (Blume-adjusted toward 1, because short-window betas are noisy)."""
        rf, beta = DEFAULT_RISK_FREE, 1.0
        if "yield_3m" in frame and pd.notna(frame["yield_3m"].iloc[-1]):
            rf = float(np.clip(frame["yield_3m"].iloc[-1] / 100, 0.0, 0.12))
        if "beta_60d" in frame and pd.notna(frame["beta_60d"].iloc[-1]):
            beta = float(frame["beta_60d"].iloc[-1])
        beta_adj = float(np.clip(0.67 * beta + 0.33, 0.0, 2.5))
        annual = rf + beta_adj * EQUITY_PREMIUM
        return float(np.log1p(annual) / 252), {
            "risk_free_pct": round(rf * 100, 2),
            "beta": round(beta, 2),
            "beta_adjusted": round(beta_adj, 2),
            "equity_premium_pct": EQUITY_PREMIUM * 100,
            "expected_annual_return_pct": round(annual * 100, 2),
        }

    def _signal_weight(self, pred: np.ndarray, actual: np.ndarray) -> float:
        """OLS-through-origin weight of predicted vs. realised returns, minus
        ``signal_z`` standard errors, clipped to [0, 1]. Validation origins overlap by up to H
        days and the H outputs are correlated, so the effective sample size is
        roughly n / H; the standard error is inflated accordingly."""
        p, a = pred.ravel(), actual.ravel()
        sxx = float(np.sum(p**2))
        if sxx <= 0:
            return 0.0
        lam = float(np.sum(p * a) / sxx)
        resid_var = float(np.mean((a - lam * p) ** 2))
        n_eff = max(len(pred) / self.horizon, 2.0)
        se = np.sqrt(resid_var / sxx * len(p) / n_eff)
        return float(np.clip(lam - self.signal_z * se, 0.0, 1.0))

    def _band_sd(self, learned_sd: np.ndarray, hist_sd: np.ndarray) -> np.ndarray:
        return np.maximum(np.sqrt(learned_sd * hist_sd) * self._calib, hist_sd)

    def _hist_sd(self, log_close: np.ndarray, lookback: int = 250) -> np.ndarray:
        """Random-walk std of the h-day log return from the last year's daily volatility."""
        daily = float(np.std(np.diff(log_close[-(lookback + 1) :])))
        return daily * np.sqrt(np.arange(1, self.horizon + 1))

    def _group_importance(self, net, xs, ys, hist_sd) -> dict[str, float]:
        """Permutation importance per factor group: % increase in the validation
        95% interval score (penalises both a wrong centre and a badly sized band)
        when that group's inputs are shuffled across samples. Higher = more useful;
        values near or below 0 mean no measurable help on this stock."""
        rng = np.random.default_rng(self.seed)
        z = Z.get(round(self.confidence, 2), 1.96)
        alpha = 1 - self.confidence

        def score(x):
            mu, sd = self._predict_dist(net, x)
            mu, sd = self.shrink * mu, self._band_sd(sd, hist_sd)
            return interval_score(ys, mu - z * sd, mu + z * sd, alpha)

        base = score(xs)
        out = {}
        for group, cols in self.groups.items():
            idx = [self.columns.index(c) for c in cols if c in self.columns]
            if not idx:
                continue
            scores = []
            for _ in range(3):
                shuffled = xs.copy()
                perm = rng.permutation(len(xs))
                shuffled[:, :, idx] = xs[perm][:, :, idx]
                scores.append(score(shuffled))
            out[group] = round(float((np.mean(scores) - base) / base * 100), 2)
        return out

    def predict(self, steps: int) -> Forecast:
        if self._net is None:
            raise RuntimeError("Model is not fitted")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        if steps > self.horizon:
            raise ValueError(f"Model was trained for up to {self.horizon} days; asked for {steps}")
        mu, sd = self._predict_dist(self._net, self._last_window[None])
        path = self._last_log_close + self.shrink * mu[0][:steps] + self._daily_drift * np.arange(1, steps + 1)
        sd = np.maximum.accumulate(self._band_sd(sd[0], self._hist_sd_now))[:steps]  # uncertainty can't shrink with horizon
        band = Z.get(round(self.confidence, 2), 1.96) * sd
        return Forecast(mean=np.exp(path), lower=np.exp(path - band), upper=np.exp(path + band), confidence=self.confidence)

    def forecast_parts(self, steps: int) -> dict:
        """What the forecast change at ``steps`` days is made of, in %."""
        mu, _ = self._predict_dist(self._net, self._last_window[None])
        raw = float(mu[0][steps - 1])
        pct = lambda x: round(float(np.expm1(x) * 100), 2)  # noqa: E731
        return {
            "drift_pct": pct(self._daily_drift * steps),
            "signal_pct": pct(self.shrink * raw),
            "raw_signal_pct": pct(raw),
            "signal_weight": round(self.shrink, 3),
            **self.drift_info,
        }

    def describe(self) -> str:
        return (
            f"Multi-factor LSTM({len(self.columns)} features, window={self.window}, horizon={self.horizon}, "
            f"epochs={self.epochs_trained}, signal weight={self.shrink:.2f})"
        )
