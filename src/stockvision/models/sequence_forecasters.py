"""GRU / LSTM sequence forecasters — Stage 4 candidates (own PyTorch).

Same task and protocol as every other candidate: next-session log
return (regression head) and direction (probability head), features
standardised with TRAIN statistics only. Inputs are lookback windows of
the project's causal features ending at the forecast row itself, built
per symbol from the full panel, so an eval segment's first rows still
see their earlier, causal history.

The Round-2 zoo's LSTM (lookback 20, hidden 64, dropout 0.2) scored
test skill -4.32% and was pruned. Stage 4 re-runs the LSTM and adds a
GRU under the current protocol for a fair, current comparison. Neural
candidates run a single seed (42), disclosed wherever their numbers
appear: small differences against them are seed noise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

torch.set_num_threads(2)


class _TwoHeadRNN(nn.Module):
    def __init__(self, cell: str, n_features: int, hidden: int, dropout: float):
        super().__init__()
        rnn_cls = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn_cls(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ret_head = nn.Linear(hidden, 1)
        self.up_head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        h = self.drop(out[:, -1, :])
        return self.ret_head(h).squeeze(-1), self.up_head(h).squeeze(-1)


class SequenceForecaster:
    def __init__(self, cell: str = "gru", lookback: int = 20, hidden: int = 64,
                 dropout: float = 0.2, epochs: int = 25, lr: float = 1e-3,
                 batch: int = 256, seed: int = 42, features=None):
        self.cell, self.lookback, self.hidden = cell, lookback, hidden
        self.dropout, self.epochs, self.lr = dropout, epochs, lr
        self.batch, self.seed = batch, seed
        self.features = list(features) if features is not None else None
        self._series: dict = {}
        self._mean = self._std = None
        self._model: _TwoHeadRNN | None = None

    def prepare(self, panel: pd.DataFrame) -> "SequenceForecaster":
        """Cache each symbol's dates and float32 feature matrix."""
        if self.features is None:
            raise ValueError("features must be set before prepare()")
        self._series.clear()
        for sym, d in panel.groupby("symbol", sort=False):
            d = d.sort_values("date")
            dates = d["date"].to_numpy(dtype="datetime64[ns]")
            values = d.loc[:, self.features].to_numpy(dtype=np.float32, copy=True)
            self._series[sym] = (dates, values)
        return self

    def _windows(self, frame: pd.DataFrame):
        """Build float32 lookback windows and original row positions."""
        L, n_features = self.lookback, len(self.features)
        if frame.empty:
            return np.empty((0, L, n_features), dtype=np.float32), []

        all_windows, all_positions = [], []
        for sym, group in frame.groupby("symbol", sort=False):
            cached = self._series.get(sym)
            if cached is None:
                continue
            dates, values = cached
            row_dates = group["date"].to_numpy(dtype="datetime64[ns]")
            j = np.searchsorted(dates, row_dates)

            valid = (j < len(dates)) & (j >= L - 1)
            candidate = np.flatnonzero(valid)
            if candidate.size == 0:
                continue
            candidate = candidate[dates[j[candidate]] == row_dates[candidate]]
            if candidate.size == 0:
                continue

            # A view over the cached matrix; copy only the selected windows.
            view = np.lib.stride_tricks.sliding_window_view(
                values, window_shape=L, axis=0
            ).transpose(0, 2, 1)
            windows = view[j[candidate] - L + 1].astype(np.float32, copy=True)
            all_windows.append(windows)
            all_positions.append(group.index.to_numpy()[candidate])

        if not all_windows:
            return np.empty((0, L, n_features), dtype=np.float32), []
        X = np.concatenate(all_windows, axis=0)
        keep = np.concatenate(all_positions).astype(np.int64).tolist()
        return X, keep

    def fit(self, frame: pd.DataFrame) -> "SequenceForecaster":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        d = frame.dropna(subset=["target_return"]).reset_index(drop=True)
        X, keep = self._windows(d)
        if not keep:
            raise ValueError(
                "No valid sequence windows were created. Check lookback, "
                "symbol/date alignment, and feature availability."
            )

        rows = d.iloc[keep]
        y_ret = rows["target_return"].to_numpy(dtype=np.float32)
        y_up = rows["target_up"].to_numpy(dtype=np.float32)

        # Statistics are calculated from training windows only.
        self._mean = X.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        self._std = X.std(axis=(0, 1), dtype=np.float64).astype(np.float32) + 1e-9
        X -= self._mean[None, None, :]
        X /= self._std[None, None, :]

        # Shares X's memory; avoids a second full-sized tensor copy.
        Xt = torch.from_numpy(X)
        rt, ut = torch.from_numpy(y_ret), torch.from_numpy(y_up)
        self._model = _TwoHeadRNN(
            self.cell, X.shape[2], self.hidden, self.dropout
        )
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
        n = len(Xt)

        for _epoch in range(self.epochs):
            self._model.train()
            perm = rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = torch.as_tensor(perm[i:i + self.batch], dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                pr, pu = self._model(Xt[idx])
                loss = mse(pr, rt[idx]) + 0.5 * bce(pu, ut[idx])
                loss.backward()
                opt.step()
        return self

    def _predict(self, frame: pd.DataFrame):
        d = frame.reset_index(drop=True)
        X, keep = self._windows(d)
        ret = np.full(len(d), np.nan, dtype=np.float32)
        prob = np.full(len(d), np.nan, dtype=np.float32)
        if len(X):
            X -= self._mean[None, None, :]
            X /= self._std[None, None, :]
            self._model.eval()
            with torch.no_grad():
                for i in range(0, len(X), self.batch):
                    xb = torch.from_numpy(X[i:i + self.batch])
                    pr, pu = self._model(xb)
                    positions = np.asarray(keep[i:i + self.batch], dtype=np.int64)
                    ret[positions] = pr.numpy()
                    prob[positions] = torch.sigmoid(pu).numpy()
        return ret, prob

    def predict_return(self, frame: pd.DataFrame) -> np.ndarray:
        return self._predict(frame)[0]

    def predict_up_probability(self, frame: pd.DataFrame) -> np.ndarray:
        return self._predict(frame)[1]
