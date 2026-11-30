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
        """Index the full panel per symbol for window building."""
        if self.features is None:
            raise ValueError("features must be set before prepare()")
        for sym, d in panel.groupby("symbol"):
            self._series[sym] = d.sort_values("date").reset_index(drop=True)
        return self

    def _windows(self, frame: pd.DataFrame):
        """(windows, kept row positions) for rows with a full lookback."""
        L, F = self.lookback, self.features
        Xs, keep = [], []
        for pos, (_idx, row) in enumerate(frame.iterrows()):
            d = self._series.get(row["symbol"])
            if d is None:
                continue
            j = int(np.searchsorted(d["date"].to_numpy(),
                                    np.datetime64(row["date"])))
            if j >= len(d) or d["date"].iloc[j] != row["date"] or j < L - 1:
                continue
            Xs.append(d[F].iloc[j - L + 1: j + 1].to_numpy(dtype=np.float64))
            keep.append(pos)
        if not Xs:
            return np.empty((0, L, len(F))), keep
        return np.stack(Xs), keep

    def fit(self, frame: pd.DataFrame) -> "SequenceForecaster":
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        d = frame.dropna(subset=["target_return"]).reset_index(drop=True)
        X, keep = self._windows(d)
        rows = d.iloc[keep]
        y_ret = rows["target_return"].to_numpy(dtype=np.float32)
        y_up = rows["target_up"].to_numpy(dtype=np.float32)
        self._mean = X.mean(axis=(0, 1))
        self._std = X.std(axis=(0, 1)) + 1e-9
        Xn = ((X - self._mean) / self._std).astype(np.float32)
        Xt = torch.tensor(Xn)
        rt = torch.tensor(y_ret)
        ut = torch.tensor(y_up)
        self._model = _TwoHeadRNN(self.cell, Xn.shape[2], self.hidden, self.dropout)
        opt = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()
        n = len(Xt)
        for _epoch in range(self.epochs):
            self._model.train()
            perm = torch.tensor(rng.permutation(n))
            for i in range(0, n, self.batch):
                idx = perm[i: i + self.batch]
                opt.zero_grad()
                pr, pu = self._model(Xt[idx])
                loss = mse(pr, rt[idx]) + 0.5 * bce(pu, ut[idx])
                loss.backward()
                opt.step()
        return self

    def _predict(self, frame: pd.DataFrame):
        d = frame.reset_index(drop=True)
        X, keep = self._windows(d)
        ret = np.full(len(d), np.nan)
        prob = np.full(len(d), np.nan)
        if len(X):
            Xn = ((X - self._mean) / self._std).astype(np.float32)
            self._model.eval()
            with torch.no_grad():
                pr, pu = self._model(torch.tensor(Xn))
            ret[keep] = pr.numpy()
            prob[keep] = torch.sigmoid(pu).numpy()
        return ret, prob

    def predict_return(self, frame: pd.DataFrame) -> np.ndarray:
        return self._predict(frame)[0]

    def predict_up_probability(self, frame: pd.DataFrame) -> np.ndarray:
        return self._predict(frame)[1]
