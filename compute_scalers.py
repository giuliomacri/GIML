"""
Compute model/scalers.json: the mean and standard deviation of the training set.

The network works on standardized inputs and outputs, (value - mean) / scale. In
giml_train.ipynb these come from sklearn's StandardScaler, fitted on the whole filtered
10^7-model dataset before the train/validation split. This script computes the same numbers
in chunks, so the 4 GB of CSV files do not need to fit in memory. It also stores the minimum
and maximum of each feature, which the GUI uses to warn about inputs outside the training set.

Usage:
    python compute_scalers.py data/X_data_1e07.csv data/Y_data_1e07.csv model/scalers.json
"""

import json
import sys

import numpy as np
import pandas as pd


def training_mask(X, Y, h2_min=1.0, h2_max=1e3, k2_min=0.2, k2_max=1e3, Rgs_max=4.6e3):
    """Same cuts as filter_data() in giml_dataset_mod.py, with its default arguments."""
    return ((np.abs(X[:, 7]) < Rgs_max) &
            (X[:, 1] >= h2_min) & (X[:, 1] <= h2_max) &
            (X[:, 2] >= k2_min) & (X[:, 2] <= k2_max) &
            (Y[:, 0] >= 0) & (Y[:, 0] <= 0.1) &
            (Y[:, 1] >= 0) & (Y[:, 1] <= 0.1) &
            (Y[:, 2] >= 0) & (Y[:, 2] <= 0.3) &
            (Y[:, 4] >= 0.1) & (Y[:, 4] <= 0.5) &
            (Y[:, 5] >= 800) & (Y[:, 5] <= 1200) &
            (Y[:, 6] >= Y[:, 5]) & (Y[:, 6] <= 1200) &
            (Y[:, 7] >= Y[:, 6]) & (Y[:, 7] <= 1400) &
            (Y[:, 8] > 2500) & (Y[:, 8] <= 5000) &
            (Y[:, 9] >= 5000) & (Y[:, 9] <= 8000) &
            (Y[:, 10] >= 0.1) & (Y[:, 10] <= 5.0) &
            (Y[:, 11] >= 13) & (Y[:, 11] <= 16))


class RunningStats:
    """Mean and population variance merged chunk by chunk (Chan et al. 1979)."""

    def __init__(self, n_features):
        self.n = 0
        self.mean = np.zeros(n_features)
        self.m2 = np.zeros(n_features)
        self.min = np.full(n_features, np.inf)
        self.max = np.full(n_features, -np.inf)

    def update(self, A):
        if len(A) == 0:
            return
        n_b = len(A)
        mean_b = A.mean(axis=0)
        m2_b = ((A - mean_b) ** 2).sum(axis=0)
        delta = mean_b - self.mean
        n = self.n + n_b
        self.mean = self.mean + delta * n_b / n
        self.m2 = self.m2 + m2_b + delta ** 2 * self.n * n_b / n
        self.n = n
        self.min = np.minimum(self.min, A.min(axis=0))
        self.max = np.maximum(self.max, A.max(axis=0))

    def result(self):
        std = np.sqrt(self.m2 / self.n)
        scale = np.where(std == 0, 1.0, std)  # StandardScaler leaves constant features unscaled
        return {"mean": self.mean.tolist(), "scale": scale.tolist(),
                "min": self.min.tolist(), "max": self.max.tolist()}


def main(x_path, y_path, out_path, chunksize=500_000):
    x_stats, y_stats = RunningStats(8), RunningStats(13)
    x_chunks = pd.read_csv(x_path, chunksize=chunksize)
    y_chunks = pd.read_csv(y_path, chunksize=chunksize)
    n_total = 0
    for xc, yc in zip(x_chunks, y_chunks):
        X, Y = xc.to_numpy(float), yc.to_numpy(float)
        mask = training_mask(X, Y)
        x_stats.update(X[mask])
        y_stats.update(Y[mask])
        n_total += len(X)
        print(f"\r{n_total:,} rows read, {x_stats.n:,} kept", end="", flush=True)
    print()

    out = {"n_samples": x_stats.n, "X": x_stats.result(), "Y": y_stats.result()}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
