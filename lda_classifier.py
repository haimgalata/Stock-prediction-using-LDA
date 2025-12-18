from __future__ import annotations

import math
from typing import List

import numpy as np


class LdaClassifier:
    """Simple LDA implementation mirroring the Java version."""

    def __init__(self, reg: float) -> None:
        self.reg = float(reg)
        self.K: int | None = None
        self.d: int | None = None
        self.mu: np.ndarray | None = None
        self.pi: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.c: np.ndarray | None = None

    def fit(self, X: List[List[float]], y: List[int], num_classes: int) -> None:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        N, d = X_arr.shape
        if N == 0:
            raise ValueError("Empty dataset")

        self.K = num_classes
        self.d = d

        K = num_classes
        mu = np.zeros((K, d), dtype=float)
        counts = np.zeros(K, dtype=int)

        for i in range(N):
            k = y_arr[i]
            if k < 0 or k >= K:
                raise ValueError(f"Label out of range: {k}")
            mu[k] += X_arr[i]
            counts[k] += 1

        for k in range(K):
            if counts[k] == 0:
                raise ValueError(f"Empty class k={k}")
            mu[k] /= counts[k]

        pi = np.full(K, 1.0 / K, dtype=float)

        # pooled covariance
        sigma = np.zeros((d, d), dtype=float)
        for i in range(N):
            k = y_arr[i]
            diff = X_arr[i] - mu[k]
            sigma += np.outer(diff, diff)

        denom = max(1, N - K)
        sigma /= denom

        # regularization
        trace = float(np.trace(sigma))
        lambd = self.reg * (trace / max(1, d))
        sigma += np.eye(d) * lambd

        # w_k = Σ^{-1} μ_k, c_k = -1/2 μ_k^T w_k + log π_k
        w = np.empty_like(mu)
        c = np.empty(K, dtype=float)
        sigma_inv = np.linalg.inv(sigma)

        for k in range(K):
            w[k] = sigma_inv @ mu[k]
            mu_tw = float(mu[k] @ w[k])
            c[k] = -0.5 * mu_tw + math.log(max(pi[k], 1e-12))

        self.mu = mu
        self.pi = pi
        self.sigma = sigma
        self.w = w
        self.c = c

    def _scores(self, x: np.ndarray) -> np.ndarray:
        if self.w is None or self.c is None:
            raise RuntimeError("Model not fitted")
        return self.w @ x + self.c

    def predict_one(self, x: List[float] | np.ndarray) -> int:
        x_arr = np.asarray(x, dtype=float)
        s = self._scores(x_arr)
        return int(np.argmax(s))

    def predict(self, X: List[List[float]] | np.ndarray) -> list[int]:
        X_arr = np.asarray(X, dtype=float)
        return [self.predict_one(x) for x in X_arr]

    def predict_proba(self, x: List[float] | np.ndarray) -> list[float]:
        x_arr = np.asarray(x, dtype=float)
        s = self._scores(x_arr)
        max_s = float(np.max(s))
        exp_s = np.exp(s - max_s)
        exp_s /= np.sum(exp_s)
        return exp_s.tolist()


