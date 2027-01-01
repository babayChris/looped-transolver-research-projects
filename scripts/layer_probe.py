"""Streaming multi-output ridge probes, fitted independently at each frozen layer.

Add training geometries only. Prediction and R² use separate, held-out rows.
The ridge objective uses mean squared loss, standardized input channels and
an unpenalized intercept. No test statistics enter the fit or prediction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


RIDGE = 1e-4
_ROWS = 8192  # One 128-channel float64 workspace is at most 8 MiB.


def _slices(n):
    for start in range(0, n, _ROWS):
        yield slice(start, min(start + _ROWS, n))


def _array(a, ndim, name):
    a = np.asarray(a)
    if a.ndim != ndim or not all(a.shape) or a.dtype.kind not in "fiu":
        raise ValueError(f"Expected a nonempty, real {ndim}D {name} array")
    # Check before mutating any running statistics, without a full-size mask.
    for matrix in (a if ndim == 3 else (a,)):
        for ix in _slices(len(matrix)):
            if not np.isfinite(matrix[ix]).all():
                raise ValueError(f"Nonfinite {name}")
    return a


def _center(x):
    """Center a float64 workspace in place and return its mean.

    Shifting by one observation first keeps constant channels exactly zero,
    even when the repeated value has a non-exact floating point sum.
    """
    origin = x[0].copy()
    x -= origin
    offset = x.mean(axis=0)
    x -= offset
    return origin + offset


@dataclass(frozen=True)
class RidgeFit:
    weights: np.ndarray  # [layers, d, q], in original channel units
    mean_x: np.ndarray
    mean_y: np.ndarray

    def predict(self, features):
        """Predict [layers, n, q] without recentering on evaluation geometries."""
        x = _array(features, 3, "features")
        layers, n, d = x.shape
        if (layers, d) != self.mean_x.shape:
            raise ValueError("Layer or channel count differs from the fit")
        result = np.empty((layers, n, self.mean_y.size), dtype=np.float64)
        buffer = np.empty((min(n, _ROWS), d), dtype=np.float64)
        for layer in range(layers):
            for ix in _slices(n):
                block = buffer[:ix.stop - ix.start]
                block[:] = x[layer, ix]
                block -= self.mean_x[layer]
                np.matmul(block, self.weights[layer], out=result[layer, ix])
        result += self.mean_y
        return result


class RidgeMoments:
    """Accumulate centered sums of products in O(layers × d × (d + q)) storage."""

    def __init__(self):
        self.n = 0

    def add(self, features, targets):
        """Append paired features [layers, n, d] and targets [n, q]."""
        x = _array(features, 3, "features")
        y = _array(targets, 2, "targets")
        layers, n, d = x.shape
        q = y.shape[1]
        if len(y) != n:
            raise ValueError("Features and targets must have the same number of rows")
        if not self.n:
            self.mean_x = np.zeros((layers, d))
            self.mean_y = np.zeros(q)
            self.xx = np.zeros((layers, d, d))
            self.xy = np.zeros((layers, d, q))
        elif self.mean_x.shape != (layers, d) or self.mean_y.size != q:
            raise ValueError("Layer, channel or target count changed")

        buffer = np.empty((min(n, _ROWS), d), dtype=np.float64)
        for ix in _slices(n):
            m = ix.stop - ix.start
            fraction = m / (self.n + m)
            between = self.n * fraction
            response = np.array(y[ix], dtype=np.float64, order="C", copy=True)
            dy = _center(response) - self.mean_y
            self.mean_y += fraction * dy
            block = buffer[:m]
            for layer in range(layers):
                block[:] = x[layer, ix]
                dx = _center(block) - self.mean_x[layer]
                self.mean_x[layer] += fraction * dx
                # Combine within- and between-batch sums. Centering each new
                # geometry alone would discard information in the batch means.
                self.xx[layer] += block.T @ block
                self.xy[layer] += block.T @ response
                if self.n:
                    self.xx[layer] += between * np.outer(dx, dx)
                    self.xy[layer] += between * np.outer(dx, dy)
            self.n += m
        return self

    def solve(self):
        """Solve using population standard deviations and n × 1e-4 on the diagonal."""
        if not self.n:
            raise ValueError("No training observations")
        sd = np.sqrt(self.xx.diagonal(axis1=1, axis2=2) / self.n)
        inv = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0)
        gram = self.xx * inv[:, :, None] * inv[:, None, :]
        indices = np.arange(sd.shape[1])
        gram[:, indices, indices] += self.n * RIDGE
        coef = np.linalg.solve(gram, self.xy * inv[:, :, None])
        return RidgeFit(coef * inv[:, :, None], self.mean_x.copy(), self.mean_y.copy())


def test_r2(truth, predictions):
    """Pooled held-out R² [layers, q], with NaN for constant test targets."""
    y = _array(truth, 2, "truth")
    pred = _array(predictions, 3, "predictions")
    if y.shape != pred.shape[1:]:
        raise ValueError("Truth and predictions must agree on rows and targets")
    layers, n, q = pred.shape
    sse = np.zeros((layers, q))
    sst = np.zeros(q)
    mean = np.zeros(q)
    for ix in _slices(n):
        block = np.array(y[ix], dtype=np.float64, order="C", copy=True)
        delta = _center(block) - mean
        fraction = len(block) / ix.stop
        mean += fraction * delta
        sst += np.einsum("ij,ij->j", block, block) + ix.start * fraction * delta**2
        for layer in range(layers):
            difference = np.subtract(pred[layer, ix], y[ix], dtype=np.float64)
            sse[layer] += np.einsum("ij,ij->j", difference, difference)
    return 1.0 - np.divide(sse, sst, out=np.full_like(sse, np.nan), where=sst > 0)


test_r2.__test__ = False  # Also safe to import by name in pytest modules.
