"""k-nearest neighbours written from scratch with NumPy (no scikit-learn)."""
import numpy as np


class KNN:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.n_classes = int(y.max()) + 1
        return self

    def _distances(self, Q: np.ndarray) -> np.ndarray:
        # squared Euclidean distance via ||q||^2 + ||x||^2 - 2 q.x  (fast, no loops)
        q2 = (Q ** 2).sum(1, keepdims=True)
        x2 = (self.X ** 2).sum(1)
        return np.maximum(q2 + x2 - 2 * Q @ self.X.T, 0)

    def predict(self, Q: np.ndarray, batch: int = 512) -> np.ndarray:
        out = []
        for s in range(0, len(Q), batch):
            d = self._distances(Q[s:s + batch].astype(np.float32))
            nn = np.argpartition(d, kth=min(self.k, d.shape[1] - 1), axis=1)[:, :self.k]
            votes = np.zeros((len(nn), self.n_classes))
            for j in range(self.k):
                # closer neighbours get a slightly bigger vote -> breaks ties
                w = 1.0 / (1e-6 + np.take_along_axis(d, nn[:, j:j + 1], 1)[:, 0])
                np.add.at(votes, (np.arange(len(nn)), self.y[nn[:, j]]), w)
            out.append(votes.argmax(1))
        return np.concatenate(out)
