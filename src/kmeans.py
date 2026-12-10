"""k-means clustering written from scratch in NumPy (Lloyd's algorithm with k-means++ init)."""
import numpy as np


def _kmeanspp_init(X, k, rng):
    """k-means++: first center at random, each next one chosen with prob. proportional to squared distance."""
    n = X.shape[0]
    centers = [X[rng.integers(n)]]
    d2 = ((X - centers[0]) ** 2).sum(1)
    for _ in range(1, k):
        probs = d2 / d2.sum()
        centers.append(X[rng.choice(n, p=probs)])
        d2 = np.minimum(d2, ((X - centers[-1]) ** 2).sum(1))
    return np.array(centers)


def _sq_dists(X, C):
    """Squared Euclidean distance from every row of X to every row of C."""
    return (X ** 2).sum(1)[:, None] - 2 * X @ C.T + (C ** 2).sum(1)[None, :]


def kmeans_single(X, k, rng, max_iter=300, tol=1e-6):
    C = _kmeanspp_init(X, k, rng)
    prev = np.inf
    for _ in range(max_iter):
        D = _sq_dists(X, C)
        labels = D.argmin(1)
        cost = D[np.arange(len(X)), labels].sum()
        # Update step: each center moves to the mean of its points (empty clusters keep their center).
        for j in range(k):
            members = X[labels == j]
            if len(members):
                C[j] = members.mean(0)
        if prev - cost < tol * max(prev, 1.0):
            break
        prev = cost
    D = _sq_dists(X, C)
    labels = D.argmin(1)
    return labels, C, D[np.arange(len(X)), labels].sum()


class KMeans:
    """Minimal k-means with the same idea as sklearn.cluster.KMeans: n_init restarts, keep the lowest cost."""

    def __init__(self, n_clusters=5, n_init=10, max_iter=300, random_state=0):
        self.n_clusters, self.n_init, self.max_iter, self.random_state = n_clusters, n_init, max_iter, random_state

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            labels, C, cost = kmeans_single(X, self.n_clusters, rng, self.max_iter)
            if best is None or cost < best[2]:
                best = (labels, C, cost)
        self.labels_, self.cluster_centers_, self.inertia_ = best
        return self

    def predict(self, X):
        return _sq_dists(np.asarray(X, dtype=np.float64), self.cluster_centers_).argmin(1)
