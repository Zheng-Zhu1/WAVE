from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import LabelEncoder, StandardScaler


def gate_diagnostics(gate: np.ndarray, collapse_threshold: float = 0.02) -> dict:
    values = np.asarray(gate, dtype=float).reshape(-1)
    if not len(values):
        raise ValueError("gate must contain at least one value")
    std = float(values.std())
    return {
        "mean": float(values.mean()),
        "std": std,
        "min": float(values.min()),
        "max": float(values.max()),
        "collapse_threshold": float(collapse_threshold),
        "collapsed": bool(std < collapse_threshold),
    }


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = LabelEncoder().fit_transform(np.asarray(y_true))
    y_pred = LabelEncoder().fit_transform(np.asarray(y_pred))
    size = max(y_true.max(), y_pred.max()) + 1
    matrix = np.zeros((size, size), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        matrix[pred, true] += 1
    rows, cols = linear_sum_assignment(matrix.max() - matrix)
    return float(matrix[rows, cols].sum() / len(y_true))


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int,
    seed: int,
    n_init: int = 20,
    labels: np.ndarray | None = None,
    return_details: bool = False,
):
    scaler = StandardScaler()
    scaled_embeddings = scaler.fit_transform(embeddings)
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init)
    prediction = kmeans.fit_predict(scaled_embeddings)
    can_score = 1 < n_clusters < len(scaled_embeddings)
    result = {
        "silhouette": float(silhouette_score(scaled_embeddings, prediction))
        if can_score
        else 0.0
    }
    if labels is not None:
        result.update(
            acc=clustering_accuracy(labels, prediction),
            nmi=float(normalized_mutual_info_score(labels, prediction)),
            ari=float(adjusted_rand_score(labels, prediction)),
        )
    basic = (prediction, result, kmeans.cluster_centers_)
    if return_details:
        return (*basic, scaled_embeddings, scaler)
    return basic


def find_cluster_representatives(
    embeddings: np.ndarray,
    predictions: np.ndarray,
    centroids: np.ndarray,
) -> list[dict]:
    """For each cluster, select the sample closest to its centroid.

    Args:
        embeddings: Scaled embeddings of shape (N, D).
        predictions: K-Means cluster labels of shape (N,).
        centroids: Cluster centers of shape (K, D).

    Returns:
        A list of dicts, one per cluster, each containing:
        ``cluster`` (int), ``index`` (int — original sample index),
        ``distance`` (float — Euclidean distance to centroid).
    """
    representatives = []
    for k in range(centroids.shape[0]):
        mask = predictions == k
        if not mask.any():
            continue
        cluster_embeddings = embeddings[mask]
        cluster_indices = np.where(mask)[0]
        distances = np.linalg.norm(cluster_embeddings - centroids[k], axis=1)
        best = np.argmin(distances)
        representatives.append({
            "cluster": int(k),
            "index": int(cluster_indices[best]),
            "distance": float(distances[best]),
        })
    return representatives
